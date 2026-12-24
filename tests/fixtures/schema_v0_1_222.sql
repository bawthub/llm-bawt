


SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;


CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA public;



COMMENT ON EXTENSION pg_trgm IS 'text similarity measurement and index searching based on trigrams';



CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;



COMMENT ON EXTENSION vector IS 'vector data type and ivfflat and hnsw access methods';



CREATE TYPE public.entitytype AS ENUM (
    'USER',
    'BOT'
);


ALTER TYPE public.entitytype OWNER TO test_user;


CREATE TYPE public.jobstatus AS ENUM (
    'PENDING',
    'RUNNING',
    'SUCCESS',
    'FAILED',
    'SKIPPED'
);


ALTER TYPE public.jobstatus OWNER TO test_user;


CREATE TYPE public.jobtype AS ENUM (
    'PROFILE_MAINTENANCE',
    'HISTORY_SUMMARIZATION',
    'MEDIA_GC',
    'TOOL_RESULT_GC',
    'HARNESS_VERSION_CHECK',
    'PLAYGROUND_EXPIRY',
    'SEND_PROMPT',
    'IDLE_CONTEXT_RESET',
    'THREAD_AUTO_ARCHIVE',
    'GUIDANCE_RUN'
);


ALTER TYPE public.jobtype OWNER TO test_user;


CREATE FUNCTION public.bot_profiles_check_model_endpoint() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
DECLARE
    endpoint_protocol TEXT;
    endpoint_vendor TEXT;
    endpoint_model_key TEXT;
    endpoint_auth TEXT;
BEGIN
    -- No model (TASK-3185): only an outside-agent identity, which never runs.
    -- The API decides who may (tagged external and inactive); tags live in
    -- another table and are written after the profile on create.
    IF NEW.endpoint_id IS NULL THEN
        NEW.default_model := NULL;
        NEW.secondary_endpoint_id := NULL;
        NEW.agent_backend := CASE NEW.harness
            WHEN 'chat' THEN NULL
            WHEN 'claude-proxy' THEN 'claude-code'
            ELSE NEW.harness
        END;
        RETURN NEW;
    END IF;

    SELECT a.protocol, a.vendor, m.key, a.auth_mechanism
      INTO endpoint_protocol, endpoint_vendor, endpoint_model_key, endpoint_auth
      FROM model_endpoints e
      JOIN access_paths a ON a.id = e.access_path_id
      JOIN models m ON m.id = e.model_id
     WHERE e.id = NEW.endpoint_id;

    IF endpoint_protocol IS NULL THEN
        RAISE EXCEPTION 'bot %: endpoint_id % does not exist', NEW.slug, NEW.endpoint_id
        USING ERRCODE = 'foreign_key_violation';
    END IF;

    -- Chat also runs Messages routes reached with a key or none (TASK-3175).
    IF NEW.harness = 'chat' AND NOT (
           endpoint_protocol = 'chat-completions'
           OR (endpoint_protocol = 'anthropic-messages'
               AND endpoint_auth IN ('api-key', 'none', 'configured'))) THEN
        RAISE EXCEPTION 'bot %: chat harness requires a chat-completions or key-reached Messages endpoint, got %',
            NEW.slug, endpoint_protocol USING ERRCODE = 'check_violation';
    ELSIF NEW.harness = 'codex' AND endpoint_protocol <> 'responses' THEN
        RAISE EXCEPTION 'bot %: codex harness requires responses endpoint, got %',
            NEW.slug, endpoint_protocol USING ERRCODE = 'check_violation';
    ELSIF NEW.harness = 'claude-code'
          AND (endpoint_protocol <> 'anthropic-messages' OR endpoint_vendor <> 'anthropic') THEN
        RAISE EXCEPTION 'bot %: claude-code requires an Anthropic Messages endpoint',
            NEW.slug USING ERRCODE = 'check_violation';
    ELSIF NEW.harness = 'claude-proxy'
          AND (endpoint_vendor = 'anthropic'
               OR endpoint_protocol NOT IN ('anthropic-messages', 'responses', 'chat-completions')) THEN
        RAISE EXCEPTION 'bot %: claude-proxy requires a non-Anthropic proxy endpoint',
            NEW.slug USING ERRCODE = 'check_violation';
    ELSIF NEW.harness NOT IN ('chat', 'codex', 'claude-code', 'claude-proxy') THEN
        RAISE EXCEPTION 'bot %: unknown harness %', NEW.slug, NEW.harness
        USING ERRCODE = 'check_violation';
    END IF;

    -- The normalized pair is canonical. These two columns are derived mirrors
    -- retained for existing bot/runtime interfaces, never independent inputs.
    NEW.default_model := endpoint_model_key;
    NEW.agent_backend := CASE NEW.harness
        WHEN 'chat' THEN NULL
        WHEN 'claude-proxy' THEN 'claude-code'
        ELSE NEW.harness
    END;
    RETURN NEW;
END;
$$;


ALTER FUNCTION public.bot_profiles_check_model_endpoint() OWNER TO test_user;


COMMENT ON FUNCTION public.bot_profiles_check_model_endpoint() IS 'llm-bawt model catalog a5fda0f74298cea37d725a1e71dcf0536262459d322ac24070eebead618a9b64';



CREATE FUNCTION public.bot_slug_aliases_guard() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
  PERFORM pg_advisory_xact_lock(hashtext('bot-storage'), hashtext(NEW.old_slug));
  IF EXISTS (SELECT 1 FROM bot_profiles
             WHERE COALESCE(NULLIF(regexp_replace(lower(slug), '[^a-z0-9_]', '', 'g'), ''), 'default') = NEW.old_slug) THEN
    RAISE EXCEPTION 'bot slug % is a live bot; an alias may only reserve a retired slug', NEW.old_slug
      USING ERRCODE = 'unique_violation';
  END IF;
  RETURN NEW;
END $$;


ALTER FUNCTION public.bot_slug_aliases_guard() OWNER TO test_user;


CREATE FUNCTION public.inter_bot_deliveries_bump_revision() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
        BEGIN
            NEW.revision := OLD.revision + 1;
            RETURN NEW;
        END;
        $$;


ALTER FUNCTION public.inter_bot_deliveries_bump_revision() OWNER TO test_user;


CREATE FUNCTION public.inter_bot_deliveries_settle_batch() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
        BEGIN
            IF NEW.status = OLD.status
               OR NOT (COALESCE(OLD.metadata_json, '{}'::jsonb) ? 'batch_member_ids') THEN
                RETURN NEW;
            END IF;
            IF NEW.status = 'DELIVERED' THEN
                UPDATE inter_bot_deliveries SET status='DELIVERED',
                    delivered_at=COALESCE(delivered_at, now()), updated_at=now()
                WHERE batch_head_id=NEW.id AND status='DISPATCHING' AND delivery_mode='batched';
            ELSIF NEW.status = 'FAILED'
                  AND (COALESCE(NEW.metadata_json->>'restart_retry_pending', '') = 'true'
                       OR current_setting('llm_bawt.batch_hold', true) = NEW.id) THEN
                -- A restart-retry decision is pending: settle_retry() decides
                -- the followers with it, keeping the batch under one owner.
                RETURN NEW;
            ELSIF NEW.status = 'QUEUED' THEN
                UPDATE inter_bot_deliveries SET status='QUEUED', delivery_mode=NULL,
                    target_turn_id=NULL, available_at=now(), next_retry_at=NULL,
                    last_error='released with its inbox batch head', updated_at=now()
                WHERE batch_head_id=NEW.id AND status='DISPATCHING' AND delivery_mode='batched';
            ELSIF NEW.status IN ('FAILED', 'CANCELLED') THEN
                UPDATE inter_bot_deliveries SET status=NEW.status,
                    last_error=COALESCE(NEW.last_error, 'inbox batch head ended'), updated_at=now()
                WHERE batch_head_id=NEW.id AND status='DISPATCHING' AND delivery_mode='batched';
            ELSE
                RETURN NEW;
            END IF;
            IF NEW.status <> 'DELIVERED' THEN
                NEW.metadata_json := NEW.metadata_json - 'batch_member_ids' - 'batch_prompt';
            END IF;
            RETURN NEW;
        END;
        $$;


ALTER FUNCTION public.inter_bot_deliveries_settle_batch() OWNER TO test_user;


CREATE FUNCTION public.messages_content_tsv(content text) RETURNS tsvector
    LANGUAGE plpgsql IMMUTABLE STRICT PARALLEL SAFE
    AS $$
BEGIN
    RETURN to_tsvector('english'::regconfig, content);
EXCEPTION WHEN program_limit_exceeded THEN
    RETURN to_tsvector('english'::regconfig, left(content, 100000));
END
$$;


ALTER FUNCTION public.messages_content_tsv(content text) OWNER TO test_user;


CREATE FUNCTION public.messages_content_tsv_fill() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    NEW.content_tsv := messages_content_tsv(NEW.content);
    RETURN NEW;
END
$$;


ALTER FUNCTION public.messages_content_tsv_fill() OWNER TO test_user;

SET default_tablespace = '';

SET default_table_access_method = heap;


CREATE TABLE public.access_paths (
    id bigint NOT NULL,
    key character varying(128) NOT NULL,
    vendor character varying(64) NOT NULL,
    protocol character varying(32) NOT NULL,
    base_url text,
    auth_mechanism character varying(64) NOT NULL,
    engine_kind character varying(64),
    system_prompt_overrides jsonb DEFAULT '{}'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT access_paths_protocol_check CHECK (((protocol)::text = ANY ((ARRAY['chat-completions'::character varying, 'responses'::character varying, 'anthropic-messages'::character varying])::text[])))
);


ALTER TABLE public.access_paths OWNER TO test_user;


CREATE SEQUENCE public.access_paths_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.access_paths_id_seq OWNER TO test_user;


ALTER SEQUENCE public.access_paths_id_seq OWNED BY public.access_paths.id;



CREATE TABLE public.api_balance_ledger (
    turn_id character varying(128) NOT NULL,
    provider character varying(64) NOT NULL,
    access_path_key character varying(64) NOT NULL,
    turn_created_at timestamp with time zone NOT NULL,
    cost_usd numeric(18,8),
    updated_at timestamp with time zone NOT NULL,
    source character varying(16) DEFAULT 'chat'::character varying NOT NULL,
    usage_json text
);


ALTER TABLE public.api_balance_ledger OWNER TO test_user;


CREATE TABLE public.api_balances (
    provider character varying(64) NOT NULL,
    anchor_usd numeric(18,8) NOT NULL,
    anchor_at timestamp with time zone NOT NULL,
    spent_usd numeric(18,8) DEFAULT 0 NOT NULL,
    unpriced_turns integer DEFAULT 0 NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    CONSTRAINT api_balances_anchor_usd_nonnegative CHECK ((anchor_usd >= (0)::numeric))
);


ALTER TABLE public.api_balances OWNER TO test_user;


CREATE TABLE public.approval_approver_fanout (
    request_id text NOT NULL,
    approver_bot_id text NOT NULL,
    user_id text NOT NULL,
    state text NOT NULL,
    request_delivery_id text,
    resolved_delivery_id text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


ALTER TABLE public.approval_approver_fanout OWNER TO test_user;


CREATE TABLE public.bot_profile_changes (
    id bigint NOT NULL,
    bot_slug character varying(128) NOT NULL,
    changed_by character varying(128) NOT NULL,
    change_note text,
    changes jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT bot_profile_changes_changes_check CHECK ((jsonb_typeof(changes) = 'object'::text))
);


ALTER TABLE public.bot_profile_changes OWNER TO test_user;


CREATE SEQUENCE public.bot_profile_changes_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.bot_profile_changes_id_seq OWNER TO test_user;


ALTER SEQUENCE public.bot_profile_changes_id_seq OWNED BY public.bot_profile_changes.id;



CREATE TABLE public.bot_profile_tags (
    bot_slug character varying(128) NOT NULL,
    tag_slug character varying(64) NOT NULL,
    assigned_at timestamp with time zone DEFAULT now() NOT NULL,
    assigned_by character varying(128),
    CONSTRAINT bot_profile_tags_bot_slug_check CHECK ((((bot_slug)::text = lower(btrim((bot_slug)::text))) AND ((bot_slug)::text <> ''::text)))
);


ALTER TABLE public.bot_profile_tags OWNER TO test_user;


CREATE TABLE public.bot_profiles (
    id integer NOT NULL,
    slug character varying(128) NOT NULL,
    name character varying(255) NOT NULL,
    description text NOT NULL,
    system_prompt text NOT NULL,
    prompt_override_id integer,
    requires_memory boolean NOT NULL,
    voice_optimized boolean NOT NULL,
    tts_mode boolean DEFAULT false NOT NULL,
    include_summaries boolean DEFAULT true NOT NULL,
    include_in_global_search boolean DEFAULT true NOT NULL,
    uses_tools boolean NOT NULL,
    uses_search boolean NOT NULL,
    uses_home_assistant boolean NOT NULL,
    default_model character varying(255),
    harness character varying(32) DEFAULT 'chat'::character varying NOT NULL,
    endpoint_id bigint,
    secondary_endpoint_id bigint,
    last_session_id character varying(36),
    color character varying(64),
    cli_color character varying(64),
    avatar character varying(512),
    avatar_render text,
    default_voice character varying(128),
    nextcloud_config jsonb,
    bot_type character varying(32),
    agent_backend character varying(128),
    agent_backend_config jsonb,
    house character varying(32),
    house_pinned boolean DEFAULT false NOT NULL,
    created_via character varying(16),
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    CONSTRAINT bot_profiles_harness_check CHECK (((harness)::text = ANY ((ARRAY['chat'::character varying, 'claude-code'::character varying, 'codex'::character varying, 'claude-proxy'::character varying])::text[])))
);


ALTER TABLE public.bot_profiles OWNER TO test_user;


CREATE SEQUENCE public.bot_profiles_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.bot_profiles_id_seq OWNER TO test_user;


ALTER SEQUENCE public.bot_profiles_id_seq OWNED BY public.bot_profiles.id;



CREATE TABLE public.bot_slug_aliases (
    old_slug character varying(128) NOT NULL,
    bot_slug character varying(128) NOT NULL,
    reason text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT bot_slug_aliases_old_slug_check CHECK (((old_slug)::text = COALESCE(NULLIF(regexp_replace(lower((old_slug)::text), '[^a-z0-9_]'::text, ''::text, 'g'::text), ''::text), 'default'::text)))
);


ALTER TABLE public.bot_slug_aliases OWNER TO test_user;


CREATE TABLE public.bot_tag_catalog (
    slug character varying(64) NOT NULL,
    name character varying(128) NOT NULL,
    description text DEFAULT ''::text NOT NULL,
    kind character varying(16) NOT NULL,
    prompt_key character varying(160),
    capabilities jsonb DEFAULT '[]'::jsonb NOT NULL,
    color character varying(32),
    system boolean DEFAULT false NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT bot_tag_catalog_capabilities_check CHECK ((jsonb_typeof(capabilities) = 'array'::text)),
    CONSTRAINT bot_tag_catalog_check CHECK (((prompt_key IS NULL) OR (((kind)::text = 'role'::text) AND ((prompt_key)::text ~~ 'role.%'::text)))),
    CONSTRAINT bot_tag_catalog_check1 CHECK (((NOT system) OR ((kind)::text = 'behavior'::text))),
    CONSTRAINT bot_tag_catalog_kind_check CHECK (((kind)::text = ANY ((ARRAY['behavior'::character varying, 'role'::character varying])::text[]))),
    CONSTRAINT bot_tag_catalog_slug_check CHECK (((slug)::text ~ '^[a-z][a-z0-9_]{0,63}$'::text))
);


ALTER TABLE public.bot_tag_catalog OWNER TO test_user;


CREATE TABLE public.bridge_run_accepts (
    backend character varying(64) NOT NULL,
    request_id character varying(128) NOT NULL,
    boot_id character varying(128) NOT NULL,
    pid1 boolean,
    accepted_at timestamp with time zone DEFAULT now() NOT NULL
);


ALTER TABLE public.bridge_run_accepts OWNER TO test_user;


CREATE TABLE public.chat_pending_questions (
    tool_use_id character varying(128) NOT NULL,
    created_at timestamp with time zone NOT NULL,
    bot_id character varying(128) NOT NULL,
    user_id character varying(128) NOT NULL,
    turn_id character varying(128) NOT NULL,
    trigger_message_id character varying(128),
    session_key character varying(128),
    tool_name character varying(128) NOT NULL,
    origin_harness character varying(32) DEFAULT 'claude'::character varying NOT NULL,
    arguments_json text NOT NULL,
    status character varying(32) NOT NULL,
    live_deadline timestamp with time zone,
    answer text,
    answer_json text,
    answered_turn_id character varying(128),
    answered_at timestamp with time zone
);


ALTER TABLE public.chat_pending_questions OWNER TO test_user;


CREATE TABLE public.companion_digests (
    bot_id character varying(64) NOT NULL,
    period character varying(8) NOT NULL,
    period_start date NOT NULL,
    content text NOT NULL,
    source_hash character varying(64) NOT NULL,
    created_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP
);


ALTER TABLE public.companion_digests OWNER TO test_user;


CREATE TABLE public.companion_moment_cursors (
    bot_id character varying(64) NOT NULL,
    through_ts double precision NOT NULL,
    updated_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP
);


ALTER TABLE public.companion_moment_cursors OWNER TO test_user;


CREATE TABLE public.companion_moments (
    bot_id character varying(64) NOT NULL,
    id character varying(36) NOT NULL,
    what text NOT NULL,
    kind character varying(16) NOT NULL,
    when_happened date,
    told_at timestamp without time zone NOT NULL,
    significance smallint NOT NULL,
    valence real DEFAULT 0 NOT NULL,
    arousal real DEFAULT 0.5 NOT NULL,
    sensitivity character varying(8) DEFAULT 'normal'::character varying NOT NULL,
    follow_up_after date,
    last_mentioned_at timestamp without time zone,
    mention_count integer DEFAULT 0 NOT NULL,
    status character varying(8) DEFAULT 'active'::character varying NOT NULL,
    source_summary_id character varying(36),
    source_message_ids jsonb,
    origin character varying(8) DEFAULT 'summary'::character varying NOT NULL,
    created_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP
);


ALTER TABLE public.companion_moments OWNER TO test_user;


CREATE TABLE public.delivery_events (
    id bigint NOT NULL,
    delivery_id character varying(96) NOT NULL,
    attempt_no integer NOT NULL,
    kind character varying(16) NOT NULL,
    evidence_json jsonb DEFAULT '{}'::jsonb NOT NULL,
    bridge_epoch bigint,
    at timestamp with time zone DEFAULT now() NOT NULL
);


ALTER TABLE public.delivery_events OWNER TO test_user;


CREATE SEQUENCE public.delivery_events_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.delivery_events_id_seq OWNER TO test_user;


ALTER SEQUENCE public.delivery_events_id_seq OWNED BY public.delivery_events.id;



CREATE TABLE public.entity_profile_attributes (
    id integer NOT NULL,
    entity_type public.entitytype NOT NULL,
    entity_id character varying(100) NOT NULL,
    category character varying(50) NOT NULL,
    key character varying(100) NOT NULL,
    value json,
    confidence double precision NOT NULL,
    source character varying(50),
    source_message_id character varying(100),
    status character varying(16) DEFAULT 'live'::character varying NOT NULL,
    retire_reason text,
    owner_bot_id character varying(100),
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL
);


ALTER TABLE public.entity_profile_attributes OWNER TO test_user;


CREATE SEQUENCE public.entity_profile_attributes_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.entity_profile_attributes_id_seq OWNER TO test_user;


ALTER SEQUENCE public.entity_profile_attributes_id_seq OWNED BY public.entity_profile_attributes.id;



CREATE TABLE public.entity_profiles (
    id integer NOT NULL,
    entity_type public.entitytype NOT NULL,
    entity_id character varying(100) NOT NULL,
    email character varying(255),
    is_service boolean DEFAULT false NOT NULL,
    display_name character varying(100),
    description character varying(500),
    color character varying(64),
    avatar character varying(512),
    avatar_render text,
    summary text,
    summary_updated_at timestamp with time zone,
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL
);


ALTER TABLE public.entity_profiles OWNER TO test_user;


CREATE SEQUENCE public.entity_profiles_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.entity_profiles_id_seq OWNER TO test_user;


ALTER SEQUENCE public.entity_profiles_id_seq OWNED BY public.entity_profiles.id;



CREATE TABLE public.forgotten_messages (
    bot_id character varying(64) NOT NULL,
    id character varying(36) NOT NULL,
    role character varying(20) NOT NULL,
    content text NOT NULL,
    "timestamp" double precision NOT NULL,
    session_id character varying(36),
    summarized boolean DEFAULT false,
    summary_metadata jsonb,
    recalled_history boolean DEFAULT false,
    attachments jsonb DEFAULT '[]'::jsonb NOT NULL,
    reasoning text,
    interrupt_source_message_id character varying(36),
    interrupt_content_offset integer,
    author_entity_type character varying(16),
    author_entity_id character varying(100),
    created_at timestamp without time zone,
    forgotten_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP
)
PARTITION BY LIST (bot_id);


ALTER TABLE public.forgotten_messages OWNER TO test_user;


CREATE TABLE public.gate_escalations (
    id bigint NOT NULL,
    gate_id bigint NOT NULL,
    bot_id character varying(128) NOT NULL,
    kind character varying(32) NOT NULL,
    subject character varying(128) NOT NULL,
    actor character varying(160) NOT NULL,
    turn_id character varying(128),
    outcome text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


ALTER TABLE public.gate_escalations OWNER TO test_user;


ALTER TABLE public.gate_escalations ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.gate_escalations_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);



CREATE TABLE public.gate_members (
    id bigint NOT NULL,
    gate_id bigint NOT NULL,
    bot_id character varying(128) NOT NULL,
    turn_id character varying(128) NOT NULL,
    turn_status character varying(32) NOT NULL,
    disposition character varying(24) NOT NULL,
    backend character varying(64),
    agent_session_key character varying(128),
    agent_request_id character varying(128),
    producer_kind character varying(16) DEFAULT 'ordinary'::character varying NOT NULL,
    producer_id character varying(128),
    producer_claim character varying(128),
    control_state character varying(16) DEFAULT 'pending'::character varying NOT NULL,
    control_error text,
    ack_status character varying(32),
    ack_note text,
    acked_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    control_changed_at timestamp with time zone DEFAULT now(),
    execution_exit jsonb,
    control_delivery_id character varying(96),
    agent_steer_caps character varying(64),
    CONSTRAINT gate_members_control_state_check CHECK (((control_state)::text = ANY ((ARRAY['pending'::character varying, 'steering'::character varying, 'steered'::character varying, 'unsupported'::character varying, 'not_needed'::character varying, 'self'::character varying, 'unconfirmed'::character varying, 'cancelled'::character varying])::text[]))),
    CONSTRAINT gate_members_disposition_check CHECK (((disposition)::text = ANY ((ARRAY['revoked_unstarted'::character varying, 'accepted'::character varying, 'running'::character varying])::text[])))
);


ALTER TABLE public.gate_members OWNER TO test_user;


ALTER TABLE public.gate_members ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.gate_members_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);



CREATE TABLE public.gpu_handoff_plans (
    generation integer NOT NULL,
    plan_json text NOT NULL,
    voice_lease character varying(32)
);


ALTER TABLE public.gpu_handoff_plans OWNER TO test_user;


CREATE SEQUENCE public.gpu_handoff_plans_generation_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.gpu_handoff_plans_generation_seq OWNER TO test_user;


ALTER SEQUENCE public.gpu_handoff_plans_generation_seq OWNED BY public.gpu_handoff_plans.generation;



CREATE TABLE public.gpu_handoff_resolved_video_jobs (
    id character varying(32) NOT NULL,
    claim_generation integer NOT NULL,
    owner_generation integer NOT NULL,
    reviewed_by character varying(128) NOT NULL,
    outcome character varying(32) NOT NULL,
    evidence text NOT NULL,
    observations_json text NOT NULL,
    resolved_at double precision NOT NULL
);


ALTER TABLE public.gpu_handoff_resolved_video_jobs OWNER TO test_user;


CREATE TABLE public.gpu_handoff_state (
    id integer NOT NULL,
    owner character varying(32) NOT NULL,
    phase character varying(32) NOT NULL,
    generation integer NOT NULL,
    offer_hash character varying(64),
    offer_user character varying(128),
    offer_target character varying(32),
    offer_expires double precision,
    actions text,
    next_action integer NOT NULL,
    pending_action character varying(128),
    last_job_id character varying(128),
    last_error text,
    tts_restart_key character varying(160),
    reconcile_key character varying(160)
);


ALTER TABLE public.gpu_handoff_state OWNER TO test_user;


CREATE SEQUENCE public.gpu_handoff_state_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.gpu_handoff_state_id_seq OWNER TO test_user;


ALTER SEQUENCE public.gpu_handoff_state_id_seq OWNED BY public.gpu_handoff_state.id;



CREATE TABLE public.gpu_handoff_video_jobs (
    id character varying(32) NOT NULL,
    generation integer NOT NULL
);


ALTER TABLE public.gpu_handoff_video_jobs OWNER TO test_user;


CREATE TABLE public.gpu_video_calibrations (
    generation integer NOT NULL,
    job_id character varying(32) NOT NULL,
    measurement_json text
);


ALTER TABLE public.gpu_video_calibrations OWNER TO test_user;


CREATE SEQUENCE public.gpu_video_calibrations_generation_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.gpu_video_calibrations_generation_seq OWNER TO test_user;


ALTER SEQUENCE public.gpu_video_calibrations_generation_seq OWNED BY public.gpu_video_calibrations.generation;



CREATE TABLE public.home_audio_jobs (
    sequence integer NOT NULL,
    id character varying(32) NOT NULL,
    request_key character varying(64) NOT NULL,
    payload text NOT NULL,
    status character varying(32) NOT NULL,
    created_at double precision NOT NULL,
    expires_at double precision NOT NULL,
    updated_at double precision NOT NULL,
    asset_id character varying(64),
    error text
);


ALTER TABLE public.home_audio_jobs OWNER TO test_user;


CREATE SEQUENCE public.home_audio_jobs_sequence_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.home_audio_jobs_sequence_seq OWNER TO test_user;


ALTER SEQUENCE public.home_audio_jobs_sequence_seq OWNED BY public.home_audio_jobs.sequence;



CREATE TABLE public.home_audio_lane (
    id integer NOT NULL,
    owner character varying(32),
    lease_until double precision NOT NULL
);


ALTER TABLE public.home_audio_lane OWNER TO test_user;


CREATE SEQUENCE public.home_audio_lane_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.home_audio_lane_id_seq OWNER TO test_user;


ALTER SEQUENCE public.home_audio_lane_id_seq OWNED BY public.home_audio_lane.id;



CREATE TABLE public.house_retirements (
    house character varying(32) NOT NULL,
    reconcile_id character varying(64) NOT NULL
);


ALTER TABLE public.house_retirements OWNER TO test_user;


CREATE TABLE public.inter_bot_deliveries (
    ordinal bigint NOT NULL,
    id character varying(96) NOT NULL,
    sender_bot_id character varying(128) NOT NULL,
    author_entity_type character varying(16) DEFAULT 'bot'::character varying NOT NULL,
    author_entity_id character varying(128) NOT NULL,
    target_bot_id character varying(128) NOT NULL,
    message text NOT NULL,
    payload_json jsonb DEFAULT '{}'::jsonb NOT NULL,
    metadata_json jsonb DEFAULT '{}'::jsonb NOT NULL,
    user_message_id character varying(96) NOT NULL,
    turn_id character varying(128) NOT NULL,
    idempotency_key character varying(256),
    project_id character varying(128),
    task_id character varying(128),
    message_kind character varying(32),
    status character varying(24) NOT NULL,
    attempt_count integer DEFAULT 0 NOT NULL,
    max_attempts integer DEFAULT 5 NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    available_at timestamp with time zone DEFAULT now() NOT NULL,
    dispatch_started_at timestamp with time zone,
    lease_expires_at timestamp with time zone,
    delivered_at timestamp with time zone,
    next_retry_at timestamp with time zone,
    last_error text,
    response_model character varying(255),
    response_chars integer,
    claim_token character varying(96),
    claim_owner character varying(96),
    transport_accepted_at timestamp with time zone,
    target_turn_id character varying(128),
    sender_turn_id character varying(128),
    delivery_mode character varying(24),
    session_policy character varying(32) DEFAULT 'continue'::character varying NOT NULL,
    reset_status character varying(24),
    reset_reason text,
    old_session_id character varying(36),
    new_session_id character varying(36),
    reset_at timestamp with time zone,
    overflow_recovery_count integer DEFAULT 0 NOT NULL,
    revision bigint DEFAULT 0 NOT NULL,
    kind character varying(16),
    attempt_no integer DEFAULT 1 NOT NULL,
    outcome character varying(24),
    resent_from_id character varying(96),
    lane character varying(16) DEFAULT 'normal'::character varying NOT NULL,
    batch_head_id character varying(96),
    cancel_notified_at timestamp with time zone,
    CONSTRAINT inter_bot_deliveries_author_entity_type_check CHECK (((author_entity_type)::text = ANY ((ARRAY['user'::character varying, 'bot'::character varying])::text[]))),
    CONSTRAINT inter_bot_deliveries_session_policy_check CHECK (((session_policy)::text = ANY ((ARRAY['continue'::character varying, 'reset_retain_history'::character varying, 'reset_without_history'::character varying])::text[]))),
    CONSTRAINT inter_bot_deliveries_status_check CHECK (((status)::text = ANY ((ARRAY['QUEUED'::character varying, 'STEERING'::character varying, 'DISPATCHING'::character varying, 'DELIVERED'::character varying, 'FAILED'::character varying, 'CANCELLED'::character varying])::text[])))
);


ALTER TABLE public.inter_bot_deliveries OWNER TO test_user;


CREATE SEQUENCE public.inter_bot_deliveries_ordinal_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.inter_bot_deliveries_ordinal_seq OWNER TO test_user;


ALTER SEQUENCE public.inter_bot_deliveries_ordinal_seq OWNED BY public.inter_bot_deliveries.ordinal;



CREATE TABLE public.job_runs (
    id character varying NOT NULL,
    job_id character varying NOT NULL,
    bot_id character varying NOT NULL,
    status public.jobstatus NOT NULL,
    started_at timestamp with time zone,
    finished_at timestamp with time zone,
    duration_ms integer,
    result_json text,
    error_message text
);


ALTER TABLE public.job_runs OWNER TO test_user;


CREATE TABLE public.llm_response_records (
    id integer NOT NULL,
    turn_id character varying(64) NOT NULL,
    response_id character varying(128) NOT NULL,
    bot_id character varying,
    user_id character varying,
    host_parent character varying(128),
    first_seen_seq integer NOT NULL,
    model character varying(128),
    fresh_input_tokens integer,
    cache_read_tokens integer,
    cache_write_tokens integer,
    output_tokens integer,
    usage_state character varying(16) NOT NULL,
    wait_ms integer,
    stream_ms integer,
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL
);


ALTER TABLE public.llm_response_records OWNER TO test_user;


CREATE SEQUENCE public.llm_response_records_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.llm_response_records_id_seq OWNER TO test_user;


ALTER SEQUENCE public.llm_response_records_id_seq OWNED BY public.llm_response_records.id;



CREATE TABLE public.mcp_server_grants (
    server_slug text NOT NULL,
    scope_type text NOT NULL,
    scope_id text NOT NULL,
    updated_by text,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT mcp_server_grants_scope_type_check CHECK ((scope_type = ANY (ARRAY['bot'::text, 'tag'::text])))
);


ALTER TABLE public.mcp_server_grants OWNER TO test_user;


CREATE TABLE public.mcp_servers (
    slug text NOT NULL,
    name text NOT NULL,
    url text NOT NULL,
    transport text NOT NULL,
    auth_kind text NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    generation text NOT NULL,
    updated_by text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT mcp_servers_auth_kind_check CHECK ((auth_kind = ANY (ARRAY['oauth'::text, 'bearer'::text, 'none'::text]))),
    CONSTRAINT mcp_servers_transport_check CHECK ((transport = ANY (ARRAY['streamable_http'::text, 'sse'::text])))
);


ALTER TABLE public.mcp_servers OWNER TO test_user;


CREATE TABLE public.media_assets (
    id text NOT NULL,
    sha256 text NOT NULL,
    mime_type text NOT NULL,
    original_mime_type text,
    size_bytes integer NOT NULL,
    width integer,
    height integer,
    kind text DEFAULT 'image'::text NOT NULL,
    filename text,
    storage_key text,
    source text NOT NULL,
    owner_user_id text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    expires_at timestamp with time zone,
    caption text,
    caption_status text,
    caption_attempts integer DEFAULT 0 NOT NULL,
    caption_claimed_at timestamp with time zone,
    CONSTRAINT media_assets_source_check CHECK ((source = ANY (ARRAY['chat_upload'::text, 'tool_generated'::text, 'agent_attachment'::text, 'tts_response'::text])))
);


ALTER TABLE public.media_assets OWNER TO test_user;


CREATE TABLE public.media_generations (
    id text NOT NULL,
    status text DEFAULT 'pending'::text NOT NULL,
    media_type text DEFAULT 'video'::text NOT NULL,
    prompt text NOT NULL,
    revised_prompt text,
    original_prompt text,
    negative_prompt text,
    provider text DEFAULT 'xai'::text NOT NULL,
    model text DEFAULT 'grok-imagine-video'::text NOT NULL,
    aspect_ratio text DEFAULT '16:9'::text,
    duration real,
    actual_duration real,
    resolution text DEFAULT '720p'::text,
    width integer,
    height integer,
    file_path text,
    thumbnail_path text,
    file_size_bytes bigint,
    mime_type text,
    provider_job_id text,
    source_image_hash text,
    error text,
    progress integer DEFAULT 0,
    created_at timestamp with time zone DEFAULT now(),
    completed_at timestamp with time zone
);


ALTER TABLE public.media_generations OWNER TO test_user;


CREATE TABLE public.memory_ownership_activations (
    bot_id text NOT NULL,
    mode text NOT NULL,
    owner_user_id text,
    actor_id text NOT NULL,
    activated_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP NOT NULL,
    counts jsonb DEFAULT '{}'::jsonb NOT NULL,
    CONSTRAINT memory_ownership_activations_mode_check CHECK ((mode = ANY (ARRAY['new'::text, 'inferred'::text, 'attested'::text, 'mark_only'::text])))
);


ALTER TABLE public.memory_ownership_activations OWNER TO test_user;


CREATE TABLE public.messages (
    bot_id character varying(64) NOT NULL,
    id character varying(36) NOT NULL,
    role character varying(20) NOT NULL,
    content text NOT NULL,
    "timestamp" double precision NOT NULL,
    session_id character varying(36),
    summarized boolean DEFAULT false,
    summary_metadata jsonb,
    recalled_history boolean DEFAULT false,
    attachments jsonb DEFAULT '[]'::jsonb NOT NULL,
    reasoning text,
    interrupt_source_message_id character varying(36),
    interrupt_content_offset integer,
    author_entity_type character varying(16),
    author_entity_id character varying(100),
    created_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP,
    content_tsv tsvector
)
PARTITION BY LIST (bot_id);


ALTER TABLE public.messages OWNER TO test_user;


CREATE TABLE public.model_endpoints (
    id bigint NOT NULL,
    model_id bigint NOT NULL,
    access_path_id bigint NOT NULL,
    upstream_model_id character varying(512),
    serving_config jsonb DEFAULT '{}'::jsonb NOT NULL,
    context_window_override integer,
    tool_support_override character varying(64),
    pricing jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


ALTER TABLE public.model_endpoints OWNER TO test_user;


CREATE SEQUENCE public.model_endpoints_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.model_endpoints_id_seq OWNER TO test_user;


ALTER SEQUENCE public.model_endpoints_id_seq OWNED BY public.model_endpoints.id;



CREATE TABLE public.models (
    id bigint NOT NULL,
    key character varying(128) NOT NULL,
    vendor character varying(64) NOT NULL,
    display_name character varying(256) NOT NULL,
    description text,
    default_context_window integer NOT NULL,
    default_tool_support character varying(64),
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    compact_threshold integer,
    pricing_threshold integer,
    CONSTRAINT models_compact_threshold_positive CHECK (((compact_threshold IS NULL) OR (compact_threshold > 0))),
    CONSTRAINT models_context_window_positive CHECK ((default_context_window > 0)),
    CONSTRAINT models_pricing_threshold_nonnegative CHECK (((pricing_threshold IS NULL) OR (pricing_threshold >= 0)))
);


ALTER TABLE public.models OWNER TO test_user;


CREATE SEQUENCE public.models_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.models_id_seq OWNER TO test_user;


ALTER SEQUENCE public.models_id_seq OWNED BY public.models.id;



CREATE TABLE public.new_session_event_outbox (
    delivery_id character varying(96) NOT NULL,
    bot_id character varying(128) NOT NULL,
    user_id character varying(128) NOT NULL,
    new_session_id character varying(36) NOT NULL,
    payload_json jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    published_at timestamp with time zone
);


ALTER TABLE public.new_session_event_outbox OWNER TO test_user;


CREATE TABLE public.ops_bell_outbox (
    id integer NOT NULL,
    event_key character varying(160) NOT NULL,
    job_id character varying(64) NOT NULL,
    phase character varying(16) NOT NULL,
    created_at timestamp with time zone NOT NULL,
    attempts integer DEFAULT 0 NOT NULL,
    next_attempt_at timestamp with time zone NOT NULL,
    delivered_at timestamp with time zone,
    gave_up_at timestamp with time zone,
    last_error character varying(256)
);


ALTER TABLE public.ops_bell_outbox OWNER TO test_user;


CREATE SEQUENCE public.ops_bell_outbox_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.ops_bell_outbox_id_seq OWNER TO test_user;


ALTER SEQUENCE public.ops_bell_outbox_id_seq OWNED BY public.ops_bell_outbox.id;



CREATE TABLE public.ops_catalog_proposals (
    id character varying NOT NULL,
    batch_id character varying NOT NULL,
    "position" integer NOT NULL,
    operation_slug character varying NOT NULL,
    base_version integer NOT NULL,
    before_json text NOT NULL,
    after_json text NOT NULL,
    reason text NOT NULL,
    status character varying NOT NULL,
    proposed_by character varying NOT NULL,
    decided_by character varying,
    decided_at timestamp with time zone,
    result_version integer,
    created_at timestamp with time zone NOT NULL,
    proposer_turn_id character varying,
    wake_delivery_id character varying
);


ALTER TABLE public.ops_catalog_proposals OWNER TO test_user;


CREATE TABLE public.ops_jobs (
    id character varying(64) NOT NULL,
    operation_slug character varying(128) NOT NULL,
    operation_version integer DEFAULT 1 NOT NULL,
    operation_script_hash character varying(64) NOT NULL,
    args_json text NOT NULL,
    display_args_json text NOT NULL,
    invocation_snapshot_json text,
    request_payload_json text,
    caller_actor character varying(128),
    caller_bot_id character varying(128),
    caller_user_id character varying(128),
    caller_turn_id character varying(128),
    caller_session_key character varying(128),
    caller_backend character varying(64),
    approval_request_id character varying(128),
    state character varying(16) DEFAULT 'queued'::character varying NOT NULL,
    host_unit_name character varying(128),
    submitted_at timestamp with time zone NOT NULL,
    dispatched_at timestamp with time zone,
    started_at timestamp with time zone,
    finished_at timestamp with time zone,
    exit_code integer,
    output_tail text,
    sequence_json text,
    test_run_pin_json text,
    progress_json text,
    error_text text,
    status_file_path character varying(1024),
    log_file_path character varying(1024),
    idempotency_key character varying(128) NOT NULL,
    retry_count integer DEFAULT 0 NOT NULL,
    last_reconcile_at timestamp with time zone,
    quiesce_gate_id bigint,
    quiesce_driver_id character varying(64),
    quiesce_driver_lease_expires_at timestamp with time zone,
    quiesce_deadline_at timestamp with time zone,
    quiesce_fence_json text,
    quiesce_json text,
    receipt_callback_json text,
    receipt_callback_delivery_id character varying(128),
    worker_slot_at timestamp with time zone
);


ALTER TABLE public.ops_jobs OWNER TO test_user;


CREATE TABLE public.ops_operation_revisions (
    id character varying NOT NULL,
    operation_id character varying NOT NULL,
    operation_slug character varying NOT NULL,
    version integer NOT NULL,
    snapshot_json text NOT NULL,
    actor character varying,
    recorded_at timestamp with time zone NOT NULL
);


ALTER TABLE public.ops_operation_revisions OWNER TO test_user;


CREATE TABLE public.ops_operations (
    id character varying(64) NOT NULL,
    slug character varying(128) NOT NULL,
    title character varying(256) NOT NULL,
    description text NOT NULL,
    enabled boolean DEFAULT false NOT NULL,
    executor_kind character varying(32) NOT NULL,
    target_host character varying(256) NOT NULL,
    run_as_user character varying(64),
    working_directory character varying(1024),
    command_script text NOT NULL,
    args_schema_json text NOT NULL,
    args_defaults_json text NOT NULL,
    timeout_seconds integer DEFAULT 300 NOT NULL,
    start_delay_seconds integer DEFAULT 0 NOT NULL,
    max_output_bytes integer DEFAULT 65536 NOT NULL,
    max_concurrent integer,
    risk_level character varying(16) DEFAULT 'medium'::character varying NOT NULL,
    category character varying(64),
    approval_required boolean DEFAULT true NOT NULL,
    approval_prompt_prefix text,
    execution_tag character varying(64),
    version integer DEFAULT 1 NOT NULL,
    script_hash character varying(64) NOT NULL,
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    created_by character varying(128),
    updated_by character varying(128),
    soft_deleted_at timestamp with time zone,
    quiesce_enabled boolean DEFAULT false NOT NULL,
    notify_bell boolean DEFAULT false NOT NULL,
    quiesce_timeout_seconds integer DEFAULT 600 NOT NULL,
    quiesce_scope_json text,
    execution_mode character varying(16) DEFAULT 'process'::character varying NOT NULL
);


ALTER TABLE public.ops_operations OWNER TO test_user;


CREATE TABLE public.ops_release_events (
    id character varying NOT NULL,
    release_run_id character varying(64) NOT NULL,
    sequence integer NOT NULL,
    event_type character varying(64) NOT NULL,
    state character varying(40) NOT NULL,
    detail_json text NOT NULL,
    created_at timestamp with time zone NOT NULL
);


ALTER TABLE public.ops_release_events OWNER TO test_user;


CREATE TABLE public.ops_release_runs (
    id character varying(64) NOT NULL,
    parent_job_id character varying(64) NOT NULL,
    release_request_id character varying(128) NOT NULL,
    state character varying(40) DEFAULT 'preflight'::character varying NOT NULL,
    release_task character varying(64) NOT NULL,
    bump character varying(16) NOT NULL,
    github_repository character varying(256) NOT NULL,
    workflow_path character varying(512) NOT NULL,
    canonical_branch character varying(256) NOT NULL,
    source_sha character varying(40),
    release_plan_json text,
    dispatch_started_at timestamp with time zone,
    github_run_id character varying(32),
    github_run_attempt integer,
    github_run_url text,
    rerun_count integer DEFAULT 0 NOT NULL,
    receipt_json text,
    receipt_verified_at timestamp with time zone,
    deployable boolean DEFAULT false NOT NULL,
    version character varying(32),
    tag character varying(128),
    digest character varying(80),
    image_repository character varying(256),
    deploy_approval_request_id character varying(128),
    deploy_job_id character varying(64),
    next_check_at timestamp with time zone,
    phase_deadline_at timestamp with time zone,
    error_code character varying(64),
    error_text text,
    claim_token character varying(64),
    claim_expires_at timestamp with time zone,
    reconcile_attempts integer DEFAULT 0 NOT NULL,
    event_seq integer DEFAULT 0 NOT NULL,
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    finished_at timestamp with time zone
);


ALTER TABLE public.ops_release_runs OWNER TO test_user;


CREATE TABLE public.ops_resume_notices (
    job_id character varying(64) NOT NULL,
    bot_id character varying(128) NOT NULL,
    kind character varying(16) NOT NULL,
    delivery_id character varying(96),
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ops_resume_notices_kind_check CHECK (((kind)::text = ANY ((ARRAY['resume'::character varying, 'escalation'::character varying, 'done'::character varying])::text[])))
);


ALTER TABLE public.ops_resume_notices OWNER TO test_user;


CREATE TABLE public.prompt_occurrences (
    run_id character varying NOT NULL,
    job_id character varying NOT NULL,
    occurrence_key character varying NOT NULL,
    scheduled_for timestamp with time zone NOT NULL,
    kind character varying NOT NULL,
    schedule_revision integer NOT NULL,
    snapshot_json json NOT NULL,
    session_id character varying,
    delivery_id character varying,
    state character varying NOT NULL,
    main_notice_json json,
    main_notice_turn_id character varying,
    enqueue_attempts integer NOT NULL,
    last_error text,
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    CONSTRAINT prompt_occurrences_kind_check CHECK (((kind)::text = ANY ((ARRAY['scheduled'::character varying, 'manual'::character varying])::text[]))),
    CONSTRAINT prompt_occurrences_state_check CHECK (((state)::text = ANY ((ARRAY['pending'::character varying, 'queued'::character varying, 'running'::character varying, 'succeeded'::character varying, 'failed'::character varying, 'skipped'::character varying, 'cancelled'::character varying, 'unknown'::character varying])::text[])))
);


ALTER TABLE public.prompt_occurrences OWNER TO test_user;


CREATE TABLE public.prompt_schedules (
    job_id character varying NOT NULL,
    owner_user_id character varying NOT NULL,
    creator_bot_id character varying,
    name character varying(120) NOT NULL,
    description text NOT NULL,
    prompt text NOT NULL,
    task_id character varying,
    task_owner_bot_id character varying,
    requested_model character varying,
    target_mode character varying NOT NULL,
    candidate_bot_ids json,
    create_request_hash character varying,
    timing_json json NOT NULL,
    clear_context boolean NOT NULL,
    augment_memory boolean NOT NULL,
    dedicated_session_id character varying,
    missed_policy character varying NOT NULL,
    misfire_grace_seconds integer NOT NULL,
    lifecycle character varying NOT NULL,
    revision integer NOT NULL,
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    cancelled_at timestamp with time zone,
    CONSTRAINT prompt_schedules_lifecycle_check CHECK (((lifecycle)::text = ANY ((ARRAY['active'::character varying, 'paused'::character varying, 'completed'::character varying, 'cancelled'::character varying])::text[]))),
    CONSTRAINT prompt_schedules_misfire_grace_seconds_check CHECK (((misfire_grace_seconds >= 60) AND (misfire_grace_seconds <= 604800))),
    CONSTRAINT prompt_schedules_missed_policy_check CHECK (((missed_policy)::text = ANY ((ARRAY['skip'::character varying, 'run_latest'::character varying])::text[]))),
    CONSTRAINT prompt_schedules_name_check CHECK (((length(TRIM(BOTH FROM name)) >= 1) AND (length(TRIM(BOTH FROM name)) <= 120))),
    CONSTRAINT prompt_schedules_prompt_check CHECK (((length(TRIM(BOTH FROM prompt)) >= 1) AND (length(TRIM(BOTH FROM prompt)) <= 100000))),
    CONSTRAINT prompt_schedules_revision_check CHECK ((revision > 0))
);


ALTER TABLE public.prompt_schedules OWNER TO test_user;


CREATE TABLE public.quiesce_run_sightings (
    backend character varying(64) NOT NULL,
    request_id character varying(128) NOT NULL,
    boot_id character varying(128) NOT NULL,
    pid1 boolean,
    first_seen_at timestamp with time zone DEFAULT now() NOT NULL,
    last_seen_at timestamp with time zone DEFAULT now() NOT NULL
);


ALTER TABLE public.quiesce_run_sightings OWNER TO test_user;


CREATE TABLE public.runtime_settings (
    id integer NOT NULL,
    scope_type character varying(16) NOT NULL,
    scope_id character varying(128) NOT NULL,
    key character varying(128) NOT NULL,
    value_json text NOT NULL,
    updated_at timestamp with time zone NOT NULL
);


ALTER TABLE public.runtime_settings OWNER TO test_user;


CREATE SEQUENCE public.runtime_settings_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.runtime_settings_id_seq OWNER TO test_user;


ALTER SEQUENCE public.runtime_settings_id_seq OWNED BY public.runtime_settings.id;



CREATE TABLE public.scheduled_jobs (
    id character varying NOT NULL,
    job_type public.jobtype NOT NULL,
    bot_id character varying NOT NULL,
    enabled boolean NOT NULL,
    interval_minutes integer NOT NULL,
    last_run_at timestamp with time zone,
    next_run_at timestamp with time zone,
    created_at timestamp with time zone,
    config_json text
);


ALTER TABLE public.scheduled_jobs OWNER TO test_user;


CREATE TABLE public.session_resumption_receipts (
    bot_id character varying(128) NOT NULL,
    trigger_message_id character varying(128) NOT NULL,
    turn_id character varying(128) NOT NULL,
    user_id character varying(128) NOT NULL,
    session_id character varying(36) NOT NULL,
    previous_session_id character varying(36) NOT NULL,
    accepted_at double precision NOT NULL,
    session_started_at double precision,
    title text
);


ALTER TABLE public.session_resumption_receipts OWNER TO test_user;


CREATE TABLE public.sessions (
    id character varying(36) NOT NULL,
    bot_id character varying(64) NOT NULL,
    user_id character varying(64),
    started_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP NOT NULL,
    ended_at timestamp without time zone,
    archived_at timestamp without time zone,
    status character varying(16) DEFAULT 'active'::character varying NOT NULL,
    session_metadata jsonb,
    is_private boolean DEFAULT false NOT NULL
);


ALTER TABLE public.sessions OWNER TO test_user;


CREATE TABLE public.system_events (
    id bigint NOT NULL,
    event_key character varying(256) NOT NULL,
    kind character varying(64) NOT NULL,
    source character varying(32) NOT NULL,
    user_id character varying(128),
    visibility character varying(16) NOT NULL,
    bot_id character varying(128),
    actor_type character varying(32),
    actor_id character varying(128),
    subject_type character varying(32),
    subject_id character varying(128),
    tone character varying(16) NOT NULL,
    summary character varying(500) NOT NULL,
    payload jsonb DEFAULT '{}'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    published_at timestamp with time zone,
    CONSTRAINT ck_system_events_feed_owner CHECK ((((visibility)::text = 'audit_only'::text) OR (user_id IS NOT NULL))),
    CONSTRAINT ck_system_events_tone CHECK (((tone)::text = ANY ((ARRAY['info'::character varying, 'success'::character varying, 'warning'::character varying, 'error'::character varying])::text[]))),
    CONSTRAINT ck_system_events_visibility CHECK (((visibility)::text = ANY ((ARRAY['user_feed'::character varying, 'audit_only'::character varying])::text[])))
);


ALTER TABLE public.system_events OWNER TO test_user;


ALTER TABLE public.system_events ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.system_events_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);



CREATE TABLE public.system_gates (
    id bigint NOT NULL,
    owner_kind character varying(16) NOT NULL,
    owner_id character varying(128) NOT NULL,
    mode character varying(8) NOT NULL,
    scope jsonb NOT NULL,
    reason text,
    allow_actors jsonb DEFAULT '[]'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    released_at timestamp with time zone,
    admit_user boolean DEFAULT false,
    CONSTRAINT system_gates_mode_check CHECK (((mode)::text = ANY ((ARRAY['hold'::character varying, 'deny'::character varying])::text[]))),
    CONSTRAINT system_gates_owner_kind_check CHECK (((owner_kind)::text = ANY ((ARRAY['job'::character varying, 'operator'::character varying])::text[])))
);


ALTER TABLE public.system_gates OWNER TO test_user;


ALTER TABLE public.system_gates ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.system_gates_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);



CREATE TABLE public.talk_reply_subscriptions (
    message_id character varying(96) NOT NULL,
    bot_id character varying(128) NOT NULL,
    user_id character varying(128) NOT NULL,
    source_type character varying(16) NOT NULL,
    source_id character varying(128) NOT NULL,
    backend text NOT NULL,
    conversation_token text NOT NULL,
    reply_to bigint,
    state character varying(16) DEFAULT 'PENDING'::character varying NOT NULL,
    last_error text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    next_check_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT talk_reply_subscriptions_source_type_check CHECK (((source_type)::text = ANY ((ARRAY['delivery'::character varying, 'turn'::character varying])::text[]))),
    CONSTRAINT talk_reply_subscriptions_state_check CHECK (((state)::text = ANY ((ARRAY['PENDING'::character varying, 'SENDING'::character varying, 'SENT'::character varying, 'UNCERTAIN'::character varying])::text[])))
);


ALTER TABLE public.talk_reply_subscriptions OWNER TO test_user;


CREATE TABLE public.task_chain_breaks (
    id bigint NOT NULL,
    task_ref character varying(128) NOT NULL,
    bot_id character varying(128) NOT NULL,
    state character varying(16) NOT NULL,
    missing text,
    owner_delivery_id character varying(96),
    escalated_to character varying(128),
    escalation_delivery_id character varying(96),
    opened_at timestamp with time zone DEFAULT now() NOT NULL,
    escalated_at timestamp with time zone,
    resolved_at timestamp with time zone,
    resolution text,
    CONSTRAINT task_chain_breaks_state_check CHECK (((state)::text = ANY ((ARRAY['notified'::character varying, 'escalated'::character varying, 'resolved'::character varying])::text[])))
);


ALTER TABLE public.task_chain_breaks OWNER TO test_user;


ALTER TABLE public.task_chain_breaks ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.task_chain_breaks_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);



CREATE TABLE public.task_chain_checks (
    id bigint NOT NULL,
    turn_id character varying(160) NOT NULL,
    bot_id character varying(128) NOT NULL,
    task_ref character varying(128),
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    processed_at timestamp with time zone
);


ALTER TABLE public.task_chain_checks OWNER TO test_user;


ALTER TABLE public.task_chain_checks ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.task_chain_checks_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);



CREATE TABLE public.task_chain_events (
    id character varying(160) NOT NULL,
    kind character varying(16) NOT NULL,
    note text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    processed_at timestamp with time zone,
    CONSTRAINT task_chain_events_kind_check CHECK (((kind)::text = ANY ((ARRAY['epoch'::character varying, 'release'::character varying, 'restart'::character varying])::text[])))
);


ALTER TABLE public.task_chain_events OWNER TO test_user;


CREATE TABLE public.task_chain_holds (
    id character varying(64) NOT NULL,
    task_ref character varying(128) NOT NULL,
    bot_id character varying(128),
    source character varying(64) NOT NULL,
    ref character varying(200) NOT NULL,
    note text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    released_at timestamp with time zone,
    expiry_checked_at timestamp with time zone
);


ALTER TABLE public.task_chain_holds OWNER TO test_user;


CREATE TABLE public.tool_approval_decisions (
    id character varying NOT NULL,
    created_at timestamp with time zone NOT NULL,
    backend character varying NOT NULL,
    tool_name character varying NOT NULL,
    action character varying NOT NULL,
    severity character varying NOT NULL,
    subject text NOT NULL,
    policy_id character varying,
    policy_version integer,
    policy_snapshot_json text,
    bundle_etag character varying NOT NULL,
    invocation_hash character varying NOT NULL,
    bot_id character varying,
    user_id character varying,
    turn_id character varying,
    source character varying NOT NULL,
    session_key character varying,
    session_id character varying,
    request_id character varying,
    tool_use_id character varying,
    outcome character varying
);


ALTER TABLE public.tool_approval_decisions OWNER TO test_user;


CREATE TABLE public.tool_approval_policies (
    id character varying(64) NOT NULL,
    enabled boolean NOT NULL,
    backend_scope character varying(64) NOT NULL,
    tool_name character varying(128) NOT NULL,
    matcher_type character varying(16) NOT NULL,
    pattern text NOT NULL,
    field character varying(128) NOT NULL,
    action character varying(24) NOT NULL,
    severity character varying(16) NOT NULL,
    category character varying(64),
    approval_prompt text,
    order_index integer NOT NULL,
    version integer NOT NULL,
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    created_by character varying(128),
    updated_by character varying(128)
);


ALTER TABLE public.tool_approval_policies OWNER TO test_user;


CREATE TABLE public.tool_approval_policy_revisions (
    id character varying(128) NOT NULL,
    policy_id character varying NOT NULL,
    version integer NOT NULL,
    change character varying NOT NULL,
    actor character varying,
    created_at timestamp with time zone NOT NULL,
    snapshot_json text NOT NULL
);


ALTER TABLE public.tool_approval_policy_revisions OWNER TO test_user;


CREATE TABLE public.tool_approval_requests (
    id character varying(128) NOT NULL,
    created_at timestamp with time zone NOT NULL,
    bot_id character varying(128) NOT NULL,
    user_id character varying(128) NOT NULL,
    turn_id character varying(128) NOT NULL,
    trigger_message_id character varying(128),
    session_key character varying(128),
    backend character varying(64) NOT NULL,
    tool_name character varying(128) NOT NULL,
    tool_arguments_json text NOT NULL,
    subject text NOT NULL,
    grant_key character varying(64) NOT NULL,
    policy_id character varying(64),
    severity character varying(16) NOT NULL,
    prompt text NOT NULL,
    status character varying(24) NOT NULL,
    resolved_at timestamp with time zone,
    resolved_by character varying(128),
    resolved_turn_id character varying(128),
    resolution_message text DEFAULT ''::text NOT NULL,
    resolved_via text DEFAULT 'user'::text NOT NULL,
    continuation_owner character varying(16) DEFAULT 'client'::character varying NOT NULL,
    operations_snapshot_json text,
    execution_claim_token character varying(64),
    continuation_claim_token character varying(64),
    continuation_id character varying(128),
    grant_state character varying(24) DEFAULT 'pending'::character varying NOT NULL,
    grant_error text,
    request_kind character varying(16) DEFAULT 'harness'::character varying NOT NULL,
    tool_use_id character varying(128),
    mcp_server character varying(128),
    invocation_hash character varying(64),
    caller_context_json text,
    continuation_capable boolean DEFAULT false NOT NULL,
    execution_state character varying(16) DEFAULT 'not_applicable'::character varying NOT NULL,
    execution_attempts integer DEFAULT 0 NOT NULL,
    execution_started_at timestamp with time zone,
    execution_finished_at timestamp with time zone,
    execution_error text,
    result_json text,
    result_is_error boolean,
    continuation_state character varying(16) DEFAULT 'not_needed'::character varying NOT NULL,
    continuation_attempts integer DEFAULT 0 NOT NULL,
    continuation_last_error text,
    continuation_next_attempt_at timestamp with time zone,
    continuation_delivered_at timestamp with time zone,
    CONSTRAINT ck_tool_approval_requests_pending_mcp_routable CHECK ((((request_kind)::text <> 'mcp'::text) OR ((status)::text <> 'pending'::text) OR (NOT ((bot_id IS NULL) OR (btrim((bot_id)::text) = ''::text) OR (lower(btrim((bot_id)::text)) = ANY (ARRAY['unknown'::text, 'none'::text, 'null'::text, 'undefined'::text])) OR (user_id IS NULL) OR (btrim((user_id)::text) = ''::text) OR (lower(btrim((user_id)::text)) = ANY (ARRAY['unknown'::text, 'none'::text, 'null'::text, 'undefined'::text])) OR (turn_id IS NULL) OR (btrim((turn_id)::text) = ''::text) OR (lower(btrim((turn_id)::text)) = ANY (ARRAY['unknown'::text, 'none'::text, 'null'::text, 'undefined'::text])) OR (trigger_message_id IS NULL) OR (btrim((trigger_message_id)::text) = ''::text) OR (lower(btrim((trigger_message_id)::text)) = ANY (ARRAY['unknown'::text, 'none'::text, 'null'::text, 'undefined'::text])) OR (session_key IS NULL) OR (btrim((session_key)::text) = ''::text) OR (lower(btrim((session_key)::text)) = ANY (ARRAY['unknown'::text, 'none'::text, 'null'::text, 'undefined'::text])) OR (backend IS NULL) OR (btrim((backend)::text) = ''::text) OR (lower(btrim((backend)::text)) = ANY (ARRAY['unknown'::text, 'none'::text, 'null'::text, 'undefined'::text])) OR (tool_use_id IS NULL) OR (btrim((tool_use_id)::text) = ''::text) OR (lower(btrim((tool_use_id)::text)) = ANY (ARRAY['unknown'::text, 'none'::text, 'null'::text, 'undefined'::text])) OR (mcp_server IS NULL) OR (btrim((mcp_server)::text) = ''::text) OR (lower(btrim((mcp_server)::text)) = ANY (ARRAY['unknown'::text, 'none'::text, 'null'::text, 'undefined'::text])) OR (invocation_hash IS NULL) OR ((invocation_hash)::text !~ '^[0-9a-f]{64}$'::text) OR (caller_context_json IS NULL) OR (btrim(caller_context_json) = ''::text) OR (continuation_capable IS NOT TRUE)))))
);


ALTER TABLE public.tool_approval_requests OWNER TO test_user;


CREATE TABLE public.tool_call_records (
    id integer NOT NULL,
    created_at timestamp with time zone NOT NULL,
    turn_id character varying,
    bot_id character varying,
    user_id character varying,
    call_id character varying,
    tool_name character varying(128) NOT NULL,
    arguments_json text,
    result_text text,
    iteration integer NOT NULL,
    started_at double precision,
    ended_at double precision,
    exec_started_at double precision,
    exec_tracked boolean DEFAULT false NOT NULL,
    duration_ms double precision,
    text_offset integer,
    reasoning_offset integer,
    is_error boolean,
    tool_use_id character varying,
    parent_tool_use_id character varying,
    response_id character varying(128),
    approval_request_id character varying,
    approval_status character varying,
    preapproved boolean,
    result_total_chars integer,
    result_total_bytes bigint,
    result_total_tokens integer,
    skill_context_tokens integer,
    result_accounting integer,
    result_media_blocks integer,
    result_sha256 character varying(64),
    result_content_type character varying(128),
    result_complete boolean,
    result_payload_available boolean DEFAULT false NOT NULL,
    result_blob_key character varying(128),
    attachments_json text
)
WITH (autovacuum_vacuum_scale_factor='0.02');


ALTER TABLE public.tool_call_records OWNER TO test_user;


CREATE SEQUENCE public.tool_call_records_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.tool_call_records_id_seq OWNER TO test_user;


ALTER SEQUENCE public.tool_call_records_id_seq OWNED BY public.tool_call_records.id;



CREATE TABLE public.tool_call_result_payloads (
    tool_call_record_id integer NOT NULL,
    content_text text NOT NULL,
    content_type character varying(128) NOT NULL,
    total_chars integer NOT NULL,
    total_bytes bigint NOT NULL,
    sha256 character varying(64) NOT NULL,
    complete boolean NOT NULL,
    created_at timestamp with time zone NOT NULL
);


ALTER TABLE public.tool_call_result_payloads OWNER TO test_user;


CREATE SEQUENCE public.tool_call_result_payloads_tool_call_record_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.tool_call_result_payloads_tool_call_record_id_seq OWNER TO test_user;


ALTER SEQUENCE public.tool_call_result_payloads_tool_call_record_id_seq OWNED BY public.tool_call_result_payloads.tool_call_record_id;



CREATE TABLE public.turn_changed_files (
    id integer NOT NULL,
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone,
    turn_id character varying(128) NOT NULL,
    bot_id character varying,
    user_id character varying,
    trigger_message_id character varying,
    repo_key character varying(128) NOT NULL,
    repo_label character varying(255),
    in_repo boolean,
    path text NOT NULL,
    old_path text,
    change_kind character varying(16) NOT NULL,
    additions integer,
    deletions integer,
    "binary" boolean NOT NULL,
    truncated boolean NOT NULL,
    before_sha256 character varying(64),
    before_bytes bigint,
    before_blob_key character varying(128),
    after_sha256 character varying(64),
    after_bytes bigint,
    after_blob_key character varying(128),
    content_type character varying(128),
    source_tool_call_ids text,
    ignored_version character varying(64),
    restored_version character varying(64),
    commit_requested_at timestamp with time zone,
    workspace_repo_id character varying(128),
    workspace_repo_name character varying(255),
    workspace_id character varying(160),
    workspace_kind character varying(16),
    repo_relative_path text,
    git_branch character varying(255),
    git_head_sha character varying(64),
    git_base_sha character varying(64),
    identity_status character varying(16),
    provenance character varying(32)
);


ALTER TABLE public.turn_changed_files OWNER TO test_user;


CREATE SEQUENCE public.turn_changed_files_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.turn_changed_files_id_seq OWNER TO test_user;


ALTER SEQUENCE public.turn_changed_files_id_seq OWNED BY public.turn_changed_files.id;



CREATE TABLE public.turn_diff_payloads (
    sha256 character varying(64) NOT NULL,
    content text NOT NULL,
    total_bytes bigint NOT NULL,
    created_at timestamp with time zone NOT NULL
);


ALTER TABLE public.turn_diff_payloads OWNER TO test_user;


CREATE TABLE public.turn_egress_requests (
    id integer NOT NULL,
    turn_id character varying(64) NOT NULL,
    request_id character varying(128) NOT NULL,
    seq integer NOT NULL,
    attempt integer NOT NULL,
    provider character varying(64),
    transport character varying(64),
    model character varying(128),
    body_bytes integer NOT NULL,
    body_sha256 character varying(64) NOT NULL,
    body_json text,
    body_state character varying(16) NOT NULL,
    captured_at timestamp with time zone NOT NULL
);


ALTER TABLE public.turn_egress_requests OWNER TO test_user;


CREATE SEQUENCE public.turn_egress_requests_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.turn_egress_requests_id_seq OWNER TO test_user;


ALTER SEQUENCE public.turn_egress_requests_id_seq OWNED BY public.turn_egress_requests.id;



CREATE TABLE public.turn_logs (
    id character varying NOT NULL,
    created_at timestamp with time zone NOT NULL,
    request_id character varying,
    path character varying(128) NOT NULL,
    stream boolean NOT NULL,
    model character varying,
    bot_id character varying,
    user_id character varying,
    status character varying(32) NOT NULL,
    latency_ms double precision,
    user_prompt text,
    request_json text,
    response_text text,
    reasoning text,
    tool_calls_json text,
    error_text text,
    trigger_message_id character varying,
    assistant_message_id character varying,
    task_ref character varying(128),
    task_attribution_source character varying(32),
    agent_session_key character varying(128),
    agent_request_id character varying(128),
    agent_backend character varying(64),
    agent_steer_caps character varying(64),
    animation character varying(255),
    token_usage_json text,
    quota_snapshot_json text,
    tts_scrubbed boolean,
    end_reason character varying(32),
    error_code character varying(64),
    fallback_digest_json text,
    fallback_digest_claimed_by character varying(64),
    question_id character varying(128),
    parent_turn_id character varying(128),
    ended_at timestamp with time zone,
    terminal_protocol_state character varying(32),
    history_session_id character varying,
    lane character varying(16) DEFAULT 'main'::character varying NOT NULL,
    follower_owner character varying,
    follower_lease_until timestamp with time zone,
    terminal_snapshot_json text,
    terminal_history_projected_at timestamp with time zone,
    terminal_publication_deadline timestamp with time zone,
    terminal_published_stream_id character varying,
    terminal_published_at timestamp with time zone
);


ALTER TABLE public.turn_logs OWNER TO test_user;


CREATE TABLE public.utility_usage (
    id bigint NOT NULL,
    created_at timestamp with time zone NOT NULL,
    caller character varying(64) NOT NULL,
    bot_id character varying(64),
    model character varying(128),
    input_tokens integer DEFAULT 0 NOT NULL,
    cache_read_tokens integer DEFAULT 0 NOT NULL,
    cache_write_tokens integer DEFAULT 0 NOT NULL,
    output_tokens integer DEFAULT 0 NOT NULL,
    estimated boolean NOT NULL,
    elapsed_ms integer NOT NULL,
    outcome character varying(32) NOT NULL,
    cost_usd numeric(18,8)
);


ALTER TABLE public.utility_usage OWNER TO test_user;


CREATE SEQUENCE public.utility_usage_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.utility_usage_id_seq OWNER TO test_user;


ALTER SEQUENCE public.utility_usage_id_seq OWNED BY public.utility_usage.id;



CREATE TABLE public.worker_lifecycle_records (
    id integer NOT NULL,
    turn_id character varying(64) NOT NULL,
    task_id character varying(128) NOT NULL,
    tool_use_id character varying(128),
    bot_id character varying,
    user_id character varying,
    description text,
    task_type character varying(64),
    provider character varying(64),
    status character varying(16) NOT NULL,
    summary text,
    last_tool_name character varying(128),
    usage json,
    failure json,
    first_event_ts double precision,
    last_event_ts double precision,
    created_at timestamp with time zone NOT NULL,
    updated_at timestamp with time zone NOT NULL
);


ALTER TABLE public.worker_lifecycle_records OWNER TO test_user;


CREATE SEQUENCE public.worker_lifecycle_records_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.worker_lifecycle_records_id_seq OWNER TO test_user;


ALTER SEQUENCE public.worker_lifecycle_records_id_seq OWNED BY public.worker_lifecycle_records.id;



ALTER TABLE ONLY public.access_paths ALTER COLUMN id SET DEFAULT nextval('public.access_paths_id_seq'::regclass);



ALTER TABLE ONLY public.bot_profile_changes ALTER COLUMN id SET DEFAULT nextval('public.bot_profile_changes_id_seq'::regclass);



ALTER TABLE ONLY public.bot_profiles ALTER COLUMN id SET DEFAULT nextval('public.bot_profiles_id_seq'::regclass);



ALTER TABLE ONLY public.delivery_events ALTER COLUMN id SET DEFAULT nextval('public.delivery_events_id_seq'::regclass);



ALTER TABLE ONLY public.entity_profile_attributes ALTER COLUMN id SET DEFAULT nextval('public.entity_profile_attributes_id_seq'::regclass);



ALTER TABLE ONLY public.entity_profiles ALTER COLUMN id SET DEFAULT nextval('public.entity_profiles_id_seq'::regclass);



ALTER TABLE ONLY public.gpu_handoff_plans ALTER COLUMN generation SET DEFAULT nextval('public.gpu_handoff_plans_generation_seq'::regclass);



ALTER TABLE ONLY public.gpu_handoff_state ALTER COLUMN id SET DEFAULT nextval('public.gpu_handoff_state_id_seq'::regclass);



ALTER TABLE ONLY public.gpu_video_calibrations ALTER COLUMN generation SET DEFAULT nextval('public.gpu_video_calibrations_generation_seq'::regclass);



ALTER TABLE ONLY public.home_audio_jobs ALTER COLUMN sequence SET DEFAULT nextval('public.home_audio_jobs_sequence_seq'::regclass);



ALTER TABLE ONLY public.home_audio_lane ALTER COLUMN id SET DEFAULT nextval('public.home_audio_lane_id_seq'::regclass);



ALTER TABLE ONLY public.inter_bot_deliveries ALTER COLUMN ordinal SET DEFAULT nextval('public.inter_bot_deliveries_ordinal_seq'::regclass);



ALTER TABLE ONLY public.llm_response_records ALTER COLUMN id SET DEFAULT nextval('public.llm_response_records_id_seq'::regclass);



ALTER TABLE ONLY public.model_endpoints ALTER COLUMN id SET DEFAULT nextval('public.model_endpoints_id_seq'::regclass);



ALTER TABLE ONLY public.models ALTER COLUMN id SET DEFAULT nextval('public.models_id_seq'::regclass);



ALTER TABLE ONLY public.ops_bell_outbox ALTER COLUMN id SET DEFAULT nextval('public.ops_bell_outbox_id_seq'::regclass);



ALTER TABLE ONLY public.runtime_settings ALTER COLUMN id SET DEFAULT nextval('public.runtime_settings_id_seq'::regclass);



ALTER TABLE ONLY public.tool_call_records ALTER COLUMN id SET DEFAULT nextval('public.tool_call_records_id_seq'::regclass);



ALTER TABLE ONLY public.tool_call_result_payloads ALTER COLUMN tool_call_record_id SET DEFAULT nextval('public.tool_call_result_payloads_tool_call_record_id_seq'::regclass);



ALTER TABLE ONLY public.turn_changed_files ALTER COLUMN id SET DEFAULT nextval('public.turn_changed_files_id_seq'::regclass);



ALTER TABLE ONLY public.turn_egress_requests ALTER COLUMN id SET DEFAULT nextval('public.turn_egress_requests_id_seq'::regclass);



ALTER TABLE ONLY public.utility_usage ALTER COLUMN id SET DEFAULT nextval('public.utility_usage_id_seq'::regclass);



ALTER TABLE ONLY public.worker_lifecycle_records ALTER COLUMN id SET DEFAULT nextval('public.worker_lifecycle_records_id_seq'::regclass);



ALTER TABLE ONLY public.access_paths
    ADD CONSTRAINT access_paths_key_key UNIQUE (key);



ALTER TABLE ONLY public.access_paths
    ADD CONSTRAINT access_paths_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.api_balance_ledger
    ADD CONSTRAINT api_balance_ledger_pkey PRIMARY KEY (turn_id);



ALTER TABLE ONLY public.api_balances
    ADD CONSTRAINT api_balances_pkey PRIMARY KEY (provider);



ALTER TABLE ONLY public.approval_approver_fanout
    ADD CONSTRAINT approval_approver_fanout_pkey PRIMARY KEY (request_id, approver_bot_id);



ALTER TABLE ONLY public.bot_profile_changes
    ADD CONSTRAINT bot_profile_changes_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.bot_profile_tags
    ADD CONSTRAINT bot_profile_tags_pkey PRIMARY KEY (bot_slug, tag_slug);



ALTER TABLE ONLY public.bot_profiles
    ADD CONSTRAINT bot_profiles_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.bot_slug_aliases
    ADD CONSTRAINT bot_slug_aliases_pkey PRIMARY KEY (old_slug);



ALTER TABLE ONLY public.bot_tag_catalog
    ADD CONSTRAINT bot_tag_catalog_pkey PRIMARY KEY (slug);



ALTER TABLE ONLY public.bridge_run_accepts
    ADD CONSTRAINT bridge_run_accepts_pkey PRIMARY KEY (backend, request_id);



ALTER TABLE ONLY public.chat_pending_questions
    ADD CONSTRAINT chat_pending_questions_pkey PRIMARY KEY (tool_use_id);



ALTER TABLE ONLY public.companion_digests
    ADD CONSTRAINT companion_digests_pkey PRIMARY KEY (bot_id, period, period_start);



ALTER TABLE ONLY public.companion_moment_cursors
    ADD CONSTRAINT companion_moment_cursors_pkey PRIMARY KEY (bot_id);



ALTER TABLE ONLY public.companion_moments
    ADD CONSTRAINT companion_moments_pkey PRIMARY KEY (bot_id, id);



ALTER TABLE ONLY public.delivery_events
    ADD CONSTRAINT delivery_events_delivery_id_attempt_no_kind_key UNIQUE (delivery_id, attempt_no, kind);



ALTER TABLE ONLY public.delivery_events
    ADD CONSTRAINT delivery_events_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.entity_profile_attributes
    ADD CONSTRAINT entity_profile_attributes_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.entity_profiles
    ADD CONSTRAINT entity_profiles_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.forgotten_messages
    ADD CONSTRAINT forgotten_messages_pkey PRIMARY KEY (bot_id, id);



ALTER TABLE ONLY public.gate_escalations
    ADD CONSTRAINT gate_escalations_gate_id_kind_subject_key UNIQUE (gate_id, kind, subject);



ALTER TABLE ONLY public.gate_escalations
    ADD CONSTRAINT gate_escalations_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.gate_members
    ADD CONSTRAINT gate_members_gate_id_turn_id_key UNIQUE (gate_id, turn_id);



ALTER TABLE ONLY public.gate_members
    ADD CONSTRAINT gate_members_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.gpu_handoff_plans
    ADD CONSTRAINT gpu_handoff_plans_pkey PRIMARY KEY (generation);



ALTER TABLE ONLY public.gpu_handoff_resolved_video_jobs
    ADD CONSTRAINT gpu_handoff_resolved_video_jobs_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.gpu_handoff_state
    ADD CONSTRAINT gpu_handoff_state_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.gpu_handoff_video_jobs
    ADD CONSTRAINT gpu_handoff_video_jobs_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.gpu_video_calibrations
    ADD CONSTRAINT gpu_video_calibrations_job_id_key UNIQUE (job_id);



ALTER TABLE ONLY public.gpu_video_calibrations
    ADD CONSTRAINT gpu_video_calibrations_pkey PRIMARY KEY (generation);



ALTER TABLE ONLY public.home_audio_jobs
    ADD CONSTRAINT home_audio_jobs_id_key UNIQUE (id);



ALTER TABLE ONLY public.home_audio_jobs
    ADD CONSTRAINT home_audio_jobs_pkey PRIMARY KEY (sequence);



ALTER TABLE ONLY public.home_audio_jobs
    ADD CONSTRAINT home_audio_jobs_request_key_key UNIQUE (request_key);



ALTER TABLE ONLY public.home_audio_lane
    ADD CONSTRAINT home_audio_lane_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.house_retirements
    ADD CONSTRAINT house_retirements_pkey PRIMARY KEY (house);



ALTER TABLE ONLY public.inter_bot_deliveries
    ADD CONSTRAINT inter_bot_deliveries_ordinal_key UNIQUE (ordinal);



ALTER TABLE ONLY public.inter_bot_deliveries
    ADD CONSTRAINT inter_bot_deliveries_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.inter_bot_deliveries
    ADD CONSTRAINT inter_bot_deliveries_turn_id_key UNIQUE (turn_id);



ALTER TABLE ONLY public.inter_bot_deliveries
    ADD CONSTRAINT inter_bot_deliveries_user_message_id_key UNIQUE (user_message_id);



ALTER TABLE ONLY public.job_runs
    ADD CONSTRAINT job_runs_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.llm_response_records
    ADD CONSTRAINT llm_response_records_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.mcp_server_grants
    ADD CONSTRAINT mcp_server_grants_pkey PRIMARY KEY (server_slug, scope_type, scope_id);



ALTER TABLE ONLY public.mcp_servers
    ADD CONSTRAINT mcp_servers_pkey PRIMARY KEY (slug);



ALTER TABLE ONLY public.media_assets
    ADD CONSTRAINT media_assets_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.media_generations
    ADD CONSTRAINT media_generations_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.memory_ownership_activations
    ADD CONSTRAINT memory_ownership_activations_pkey PRIMARY KEY (bot_id);



ALTER TABLE ONLY public.messages
    ADD CONSTRAINT messages_pkey PRIMARY KEY (bot_id, id);



ALTER TABLE ONLY public.model_endpoints
    ADD CONSTRAINT model_endpoints_model_access_key UNIQUE (model_id, access_path_id);



ALTER TABLE ONLY public.model_endpoints
    ADD CONSTRAINT model_endpoints_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.models
    ADD CONSTRAINT models_key_key UNIQUE (key);



ALTER TABLE ONLY public.models
    ADD CONSTRAINT models_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.new_session_event_outbox
    ADD CONSTRAINT new_session_event_outbox_pkey PRIMARY KEY (delivery_id);



ALTER TABLE ONLY public.ops_bell_outbox
    ADD CONSTRAINT ops_bell_outbox_event_key_key UNIQUE (event_key);



ALTER TABLE ONLY public.ops_bell_outbox
    ADD CONSTRAINT ops_bell_outbox_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.ops_catalog_proposals
    ADD CONSTRAINT ops_catalog_proposals_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.ops_jobs
    ADD CONSTRAINT ops_jobs_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.ops_operation_revisions
    ADD CONSTRAINT ops_operation_revisions_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.ops_operations
    ADD CONSTRAINT ops_operations_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.ops_release_events
    ADD CONSTRAINT ops_release_events_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.ops_release_runs
    ADD CONSTRAINT ops_release_runs_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.ops_resume_notices
    ADD CONSTRAINT ops_resume_notices_pkey PRIMARY KEY (job_id, bot_id, kind);



ALTER TABLE ONLY public.prompt_occurrences
    ADD CONSTRAINT prompt_occurrences_delivery_id_key UNIQUE (delivery_id);



ALTER TABLE ONLY public.prompt_occurrences
    ADD CONSTRAINT prompt_occurrences_pkey PRIMARY KEY (run_id);



ALTER TABLE ONLY public.prompt_schedules
    ADD CONSTRAINT prompt_schedules_pkey PRIMARY KEY (job_id);



ALTER TABLE ONLY public.quiesce_run_sightings
    ADD CONSTRAINT quiesce_run_sightings_pkey PRIMARY KEY (backend, request_id);



ALTER TABLE ONLY public.runtime_settings
    ADD CONSTRAINT runtime_settings_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.scheduled_jobs
    ADD CONSTRAINT scheduled_jobs_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.session_resumption_receipts
    ADD CONSTRAINT session_resumption_receipts_pkey PRIMARY KEY (bot_id, trigger_message_id);



ALTER TABLE ONLY public.sessions
    ADD CONSTRAINT sessions_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.system_events
    ADD CONSTRAINT system_events_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.system_gates
    ADD CONSTRAINT system_gates_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.talk_reply_subscriptions
    ADD CONSTRAINT talk_reply_subscriptions_pkey PRIMARY KEY (message_id);



ALTER TABLE ONLY public.task_chain_breaks
    ADD CONSTRAINT task_chain_breaks_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.task_chain_checks
    ADD CONSTRAINT task_chain_checks_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.task_chain_checks
    ADD CONSTRAINT task_chain_checks_turn_id_key UNIQUE (turn_id);



ALTER TABLE ONLY public.task_chain_events
    ADD CONSTRAINT task_chain_events_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.task_chain_holds
    ADD CONSTRAINT task_chain_holds_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.task_chain_holds
    ADD CONSTRAINT task_chain_holds_source_ref_key UNIQUE (source, ref);



ALTER TABLE ONLY public.tool_approval_decisions
    ADD CONSTRAINT tool_approval_decisions_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.tool_approval_policies
    ADD CONSTRAINT tool_approval_policies_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.tool_approval_policy_revisions
    ADD CONSTRAINT tool_approval_policy_revisions_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.tool_approval_requests
    ADD CONSTRAINT tool_approval_requests_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.tool_call_records
    ADD CONSTRAINT tool_call_records_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.tool_call_result_payloads
    ADD CONSTRAINT tool_call_result_payloads_pkey PRIMARY KEY (tool_call_record_id);



ALTER TABLE ONLY public.turn_changed_files
    ADD CONSTRAINT turn_changed_files_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.turn_diff_payloads
    ADD CONSTRAINT turn_diff_payloads_pkey PRIMARY KEY (sha256);



ALTER TABLE ONLY public.turn_egress_requests
    ADD CONSTRAINT turn_egress_requests_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.turn_logs
    ADD CONSTRAINT turn_logs_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.llm_response_records
    ADD CONSTRAINT uq_llm_response_turn_response UNIQUE (turn_id, response_id);



ALTER TABLE ONLY public.ops_jobs
    ADD CONSTRAINT uq_ops_jobs_idempotency_key UNIQUE (idempotency_key);



ALTER TABLE ONLY public.ops_release_events
    ADD CONSTRAINT uq_ops_release_event_sequence UNIQUE (release_run_id, sequence);



ALTER TABLE ONLY public.ops_release_runs
    ADD CONSTRAINT uq_ops_release_parent_job UNIQUE (parent_job_id);



ALTER TABLE ONLY public.ops_release_runs
    ADD CONSTRAINT uq_ops_release_request UNIQUE (release_request_id);



ALTER TABLE ONLY public.ops_operation_revisions
    ADD CONSTRAINT uq_ops_revision UNIQUE (operation_id, version);



ALTER TABLE ONLY public.prompt_occurrences
    ADD CONSTRAINT uq_prompt_occurrence_key UNIQUE (job_id, occurrence_key);



ALTER TABLE ONLY public.system_events
    ADD CONSTRAINT uq_system_events_key UNIQUE (event_key);



ALTER TABLE ONLY public.turn_egress_requests
    ADD CONSTRAINT uq_turn_egress_request_seq UNIQUE (request_id, seq);



ALTER TABLE ONLY public.worker_lifecycle_records
    ADD CONSTRAINT uq_worker_lifecycle_turn_task UNIQUE (turn_id, task_id);



ALTER TABLE ONLY public.utility_usage
    ADD CONSTRAINT utility_usage_pkey PRIMARY KEY (id);



ALTER TABLE ONLY public.worker_lifecycle_records
    ADD CONSTRAINT worker_lifecycle_records_pkey PRIMARY KEY (id);



CREATE INDEX bot_profile_changes_bot_idx ON public.bot_profile_changes USING btree (bot_slug, created_at DESC);



CREATE INDEX bot_profile_tags_tag_idx ON public.bot_profile_tags USING btree (tag_slug);



CREATE INDEX bot_slug_aliases_bot_idx ON public.bot_slug_aliases USING btree (bot_slug);



CREATE UNIQUE INDEX bot_tag_catalog_prompt_key_key ON public.bot_tag_catalog USING btree (prompt_key) WHERE (prompt_key IS NOT NULL);



CREATE INDEX idx_bot_profiles_endpoint_id ON public.bot_profiles USING btree (endpoint_id);



CREATE INDEX idx_companion_moments_bot_status ON public.companion_moments USING btree (bot_id, status, significance);



CREATE INDEX idx_entity_profile_attr_entity ON public.entity_profile_attributes USING btree (entity_type, entity_id, category);



CREATE UNIQUE INDEX idx_entity_profile_unique ON public.entity_profiles USING btree (entity_type, entity_id);



CREATE INDEX idx_entity_profiles_email ON public.entity_profiles USING btree (email) WHERE (email IS NOT NULL);



CREATE INDEX idx_media_assets_caption_queue ON public.media_assets USING btree (created_at) WHERE (caption_status = ANY (ARRAY['pending'::text, 'running'::text]));



CREATE INDEX idx_media_assets_expires_at ON public.media_assets USING btree (expires_at) WHERE (expires_at IS NOT NULL);



CREATE UNIQUE INDEX idx_media_assets_immutable_sha ON public.media_assets USING btree (sha256) WHERE (storage_key IS NULL);



CREATE INDEX idx_media_assets_owner_created ON public.media_assets USING btree (owner_user_id, created_at DESC);



CREATE UNIQUE INDEX idx_media_assets_storage_key ON public.media_assets USING btree (storage_key);



CREATE INDEX idx_media_generations_created_at ON public.media_generations USING btree (created_at);



CREATE INDEX idx_media_generations_media_type ON public.media_generations USING btree (media_type);



CREATE INDEX idx_media_generations_provider_job_id ON public.media_generations USING btree (provider_job_id);



CREATE INDEX idx_media_generations_status ON public.media_generations USING btree (status);



CREATE INDEX idx_messages_session_ts ON ONLY public.messages USING btree (session_id, "timestamp" DESC);



CREATE INDEX idx_messages_timestamp ON ONLY public.messages USING btree ("timestamp");



CREATE INDEX idx_model_endpoints_access_path_id ON public.model_endpoints USING btree (access_path_id);



CREATE INDEX idx_model_endpoints_model_id ON public.model_endpoints USING btree (model_id);



CREATE UNIQUE INDEX idx_runtime_settings_scope_key ON public.runtime_settings USING btree (scope_type, scope_id, key);



CREATE INDEX idx_sessions_bot_started ON public.sessions USING btree (bot_id, started_at);



CREATE INDEX idx_sessions_bot_user_active ON public.sessions USING btree (bot_id, user_id, status, started_at);



CREATE UNIQUE INDEX idx_sessions_one_active_per_bot_user ON public.sessions USING btree (bot_id, user_id) NULLS NOT DISTINCT WHERE ((status)::text = 'active'::text);



CREATE INDEX idx_sessions_status ON public.sessions USING btree (status);



CREATE INDEX idx_system_events_outbox ON public.system_events USING btree (published_at, id);



CREATE INDEX idx_system_events_user_id_id ON public.system_events USING btree (user_id, id);



CREATE INDEX ix_api_balance_ledger_provider_created ON public.api_balance_ledger USING btree (provider, turn_created_at);



CREATE INDEX ix_approval_approver_fanout_open ON public.approval_approver_fanout USING btree (request_id) WHERE (state = 'requested'::text);



CREATE INDEX ix_bot_profiles_endpoint_id ON public.bot_profiles USING btree (endpoint_id);



CREATE INDEX ix_bot_profiles_prompt_override_id ON public.bot_profiles USING btree (prompt_override_id);



CREATE UNIQUE INDEX ix_bot_profiles_slug ON public.bot_profiles USING btree (slug);



CREATE INDEX ix_bridge_run_accepts_accepted_at ON public.bridge_run_accepts USING btree (accepted_at);



CREATE INDEX ix_chat_pending_questions_bot_id ON public.chat_pending_questions USING btree (bot_id);



CREATE INDEX ix_chat_pending_questions_created_at ON public.chat_pending_questions USING btree (created_at);



CREATE INDEX ix_chat_pending_questions_status ON public.chat_pending_questions USING btree (status);



CREATE INDEX ix_chat_pending_questions_trigger_message_id ON public.chat_pending_questions USING btree (trigger_message_id);



CREATE INDEX ix_chat_pending_questions_turn_id ON public.chat_pending_questions USING btree (turn_id);



CREATE INDEX ix_chat_pending_questions_user_id ON public.chat_pending_questions USING btree (user_id);



CREATE INDEX ix_entity_profile_attributes_category ON public.entity_profile_attributes USING btree (category);



CREATE INDEX ix_entity_profile_attributes_entity_id ON public.entity_profile_attributes USING btree (entity_id);



CREATE INDEX ix_entity_profile_attributes_entity_type ON public.entity_profile_attributes USING btree (entity_type);



CREATE INDEX ix_entity_profile_attributes_key ON public.entity_profile_attributes USING btree (key);



CREATE INDEX ix_entity_profile_attributes_owner_bot_id ON public.entity_profile_attributes USING btree (owner_bot_id);



CREATE INDEX ix_entity_profiles_email ON public.entity_profiles USING btree (email);



CREATE INDEX ix_entity_profiles_entity_id ON public.entity_profiles USING btree (entity_id);



CREATE INDEX ix_entity_profiles_entity_type ON public.entity_profiles USING btree (entity_type);



CREATE INDEX ix_gate_members_control_delivery ON public.gate_members USING btree (control_delivery_id) WHERE (control_delivery_id IS NOT NULL);



CREATE INDEX ix_gate_members_turn ON public.gate_members USING btree (turn_id);



CREATE INDEX ix_inter_bot_delivery_batch_head ON public.inter_bot_deliveries USING btree (batch_head_id) WHERE (batch_head_id IS NOT NULL);



CREATE INDEX ix_inter_bot_delivery_cancel_notice ON public.inter_bot_deliveries USING btree (updated_at, ordinal) WHERE ((((status)::text = 'CANCELLED'::text) OR (((status)::text = 'DELIVERED'::text) AND ((metadata_json ->> 'stopped_after_start'::text) = 'true'::text))) AND (cancel_notified_at IS NULL) AND ((author_entity_type)::text = 'bot'::text) AND ((sender_bot_id)::text <> (target_bot_id)::text) AND ((message_kind)::text IS DISTINCT FROM 'DELIVERY_CANCELLED'::text) AND ((message_kind)::text IS DISTINCT FROM 'DELIVERY_FAILED'::text) AND ((metadata_json -> 'prompt_schedule'::text) IS NULL));



CREATE INDEX ix_inter_bot_delivery_control_head ON public.inter_bot_deliveries USING btree (target_bot_id, ordinal) WHERE (((lane)::text = 'control'::text) AND ((status)::text = 'QUEUED'::text));



CREATE INDEX ix_inter_bot_delivery_control_run ON public.inter_bot_deliveries USING btree (target_bot_id, (((metadata_json -> 'control'::text) ->> 'run_key'::text))) WHERE ((lane)::text = 'control'::text);



CREATE INDEX ix_inter_bot_delivery_dispatch ON public.inter_bot_deliveries USING btree (target_bot_id, ordinal) WHERE ((status)::text = ANY ((ARRAY['QUEUED'::character varying, 'STEERING'::character varying, 'DISPATCHING'::character varying])::text[]));



CREATE INDEX ix_inter_bot_delivery_failure_pending ON public.inter_bot_deliveries USING btree (updated_at, ordinal) WHERE ((metadata_json ? '_failure_origin'::text) AND (NOT (metadata_json ? '_failure_notice'::text)));



CREATE INDEX ix_inter_bot_delivery_reset_receipt_pending ON public.inter_bot_deliveries USING btree (updated_at) WHERE (((status)::text = 'DELIVERED'::text) AND ((delivery_mode)::text = 'turn'::text) AND ((session_policy)::text = ANY ((ARRAY['reset_retain_history'::character varying, 'reset_without_history'::character varying])::text[])) AND ((metadata_json -> 'new_session_receipt'::text) IS NULL));



CREATE INDEX ix_inter_bot_delivery_restart_retry_pending ON public.inter_bot_deliveries USING btree (updated_at, ordinal) WHERE (((status)::text = 'FAILED'::text) AND ((metadata_json ->> 'restart_retry_pending'::text) = 'true'::text));



CREATE INDEX ix_inter_bot_delivery_retry ON public.inter_bot_deliveries USING btree (available_at, ordinal) WHERE ((status)::text = 'QUEUED'::text);



CREATE INDEX ix_inter_bot_delivery_sender_created ON public.inter_bot_deliveries USING btree (sender_bot_id, created_at);



CREATE INDEX ix_inter_bot_delivery_status_updated ON public.inter_bot_deliveries USING btree (status, updated_at);



CREATE INDEX ix_inter_bot_delivery_stopped_notice ON public.inter_bot_deliveries USING btree (updated_at, ordinal) WHERE (((status)::text = 'DELIVERED'::text) AND ((metadata_json ->> 'stopped_after_start'::text) = 'true'::text) AND (cancel_notified_at IS NULL));



CREATE INDEX ix_inter_bot_delivery_typed_receipt_pending ON public.inter_bot_deliveries USING btree (updated_at) WHERE (((status)::text = 'DELIVERED'::text) AND ((session_policy)::text = 'continue'::text) AND ((metadata_json -> 'new_session_receipt'::text) IS NULL) AND (((metadata_json -> 'new_session_intent'::text) ->> 'origin'::text) = ANY (ARRAY['chat_command'::text, 'scheduler'::text])));



CREATE INDEX ix_job_runs_bot_id ON public.job_runs USING btree (bot_id);



CREATE INDEX ix_job_runs_job_id ON public.job_runs USING btree (job_id);



CREATE INDEX ix_llm_response_records_turn_id ON public.llm_response_records USING btree (turn_id);



CREATE INDEX ix_new_session_event_outbox_pending ON public.new_session_event_outbox USING btree (created_at) WHERE (published_at IS NULL);



CREATE INDEX ix_ops_bell_outbox_job_id ON public.ops_bell_outbox USING btree (job_id);



CREATE INDEX ix_ops_bell_outbox_next_attempt_at ON public.ops_bell_outbox USING btree (next_attempt_at);



CREATE INDEX ix_ops_catalog_proposals_batch_id ON public.ops_catalog_proposals USING btree (batch_id);



CREATE INDEX ix_ops_catalog_proposals_operation_slug ON public.ops_catalog_proposals USING btree (operation_slug);



CREATE INDEX ix_ops_catalog_proposals_status ON public.ops_catalog_proposals USING btree (status);



CREATE INDEX ix_ops_jobs_approval_request_id ON public.ops_jobs USING btree (approval_request_id);



CREATE INDEX ix_ops_jobs_caller_bot_id ON public.ops_jobs USING btree (caller_bot_id);



CREATE INDEX ix_ops_jobs_caller_turn_id ON public.ops_jobs USING btree (caller_turn_id);



CREATE INDEX ix_ops_jobs_operation_slug ON public.ops_jobs USING btree (operation_slug);



CREATE INDEX ix_ops_jobs_state ON public.ops_jobs USING btree (state);



CREATE INDEX ix_ops_jobs_submitted_at ON public.ops_jobs USING btree (submitted_at);



CREATE INDEX ix_ops_operation_revisions_operation_id ON public.ops_operation_revisions USING btree (operation_id);



CREATE INDEX ix_ops_operation_revisions_operation_slug ON public.ops_operation_revisions USING btree (operation_slug);



CREATE INDEX ix_ops_operations_category ON public.ops_operations USING btree (category);



CREATE INDEX ix_ops_operations_enabled ON public.ops_operations USING btree (enabled);



CREATE UNIQUE INDEX ix_ops_operations_slug ON public.ops_operations USING btree (slug);



CREATE INDEX ix_ops_release_events_created_at ON public.ops_release_events USING btree (created_at);



CREATE INDEX ix_ops_release_events_event_type ON public.ops_release_events USING btree (event_type);



CREATE INDEX ix_ops_release_events_release_run_id ON public.ops_release_events USING btree (release_run_id);



CREATE INDEX ix_ops_release_events_state ON public.ops_release_events USING btree (state);



CREATE INDEX ix_ops_release_runs_claim_expires_at ON public.ops_release_runs USING btree (claim_expires_at);



CREATE INDEX ix_ops_release_runs_claim_token ON public.ops_release_runs USING btree (claim_token);



CREATE INDEX ix_ops_release_runs_created_at ON public.ops_release_runs USING btree (created_at);



CREATE INDEX ix_ops_release_runs_deploy_approval_request_id ON public.ops_release_runs USING btree (deploy_approval_request_id);



CREATE INDEX ix_ops_release_runs_deploy_job_id ON public.ops_release_runs USING btree (deploy_job_id);



CREATE INDEX ix_ops_release_runs_github_run_id ON public.ops_release_runs USING btree (github_run_id);



CREATE INDEX ix_ops_release_runs_next_check_at ON public.ops_release_runs USING btree (next_check_at);



CREATE INDEX ix_ops_release_runs_parent_job_id ON public.ops_release_runs USING btree (parent_job_id);



CREATE INDEX ix_ops_release_runs_release_request_id ON public.ops_release_runs USING btree (release_request_id);



CREATE INDEX ix_ops_release_runs_state ON public.ops_release_runs USING btree (state);



CREATE INDEX ix_ops_release_runs_updated_at ON public.ops_release_runs USING btree (updated_at);



CREATE INDEX ix_pending_questions_bot_status_created ON public.chat_pending_questions USING btree (bot_id, user_id, status, created_at DESC);



CREATE INDEX ix_prompt_occurrences_job_created ON public.prompt_occurrences USING btree (job_id, created_at);



CREATE INDEX ix_prompt_occurrences_job_id ON public.prompt_occurrences USING btree (job_id);



CREATE INDEX ix_prompt_occurrences_state ON public.prompt_occurrences USING btree (state);



CREATE INDEX ix_prompt_schedules_owner_lifecycle ON public.prompt_schedules USING btree (owner_user_id, lifecycle);



CREATE INDEX ix_prompt_schedules_owner_user_id ON public.prompt_schedules USING btree (owner_user_id);



CREATE INDEX ix_quiesce_run_sightings_last_seen ON public.quiesce_run_sightings USING btree (last_seen_at);



CREATE INDEX ix_runtime_settings_key ON public.runtime_settings USING btree (key);



CREATE INDEX ix_runtime_settings_scope_id ON public.runtime_settings USING btree (scope_id);



CREATE INDEX ix_runtime_settings_scope_type ON public.runtime_settings USING btree (scope_type);



CREATE INDEX ix_scheduled_jobs_bot_id ON public.scheduled_jobs USING btree (bot_id);



CREATE INDEX ix_scheduled_jobs_job_type ON public.scheduled_jobs USING btree (job_type);



CREATE INDEX ix_system_gates_owner ON public.system_gates USING btree (owner_id);



CREATE INDEX ix_system_gates_unreleased ON public.system_gates USING btree (expires_at) WHERE (released_at IS NULL);



CREATE INDEX ix_talk_reply_subscriptions_ready ON public.talk_reply_subscriptions USING btree (next_check_at) WHERE ((state)::text = 'PENDING'::text);



CREATE INDEX ix_task_chain_checks_due ON public.task_chain_checks USING btree (id) WHERE (processed_at IS NULL);



CREATE INDEX ix_task_chain_holds_live ON public.task_chain_holds USING btree (task_ref) WHERE (released_at IS NULL);



CREATE INDEX ix_tool_approval_decisions_policy_id ON public.tool_approval_decisions USING btree (policy_id);



CREATE INDEX ix_tool_approval_policies_backend_scope ON public.tool_approval_policies USING btree (backend_scope);



CREATE INDEX ix_tool_approval_policies_enabled ON public.tool_approval_policies USING btree (enabled);



CREATE INDEX ix_tool_approval_policies_order_index ON public.tool_approval_policies USING btree (order_index);



CREATE INDEX ix_tool_approval_policies_tool_name ON public.tool_approval_policies USING btree (tool_name);



CREATE INDEX ix_tool_approval_policy_revisions_policy_id ON public.tool_approval_policy_revisions USING btree (policy_id);



CREATE INDEX ix_tool_approval_requests_bot_id ON public.tool_approval_requests USING btree (bot_id);



CREATE INDEX ix_tool_approval_requests_continuation_next_attempt_at ON public.tool_approval_requests USING btree (continuation_next_attempt_at);



CREATE INDEX ix_tool_approval_requests_continuation_state ON public.tool_approval_requests USING btree (continuation_state);



CREATE INDEX ix_tool_approval_requests_execution_state ON public.tool_approval_requests USING btree (execution_state);



CREATE INDEX ix_tool_approval_requests_grant_key ON public.tool_approval_requests USING btree (grant_key);



CREATE INDEX ix_tool_approval_requests_policy_id ON public.tool_approval_requests USING btree (policy_id);



CREATE INDEX ix_tool_approval_requests_request_kind ON public.tool_approval_requests USING btree (request_kind);



CREATE INDEX ix_tool_approval_requests_status ON public.tool_approval_requests USING btree (status);



CREATE INDEX ix_tool_approval_requests_tool_use_id ON public.tool_approval_requests USING btree (tool_use_id);



CREATE INDEX ix_tool_approval_requests_trigger_message_id ON public.tool_approval_requests USING btree (trigger_message_id);



CREATE INDEX ix_tool_approval_requests_turn_id ON public.tool_approval_requests USING btree (turn_id);



CREATE INDEX ix_tool_approval_requests_user_id ON public.tool_approval_requests USING btree (user_id);



CREATE INDEX ix_tool_call_records_approval_request_id ON public.tool_call_records USING btree (approval_request_id);



CREATE INDEX ix_tool_call_records_blob_key ON public.tool_call_records USING btree (result_blob_key);



CREATE INDEX ix_tool_call_records_bot_id ON public.tool_call_records USING btree (bot_id);



CREATE INDEX ix_tool_call_records_call_id ON public.tool_call_records USING btree (call_id);



CREATE INDEX ix_tool_call_records_created_at ON public.tool_call_records USING btree (created_at);



CREATE INDEX ix_tool_call_records_parent_tool_use_id ON public.tool_call_records USING btree (parent_tool_use_id);



CREATE INDEX ix_tool_call_records_search ON public.tool_call_records USING gin (to_tsvector('english'::regconfig, regexp_replace(
CASE
    WHEN ((tool_name)::text = ANY ((ARRAY['Read'::character varying, 'Write'::character varying, 'Edit'::character varying])::text[])) THEN (("substring"(arguments_json, '^\{(?:"[a-z_]+": (?:true|false|null|-?[0-9]+|"[^"\\]*"), )*"file_path": "([^"\\]+)"'::text) || ' '::text) || regexp_replace("substring"(arguments_json, '^\{(?:"[a-z_]+": (?:true|false|null|-?[0-9]+|"[^"\\]*"), )*"file_path": "([^"\\]+)"'::text), '([a-z0-9])([A-Z])'::text, '\1 \2'::text, 'g'::text))
    ELSE replace("left"(arguments_json, 8000), '\n'::text, ' '::text)
END, '[^A-Za-z0-9]+'::text, ' '::text, 'g'::text))) WHERE ((tool_name)::text = ANY ((ARRAY['Bash'::character varying, 'shell'::character varying, 'exec'::character varying, 'Monitor'::character varying, 'Read'::character varying, 'Write'::character varying, 'Edit'::character varying, 'mcp__playwright__browser_run_code_unsafe'::character varying, 'mcp__playwright__browser_evaluate'::character varying])::text[]));



CREATE INDEX ix_tool_call_records_tool_use_id ON public.tool_call_records USING btree (tool_use_id);



CREATE INDEX ix_tool_call_records_turn_call ON public.tool_call_records USING btree (turn_id, call_id);



CREATE INDEX ix_tool_call_records_turn_id ON public.tool_call_records USING btree (turn_id);



CREATE INDEX ix_tool_call_records_user_id ON public.tool_call_records USING btree (user_id);



CREATE INDEX ix_tool_call_records_waste ON public.tool_call_records USING btree (created_at) INCLUDE (bot_id, turn_id, tool_name, response_id, result_total_tokens, result_accounting, result_sha256);



CREATE INDEX ix_turn_changed_files_bot_id ON public.turn_changed_files USING btree (bot_id);



CREATE INDEX ix_turn_changed_files_commit_requested_at ON public.turn_changed_files USING btree (commit_requested_at);



CREATE INDEX ix_turn_changed_files_created_at ON public.turn_changed_files USING btree (created_at);



CREATE INDEX ix_turn_changed_files_owner_created ON public.turn_changed_files USING btree (bot_id, user_id, created_at);



CREATE INDEX ix_turn_changed_files_trigger_message_id ON public.turn_changed_files USING btree (trigger_message_id);



CREATE INDEX ix_turn_changed_files_turn_id ON public.turn_changed_files USING btree (turn_id);



CREATE INDEX ix_turn_changed_files_user_id ON public.turn_changed_files USING btree (user_id);



CREATE INDEX ix_turn_egress_requests_captured_at ON public.turn_egress_requests USING btree (captured_at);



CREATE INDEX ix_turn_egress_requests_turn_id ON public.turn_egress_requests USING btree (turn_id);



CREATE INDEX ix_turn_logs_active ON public.turn_logs USING btree (bot_id, created_at) WHERE (ended_at IS NULL);



CREATE INDEX ix_turn_logs_agent_request_id ON public.turn_logs USING btree (agent_request_id);



CREATE INDEX ix_turn_logs_agent_session_key ON public.turn_logs USING btree (agent_session_key);



CREATE INDEX ix_turn_logs_assistant_message_id ON public.turn_logs USING btree (assistant_message_id);



CREATE INDEX ix_turn_logs_bot_id ON public.turn_logs USING btree (bot_id);



CREATE INDEX ix_turn_logs_context_action ON public.turn_logs USING btree (created_at) WHERE (token_usage_json ~~ '%"context_action"%'::text);



CREATE INDEX ix_turn_logs_created_at ON public.turn_logs USING btree (created_at);



CREATE INDEX ix_turn_logs_ended_at ON public.turn_logs USING btree (ended_at);



CREATE INDEX ix_turn_logs_model ON public.turn_logs USING btree (model);



CREATE INDEX ix_turn_logs_parent_turn_id ON public.turn_logs USING btree (parent_turn_id);



CREATE INDEX ix_turn_logs_question_id ON public.turn_logs USING btree (question_id);



CREATE INDEX ix_turn_logs_request_id ON public.turn_logs USING btree (request_id);



CREATE INDEX ix_turn_logs_stream ON public.turn_logs USING btree (stream);



CREATE INDEX ix_turn_logs_task_ref ON public.turn_logs USING btree (task_ref);



CREATE INDEX ix_turn_logs_terminal_recovery ON public.turn_logs USING btree (terminal_protocol_state, follower_lease_until) WHERE (terminal_protocol_state IS NOT NULL);



CREATE INDEX ix_turn_logs_trigger_message_id ON public.turn_logs USING btree (trigger_message_id);



CREATE INDEX ix_turn_logs_user_id ON public.turn_logs USING btree (user_id);



CREATE INDEX ix_utility_usage_created ON public.utility_usage USING btree (created_at);



CREATE INDEX ix_worker_lifecycle_records_turn_id ON public.worker_lifecycle_records USING btree (turn_id);



CREATE INDEX messages_content_trgm_idx ON ONLY public.messages USING gin (content public.gin_trgm_ops);



CREATE INDEX messages_content_tsv_idx ON ONLY public.messages USING gin (content_tsv);



CREATE UNIQUE INDEX uq_inter_bot_delivery_idempotency ON public.inter_bot_deliveries USING btree (author_entity_type, author_entity_id, sender_bot_id, target_bot_id, idempotency_key) WHERE (idempotency_key IS NOT NULL);



CREATE UNIQUE INDEX uq_prompt_occurrences_active ON public.prompt_occurrences USING btree (job_id) WHERE ((state)::text = ANY ((ARRAY['pending'::character varying, 'queued'::character varying, 'running'::character varying])::text[]));



CREATE UNIQUE INDEX ux_task_chain_breaks_open ON public.task_chain_breaks USING btree (task_ref) WHERE ((state)::text <> 'resolved'::text);



CREATE UNIQUE INDEX ux_turn_changed_files_turn_repo_path ON public.turn_changed_files USING btree (turn_id, repo_key, path);



CREATE TRIGGER bot_profiles_model_endpoint_check BEFORE INSERT OR UPDATE ON public.bot_profiles FOR EACH ROW EXECUTE FUNCTION public.bot_profiles_check_model_endpoint();



CREATE TRIGGER bot_slug_aliases_guard BEFORE INSERT OR UPDATE OF old_slug ON public.bot_slug_aliases FOR EACH ROW EXECUTE FUNCTION public.bot_slug_aliases_guard();



CREATE TRIGGER inter_bot_deliveries_batch_settle BEFORE UPDATE OF status ON public.inter_bot_deliveries FOR EACH ROW EXECUTE FUNCTION public.inter_bot_deliveries_settle_batch();



CREATE TRIGGER inter_bot_deliveries_revision BEFORE UPDATE ON public.inter_bot_deliveries FOR EACH ROW EXECUTE FUNCTION public.inter_bot_deliveries_bump_revision();



CREATE TRIGGER messages_content_tsv_fill BEFORE INSERT OR UPDATE OF content ON public.messages FOR EACH ROW EXECUTE FUNCTION public.messages_content_tsv_fill();



ALTER TABLE ONLY public.bot_profile_tags
    ADD CONSTRAINT bot_profile_tags_tag_slug_fkey FOREIGN KEY (tag_slug) REFERENCES public.bot_tag_catalog(slug) ON UPDATE RESTRICT ON DELETE RESTRICT;



ALTER TABLE ONLY public.bot_profiles
    ADD CONSTRAINT bot_profiles_endpoint_fk FOREIGN KEY (endpoint_id) REFERENCES public.model_endpoints(id) ON UPDATE CASCADE ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED;



ALTER TABLE ONLY public.bot_slug_aliases
    ADD CONSTRAINT bot_slug_aliases_bot_slug_fkey FOREIGN KEY (bot_slug) REFERENCES public.bot_profiles(slug) ON UPDATE CASCADE ON DELETE RESTRICT;



ALTER TABLE ONLY public.bot_profiles
    ADD CONSTRAINT fk_bot_profiles_last_session FOREIGN KEY (last_session_id) REFERENCES public.sessions(id) ON DELETE SET NULL NOT VALID;



ALTER TABLE public.messages
    ADD CONSTRAINT fk_messages_session FOREIGN KEY (session_id) REFERENCES public.sessions(id);



ALTER TABLE ONLY public.tool_call_records
    ADD CONSTRAINT fk_toolcalls_turn FOREIGN KEY (turn_id) REFERENCES public.turn_logs(id) ON DELETE SET NULL;



ALTER TABLE ONLY public.gate_escalations
    ADD CONSTRAINT gate_escalations_gate_id_fkey FOREIGN KEY (gate_id) REFERENCES public.system_gates(id) ON DELETE CASCADE;



ALTER TABLE ONLY public.gate_members
    ADD CONSTRAINT gate_members_gate_id_fkey FOREIGN KEY (gate_id) REFERENCES public.system_gates(id);



ALTER TABLE ONLY public.job_runs
    ADD CONSTRAINT job_runs_job_id_fkey FOREIGN KEY (job_id) REFERENCES public.scheduled_jobs(id);



ALTER TABLE ONLY public.mcp_server_grants
    ADD CONSTRAINT mcp_server_grants_server_slug_fkey FOREIGN KEY (server_slug) REFERENCES public.mcp_servers(slug) ON DELETE CASCADE;



ALTER TABLE ONLY public.model_endpoints
    ADD CONSTRAINT model_endpoints_access_path_id_fkey FOREIGN KEY (access_path_id) REFERENCES public.access_paths(id) ON DELETE RESTRICT;



ALTER TABLE ONLY public.model_endpoints
    ADD CONSTRAINT model_endpoints_model_id_fkey FOREIGN KEY (model_id) REFERENCES public.models(id) ON DELETE CASCADE;



ALTER TABLE ONLY public.prompt_occurrences
    ADD CONSTRAINT prompt_occurrences_job_id_fkey FOREIGN KEY (job_id) REFERENCES public.scheduled_jobs(id);



ALTER TABLE ONLY public.prompt_occurrences
    ADD CONSTRAINT prompt_occurrences_run_id_fkey FOREIGN KEY (run_id) REFERENCES public.job_runs(id);



ALTER TABLE ONLY public.prompt_schedules
    ADD CONSTRAINT prompt_schedules_job_id_fkey FOREIGN KEY (job_id) REFERENCES public.scheduled_jobs(id);




