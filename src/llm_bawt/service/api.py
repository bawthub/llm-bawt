"""FastAPI-based background service wiring for llm-bawt."""

import asyncio
import threading
from contextlib import asynccontextmanager

from ..utils.config import Config
from .background_service import BackgroundService, _ensure_mcp_server
from .dependencies import (
    get_media_asset_store,
    get_media_generation_store,
    get_profile_manager,
    set_service,
)
from .lifespan_shutdown import cancel_tasks, run_shutdown_phases
from .logging import get_service_logger, setup_service_logging
from .partial_text import PartialText

log = get_service_logger(__name__)

# Configuration
DEFAULT_HTTP_PORT = 8642
SERVICE_VERSION = "0.1.0"

def _is_tcp_listening(host: str, port: int) -> bool:
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            return sock.connect_ex((host, port)) == 0
    except OSError:
        return False


DEFAULT_WORKERS = 20


@asynccontextmanager
async def lifespan(app):
    """FastAPI lifespan handler for startup/shutdown."""
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime, timezone

    # Python sizes this pool by CPU count, which leaves a small machine too few
    # threads for the app's short blocking calls. Turns and listeners have their own.
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=DEFAULT_WORKERS, thread_name_prefix="default"))

    # Build FastAPI's cached schema before readiness, not on the serving loop
    # during the first request. All routers are registered before lifespan starts.
    await asyncio.to_thread(app.openapi)

    # TASK-2665: every new Redis connection otherwise re-reads package metadata
    # from disk on the serving loop; resolve redis-py's version once, off-loop.
    from ..utils.redis_lib_version import pin_redis_lib_version

    await asyncio.to_thread(pin_redis_lib_version)

    # TASK-3879: the first chat otherwise imports these on the serving loop.
    from .startup_imports import load_first_chat_modules

    await asyncio.to_thread(load_first_chat_modules)

    # TASK-1232: the startup recovery check only touches turns created before
    # this instant; anything newer belongs to this process's own workers.
    process_started_at = datetime.now(timezone.utc)
    config = Config()

    # TASK-631: upgrade a stamped database to the Alembic head before any secret
    # export or store construction. An unstamped database is left alone, and
    # its runtime bootstraps stay authoritative. An invalid state or a failed
    # migration stops startup instead of serving on a half-applied schema.
    from ..utils.alembic_state import upgrade_on_startup
    from ..utils.config import has_database_credentials
    from ..utils.db import get_shared_engine

    if has_database_credentials(config):
        upgrade_on_startup(get_shared_engine(config))
        # TASK-2875: unstamped databases get 0010's cleanup from the runtime
        # path, before the scheduler loads jobs whose retired types no longer parse.
        from ..memory.old_memory_cleanup import ensure_old_memory_dropped

        ensure_old_memory_dropped(get_shared_engine(config))

    # TASK-2386: the master key never resets while encrypted records exist;
    # crypto's default guard enforces that for every entry point, this one too.

    # TASK-1472: publish the derived BawtHub service token to the shared file
    # BawtHub reads. Never raises; BawtHub fails closed until it is written.
    from ..bawthub_auth import export_service_token

    export_service_token()

    # The read-only inspection key is published by the MCP server process,
    # which is the only signer (mcp_server.server.run_server).

    # TASK-2386: the ops reconciler holds no master key; hand it the values it
    # derives or decrypts. Never raises; a missing value keeps its last copy.
    from ..ops.secret_exports import export_all as export_ops_secrets

    export_ops_secrets()

    # TASK-2380: each caller's API key into its own directory volume.
    # Never raises; a key that can't be derived keeps its last copy.
    from ..api_auth.export import export_all as export_api_keys

    export_api_keys()
    from ..api_auth.outbound import install as install_api_key

    install_api_key()

    # TASK-1477: export the derived bridge-gate tokens for the bridges, and
    # record enforcement for a tenant bootstrap marked fresh. Before any route
    # serves, so an enforced gate has no open window.
    from ..runtime_settings import RuntimeSettingsStore
    from .bridge_gate import bridge_gates, seed_enforced_defaults, use_store

    bridge_gates().export_tokens()
    # Bootstrap before the Crawl4AI generation read on a fresh tenant.
    gate_settings = RuntimeSettingsStore(config)
    # TASK-1476/1955: the independently versioned Crawl4AI bearer.
    from .crawl4ai_token_export import export_crawl4ai_token

    export_crawl4ai_token()
    use_store(gate_settings)
    from ..api_auth import wiring as api_auth_wiring

    api_auth_wiring.use_store(gate_settings)
    try:
        seed_enforced_defaults(gate_settings.engine)
    except Exception as exc:  # noqa: BLE001 - the env default still enforces
        log.warning("Could not seed bridge gate enforcement (%s)", type(exc).__name__)

    # Skill sources (TASK-2534): a fresh volume gets its effective tree from
    # the configured sources and the image bundle. Optional; skills fall back
    # to CLAUDE_CODE_SKILLS_PATH when this is unset or fails.
    try:
        from ..skills.source_config import source_service_for

        if gate_settings.engine is not None:
            sources = source_service_for(gate_settings.engine, config)
            sources.ensure_current()
            # The built-in archive source downloads in the background so a slow
            # or offline release host never delays startup; the bundle serves meanwhile.
            from ..skills.source_config import install_default_source

            threading.Thread(target=install_default_source, args=(sources,),
                             name="skill-default-source", daemon=True).start()
    except Exception as exc:  # noqa: BLE001 - startup continues on the old path
        log.warning("Could not prepare skill sources (%s)", type(exc).__name__)

    # Prefer MCP tool-based memory retrieval for llm-service.
    # This ensures memory retrieval happens via MCP tools and can be logged clearly.
    _ensure_mcp_server(config)

    # The normalized catalog is the only model authority. Migration/repair is
    # transactional and intentionally fatal: serving with unresolved bot pins is
    # worse than refusing startup with a concrete error.
    from ..memory.model_catalog_migration import ensure_model_catalog
    from ..model_catalog import ModelCatalogStore
    from ..utils.db import get_shared_engine

    model_engine = get_shared_engine(config)
    if model_engine is None:
        raise RuntimeError("Normalized model catalog database unavailable")
    catalog_result = ensure_model_catalog(model_engine)
    log.info("normalized model catalog ready: %s", catalog_result)
    from .ollama_routes import sync_routes
    try:
        log.info("ollama routes: %s", sync_routes(model_engine))
    except Exception:  # rolled back whole: the saved routes still work as they were
        log.exception("Ollama route sync failed; keeping the saved routes")
    normalized_catalog = ModelCatalogStore(model_engine).load()
    config.install_model_catalog(normalized_catalog)
    log.info("Loaded %d normalized model endpoints", len(normalized_catalog))

    # TASK-2449: read-only GETs never provision schema, so a fresh install
    # must have the shared memory tables (messages parents, sessions) before
    # its first bot page loads.
    try:
        from ..memory.postgresql import provision_shared_memory_schema
        provision_shared_memory_schema(config)
        log.info("shared memory schema ready")
    except Exception as e:
        log.warning("Failed to initialise shared memory schema: %s", e)

    # Ensure media_generations table exists
    try:
        get_media_generation_store(config)
        log.info("media_generations table ready")
    except Exception as e:
        log.warning("Failed to initialise media_generations table: %s", e)

    # TASK-222: ensure media_assets table exists. Separate from
    # media_generations (different concern — that one tracks long-running
    # generation jobs; this one is the canonical registry for normalized
    # chat-upload / tool-output / agent-attachment blobs).
    try:
        get_media_asset_store(config)
        log.info("media_assets table ready")
    except Exception as e:
        log.warning("Failed to initialise media_assets table: %s", e)

    # TASK-216: warm the sentence-transformer used by the animation
    # classifier in the background so the first
    # voice response after a restart doesn't pay a ~6s lazy-load. Fire it
    # off-thread — the model load is CPU-bound and ~6s, and we don't want
    # to block the event loop or delay the rest of startup.
    def _warm_embedding_model() -> None:
        try:
            from ..memory.embeddings import generate_embedding
            generate_embedding("warmup")
            log.info("🔥 embedding model warm")
        except Exception as warm_err:
            log.debug("embedding warmup skipped: %s", warm_err)

    import threading as _threading
    _threading.Thread(target=_warm_embedding_model, daemon=True, name="embedding-warmup").start()

    service = BackgroundService(config)
    set_service(service)
    service.start_worker()
    # TASK-2108: committed work wakes the outbox loops via LISTEN; their timers are backstops.
    from .commit_wake import WakeHub, run_commit_wake_listener
    service._commit_wake_hub = WakeHub()
    # One committed ledger feeds both the bounded read API and Redis outbox.
    # Bootstrap off-loop; a schema outage keeps history visibly unavailable.
    from ..system_events import SystemEventEmitter
    try:
        service._system_events = await asyncio.to_thread(SystemEventEmitter, model_engine)
    except Exception:
        log.exception("System event history unavailable; outbox not started")
        service._system_events = None

    # Start job scheduler if enabled
    scheduler = None
    if config.SCHEDULER_ENABLED:
        from .scheduler import JobScheduler, create_scheduler_tables, init_default_jobs

        # Get engine from profile manager (reuse existing connection)
        pm = get_profile_manager(config)
        create_scheduler_tables(pm.engine)
        init_default_jobs(pm.engine, config)

        from .prompt_delivery import PromptDeliveryWorker
        prompt_worker = PromptDeliveryWorker(pm.engine, service)
        scheduler = JobScheduler(
            engine=pm.engine,
            task_processor=service,
            check_interval=config.SCHEDULER_CHECK_INTERVAL_SECONDS,
            prompt_sweep=prompt_worker.sweep,
        )
        # Start below, after the shared transport and durable dispatcher exist.
    service._scheduler = scheduler

    # Start the shared Redis agent transport for every bridge harness. Claude
    # Code, Codex and the local-model bridge all depend on this subscriber.
    redis_subscriber = None
    if config.REDIS_URL:
        try:
            from agent_bridge.secret_scrub import scrub_log
            from agent_bridge.subscriber import RedisSubscriber
            from ..agent_backends.agent_bridge import set_agent_subscriber

            redis_subscriber = RedisSubscriber(config.REDIS_URL)
            await redis_subscriber.connect()
            service._redis_subscriber = redis_subscriber

            # Make subscriber available to every Redis-backed agent backend.
            set_agent_subscriber(redis_subscriber)

            # TASK-3179: usage reports are pushed to windows from this loop.
            from .usage.usage_push import bind_loop as bind_usage_push

            bind_usage_push(asyncio.get_running_loop())

            # DEACTIVATED: passive history drain causes duplicates with
            # finalize_response().  The active chat.send path persists via
            # finalize_response() and does not need this consumer.

            # No ui:* consumer-group sweep (TASK-1582): UI windows read by
            # cursor, and a retired ui:* group is destroyed only by its own
            # window once its state is migrated (agent_bridge.ui_stream).

            # Start persistence consumer for tool events → Postgres.
            # TASK-286: also accumulates assistant text deltas per turn so a
            # COLD reload (and a turn that completes after the client
            # disconnects) recovers the response TEXT, not just tool calls.
            _partial_text: dict[str, str] = {}
            _partial_text_chunks: dict[str, PartialText] = {}
            # TASK-360 (P4): accumulate per-turn reasoning ("thinking") the
            # same way, flushed to turn_logs.reasoning so a COLD reload
            # mid-turn recovers already-produced reasoning, not just text.
            # TASK-1273: placed by reasoning_offset like text (TASK-957); the
            # unified publish reorders deltas, so arrival-order appends stored
            # a permutation that the live drawer seeded from on resume.
            _partial_reasoning: dict[str, PartialText] = {}

            async def _tool_event_sink(event_data: dict) -> None:
                """Observe the live phase on the loop, then persist off it.

                TASK-2787: the Postgres writes are synchronous, so they run in
                a worker thread. The drain awaits each event before reading the
                next, which keeps tool and partial-text writes in stream order.
                """
                service._live_turn_phases.observe(event_data)
                await asyncio.to_thread(_persist_event, event_data)

            def _persist_event(event_data: dict) -> None:
                """Write one drained event through its turn's sink (TASK-3002)."""
                from ..sessions.persistence import persistence_for_turn

                persistence_for_turn(event_data.get("turn_id")).record(_write_event, event_data)

            def _write_event(event_data: dict) -> None:
                """Persist tool_start/tool_end + text_delta + reasoning_delta events to Postgres."""
                store = service._turn_log_store
                _type = event_data.get("_type")
                if event_data.get("_text_persisted"):
                    return  # the turn's own worker saved it before publishing
                if _type == "reasoning_delta":
                    turn_id = event_data.get("turn_id")
                    if not turn_id:
                        return
                    delta = event_data.get("delta", "") or ""
                    offset = event_data.get("reasoning_offset")
                    rbuf = _partial_reasoning.setdefault(turn_id, PartialText()).add(delta, offset)
                    # Pass the current text buffer too so the write never
                    # clobbers already-flushed partial text (reasoning
                    # usually precedes text, so the buffer is often "").
                    store.update_partial_response(
                        turn_id=turn_id,
                        response_text=_partial_text.get(turn_id, ""),
                        reasoning=rbuf,
                    )
                    return
                if _type == "text_delta":
                    turn_id = event_data.get("turn_id")
                    if not turn_id:
                        return
                    delta = event_data.get("delta", "") or ""
                    offset = event_data.get("text_offset")
                    buf = _partial_text_chunks.setdefault(turn_id, PartialText()).add(delta, offset)
                    _partial_text[turn_id] = buf
                    store.update_partial_response(turn_id=turn_id, response_text=buf)
                    return
                if _type == "turn_complete":
                    tid = event_data.get("turn_id")
                    if tid:
                        _partial_text.pop(tid, None)
                        _partial_text_chunks.pop(tid, None)
                        _partial_reasoning.pop(tid, None)
                    return
                event_type = event_data.get("event", "")
                # Active chat turns persist synchronously through
                # ToolEventCoordinator before public publication. The drain
                # remains the compatibility path for passive/legacy producers.
                if event_data.get("_tool_persisted"):
                    return
                if event_type == "tool_start" and not event_data.get("pending"):
                    store.save_tool_call(
                        turn_id=event_data.get("turn_id"),
                        bot_id=event_data.get("bot_id"),
                        user_id=event_data.get("user_id"),
                        call_id=event_data.get("call_id"),
                        tool_name=event_data.get("tool_name", "unknown"),
                        arguments=event_data.get("arguments"),
                        iteration=event_data.get("iteration", 1),
                        started_at=event_data.get("ts"),
                        text_offset=event_data.get("text_offset"),
                        reasoning_offset=event_data.get("reasoning_offset"),
                        tool_use_id=event_data.get("tool_use_id"),
                        parent_tool_use_id=event_data.get("parent_tool_use_id"),
                        response_id=event_data.get("response_id"),
                    )
                elif event_type == "tool_end":
                    call_id = event_data.get("call_id")
                    if call_id:
                        store.update_tool_call_result(
                            call_id=call_id,
                            result=event_data.get("result", ""),
                            ended_at=event_data.get("ts"),
                            is_error=event_data.get("is_error"),
                        )
                    else:
                        # No call_id — save as complete record
                        store.save_tool_call(
                            turn_id=event_data.get("turn_id"),
                            bot_id=event_data.get("bot_id"),
                            user_id=event_data.get("user_id"),
                            call_id=None,
                            tool_name=event_data.get("tool_name", "unknown"),
                            result=event_data.get("result", ""),
                            iteration=event_data.get("iteration", 1),
                            ended_at=event_data.get("ts"),
                            is_error=event_data.get("is_error"),
                            tool_use_id=event_data.get("tool_use_id"),
                            parent_tool_use_id=event_data.get("parent_tool_use_id"),
                        )

            service._tool_persist_task = asyncio.create_task(
                redis_subscriber.drain_tool_events(_tool_event_sink)
            )

            log.info(
                "Shared agent Redis subscriber started (redis=%s)", scrub_log(config.REDIS_URL),
            )
        except Exception:
            log.exception("Failed to start shared agent Redis transport")
            await abandon_redis_subscriber(service, redis_subscriber)
            redis_subscriber = None

    if config.REDIS_URL and service._turn_log_store.engine is not None:
        from agent_bridge.subscriber import RedisSubscriber
        from ..runtime_setting_resolution import resolve_global_runtime_setting
        from .turn_terminal_protocol import TurnTerminalProtocol
        from .turn_terminal_pump import run_terminal_recovery_pump

        from .turn_terminal_resume import TurnRunResumer

        service._terminal_recovery_stop = asyncio.Event()
        terminal_protocol = TurnTerminalProtocol(service._turn_log_store)
        service._terminal_recovery_task = asyncio.create_task(
            run_terminal_recovery_pump(
                terminal_protocol, redis_subscriber,
                service._terminal_recovery_stop,
                resume=TurnRunResumer(service, terminal_protocol, service._terminal_recovery_stop),
                mode_resolver=lambda: resolve_global_runtime_setting(config, "terminal_recovery_mode"),
                subscriber_factory=lambda: RedisSubscriber(config.REDIS_URL),
            ),
            name="terminal-recovery",
        )

    if service._system_events is not None and config.REDIS_URL:
        # Keep retrying Redis even when the shared subscriber was unavailable
        # at startup; committed rows must not wait for another app restart.
        from .system_event_outbox import run_system_event_outbox
        service._system_event_outbox_task = asyncio.create_task(
            run_system_event_outbox(service._system_events, config.REDIS_URL,
                                    hub=service._commit_wake_hub),
            name="system-event-outbox",
        )

    # Durable callbacks target agent harnesses and require the shared Redis
    # transport. Start recovery only after subscriber initialization; when Redis
    # is unavailable rows remain QUEUED and no retry attempt is consumed.
    from .inter_bot_dispatcher import InterBotDeliveryDispatcher
    from .recovery.orphan_turns import BridgeRunProbe
    from .recovery.sweep import RecoverySweep, StartupRecoveryCheck

    # TASK-1232: the startup recovery check. It runs once, when this process
    # takes dispatcher leadership, after the dispatcher's first
    # recover_expired; never on a timer.
    startup_recovery = StartupRecoveryCheck(RecoverySweep(
        model_engine, probe=BridgeRunProbe(), started_at=process_started_at,
    ))
    service._inter_bot_dispatcher = InterBotDeliveryDispatcher(
        service, startup_recovery=startup_recovery,
    )
    service._inter_bot_dispatcher.start()
    service._commit_wake_task = asyncio.create_task(
        run_commit_wake_listener(service, model_engine), name="commit-wake-listener")
    # TASK-2109: one loop turns commit wakes into browser `state_changed` events.
    from .state_events import MAINTENANCE_JOBS, mark as mark_state, nudge as nudge_state, run_state_watcher
    service._state_watcher_task = asyncio.create_task(
        run_state_watcher(service, model_engine), name="state-watcher")
    # TASK-1183: opted-in operations' start/finish entries into the BawtHub bell.
    from .dependencies import get_ops_store
    from .ops_bell_pump import run_ops_bell_pump
    service._ops_bell_task = asyncio.create_task(
        run_ops_bell_pump(service, lambda: get_ops_store(config)), name="ops-bell-pump")
    # TASK-2120: house up/down/recreating from lease keyspace events.
    from ..house_watcher import HouseWatcher
    service._house_watcher = HouseWatcher(service.config)
    service._house_watcher_task = asyncio.create_task(
        service._house_watcher.run(), name="house-watcher")
    # TASK-2403: the bridge's own watchers can't report its outage; the app does.
    from .bridge_down_alert import run_bridge_down_alert
    service._bridge_down_alert_task = asyncio.create_task(
        run_bridge_down_alert(config), name="bridge-down-alert")
    # TASK-2946: collect bot mail queued for this install on connected installs.
    from ..remote_mail.poller import run_remote_mail_poller
    service._remote_mail_task = asyncio.create_task(
        run_remote_mail_poller(config), name="remote-mail-poller")
    # TASK-3611: one-line captions for uploaded images, off the upload path.
    from ..media.captioner import run_captioner
    service._captioner_task = asyncio.create_task(run_captioner(service), name="image-captioner")
    # TASK-3733: Ollama downloads run here, and unfinished ones resume.
    from .ollama_pulls import OllamaPulls
    service._ollama_pulls = OllamaPulls(service)
    await service._ollama_pulls.resume()
    # TASK-3686: bots created without avatar egress get their render now.
    from .routes.settings import schedule_avatar_render_fill
    schedule_avatar_render_fill(service)
    if scheduler is not None:
        scheduler.wake_hub = service._commit_wake_hub
        scheduler.on_runs_changed = lambda: mark_state(service, MAINTENANCE_JOBS)
        scheduler.state_nudge = lambda: nudge_state(service)
        await scheduler.start()
        log.info("Scheduler started (maintenance interval=%ss; prompt sweep=5s)",
                 config.SCHEDULER_CHECK_INTERVAL_SECONDS)

    # TASK-1220: register every MCP tool now, before approvals can execute.
    # A lazy import at approval time loads the live bind-mounted tree into a
    # process holding older modules. A failure degrades (approved generic calls
    # refuse with [tool_registry_unavailable]; /v1/health/checks reports it)
    # rather than taking the whole app down.
    try:
        from ..mcp_server.registry import ensure_tools_registered

        ensure_tools_registered()
    except Exception:
        log.exception("MCP tool registration failed; approved MCP calls will be refused")

    # TASK-861: recover stranded approved MCP claims (uncertain generic calls
    # are not replayed), repair old result/outbox gaps, and deliver MCP results
    # plus server-owned harness decisions through the fenced durable outbox.
    from .approval_continuations import run_mcp_continuation_outbox
    service._mcp_continuation_task = asyncio.create_task(
        run_mcp_continuation_outbox(service, service._tool_approval_policy_store)
    )
    # TASK-1233 (f) N1: direct quiesce receipts are enqueued here, beside the
    # dispatcher, so each is announced (QUEUED) at once.
    from .ops_receipt_outbox import run_ops_receipt_outbox
    service._ops_receipt_task = asyncio.create_task(run_ops_receipt_outbox(service))
    # TASK-2700: every ended turn's chain check of its bot's open cards.
    from .task_chain_outbox import run_task_chain_outbox
    service._task_chain_task = asyncio.create_task(run_task_chain_outbox(service))
    # TASK-1233 B1 (b)/(c): run.status exit evidence for held quiesce members;
    # needs the shared Redis transport started above.
    from .quiesce_exit_sweep import run_quiesce_exit_sweep
    service._quiesce_exit_task = asyncio.create_task(run_quiesce_exit_sweep(service))
    # TASK-1676: relabel waiting chat sends when a gate opens, releases or lapses.
    from .gate_change_republisher import run_gate_change_republisher
    service._gate_change_task = asyncio.create_task(run_gate_change_republisher(service))

    # Log startup with rich formatting
    log.startup(
        version=SERVICE_VERSION,
        host=config.SERVICE_HOST,
        port=config.SERVICE_PORT,
        models=service._available_models,
        default_model=service._default_model,
    )

    log.info(
        "Memory mode: %s (%s)",
        "mcp" if config.MCP_SERVER_URL else "embedded",
        config.MCP_SERVER_URL or "",
    )

    # TASK-635: the app is the SOLE refresher of the app-owned Claude
    # credential (bridge + usage are read-only consumers). Keep it fresh
    # proactively so readers never see a lapsed token, even when idle.
    from .usage.claude_oauth import proactive_refresh_loop
    service._claude_refresh_task = asyncio.create_task(proactive_refresh_loop())

    # TASK-636 Phase 2: same pattern for the ChatGPT/codex OAuth bundle.
    from .usage.codex_oauth import proactive_refresh_loop as _codex_loop
    service._codex_refresh_task = asyncio.create_task(_codex_loop())

    # TASK-2105 S3: the one provider probe kept on a timer (a switched-off Ollama
    # or llama.cpp server has no event). Requests read its last result.
    # Uses the module-level threading import: a local one would make the name
    # local to lifespan and break the earlier skill-source thread (TASK-2534).
    from .providers.ollama import reachability_loop
    service._ollama_reachability_stop = threading.Event()
    threading.Thread(
        target=reachability_loop, args=(config, service._ollama_reachability_stop),
        name="ollama-reachability", daemon=True,
    ).start()

    # GPU transition intent is durable. An app restart cannot replay an
    # unconfirmed stop/start or assume that the old owner still holds the GPU.
    from ..media.gpu_handoff_store import GpuHandoffStore
    gpu_handoff = await asyncio.to_thread(GpuHandoffStore, model_engine)
    gpu_state = await asyncio.to_thread(gpu_handoff.mark_interrupted)
    if gpu_state.phase == "recovery_required":
        log.warning("GPU handoff requires operator reconciliation: %s", gpu_state.last_error)

    # Durable speech playback belongs to the app, not a short-lived MCP call.
    from ..integrations.home_audio_store import HomeAudioStore
    from ..integrations.home_audio_worker import HomeAudioWorker
    home_audio_worker = HomeAudioWorker(config, HomeAudioStore(model_engine), hub=service._commit_wake_hub)
    home_audio_worker.start()

    from ..bot_access.refresh import policy_refresh_async_lifecycle
    from .loop_watchdog import freeze_startup_heap, monitor_serving_loop

    freeze_startup_heap()
    async with policy_refresh_async_lifecycle(model_engine), monitor_serving_loop(app):
        try:
            yield
        finally:
            log.info("lifespan shutdown: started")
            # TASK-1311: every phase runs even when an earlier one raises (a dead
            # leadership lock session once aborted the whole teardown here).
            failed = await run_shutdown_phases(
                shutdown_phases(
                    service, scheduler=scheduler, redis_subscriber=redis_subscriber,
                    home_audio_worker=home_audio_worker,
                ),
                log=log,
            )
            set_service(None)
            if failed:
                log.warning("lifespan shutdown: complete with failed phase(s): %s", ", ".join(failed))
            else:
                log.info("lifespan shutdown: complete")


BACKGROUND_TASK_ATTRIBUTES = (
    "_terminal_recovery_task",
    "_system_event_outbox_task",
    "_tool_persist_task",
    "_mcp_continuation_task",
    "_ops_receipt_task",
    "_task_chain_task",
    "_quiesce_exit_task",
    "_gate_change_task",
    "_commit_wake_task",
    "_state_watcher_task",
    "_ops_bell_task",
    "_house_watcher_task",
    "_bridge_down_alert_task",
    "_remote_mail_task",
    "_captioner_task",
    "_claude_refresh_task",
    "_codex_refresh_task",
)


async def abandon_redis_subscriber(service, subscriber) -> None:
    """Undo a partly started shared Redis transport (TASK-1265).

    Setup can fail after ``connect()`` and after the subscriber was published
    globally and on ``service``. Shutdown only closes a subscriber that setup
    returned, so unpublish it, stop its tool drain and close it here: backends
    then see no subscriber instead of one nobody will ever close.
    """
    if subscriber is None:
        return
    from ..agent_backends.agent_bridge import get_agent_subscriber, set_agent_subscriber

    if get_agent_subscriber() is subscriber:
        set_agent_subscriber(None)
    if getattr(service, "_redis_subscriber", None) is subscriber:
        service._redis_subscriber = None
    task = getattr(service, "_tool_persist_task", None)
    if task is not None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        service._tool_persist_task = None
    try:
        await subscriber.close()
    except Exception:
        log.exception("closing the abandoned Redis subscriber failed")


def shutdown_phases(service, *, scheduler, redis_subscriber, home_audio_worker) -> list:
    """The lifespan teardown, in order, as independent phases (TASK-1311).

    Order matters: the scheduler (a producer) stops before its consumer and
    the Redis transport; the dispatcher stops while Redis is still up, since
    stop() detaches every streaming agent worker (TASK-1286) and a claim
    whose worker provably exited has its lease expired for the next
    dispatcher, while any other claim stays leased until it expires. Orderly
    shutdown is never counted as a delivery failure.
    """
    phases: list = [("home audio worker", home_audio_worker.stop)]
    if hasattr(service, "_ollama_reachability_stop"):
        phases.append(("ollama reachability stop", service._ollama_reachability_stop.set))
    if hasattr(service, "_ollama_pulls"):
        phases.append(("ollama downloads", service._ollama_pulls.stop))
    if hasattr(service, "_terminal_recovery_stop"):
        phases.append(("terminal recovery stop", service._terminal_recovery_stop.set))
    if scheduler:
        phases.append(("scheduler", scheduler.stop))
    dispatcher = service._inter_bot_dispatcher
    if dispatcher is not None:
        phases.append(("inter-bot dispatcher", dispatcher.stop))
    phases.append(("background tasks", lambda: cancel_tasks(service, BACKGROUND_TASK_ATTRIBUTES)))
    if redis_subscriber:
        async def close_redis() -> None:
            from ..agent_backends.agent_bridge import set_agent_subscriber
            set_agent_subscriber(None)
            await redis_subscriber.close()

        phases.append(("redis subscriber", close_redis))
    phases.append(("service", service.shutdown))
    return phases


# Create FastAPI app
try:
    from fastapi import FastAPI

    from .metrics import install as install_metrics
    from .routes import all_routers

    app = FastAPI(
        title="llm-bawt API",
        description="OpenAI-compatible API with integrated memory system",
        version=SERVICE_VERSION,
        lifespan=lifespan,
    )

    for router in all_routers:
        app.include_router(router)
    prometheus_metrics = install_metrics(app)

    from .request_guard import RequestGuardMiddleware

    app.add_middleware(RequestGuardMiddleware)

    # TASK-2380: added last so it runs first; mode off unless set.
    from ..api_auth.wiring import install as install_api_auth

    install_api_auth(app, prometheus_metrics=prometheus_metrics)

except ImportError:
    # FastAPI not installed - create stub
    app = None
    log.warning("FastAPI not installed. Install with: pip install fastapi uvicorn")


# =============================================================================
# CLI Entry Point
# =============================================================================

def _find_service_pid(port: int) -> int | None:
    """Find the PID of a process listening on the given port."""
    import subprocess
    try:
        # Use lsof to find the process listening on the port
        result = subprocess.run(
            ["lsof", "-ti", f"tcp:{port}"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and result.stdout.strip():
            # May return multiple PIDs (parent/child), get the first one
            pids = result.stdout.strip().split("\n")
            return int(pids[0])
    except (subprocess.SubprocessError, FileNotFoundError, ValueError):
        pass
    return None


def _is_service_running(host: str, port: int) -> bool:
    """Check if the service is already running by attempting to connect."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1)
            # Use 127.0.0.1 for 0.0.0.0 since we can't connect to 0.0.0.0
            check_host = "127.0.0.1" if host == "0.0.0.0" else host
            result = sock.connect_ex((check_host, port))
            return result == 0
    except (OSError, socket.error):
        return False


def _kill_service(port: int) -> bool:
    """Kill the service running on the given port. Returns True if successful."""
    import signal
    import os
    
    pid = _find_service_pid(port)
    if pid is None:
        return False
    
    try:
        # Send SIGTERM for graceful shutdown
        os.kill(pid, signal.SIGTERM)
        
        # Wait briefly for the process to terminate
        import time
        for _ in range(10):  # Wait up to 1 second
            time.sleep(0.1)
            try:
                os.kill(pid, 0)  # Check if process still exists
            except OSError:
                return True  # Process terminated
        
        # If still running, send SIGKILL
        os.kill(pid, signal.SIGKILL)
        time.sleep(0.1)
        return True
    except OSError:
        return False


def main():
    """Entry point for the background service."""
    import argparse
    
    # Load config for defaults
    config = Config()
    
    parser = argparse.ArgumentParser(description="llm-bawt background service")
    parser.add_argument("--host", default=config.SERVICE_HOST, help="Host to bind to")
    parser.add_argument("--port", type=int, default=config.SERVICE_PORT, help="Port to listen on")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show additional detail (payloads, timing)")
    parser.add_argument("--debug", action="store_true", help="Enable low-level DEBUG messages (unformatted)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (dev mode)")
    parser.add_argument("--restart", action="store_true", help="Kill existing service and start a new one")
    parser.add_argument("--stop", action="store_true", help="Stop the running service and exit")
    args = parser.parse_args()
    
    # Setup logging with the new rich-formatted logger
    # Note: --verbose enables payload logging, --debug enables low-level DEBUG
    setup_service_logging(verbose=args.verbose, debug=args.debug)
    
    # Also update config.VERBOSE so BackgroundService can use it
    config.VERBOSE = args.verbose
    
    # Handle --stop: kill the service and exit
    if args.stop:
        if _is_service_running(args.host, args.port):
            print(f"Stopping service on port {args.port}...")
            if _kill_service(args.port):
                print("Service stopped.")
                return 0
            else:
                print("Failed to stop service.")
                return 1
        else:
            print(f"No service running on port {args.port}.")
            return 0
    
    # Check if service is already running
    if _is_service_running(args.host, args.port):
        if args.restart:
            print(f"Restarting service on port {args.port}...")
            if not _kill_service(args.port):
                print("Warning: Could not kill existing service, attempting to start anyway...")
            # Brief pause to ensure port is released
            import time
            time.sleep(0.5)
        else:
            print(f"Service is already running on port {args.port}.")
            print("Use --restart to restart the service, or --stop to stop it.")
            return 0
    
    if app is None:
        print("Error: FastAPI not installed. Install with: pip install fastapi uvicorn")
        return 1
    
    try:
        import uvicorn
        
        # Configure uvicorn log level
        # When using our rich logging, set uvicorn to warning to reduce noise
        # Off a TTY uvicorn must emit access records at INFO so the standard
        # handler's filter can keep 4xx/5xx (TASK-2225); a terminal keeps the
        # old quiet default.
        from ..shared.logfmt import is_tty
        uvicorn_log_level = "debug" if args.debug else ("warning" if is_tty() else "info")
        
        # Exclude generated/data files from reload watching to prevent feedback loops
        reload_excludes = [
            "__pycache__", "*.pyc", ".git",
            ".logs", ".run", "models",
            "*.log", "*.pid",
        ] if args.reload else None
        
        uvicorn.run(
            "llm_bawt.service.server:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            reload_excludes=reload_excludes,
            # The app's watchdog and Prometheus registry are process-local.
            workers=1,
            log_level=uvicorn_log_level,
            # Keep uvicorn on our root handler so access lines use the standard
            # format and the polling filter (TASK-2225).
            log_config=None,
            # Open SSE streams would otherwise hold shutdown open forever, and
            # the lifespan teardown has to finish inside Docker's 10s stop
            # window (server.sh gives the process 8s; TASK-1286).
            timeout_graceful_shutdown=3,
        )
    except ImportError:
        print("Error: uvicorn not installed. Install with: pip install uvicorn")
        return 1
