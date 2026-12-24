from __future__ import annotations

import asyncio
import logging
import uuid
from functools import partial
from pathlib import Path

from claude_agent_sdk import ClaudeSDKClient, StreamEvent
from claude_agent_sdk.types import (
    AssistantMessage,
    MirrorErrorMessage,
    ResultMessage,
    SystemMessage,
    TaskStartedMessage,
    UserMessage,
)

from agent_bridge.abort_contract import HOST_SHUTDOWN, aborted_terminal_raw
from agent_bridge.continuity import seed_receipt
from agent_bridge.private_home import claude_env, files_root
from agent_bridge.turn_files import prepare_turn_files, with_note
from agent_bridge.events import AgentEventKind
from agent_bridge.maintenance import is_compact_command
from agent_bridge.publisher import COMMANDS_STREAM
from agent_bridge.run_contract import UNATTEMPTED
from agent_bridge.user_scope import session_user
from agent_bridge.bridge_prompts import bridge_prompt, refresh_bridge_prompts
from claude_code_bridge.tool_policy import effective_disallowed_tools
import llm_bawt.claude_accounts as claude_accounts

from ._bridge_helpers import (
    _is_cli_crash,
    _is_auth_failure,
    AgentSpawnIndex,
)
from .active_run import STEER_INTERRUPTED_TOOL_RESULT, ClaudeActiveRun
from .inbox_consumer import InboxRun
from .local_command import local_command_text
from .native_auth import resolve_native_route
from .native_limits import TurnNativeLimits
from .send_errors import (
    AuthRetryPolicy,
    TerminalSDKResultError,
    classify_terminal_error,
    result_message_error,
    retry_exhausted_text,
)
from .run_teardown import RunTeardown, cli_process
from .secondary_fallback import (
    egress_domain, is_usage_exhausted, mark_transcript, plan_flip, prompt_text,
)
from .run_terminal import RunTerminalLatch
from .send_admission import ClaudeSendAdmissionMixin
from .send_preflight import SendPreflight
from .send_result import ClaudeResultMixin
from .send_stream import ClaudeStreamMixin, background_tasks_enabled
from .send_stream_events import StreamBlockState
from .send_usage import ClaudeUsageMixin, LiveUsagePublisher, apply_provider_reported_cost, turn_session_ledger
from .response_tracker import ResponseTracker
from .subagent_usage import SubagentUsage
from .worker_liveness import WorkerLiveness
from .turn_phase import TurnPhaseTracker
from .turn_prompt_cache import TurnPromptCache
from .turn_activity import TreeActivityProbe
from .turn_watchdog import TurnWatchdog, TurnWatchdogTimeout

logger = logging.getLogger("claude_code_bridge.bridge")


class ClaudeSendMixin(
    ClaudeSendAdmissionMixin, ClaudeStreamMixin, ClaudeUsageMixin, ClaudeResultMixin,
):
    """Claude agent send-path (TASK-555 quarantine; see TASK-622-style follow-up).

    Split out of ``ClaudeCodeBridge`` (TASK-555); composed back via
    inheritance so ``self.*`` state and sibling-mixin methods resolve
    on the assembled instance.
    """

    async def _run_send(
        self, preflight: SendPreflight, msg_id: str, async_redis,
        terminal: RunTerminalLatch,
    ) -> None:
        """Run one admitted, preflighted send (``_handle_send`` admits it).

        ``_handle_send`` publishes the run's ``done`` through ``terminal``
        after this returns; this records each SDK client's teardown on it, and
        publishes early only for a host shutdown (TASK-1233).
        """
        req = preflight.request
        message = preflight.message
        reset_requested = preflight.reset_requested
        request_id = req.request_id
        session_key = req.session_key
        bot_slug = req.bot_slug
        system_prompt = req.system_prompt
        model = req.model
        inject_messages = req.inject_messages
        bot_effort = req.bot_effort
        bot_max_turns = req.bot_max_turns
        subagent_model = req.subagent_model
        bot_context_window = req.bot_context_window
        responses_transport = req.responses_transport
        mcp_tool_timeout_ms = req.mcp_tool_timeout_ms
        configured_disallowed_tools = req.configured_disallowed_tools
        thread_session_id = req.thread_session_id
        task_turn_capability = req.task_turn_capability

        queue_seq = 0
        early_cancel_published = False
        # This send already published its terminal event (ASSISTANT_DONE or
        # ERROR); a later cancel must not add a cancelled one.
        terminal_event_published = False

        def _cancelled_raw() -> dict:
            # TASK-1231B: a host-shutdown cancel is stamped so the app can
            # retry it; an abort/cancel RPC keeps the historical shape.
            return aborted_terminal_raw(
                self._session_queue.cancel_cause(session_key, request_id)
            )

        async def _publish_early_cancel() -> None:
            nonlocal early_cancel_published
            if early_cancel_published or terminal_event_published:
                return
            early_cancel_published = True
            await self._publish_request_cancelled(
                request_id, session_key, queue_seq + 1, msg_id, async_redis,
            )
        def _publish_queue_heartbeat() -> None:
            nonlocal queue_seq
            queue_seq += 1
            self._publish_event(
                request_id,
                session_key,
                queue_seq,
                kind=AgentEventKind.SYSTEM_NOTE,
                extra_raw={"turn_health": {"phase": "queued"}},
            )

        if self._session_queue.is_busy(session_key):
            logger.info(
                "Session %s busy — queuing send request_id=%s",
                session_key, request_id,
            )

        async with self._session_queue.active(
            session_key,
            on_wait=_publish_queue_heartbeat,
            on_cancel=_publish_early_cancel,
            request_id=request_id,
        ):
            logger.info(
                "Handling send: request_id=%s session=%s model=%s system_prompt=%s msg=%d chars",
                request_id, session_key, model,
                f"{len(system_prompt)} chars" if system_prompt else "none",
                len(message),
            )
            # TASK-3368: every attachment is saved for the agent's file tools;
            # only images go to the model inline, the rest is just a path.
            attachments, files_note = await prepare_turn_files(
                req.attachments, request_id,
                files_root("claude", bot_slug, req.private_session))
            message = with_note(message, files_note)

            seq = 0
            text_parts: list[str] = []
            stream_blocks = StreamBlockState(self, request_id, session_key, text_parts)

            def _publish_phase(text: str, status: dict) -> None:
                nonlocal seq
                seq += 1
                self._publish_event(
                    request_id, session_key, seq,
                    kind=AgentEventKind.UPSTREAM_STATUS,
                    text=text,
                    extra_raw={"upstream_status": status},
                )

            # TASK-1074: transient turn phase (waiting/reasoning/compacting/…);
            # registered so in-process proxy statuses route through it too.
            phase_tracker = TurnPhaseTracker(_publish_phase, model=model)
            self._turn_phase_trackers[request_id] = phase_tracker
            actual_model: str = model  # updated from SystemMessage if available
            # Map tool_use_id -> tool name (the SDK's ToolResultBlock doesn't echo
            # the name, only the id) so we can recognise a Playwright screenshot
            # result and persist its image instead of letting the inline base64
            # ride in the model context forever.
            tool_names_by_id: dict[str, str] = {}
            tool_arguments_by_id: dict[str, dict] = {}
            # {asset_id, kind} refs for screenshots persisted to the media store
            # during this turn; stamped onto the terminal ASSISTANT_DONE event so
            # the app can attach them to the bot's reply message.
            turn_screenshot_assets: list[dict] = []
            # Canonical upload-response envelopes keyed by SDK tool_use_id. The
            # PostToolUse hook fills this before the model resumes so it receives
            # curlable Garage URLs; the later UserMessage observer reuses the same
            # upload for TOOL_END/history instead of uploading duplicate bytes.
            screenshot_artifacts_by_tool_use_id: dict[str, list[dict]] = {}
            # The proxy adapter this turn routes to; None = Anthropic-direct.
            proxy_provider = (
                self._model_provider_prefix(model) if self._proxy_base_url is not None else None
            )
            direct_anthropic = proxy_provider is None
            if not direct_anthropic:
                self._proxy_request_sessions[request_id] = session_key
            interrupted_usage: dict | None = None
            live_usage: LiveUsagePublisher | None = None
            # Credential failures map to the Claude reconnect only when the
            # turn actually authenticates with the Claude subscription.
            claude_subscription_auth = direct_anthropic
            attempt_access_path = req.access_path
            try:
                # TASK-1295: the endpoint's access path picks the native
                # credential, once per turn so every retry uses the same route.
                # Unknown/inconsistent paths fail here, before any SDK work.
                native_route = resolve_native_route(
                    req.access_path, proxy_provider=proxy_provider,
                    access_path_provider=req.access_path_provider,
                )
                claude_subscription_auth = (
                    native_route is not None and native_route.claude_subscription
                )
                # The access path this attempt actually uses (flips change it).
                attempt_access_path = req.access_path
                # Inject MCP tool context so Claude passes the right identifiers.
                # Body comes from the registry (TASK-490); separator added here.
                await refresh_bridge_prompts(self._app_api_url)
                if system_prompt and self._mcp_servers and bot_slug:
                    mcp_ctx = await self._get_mcp_tool_context(bot_slug, session_user(session_key, req.user_id))
                    system_prompt += f"\n\n{mcp_ctx}"

                # Session resolution: the app resolved the thread's stored
                # SDK session id (model-checked). None → cold-start.
                resume_id = None if reset_requested else req.thread_resume_id
                # TASK-3887: a side chat's first turn starts from a copy of the
                # main transcript. The main session is only read, never written.
                forking = bool(resume_id and req.fork_session)
                session_start: str | None = None
                # TASK-2286: a seed whose thread binding failed is persisted
                # again at this turn's init.
                seed_unpersisted = False
                cold_seeded = False
                if resume_id:
                    logger.info(
                        "Resuming thread: thread=%s resume=%s",
                        thread_session_id or "(active)", resume_id,
                    )
                else:
                    logger.info(
                        "No resume key for thread=%s (cold-start)",
                        thread_session_id or "(active)",
                    )

                # Cold start with no session to resume — first-ever run,
                # post-model-switch, or post-/new. Seed from the app-injected
                # history so the new SDK session opens with continuity.
                if resume_id is None:
                    cold_seed = await self._seed_new_session(
                        bot_slug, model, injected=inject_messages,
                        thread_session_id=thread_session_id,
                        framing=req.inject_seed_framing,
                    )
                    # A reset followed by a task promises the selected
                    # continuity. A failed retained seed must stop before the
                    # SDK executes that task in an accidentally clean context.
                    if (req.bridge_reset_action == "reset_follow_up"
                            and isinstance(cold_seed, dict)
                            and cold_seed.get("reason")
                            and not cold_seed.get("clean_start")):
                        raise RuntimeError(f"new-session seed failed: {cold_seed['reason']}")
                    if cold_seed and cold_seed.get("seeded"):
                        resume_id = cold_seed["session_id"]
                        cold_seeded = True
                        seed_unpersisted = cold_seed.get("persisted") is False
                        logger.info(
                            "Cold-start seeded session for %s: %s (%s summaries, %s msgs)",
                            bot_slug, resume_id,
                            cold_seed.get("summary_count"), cold_seed.get("message_count"),
                        )
                    # Mark the actual first turn of this SDK session. The
                    # thread's stored session key is overwritten on reset, so
                    # historical turn timestamps cannot recover this boundary.
                    session_start = "seeded" if cold_seed and cold_seed.get("seeded") else "clean"

                # Resolve settings file path
                settings_path = str(Path.home() / ".claude" / "settings.json")
                if not Path(settings_path).exists():
                    settings_path = None

                # Build prompt — multimodal if attachments present
                if attachments:
                    content: list[dict] = [{"type": "text", "text": message}]
                    for att in attachments:
                        mime = att.get("mimeType", "image/png")
                        data = att.get("content", "")
                        if data:
                            content.append({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": mime,
                                    "data": data,
                                },
                            })
                    logger.info("Multimodal prompt: %d text + %d images", 1, len(attachments))
                    user_content: str | list[dict] = content
                else:
                    user_content = message

                auth_retry = AuthRetryPolicy()
                fresh_session_retry = False
                # TASK-2836 path B: one flip per turn to the secondary route.
                secondary_used = False
                pending_flip: tuple[BaseException, object] | None = None
                attempt_mark = None
                # Pull (or create) the cooperative cancel event for this session so a
                # chat.abort that arrives mid-loop is observed at the next message
                # boundary — without waiting for `task.cancel()` to fire CancelledError
                # at the next `await` (which can be tens of seconds inside a tool call).
                cancel_event = (
                    self._session_queue.cancel_event(session_key) if session_key else None
                )
                while True:
                    interrupted_usage = None
                    # TASK-3162: one browser key per CLI attempt, so a failed
                    # attempt's cleanup never closes its retry's session.
                    browser_key = f"{request_id}-{uuid.uuid4().hex[:8]}"
                    attempt_content = user_content
                    flipped_now = False
                    if pending_flip is not None:
                        # TASK-2836: the failed attempt's teardown ran in its
                        # finally; decide only now that its CLI has exited.
                        flip_error, flip_teardown = pending_flip
                        pending_flip = None
                        outcome = getattr(flip_teardown, "outcome", None)
                        plan = await asyncio.to_thread(
                            plan_flip, mark=attempt_mark, turn_session_id=turn_session_id,
                            cli_exited=getattr(outcome, "exited", None),
                            prompt=prompt_text(user_content),
                        )
                        if plan is None or (cancel_event is not None and cancel_event.is_set()):
                            raise flip_error
                        route = req.secondary_route or {}
                        secondary_provider = (
                            self._model_provider_prefix(route["model"])
                            if self._proxy_base_url is not None else None
                        )
                        if egress_domain(secondary_provider) != egress_domain(proxy_provider):
                            # The resumed transcript would cross providers.
                            logger.warning(
                                "Quota fallback skipped for %s: secondary egress %s differs from %s",
                                request_id, egress_domain(secondary_provider),
                                egress_domain(proxy_provider),
                            )
                            raise flip_error
                        model = route["model"]
                        proxy_provider = secondary_provider
                        attempt_access_path = route.get("access_path")
                        direct_anthropic = proxy_provider is None
                        if not direct_anthropic:
                            self._proxy_request_sessions[request_id] = session_key
                        native_route = resolve_native_route(
                            route.get("access_path"), proxy_provider=proxy_provider,
                            access_path_provider=route.get("access_path_provider"),
                        )
                        claude_subscription_auth = (
                            native_route is not None and native_route.claude_subscription
                        )
                        auth_retry = AuthRetryPolicy()
                        resume_id = plan.resume_id
                        session_start = None
                        if plan.nudge:
                            attempt_content = bridge_prompt("bridge.fallback_continue")
                        flipped_now = True
                        logger.warning(
                            "Quota exhausted for %s; continuing on secondary model %s "
                            "(resume=%s nudge=%s)", request_id, model, resume_id, plan.nudge,
                        )
                    # An async generator is single-use and the auth/session retry
                    # paths below re-enter this loop, so build a fresh prompt +
                    # completion gate per attempt.  turn_done releases the prompt
                    # generator (closing SDK input) only once the turn finishes —
                    # see _make_prompt_input for why it must stay open until then.
                    prompt_input, turn_done = self._make_prompt_input(attempt_content)
                    stderr_lines: list[str] = []
                    # Per-attempt: the auth/session retry paths re-run the turn
                    # from scratch, so reset screenshot tracking to avoid double-
                    # counting an earlier attempt's uploads on the final DONE event.
                    # A quota flip continues the same turn, so it keeps them.
                    if not flipped_now:
                        tool_names_by_id.clear()
                        tool_arguments_by_id.clear()
                        turn_screenshot_assets.clear()
                        screenshot_artifacts_by_tool_use_id.clear()

                    def _log_stderr(line: str) -> None:
                        line = line.rstrip()
                        stderr_lines.append(line)
                        logger.warning("CLI stderr: %s", line)

                    # TASK-270: route this turn to the in-process Anthropic-compat
                    # proxy when the model name carries a known provider prefix
                    # (e.g. "openai_chatgpt/gpt-5.4"). The proxy fetches ChatGPT
                    # OAuth from the app's token broker and forwards to OpenAI's
                    # Responses API. Otherwise fall through to Anthropic-direct.
                    use_proxy = (
                        self._proxy_base_url is not None
                        and self._model_provider_prefix(model) is not None
                    )

                    # TASK-593: the app resolves the DB-managed base list on each
                    # dispatch. Normalize again at this trust boundary and preserve
                    # the proxy transport rule: Anthropic server-side WebSearch /
                    # WebFetch cannot execute through non-Anthropic upstreams.
                    disallowed_tools = effective_disallowed_tools(
                        configured_disallowed_tools,
                        use_proxy=use_proxy,
                    )

                    # Off the loop: the credential read may wait out an app
                    # restart (broker_http), and other turns must keep running.
                    sdk_env = await asyncio.to_thread(
                        self._build_sdk_env,
                        use_proxy=use_proxy,
                        model=model,
                        subagent_model=subagent_model,
                        context_window=bot_context_window,
                        compact_threshold=req.compact_threshold,
                        responses_transport=responses_transport,
                        openrouter_provider=req.openrouter_provider,
                        local_base_url=req.local_base_url,
                        strict_tools=req.strict_tools,
                        apply_patch=req.apply_patch,
                        force_refresh=auth_retry.attempted,
                        bot_id=bot_slug,
                        session_key=session_key,
                        thread_session_id=thread_session_id,
                        request_id=request_id,
                        skill_selection=req.skill_selection,
                        injected_skills=req.injected_skills,
                        room_freeze=req.room_freeze,
                        native_route=native_route,
                        prompt_cache_ttl=req.prompt_cache_ttl,
                    )
                    # TASK-3002: a private session's harness writes only into
                    # its per-session temporary home; any turn for this bot
                    # ends the bot's other private homes.
                    sdk_env.update(await asyncio.to_thread(claude_env, bot_slug, req.private_session))
                    if mcp_tool_timeout_ms:
                        # TASK-618: DB-backed app policy, delivered per turn so
                        # runtime-setting edits require no bridge recreation.
                        sdk_env["MCP_TOOL_TIMEOUT"] = str(mcp_tool_timeout_ms)

                    # One-time copy of `seq` in a mutable list, shared by the
                    # can_use_tool and hook closures. It is never synced back to
                    # `seq`, so their events can reuse sequence numbers of the
                    # main stream (event_id stays unique).
                    seq_holder = [seq]
                    can_use_tool_cb = self._make_can_use_tool(
                        request_id=request_id,
                        session_key=session_key,
                        seq_holder=seq_holder,
                        question_answer_wait_seconds=req.question_answer_wait_seconds,
                    )
                    # TASK-292: the approval gate lives in a PreToolUse hook, NOT
                    # can_use_tool. Under permission_mode="bypassPermissions" (our
                    # standing config) the SDK auto-approves regular tools and
                    # never calls can_use_tool for them, so a can_use_tool-based
                    # gate is dead code. PreToolUse hooks are a separate control
                    # plane that fires regardless of permission_mode (verified
                    # live: hook fires + "deny" blocks under bypass). Shares
                    # seq_holder with can_use_tool — turns are sequential, so no
                    # concurrent mutation.
                    pre_tool_use_cb = self._make_pre_tool_use_hook(
                        request_id=request_id,
                        session_key=session_key,
                        seq_holder=seq_holder,
                        task_turn_capability=task_turn_capability,
                        remote_mcp=req.remote_mcp,
                        cli_env=sdk_env,
                    )
                    worker_liveness = WorkerLiveness()  # TASK-1148 resumed-worker containment
                    post_tool_use_cb = self._make_post_tool_use_hook(
                        session_key=session_key,
                        worker_liveness=worker_liveness,
                        remote_mcp=req.remote_mcp,
                        screenshot_artifacts_by_tool_use_id=(
                            screenshot_artifacts_by_tool_use_id
                        ),
                    )

                    # TASK-288 observability: log the system_prompt value AS SENT
                    # to the SDK, paired with resume state. This is the only place
                    # the resume-gate decision is visible — the earlier "Handling
                    # send" log prints the pre-gate request value and cannot prove
                    # whether persona actually reached the agent on a resumed turn.
                    logger.info(
                        "SDK call: resume=%s system_prompt_sent=%s",
                        bool(resume_id),
                        f"{len(system_prompt)} chars" if system_prompt else "none",
                    )

                    # TASK-623: ClaudeAgentOptions construction moved to
                    # _build_agent_options (behavior-identical).
                    options = self._build_agent_options(
                        model=model,
                        system_prompt=system_prompt,
                        disallowed_tools=disallowed_tools,
                        resume_id=resume_id,
                        fork_session=forking,
                        sdk_env=sdk_env,
                        settings_path=settings_path,
                        bot_effort=bot_effort,
                        bot_max_turns=bot_max_turns,
                        can_use_tool_cb=can_use_tool_cb,
                        pre_tool_use_cb=pre_tool_use_cb,
                        post_tool_use_cb=post_tool_use_cb,
                        stderr=_log_stderr,
                        task_turn_capability=task_turn_capability,
                        skill_selection=req.skill_selection,
                        remote_mcp=req.remote_mcp,
                        run_id=browser_key,
                    )

                    prompt_cache = TurnPromptCache.from_sdk_env(
                        getattr(options, "env", {}), use_proxy=use_proxy, access_path=attempt_access_path,
                        model=model, resumed=bool(resume_id),
                        oauth_gateway_url=(self._oauth_gateway_base_url(native_route)
                                           if claude_accounts.is_claude_account_path(attempt_access_path)
                                           and native_route else None),
                    )
                    maintenance = is_compact_command(message)
                    if maintenance:
                        prompt_cache.suppress_estimate()
                    session_persisted = False
                    aborted = False
                    # Track the latest AssistantMessage.usage to surface "current
                    # context fullness" to the UI. ResultMessage.usage is
                    # cumulative across all internal API iterations in a turn,
                    # so cache_read_input_tokens can exceed contextWindow on
                    # multi-tool-use turns and produce >100% counters. The last
                    # AssistantMessage's usage reflects the actual final API
                    # call's view of the context.
                    latest_assistant_usage: dict | None = None
                    # Late-bound on purpose: resume_id is None after a fresh-
                    # session retry, and then no earlier spawn can exist.
                    spawn_index = AgentSpawnIndex(lambda: resume_id)
                    subagent_usage = SubagentUsage(spawn_lookup=spawn_index)
                    # TASK-2110: per-LLM-response identity + attributable usage.
                    response_tracker = ResponseTracker()
                    # One request-local publisher merges sparse message_delta
                    # frames and de-duplicates AssistantMessage echoes.
                    live_usage = LiveUsagePublisher(
                        self, request_id, session_key, actual_model, model,
                        bot_context_window,
                        compact_threshold=req.compact_threshold,
                        prompt_cache=prompt_cache,
                        # Requests a failed attempt already made still count
                        # toward the turn's totals after an auth/session retry.
                        request_usages=live_usage.request_usages if live_usage is not None else [],
                        # A proxy turn's CLI guesses the window; the catalog knows it.
                        limits=None if use_proxy else TurnNativeLimits(
                            getattr(self, "_native_limits", {}), model, req.compact_threshold,
                        ),
                    )
                    phase_tracker.set_context_source(lambda: live_usage.resident_tokens)
                    # /compact lifecycle tracking for this turn. The SDK reports
                    # compaction via SystemMessage(subtype="status") — never a
                    # compact_boundary on the wire — so we watch the status
                    # payload to (a) give immediate feedback (a /compact can be
                    # ~50s of otherwise-silent work the UI reads as "hung") via
                    # the transient "compacting" phase and (b) report the new
                    # resident size, since the /compact ResultMessage.usage is
                    # all-zeros.
                    compact_status: str | None = None  # None | "success" | "failed"
                    compact_error_msg: str | None = None
                    turn_session_id: str | None = resume_id
                    # Once per attempt the transcript gives the pre-turn session
                    # cost (TASK-1054: ResultMessage totals are session-wide) and
                    # whether a model turn ran yet: bare /new seeds in its own
                    # request, so its first executed turn arrives as a resume.
                    ledger = await asyncio.to_thread(turn_session_ledger, resume_id)
                    cost_baseline_usd = ledger.cost_baseline_usd
                    session_start = session_start or ledger.first_turn_start
                    # Some providers / SDK paths terminate after an
                    # AssistantMessage snapshot with text/tool_use content and
                    # NEVER emit a trailing ResultMessage. If we only finalize
                    # on ResultMessage, the bridge logs "Send completed" but
                    # the app receives no ASSISTANT_DONE and the turn is saved
                    # as an empty timeout. Capture the latest assistant text
                    # snapshot so we can publish a fallback DONE on clean EOF.
                    assistant_snapshot_text: str = ""
                    assistant_done_emitted = False
                    # Track upstream API retries so the final DONE can carry the
                    # error when all retries are exhausted and the turn ends
                    # empty. Live retry status is the transient phase.
                    api_retry_count = 0
                    api_last_error: str | None = None
                    # Retry safety is based on model/tool side effects only.
                    model_side_effects = False

                    def _reset_ack() -> dict | None:
                        if not (req.bridge_reset_action == "reset_follow_up"
                                and thread_session_id and turn_session_id):
                            return None
                        return {"thread_session_id": thread_session_id,
                                "provider_session_id": turn_session_id,
                                "clean_start": False,
                                **seed_receipt(inject_messages)}

                    def _publish_partial(text: str, *, attachments=None, reset_ack=None) -> None:
                        nonlocal seq, interrupted_usage, assistant_done_emitted
                        if assistant_done_emitted:
                            return
                        cancelled = aborted or (cancel_event is not None and cancel_event.is_set())
                        if cancelled and assistant_snapshot_text.startswith(text):
                            text = assistant_snapshot_text
                        interrupted_usage = interrupted_usage or self._compute_interrupted_usage(
                            actual_model=actual_model, model=model,
                            bot_context_window=bot_context_window,
                            compact_threshold=req.compact_threshold,
                            latest_assistant_usage=latest_assistant_usage,
                            latest_stream_usage=live_usage.stream_usage,
                        )
                        seq += 1
                        self._publish_event(
                            request_id, session_key, seq, kind=AgentEventKind.ASSISTANT_DONE,
                            text=text, model=actual_model, token_usage=live_usage.with_totals(interrupted_usage),
                            attachments=attachments or turn_screenshot_assets or None,
                            extra_raw=(
                                _cancelled_raw() if cancelled
                                else {"new_session_ack": reset_ack} if reset_ack
                                else None
                            ),
                        )
                        assistant_done_emitted = True

                    sdk_client = None
                    active_run = None
                    inbox_context = None
                    teardown = None
                    msg_stream = None
                    try:
                        # TASK-2836: pre-input checkpoint for the quota flip.
                        if req.secondary_route and not secondary_used and not forking:
                            attempt_mark = await asyncio.to_thread(mark_transcript, resume_id)
                        sdk_client = ClaudeSDKClient(options=options)
                        teardown = RunTeardown(sdk_client)
                        self._run_teardowns[request_id] = teardown
                        await sdk_client.connect(prompt_input)
                        def _publish_run_signal(kind: AgentEventKind, raw: dict) -> None:
                            nonlocal seq
                            seq += 1
                            self._publish_event(request_id, session_key, seq, kind=kind, extra_raw=raw)

                        inbox_consumer = getattr(self, "_inbox_consumer", None)

                        def _command_lifecycle(payload: dict) -> None:
                            if inbox_context is not None and inbox_consumer is not None:
                                payload = inbox_consumer.observe(inbox_context, payload)
                            _publish_run_signal(AgentEventKind.STEER_LIFECYCLE, payload)

                        active_run = ClaudeActiveRun(
                            client=sdk_client,
                            request_id=request_id,
                            maintenance=maintenance,
                            teardown=teardown,
                            background_tasks=background_tasks_enabled(),
                            # TASK-1300: every origin, with the proof the app
                            # needs to re-queue or fence a bot delivery.
                            on_command_lifecycle=_command_lifecycle,
                            on_background_wait=phase_tracker.on_background_wait,
                        )
                        msg_stream = active_run.messages()

                        def _publish_turn_health(health: dict) -> None:
                            phase_tracker.on_health(health)
                            _publish_run_signal(AgentEventKind.SYSTEM_NOTE, {"turn_health": health})

                        phase_tracker.on_turn_start()
                        response_tracker.on_turn_start()  # TASK-2114 wait boundary

                        watchdog = TurnWatchdog(
                            self._request_timeout,
                            on_health=_publish_turn_health,
                            resolve_parent=subagent_usage.host_parent,
                            liveness=worker_liveness,
                            stop_task=getattr(sdk_client, "stop_task", None),
                            background_wait=active_run.background_wait_remaining,
                            activity=TreeActivityProbe(
                                lambda: getattr(cli_process(sdk_client), "pid", None),
                            ),
                        )
                        # Register the live run controller for chat.steer (SDK
                        # interrupt -> replacement query on this same client).
                        # chat.abort only cancels this task; both paths end the
                        # client through the one RunTeardown (TASK-1232 P4/S1).
                        # A single response consumer remains here in _handle_send.
                        if session_key:
                            self._session_queue.set_active_client(session_key, active_run)
                        if (getattr(req, "inbox_next", False) and inbox_consumer is not None
                                and session_key and req.trigger_message_id and thread_session_id
                                and getattr(req, "user_id", None)):
                            inbox_context = InboxRun(
                                bot_slug, req.user_id, self._backend_name,
                                session_key, active_run, req.trigger_message_id, thread_session_id,
                            )
                            inbox_consumer.attach(inbox_context)
                        while True:
                            # Cooperative abort check — runs before every SDK
                            # `__anext__`, so an abort signalled by chat.abort is
                            # observed even if the previous `await` was already
                            # past the cancel injection point.
                            if cancel_event is not None and cancel_event.is_set():
                                logger.info(
                                    "chat.abort signalled, halting SDK iteration: session=%s request=%s",
                                    session_key, request_id,
                                )
                                aborted = True
                                break
                            try:
                                msg = await watchdog.receive_next(
                                    msg_stream,
                                    request_id=request_id,
                                    session_key=session_key,
                                )
                            except StopAsyncIteration:
                                break
                            phase_tracker.on_sdk_message()
                            # TASK-3539: a local slash command (/recap) prints
                            # its answer instead of streaming one.
                            local_stdout = local_command_text(msg)
                            if local_stdout and not getattr(msg, "parent_tool_use_id", None):
                                text_parts.append(
                                    ("\n\n" if text_parts else "") + local_stdout
                                )

                            # Session-mirror write failure. MirrorErrorMessage is a
                            # SystemMessage subclass the SDK emits when its
                            # SessionStore.append fails — i.e. a turn's frame did not
                            # get persisted to the on-disk transcript. Left unhandled
                            # it slips into the generic SystemMessage branch below,
                            # matches none of its data conditions, and vanishes — so a
                            # persistence failure that can later wedge resume/replay
                            # goes completely unsignalled. Surface it as a structured
                            # warning (operational, not user-facing — no chat bubble).
                            if isinstance(msg, MirrorErrorMessage):
                                logger.warning(
                                    "SDK session-mirror append failed: key=%s error=%s session=%s",
                                    getattr(msg, "key", None),
                                    getattr(msg, "error", None),
                                    session_key,
                                )
                            if isinstance(msg, SystemMessage):
                                data = getattr(msg, "data", {}) or {}
                                # Capture session_id + actual model from the first
                                # SystemMessage (the init), then persist once.
                                if not session_persisted:
                                    if data.get("model"):
                                        actual_model = data["model"]
                                        live_usage.actual_model = actual_model
                                        phase_tracker.model = actual_model
                                        logger.info("Actual model: %s", actual_model)
                                    if live_usage.limits is not None:
                                        live_usage.limits.start_read(partial(
                                            self._read_native_context_usage, sdk_client,
                                        ))
                                    if not resume_id or seed_unpersisted or forking:
                                        sid = data.get("session_id")
                                        if sid and thread_session_id:
                                            await self._set_thread_session(
                                                thread_session_id,
                                                bot_slug or session_key,
                                                sid, model,
                                            )
                                        seed_unpersisted = False
                                    session_persisted = True
                                # Track the session_id for this turn regardless of
                                # resume state — used to read the compaction result
                                # back from the transcript below.
                                if data.get("session_id"):
                                    turn_session_id = data["session_id"]
                                    if msg.subtype == "init":
                                        prompt_cache.bind_session(turn_session_id)
                                    if resume_id and not forking and turn_session_id != resume_id:
                                        # The SDK started a replacement session
                                        # despite the requested resume key.
                                        session_start = "clean"
                                # Compaction lifecycle. A /compact turn emits
                                # SystemMessage(subtype="status"): first
                                # status="compacting", then a payload carrying
                                # compact_result ("success"/"failed") and, on
                                # failure, compact_error. There is NO
                                # compact_boundary on the wire. The start is a
                                # transient phase (never response text); the
                                # outcome is recorded for the ResultMessage.
                                phase_tracker.on_system_status(data)
                                cr = data.get("compact_result")
                                if data.get("status") == "compacting" or cr in ("success", "failed"):
                                    prompt_cache.suppress_estimate()
                                if cr == "success":
                                    compact_status = "success"
                                    live_usage.on_compacted()
                                elif cr == "failed":
                                    compact_status = "failed"
                                    compact_error_msg = (
                                        data.get("compact_error") or "unknown error"
                                    )
                                # API retry lifecycle. The SDK CLI retries on
                                # upstream errors (429, 500, 529, etc.). The retry
                                # is a transient "retrying" phase, not a delta.
                                if data.get("subtype") == "api_retry":
                                    api_retry_count, api_last_error = self._on_api_retry_status(
                                        data,
                                        session_key=session_key,
                                        phase_tracker=phase_tracker,
                                    )
                                if isinstance(msg, TaskStartedMessage):
                                    await spawn_index.prepare()
                                # TASK-623: sub-agent (Task*) lifecycle event
                                # emission extracted into _emit_subagent_task_events.
                                seq = self._emit_subagent_task_events(
                                    msg, request_id=request_id,
                                    session_key=session_key, seq=seq, usage_ledger=subagent_usage,
                                    liveness=worker_liveness,
                                )
                            msg_type = type(msg).__name__
                            if not isinstance(msg, (StreamEvent, SystemMessage)):
                                content = getattr(msg, "content", [])
                                logger.debug(
                                    "SDK msg: %s blocks=%d content_types=%s",
                                    msg_type, len(content) if isinstance(content, list) else 0,
                                    [getattr(b, "type", type(b).__name__) for b in content] if isinstance(content, list) else "n/a",
                                )

                            if isinstance(msg, StreamEvent):
                                event = msg.event
                                prompt_cache.observe_start(event, session_id=msg.session_id,
                                                           parent=msg.parent_tool_use_id)
                                phase_tracker.on_stream_event(event, worker=msg.parent_tool_use_id)
                                live_usage.observe_stream_event(event, msg.parent_tool_use_id)
                                if msg.parent_tool_use_id:
                                    seq = self._publish_subagent_live_usage(
                                        msg, request_id=request_id,
                                        session_key=session_key, seq=seq,
                                        usage_ledger=subagent_usage,
                                    )
                                seq = self._publish_llm_response(
                                    response_tracker.on_stream_event(
                                        event, source=msg.parent_tool_use_id, seq=seq + 1,
                                    ),
                                    request_id=request_id, session_key=session_key, seq=seq,
                                )
                                # TASK-2272: a worker's stream is accounted in its
                                # own ledger above; it must not feed the parent's
                                # answer text, reasoning or resident usage.
                                if not msg.parent_tool_use_id:
                                    if event.get("type") == "message_delta":
                                        seq = live_usage.publish(
                                            seq,
                                            assistant_usage=latest_assistant_usage,
                                            stream_usage=event.get("usage"),
                                        )
                                    seq, side_effect = stream_blocks.on_event(event, seq)
                                    model_side_effects |= side_effect

                            elif isinstance(msg, AssistantMessage):
                                seq = self._publish_subagent_live_usage(
                                    msg, request_id=request_id,
                                    session_key=session_key, seq=seq,
                                    usage_ledger=subagent_usage,
                                )
                                seq = self._observe_llm_response(
                                    msg, request_id=request_id, session_key=session_key,
                                    seq=seq, response_tracker=response_tracker,
                                    usage_ledger=subagent_usage,
                                )
                                # TASK-623: AssistantMessage tool_use / snapshot
                                # handling extracted into _on_assistant_message.
                                prior_seq = seq
                                prior_snapshot = assistant_snapshot_text
                                seq, latest_assistant_usage, assistant_snapshot_text = (
                                    self._on_assistant_message(
                                        msg,
                                        request_id=request_id,
                                        session_key=session_key,
                                        seq=seq,
                                        tool_names_by_id=tool_names_by_id,
                                        tool_arguments_by_id=tool_arguments_by_id,
                                        latest_assistant_usage=latest_assistant_usage,
                                        assistant_snapshot_text=assistant_snapshot_text,
                                        usage_ledger=subagent_usage,
                                        response_tracker=response_tracker,
                                    )
                                )
                                if seq != prior_seq or assistant_snapshot_text != prior_snapshot:
                                    model_side_effects = True
                                seq = live_usage.publish(
                                    seq,
                                    assistant_usage=latest_assistant_usage,
                                )

                            elif isinstance(msg, UserMessage):
                                # TASK-623: UserMessage tool_result (TOOL_END)
                                # handling extracted into _on_user_message_tool_results.
                                response_tracker.on_user_message(msg)  # TASK-2114
                                seq = await self._on_user_message_tool_results(
                                    msg,
                                    request_id=request_id,
                                    session_key=session_key,
                                    seq=seq,
                                    tool_names_by_id=tool_names_by_id,
                                    tool_arguments_by_id=tool_arguments_by_id,
                                    turn_screenshot_assets=turn_screenshot_assets,
                                    screenshot_artifacts_by_tool_use_id=(
                                        screenshot_artifacts_by_tool_use_id
                                    ),
                                    usage_ledger=subagent_usage,
                                    liveness=worker_liveness,
                                )
                                # The watchdog observed this message before
                                # returning it, so active_tools is current.
                                phase_tracker.on_tool_results(
                                    len(watchdog.active_tools), worker=msg.parent_tool_use_id,
                                )

                            elif isinstance(msg, ResultMessage):
                                interrupted_usage, _, _ = self._compute_result_usage(
                                    msg, actual_model=actual_model, model=model,
                                    bot_context_window=bot_context_window,
                                    compact_threshold=req.compact_threshold,
                                    latest_assistant_usage=latest_assistant_usage,
                                    latest_stream_usage=live_usage.stream_usage,
                                    cost_baseline_usd=cost_baseline_usd,
                                )
                                interrupted_usage = apply_provider_reported_cost(
                                    self, request_id, interrupted_usage,
                                )
                                if cancel_event is not None and cancel_event.is_set():
                                    aborted = True
                                    break
                                if (
                                    active_run is not None
                                    and active_run.consume_replaced_result(msg)
                                ):
                                    # Tools still open at the interrupt boundary
                                    # will never receive SDK tool_result blocks.
                                    # Close their UI cards honestly before the
                                    # replacement query starts emitting events.
                                    response_tracker.on_query_replaced()
                                    for tool_use_id, tool_name in list(
                                        tool_names_by_id.items()
                                    ):
                                        seq += 1
                                        self._publish_event(
                                            request_id,
                                            session_key,
                                            seq,
                                            kind=AgentEventKind.TOOL_END,
                                            tool_name=tool_name,
                                            tool_arguments=tool_arguments_by_id.get(
                                                tool_use_id, {}
                                            ),
                                            tool_use_id=tool_use_id,
                                            tool_result=STEER_INTERRUPTED_TOOL_RESULT,
                                            tool_error=True,
                                        )
                                    tool_names_by_id.clear()
                                    tool_arguments_by_id.clear()
                                    interrupted_usage = None
                                    logger.info(
                                        "Drained steer interrupt boundary: request_id=%s "
                                        "session=%s",
                                        request_id,
                                        session_key,
                                    )
                                    continue

                                terminal_error = result_message_error(
                                    msg,
                                    fallback=api_last_error,
                                )
                                if terminal_error is not None:
                                    raise terminal_error

                                if cancel_event is not None and cancel_event.is_set():
                                    aborted = True
                                    break
                                result_session_id = getattr(msg, "session_id", None)
                                if result_session_id:
                                    turn_session_id = result_session_id
                                    prompt_cache.bind_session(turn_session_id)
                                    if resume_id and not forking and turn_session_id != resume_id:
                                        session_start = "clean"
                                terminal_usage = [None]
                                seq = await self._finalize_result_message(
                                    msg,
                                    request_id=request_id,
                                    session_key=session_key,
                                    seq=seq,
                                    text_parts=text_parts,
                                    assistant_snapshot_text=assistant_snapshot_text,
                                    api_retry_count=api_retry_count,
                                    api_last_error=api_last_error,
                                    actual_model=actual_model,
                                    model=model,
                                    bot_context_window=bot_context_window,
                                    compact_threshold=req.compact_threshold,
                                    latest_assistant_usage=latest_assistant_usage,
                                    latest_stream_usage=live_usage.stream_usage,
                                    cost_baseline_usd=cost_baseline_usd,
                                    capture_usage=lambda usage: terminal_usage.__setitem__(0, usage),
                                    turn_request_totals=live_usage.request_totals(),
                                    prompt_cache=prompt_cache.snapshot(),
                                    estimate_reasoning=live_usage.reasoning_tokens,
                                    limits=live_usage.limits,
                                    compact_status=compact_status,
                                    compact_error_msg=compact_error_msg,
                                    continued_after_compaction=live_usage.continued_after_compaction,
                                    turn_session_id=turn_session_id,
                                    turn_screenshot_assets=turn_screenshot_assets,
                                    reset_ack=_reset_ack(),
                                )
                                assistant_done_emitted = True
                                terminal_event_published = True
                                # Keep the SDK input alive for the bounded control read;
                                # closing it early closes the CLI's control channel.
                                # The finally block releases it before teardown, even
                                # on timeout or post-DONE cancellation.
                                seq = await self._publish_post_done_context(
                                    sdk_client, request_id=request_id,
                                    session_key=session_key, seq=seq,
                                    model=actual_model, final_usage=terminal_usage[0],
                                    use_proxy=use_proxy,
                                    session_start=session_start if turn_session_id else None,
                                    session_id=turn_session_id,
                                    thinking_by_message=live_usage.thinking_by_message(),
                                    limits=live_usage.limits,
                                    continued_after_compaction=live_usage.continued_after_compaction,
                                )
                                break
                        aborted = aborted or (cancel_event is not None and cancel_event.is_set())
                        if aborted:
                            # EOF during disconnect is cancellation, not success.
                            _publish_partial("".join(text_parts))
                        elif not assistant_done_emitted:
                            # Some providers end at an AssistantMessage snapshot;
                            # clean EOF still needs a terminal event for persistence.
                            full_text = "".join(text_parts)
                            if assistant_snapshot_text:
                                if not full_text:
                                    full_text = assistant_snapshot_text
                                elif assistant_snapshot_text.startswith(full_text):
                                    full_text = assistant_snapshot_text
                            # Surface retry errors when the turn ends empty
                            if not full_text and api_retry_count > 0:
                                full_text = retry_exhausted_text(
                                    api_retry_count, api_last_error
                                )
                            # Always publish — even if full_text is empty.
                            # An empty ASSISTANT_DONE is far better than no
                            # DONE at all, which causes timeout + vanishing bubble.
                            # TASK-2286: a successful EOF turn still binds its reset.
                            _publish_partial(
                                full_text, attachments=turn_screenshot_assets or None,
                                reset_ack=_reset_ack(),
                            )
                            logger.info(
                                "EOF fallback ASSISTANT_DONE: chars=%d request_id=%s session=%s",
                                len(full_text), request_id, session_key,
                            )
                        if assistant_done_emitted:
                            terminal_event_published = True
                        break
                    except asyncio.CancelledError:
                        aborted = True
                        logger.info(
                            "Send cancelled via task.cancel: request_id=%s session=%s",
                            request_id, session_key,
                        )
                        try:
                            _publish_partial("".join(text_parts))
                        except Exception:
                            logger.debug("Failed to publish ASSISTANT_DONE on cancel", exc_info=True)
                        terminal_event_published = True
                        if self._session_queue.cancel_cause(
                            session_key, request_id,
                        ) == HOST_SHUTDOWN:
                            # Publish before the teardown below: the bridge's
                            # stop must fit its grace (run_terminal.py).
                            terminal.publish(UNATTEMPTED)
                        raise
                    except Exception as e:
                        if cancel_event is not None and cancel_event.is_set():
                            logger.info(
                                "Abort teardown surfaced %r; treating as abort: session=%s",
                                e, session_key,
                            )
                            aborted = True
                            _publish_partial("".join(text_parts))
                            terminal_event_published = True
                            break

                        interrupted_usage = self._compute_interrupted_usage(
                            actual_model=actual_model,
                            model=model,
                            bot_context_window=bot_context_window,
                            compact_threshold=req.compact_threshold,
                            latest_assistant_usage=latest_assistant_usage,
                            latest_stream_usage=live_usage.stream_usage,
                        )

                        # Acknowledged OR uncertain steering is progress too:
                        # a fresh original-prompt replay would discard that input.
                        model_side_effects |= active_run is not None and active_run.steering_attempted

                        # 0) TASK-2836: the secondary attempt is the turn's last
                        #    try; never replay it through the auth/fresh rungs.
                        if secondary_used and pending_flip is None:
                            raise

                        # 1) Legacy direct path only: the OAuth gateway already
                        #    owns request-level recovery; never replay its turn.
                        auth_failure = (
                            e.credential_error
                            if isinstance(e, TerminalSDKResultError)
                            else _is_auth_failure(e, stderr_lines)
                        )
                        if auth_retry.claim(
                            is_auth_failure=auth_failure,
                            direct_anthropic=(
                                not use_proxy
                                and self._oauth_gateway_base_url(native_route) is None
                            ),
                            model_side_effects=model_side_effects,
                        ):
                            logger.warning(
                                "Auth failure for %s; force-fetching broker token and retrying once",
                                request_id,
                            )
                            # The first attempt may have emitted only a bridge-owned
                            # retry notice. It is not assistant content and must not
                            # survive into the successful retry's final message.
                            text_parts.clear()
                            continue

                        # 2) Retry fresh only before any model output or tools.
                        #    Tool-only turns have progress even without text.
                        retryable_timeout = (
                            isinstance(e, TimeoutError)
                            and not isinstance(e, TurnWatchdogTimeout)
                        ) or (
                            isinstance(e, TurnWatchdogTimeout)
                            and e.retry_fresh_session
                        )
                        if (
                            not fresh_session_retry
                            and not text_parts
                            and not model_side_effects
                            and (_is_cli_crash(e) or retryable_timeout)
                        ):
                            fresh_session_retry = True
                            reason = "timeout" if isinstance(e, TimeoutError) else "CLI crash (exit code 1)"
                            logger.warning(
                                "%s for %s; clearing session and retrying fresh",
                                reason, request_id,
                            )
                            if stderr_lines:
                                logger.warning("Captured stderr before retry: %s", stderr_lines)
                            # Retry without the wedged SDK session. The next init
                            # persists its replacement to the same durable thread.
                            resume_id = None
                            forking = False
                            session_start = "clean"
                            if cold_seeded:
                                # TASK-2286: re-seed so the retry keeps the
                                # continuity its reset ack reports.
                                reseed = await self._seed_new_session(
                                    bot_slug, model, injected=inject_messages,
                                    thread_session_id=thread_session_id,
                                    framing=req.inject_seed_framing,
                                )
                                if reseed and reseed.get("seeded"):
                                    resume_id = reseed["session_id"]
                                    session_start = "seeded"
                                    seed_unpersisted = reseed.get("persisted") is False
                                elif req.bridge_reset_action == "reset_follow_up":
                                    raise RuntimeError(
                                        "new-session seed failed on retry: "
                                        f"{(reseed or {}).get('reason')}"
                                    )
                            continue

                        # 3) TASK-2836: quota/usage exhausted -> one flip to the
                        #    bot's secondary Claude route. The decision waits for
                        #    this attempt's teardown (top of the next iteration).
                        if (
                            not secondary_used
                            and not forking
                            and req.secondary_route
                            and is_usage_exhausted(e)
                        ):
                            secondary_used = True
                            pending_flip = (e, teardown)
                            text_parts.clear()
                            continue

                        raise
                    finally:
                        # Always release SDK input and pending steer waiters,
                        # including EOF/abort/error paths (TASK-269).
                        turn_done.set()
                        if live_usage.limits is not None:
                            live_usage.limits.stop_read()
                        if active_run is not None:
                            active_run.mark_completed()
                        if inbox_context is not None:
                            inbox_consumer.detach(inbox_context)
                        # Always deregister this iteration's client so steers
                        # stop targeting a finished run. Pop only if the
                        # registry still points at our client; a successor
                        # may already own the slot.
                        if session_key and active_run is not None:
                            current = self._session_queue.get_active_client(session_key)
                            if current is active_run:
                                self._session_queue.pop_active_client(session_key)
                        if teardown is not None:
                            # TASK-1232 P4: the one bounded teardown, inside the
                            # session lock; a repeated cancel waits for it (PE1).
                            try:
                                await teardown.run_owned()
                            finally:
                                # TASK-3162: the CLI is gone; close its browser
                                # tabs in an owned task so cancellation can't skip it.
                                from .proxy import browser_sessions
                                browser_sessions.schedule_close(browser_key)
                                if active_run is not None:
                                    # TASK-1300: a held steer the run never
                                    # settled is published uncertain, before
                                    # the run's ``done``.
                                    active_run.release_unstarted(teardown.outcome)
                                terminal.record(teardown)
                                if self._run_teardowns.get(request_id) is teardown:
                                    del self._run_teardowns[request_id]

                terminal_event_published = True
                if aborted:
                    logger.info(
                        "Send aborted via chat.abort: request_id=%s session=%s",
                        request_id, session_key,
                    )
                else:
                    logger.info("Send completed: request_id=%s session=%s", request_id, session_key)

            except asyncio.CancelledError:
                # Also cover cancellation during setup, before the SDK loop exists.
                await _publish_early_cancel()
                raise
            except Exception as e:
                logger.exception("Send failed: request_id=%s", request_id)
                error_text, error_raw = classify_terminal_error(
                    e,
                    direct_anthropic=claude_subscription_auth,
                    proxy_provider=proxy_provider,
                    proxy_tool_error=getattr(self, "_proxy_tool_errors", {}).get(request_id),
                    subscription_provider=(
                        claude_accounts.provider_for_access_path(attempt_access_path) or "claude"
                    ),
                )
                seq += 1
                self._publish_event(
                    request_id, session_key, seq,
                    kind=AgentEventKind.ERROR,
                    text=error_text,
                    token_usage=(
                        live_usage.with_totals(interrupted_usage)
                        if live_usage is not None else interrupted_usage
                    ),
                    extra_raw=error_raw,
                )
                terminal_event_published = True
            finally:
                self._clear_proxy_sampling_cancel(request_id)
                self._proxy_request_sessions.pop(request_id, None)
                getattr(self, "_proxy_tool_errors", {}).pop(request_id, None)
                getattr(self, "_proxy_reported_costs", {}).pop(request_id, None)
                getattr(self, "_proxy_egress_seq", {}).pop(request_id, None)
                self._turn_phase_trackers.pop(request_id, None)
                self._trigger_message_ids.pop(request_id, None)
                await self._end_changed_file_request(request_id)
                ack_context = getattr(req, "command_ack_context", None)
                if ack_context is not None:
                    # Transport disposition only. The outer terminal is still
                    # owed, and PG inbox acceptance has its separate authority.
                    await self._command_ack_owner.acknowledge(ack_context)
                else:
                    await async_redis.xack(COMMANDS_STREAM, "claude-code-bridge", msg_id)
