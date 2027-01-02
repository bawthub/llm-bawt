"""One CLI run of a turn: its options, its event stream and its teardown."""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

from claude_agent_sdk import StreamEvent
from claude_agent_sdk.types import (
    AssistantMessage,
    ClaudeAgentOptions,
    MirrorErrorMessage,
    ResultMessage,
    SystemMessage,
    TaskStartedMessage,
    UserMessage,
)

from agent_bridge.continuity import seed_receipt
from agent_bridge.events import AgentEventKind
from agent_bridge.maintenance import is_compact_command
from agent_bridge.private_home import claude_env
from agent_bridge.stage_clock import StageClock
from agent_bridge.tool_policy import effective_disallowed_tools

from . import workspace_sessions
from ._bridge_helpers import AgentSpawnIndex
from .active_run import STEER_INTERRUPTED_TOOL_RESULT, BackgroundWaitTimeout, ClaudeActiveRun
from .local_command import local_command_text
from .native_limits import TurnNativeLimits
from .response_tracker import ResponseTracker
from .run_teardown import RunTeardown
from .run_terminal import RunTerminalLatch
from .sdk_internals import cli_process
from .secondary_fallback import TranscriptMark
from .send_errors import result_message_error, retry_exhausted_text
from .send_stream import background_tasks_enabled
from .send_turn import SendTurn
from .send_usage import LiveUsagePublisher, apply_provider_reported_cost, turn_session_ledger
from .subagent_usage import SubagentUsage
from .turn_activity import TreeActivityProbe
from .turn_phase import stopped_commands_note
from .turn_prompt_cache import TurnPromptCache
from .turn_watchdog import TurnWatchdog, TurnWatchdogTimeout
from .worker_liveness import WorkerLiveness
from .workspace_turn import WorkspaceUnavailable

logger = logging.getLogger("claude_code_bridge.bridge")


class SendAttempt:
    """State that starts over when the turn is retried."""

    options: ClaudeAgentOptions

    def __init__(self, turn: SendTurn, content: str | list[dict]) -> None:
        self.turn = turn
        self.bridge = turn.bridge
        self.req = turn.req
        # TASK-3162: one browser key per CLI attempt, so a failed
        # attempt's cleanup never closes its retry's session.
        self._browser_key = f"{turn.request_id}-{uuid.uuid4().hex[:8]}"
        # An async generator is single-use, so every attempt needs a fresh
        # prompt + completion gate. _turn_done releases the prompt generator
        # (closing SDK input) only once the turn finishes — see
        # _make_prompt_input for why it must stay open until then.
        self._prompt_input, self._turn_done = self.bridge._make_prompt_input(content)
        self.stderr_lines: list[str] = []
        # TASK-2836: where the transcript ended before this attempt's prompt.
        self.mark: TranscriptMark | None = None
        self.session_id: str | None = turn.session.resume_id
        self.teardown: RunTeardown | None = None
        # Any model output or tool use; steering counts too, separately.
        self.progressed = False
        self.aborted = False
        self._done_emitted = False
        self._session_persisted = False
        self._maintenance = is_compact_command(turn.message)
        # Track the latest AssistantMessage.usage to surface "current context
        # fullness" to the UI. ResultMessage.usage is cumulative across all
        # internal API iterations in a turn, so cache_read_input_tokens can
        # exceed contextWindow on multi-tool-use turns and produce >100%
        # counters. The last AssistantMessage's usage reflects the actual final
        # API call's view of the context.
        self._assistant_usage: dict | None = None
        # What the run's own result reported, with its cost.
        self._result_usage: dict | None = None
        # Some providers / SDK paths terminate after an AssistantMessage
        # snapshot with text/tool_use content and NEVER emit a trailing
        # ResultMessage. Capture the latest assistant text snapshot so a clean
        # EOF can still publish a DONE (see _finish).
        self._snapshot_text = ""
        # /compact lifecycle. The SDK reports compaction via
        # SystemMessage(subtype="status") — never a compact_boundary on the
        # wire — so we watch the status payload to report the new resident
        # size, since the /compact ResultMessage.usage is all-zeros.
        self._compact_status: str | None = None  # None | "success" | "failed"
        self._compact_error: str | None = None
        # Track upstream API retries so the final DONE can carry the error when
        # all retries are exhausted and the turn ends empty. Live retry status
        # is the transient phase.
        self._api_retry_count = 0
        self._api_last_error: str | None = None
        self._workers = WorkerLiveness()  # TASK-1148 resumed-worker containment
        # Late-bound on purpose: resume_id is None after a fresh-session retry,
        # and then no earlier spawn can exist.
        self._spawns = AgentSpawnIndex(lambda: turn.session.resume_id)
        self._subagents = SubagentUsage(spawn_lookup=self._spawns)
        # TASK-2110: per-LLM-response identity + attributable usage.
        self._responses = ResponseTracker()
        self._client: Any = None
        self._run: ClaudeActiveRun | None = None
        self._clock: StageClock | None = None  # from the CLI's start
        self._access = ExitStack()  # the turn's passes: what it may call, while it runs

    @property
    def steering_attempted(self) -> bool:
        return self._run is not None and self._run.steering_attempted

    # -- setup ---------------------------------------------------------------

    async def prepare(self, *, force_refresh: bool) -> None:
        turn, req = self.turn, self.req
        sdk_env = await self._sdk_env(force_refresh=force_refresh)
        self.options = self._agent_options(sdk_env)
        route, session = turn.route, turn.session
        self._prompt_cache = TurnPromptCache.from_sdk_env(
            getattr(self.options, "env", {}), use_proxy=route.use_proxy,
            access_path=route.access_path,
            model=route.model, resumed=bool(session.resume_id),
        )
        if self._maintenance:
            self._prompt_cache.suppress_estimate()
        # One request-local publisher merges sparse message_delta frames and
        # de-duplicates AssistantMessage echoes.
        self._usage = turn.live_usage = LiveUsagePublisher(
            self.bridge, turn.request_id, turn.session_key, turn.actual_model, route.model,
            req.context_window,
            compact_threshold=req.compact_threshold,
            prompt_cache=self._prompt_cache,
            # Requests a failed attempt already made still count toward the
            # turn's totals after an auth/session retry. A move to the fallback
            # route starts the list again: ``route_switch`` holds the earlier ones.
            request_usages=turn.live_usage.request_usages if turn.live_usage is not None else [],
            route_switch=turn.route_switch,
            # A proxy turn's CLI guesses the window; the catalog knows it.
            limits=None if route.use_proxy else TurnNativeLimits(
                self.bridge._native_limits, route.model, req.compact_threshold,
            ),
        )
        turn.phase.set_context_source(lambda: self._usage.resident_tokens)
        # Once per attempt the transcript gives the pre-turn session cost
        # (TASK-1054: ResultMessage totals are session-wide) and whether a
        # model turn ran yet: bare /new seeds in its own request, so its first
        # executed turn arrives as a resume.
        ledger = await asyncio.to_thread(turn_session_ledger, session.resume_id)
        self._cost_baseline_usd = ledger.cost_baseline_usd
        session.session_start = session.session_start or ledger.first_turn_start
        # The workspace has every session it ran, except one we just seeded and
        # the main chat's, which belongs to another user there.
        needs_copy = req.workspace_key and session.resume_id and (session.forking or not ledger.billed)
        await self._open_access(
            req.workspace_key, workspace_sessions.find(session.resume_id) if needs_copy else None)

    async def _open_access(self, workspace_key: str | None, copy: Path | None) -> None:
        """Last in :meth:`prepare`: from here the turn has its passes, which :meth:`close` ends."""
        workspace = self.bridge.workspace if workspace_key else None
        if workspace_key:
            if workspace is None:
                raise WorkspaceUnavailable
            await workspace.ready()
        with ExitStack() as access:
            req = self.req
            self._local_answer_only = (req.local_answer_only and req.computer_locked and not req.attachments
                                       and self.turn.route.model.startswith("local/"))
            options = access.enter_context(self.bridge.proxy.turn_pass(
                self.options, local_answer_only=self._local_answer_only,
            ))
            if workspace:
                options = access.enter_context(workspace.turn(options, workspace_key, copy))
            self.options, self._access = options, access.pop_all()

    async def _sdk_env(self, *, force_refresh: bool) -> dict:
        turn, req = self.turn, self.req
        # Off the loop: the credential read may wait out an app restart
        # (broker_http), and other turns must keep running.
        sdk_env = await asyncio.to_thread(
            self.bridge._build_sdk_env,
            # TASK-270: a model name carrying a known provider prefix (e.g.
            # "openai_chatgpt/gpt-5.4") goes through the in-process
            # Anthropic-compat proxy; otherwise the CLI calls Anthropic.
            use_proxy=turn.route.use_proxy,
            model=turn.route.model,
            subagent_model=req.subagent_model,
            context_window=req.context_window,
            compact_threshold=req.compact_threshold,
            responses_transport=req.responses_transport,
            openrouter_provider=req.openrouter_provider,
            local_base_url=req.local_base_url,
            strict_tools=req.responses_strict_tools,
            apply_patch=req.responses_apply_patch,
            force_refresh=force_refresh,
            bot_id=req.bot_slug,
            session_key=turn.session_key,
            thread_session_id=req.thread_session_id,
            request_id=turn.request_id,
            skill_selection=req.skill_selection,
            injected_skills=req.injected_skills,
            room_freeze=req.room_freeze,
            native_route=turn.route.native_route,
            access_path=turn.route.access_path,
            prompt_cache_ttl=req.prompt_cache_ttl,
        )
        # TASK-3002: a private session's harness writes only into its
        # per-session temporary home; any turn for this bot ends the bot's
        # other private homes.
        sdk_env.update(await asyncio.to_thread(claude_env, req.bot_slug, req.private_session))
        if req.mcp_tool_timeout_ms:
            # TASK-618: DB-backed app policy, delivered per turn so
            # runtime-setting edits require no bridge recreation.
            sdk_env["MCP_TOOL_TIMEOUT"] = str(req.mcp_tool_timeout_ms)
        return sdk_env

    def _agent_options(self, sdk_env: dict) -> ClaudeAgentOptions:
        turn, req, bridge = self.turn, self.req, self.bridge
        settings_path = Path.home() / ".claude" / "settings.json"
        # One-time copy of `seq` in a mutable list, shared by the can_use_tool
        # and hook closures. It is never synced back to the turn, so their
        # events can reuse sequence numbers of the main stream (event_id stays
        # unique).
        seq_holder = [turn.seq]
        ids = {"request_id": turn.request_id, "session_key": turn.session_key}
        # TASK-288 observability: log the system_prompt value AS SENT to the
        # SDK, paired with resume state. The earlier "Handling send" log prints
        # the pre-gate request value and cannot prove whether persona actually
        # reached the agent on a resumed turn.
        logger.info(
            "SDK call: resume=%s system_prompt_sent=%s",
            bool(turn.session.resume_id),
            f"{len(turn.system_prompt)} chars" if turn.system_prompt else "none",
        )
        return bridge._build_agent_options(
            model=turn.route.model,
            system_prompt=turn.system_prompt,
            # TASK-593: the app resolves the DB-managed base list on each
            # dispatch. Normalize again at this trust boundary and preserve the
            # proxy transport rule: Anthropic server-side WebSearch / WebFetch
            # cannot execute through non-Anthropic upstreams.
            disallowed_tools=effective_disallowed_tools(
                req.disallowed_tools, use_proxy=turn.route.use_proxy,
            ),
            resume_id=turn.session.resume_id,
            fork_session=turn.session.forking,
            sdk_env=sdk_env,
            # The file's hooks are programs in this container.
            settings_path=str(settings_path) if settings_path.exists() and not req.workspace_key else None,
            bot_effort=req.effort,
            bot_max_turns=req.max_turns,
            can_use_tool_cb=bridge._make_can_use_tool(
                **ids, seq_holder=seq_holder,
                question_answer_wait_seconds=req.question_answer_wait_seconds,
            ),
            # TASK-292: the approval gate lives in a PreToolUse hook, NOT
            # can_use_tool. Under permission_mode="bypassPermissions" (our
            # standing config) the SDK auto-approves regular tools and never
            # calls can_use_tool for them. PreToolUse hooks are a separate
            # control plane that fires regardless of permission_mode (verified
            # live: hook fires + "deny" blocks under bypass). Shares seq_holder
            # with can_use_tool — turns are sequential, so no concurrent
            # mutation.
            pre_tool_use_cb=bridge._make_pre_tool_use_hook(
                **ids, seq_holder=seq_holder,
                task_turn_capability=req.task_turn_capability,
                remote_mcp=req.remote_mcp,
                cli_env=sdk_env,
                computer_locked=req.computer_locked,
                key_steps=turn.key_steps,
            ),
            post_tool_use_cb=bridge._make_post_tool_use_hook(
                session_key=turn.session_key,
                worker_liveness=self._workers,
                remote_mcp=req.remote_mcp,
                screenshot_artifacts_by_tool_use_id=turn.screenshot_artifacts,
                private_session=req.private_session,
            ),
            stderr=self._log_stderr,
            task_turn_capability=req.task_turn_capability,
            skill_selection=req.skill_selection,
            remote_mcp=req.remote_mcp,
            run_id=self._browser_key,
            computer_locked=req.computer_locked,
        )

    def _log_stderr(self, line: str) -> None:
        line = line.rstrip()
        self.stderr_lines.append(line)
        logger.warning("CLI stderr: %s", line)

    def _activity(self, client: Any) -> TreeActivityProbe:
        if (key := self.turn.req.workspace_key) and self.bridge.workspace:
            return self.bridge.workspace.activity(key)
        return TreeActivityProbe(lambda: getattr(cli_process(client), "pid", None))

    # -- run -----------------------------------------------------------------

    async def run(self, client: Any) -> None:
        """Send the prompt and publish the CLI's messages until the turn ends."""
        turn = self.turn
        await self._connect(client)
        messages = self._run.messages()
        turn.phase.on_turn_start()
        self._responses.on_turn_start()  # TASK-2114 wait boundary
        self._watchdog = TurnWatchdog(
            turn.route.idle_timeout(self.bridge._request_timeout),
            on_health=self._on_turn_health,
            resolve_parent=self._subagents.host_parent,
            liveness=self._workers,
            stop_task=getattr(client, "stop_task", None),
            background_wait=self._run.background_wait_remaining,
            activity=self._activity(client),
        )
        self._register()
        # Cooperative abort check — runs before every SDK `__anext__`, so an
        # abort signalled by chat.abort is observed even if the previous
        # `await` was already past the cancel injection point.
        while not turn.cancelled:
            try:
                msg = await self._watchdog.receive_next(
                    messages, request_id=turn.request_id, session_key=turn.session_key,
                )
            except StopAsyncIteration:
                break
            except (TurnWatchdogTimeout, BackgroundWaitTimeout) as error:
                msg = self._answer_after_wait(error)
                if msg is None:
                    raise
            if await self._on_message(msg):
                break
        else:
            logger.info(
                "chat.abort signalled, halting SDK iteration: session=%s request=%s",
                turn.session_key, turn.request_id,
            )
        self._finish()

    def _answer_after_wait(self, error: Exception) -> ResultMessage | None:
        """The finished answer a background command was holding back, once the
        wait for that command ran out; None when the model itself is overdue."""
        ended = self._run.end_idle_background_wait()
        if ended is None:
            return None
        msg, running = ended
        turn = self.turn
        logger.warning(
            "Background wait over, ending the turn with its answer: request_id=%s session=%s running=%d (%s)",
            turn.request_id, turn.session_key, len(running), error,
        )
        if running and result_message_error(msg) is None:
            # A turn with no streamed text would lose its answer to the note.
            answer = "" if turn.text_parts else self._snapshot_text or str(msg.result or "")
            text = f"{answer}\n\n{stopped_commands_note(running)}"
            turn.text_parts.append(text)
            turn.publish(AgentEventKind.ASSISTANT_DELTA, text=text)
        return msg

    async def _connect(self, client: Any) -> None:
        turn = self.turn
        self._client = client
        self.teardown = RunTeardown(client)
        self.bridge._run_teardowns[turn.request_id] = self.teardown
        self._clock = StageClock()
        await client.connect(self._prompt_input)
        self._clock.mark("connected")
        self._run = ClaudeActiveRun(
            client=client,
            request_id=turn.request_id,
            maintenance=self._maintenance,
            local_answer_only=self._local_answer_only,
            teardown=self.teardown,
            background_tasks=background_tasks_enabled(),
            # TASK-1300: every origin, with the proof the app needs to
            # re-queue or fence a bot delivery.
            on_command_lifecycle=self._on_command_lifecycle,
            on_background_wait=turn.phase.on_background_wait,
        )

    def _register(self) -> None:
        """Let chat.steer reach this run.

        chat.abort only cancels the send task; both paths end the client
        through the one RunTeardown (TASK-1232 P4/S1).
        """
        session_key = self.turn.session_key
        if session_key:
            self.bridge._session_queue.set_active_client(session_key, self._run)

    def _on_command_lifecycle(self, payload: dict) -> None:
        self.turn.publish(AgentEventKind.STEER_LIFECYCLE, extra_raw=payload)

    def _on_turn_health(self, health: dict) -> None:
        self.turn.phase.on_health(health)
        self.turn.publish(AgentEventKind.SYSTEM_NOTE, extra_raw={"turn_health": health})

    # -- messages ------------------------------------------------------------

    async def _on_message(self, msg: Any) -> bool:
        """Publish one SDK message; True ends the run."""
        turn = self.turn
        turn.phase.on_sdk_message()
        # TASK-3539: a local slash command (/recap) prints its answer instead
        # of streaming one.
        local_stdout = local_command_text(msg)
        if local_stdout and not getattr(msg, "parent_tool_use_id", None):
            turn.text_parts.append(("\n\n" if turn.text_parts else "") + local_stdout)

        if isinstance(msg, StreamEvent):
            self._on_stream_event(msg)
            return False
        if isinstance(msg, SystemMessage):
            await self._on_system(msg)
            return False
        content = getattr(msg, "content", [])
        blocks = content if isinstance(content, list) else None
        logger.debug(
            "SDK msg: %s blocks=%d content_types=%s",
            type(msg).__name__, len(blocks or ()),
            "n/a" if blocks is None
            else [getattr(b, "type", type(b).__name__) for b in blocks],
        )
        if isinstance(msg, AssistantMessage):
            self._on_assistant(msg)
        elif isinstance(msg, UserMessage):
            await self._on_tool_results(msg)
        elif isinstance(msg, ResultMessage):
            return await self._on_result(msg)
        return False

    async def _on_system(self, msg: SystemMessage) -> None:
        turn, session = self.turn, self.turn.session
        # The SDK's SessionStore.append failed, so a frame of this turn is
        # missing from the on-disk transcript, which can later wedge
        # resume/replay. Operational, not user-facing — no chat bubble.
        if isinstance(msg, MirrorErrorMessage):
            logger.warning(
                "SDK session-mirror append failed: key=%s error=%s session=%s",
                getattr(msg, "key", None), getattr(msg, "error", None), turn.session_key,
            )
        data = getattr(msg, "data", {}) or {}
        if not self._session_persisted:
            await self._on_first_system(data)
        # Track the session_id for this turn regardless of resume state — used
        # to read the compaction result back from the transcript.
        if data.get("session_id"):
            self.session_id = data["session_id"]
            if msg.subtype == "init":
                self._prompt_cache.bind_session(self.session_id)
            if session.replaced_by(self.session_id):
                session.session_start = "clean"
        self._on_compaction(data)
        # API retry lifecycle. The SDK CLI retries on upstream errors (429,
        # 500, 529, etc.). The retry is a transient "retrying" phase.
        if data.get("subtype") == "api_retry":
            self._api_retry_count, self._api_last_error = self.bridge._on_api_retry_status(
                data, session_key=turn.session_key, phase_tracker=turn.phase,
            )
        if isinstance(msg, TaskStartedMessage):
            await self._spawns.prepare()
        turn.seq = self.bridge._emit_subagent_task_events(
            msg, request_id=turn.request_id, session_key=turn.session_key,
            seq=turn.seq, usage_ledger=self._subagents, liveness=self._workers,
        )

    async def _on_first_system(self, data: dict) -> None:
        """The init: the model that really runs, and the thread's new session."""
        turn, session = self.turn, self.turn.session
        if data.get("model"):
            turn.actual_model = data["model"]
            self._usage.actual_model = turn.actual_model
            turn.phase.model = turn.actual_model
            logger.info("Actual model: %s", turn.actual_model)
        if self._usage.limits is not None:
            self._usage.limits.start_read(partial(
                self.bridge._read_native_context_usage, self._client,
            ))
        if not session.resume_id or session.seed_unpersisted or session.forking:
            sid = data.get("session_id")
            if sid and self.req.thread_session_id:
                await self.bridge._set_thread_session(
                    self.req.thread_session_id,
                    self.req.bot_slug or turn.session_key,
                    sid, turn.route.model, place=self.req.place,
                )
            session.seed_unpersisted = False
        self._session_persisted = True

    def _on_compaction(self, data: dict) -> None:
        """A /compact turn emits status="compacting", then a payload carrying
        compact_result and, on failure, compact_error. The start is a transient
        phase (never response text); the outcome is kept for the result."""
        self.turn.phase.on_system_status(data)
        result = data.get("compact_result")
        if data.get("status") == "compacting" or result in ("success", "failed"):
            self._prompt_cache.suppress_estimate()
        if result == "success":
            self._compact_status = "success"
            self._usage.on_compacted()
        elif result == "failed":
            self._compact_status = "failed"
            self._compact_error = data.get("compact_error") or "unknown error"

    def _on_stream_event(self, msg: StreamEvent) -> None:
        turn, bridge = self.turn, self.bridge
        event, worker = msg.event, msg.parent_tool_use_id
        if not worker:
            self._note_first_words(event)
        self._prompt_cache.observe_start(event, session_id=msg.session_id, parent=worker)
        turn.phase.on_stream_event(event, worker=worker)
        self._usage.observe_stream_event(event, worker)
        ids = {"request_id": turn.request_id, "session_key": turn.session_key}
        if worker:
            turn.seq = bridge._publish_subagent_live_usage(
                msg, **ids, seq=turn.seq, usage_ledger=self._subagents,
            )
        turn.seq = bridge._publish_llm_response(
            self._responses.on_stream_event(event, source=worker, seq=turn.seq + 1),
            **ids, seq=turn.seq,
        )
        if worker:
            # TASK-2272: a worker's stream is accounted in its own ledger
            # above; it must not feed the parent's answer text, reasoning or
            # resident usage.
            return
        if event.get("type") == "message_delta":
            turn.seq = self._usage.publish(
                turn.seq,
                assistant_usage=self._assistant_usage,
                stream_usage=event.get("usage"),
            )
        turn.seq, side_effect = turn.stream_blocks.on_event(event, turn.seq)
        self.progressed |= side_effect

    def _note_first_words(self, event: dict) -> None:
        """Log when the first reply started, thought and spoke (TASK-4342)."""
        if self._clock is None:
            return
        kind = event.get("type")
        block = (event.get("content_block") or {}).get("type") if kind == "content_block_start" else None
        if kind == "message_start":
            self._clock.mark("model_answered")
        elif block in ("thinking", "tool_use"):
            self._clock.mark(block)
        elif block == "text":
            self._clock.mark("text")
            logger.info("First words, ms from CLI start: %s", self._clock)
            self._clock = None

    def _on_assistant(self, msg: AssistantMessage) -> None:
        turn, bridge = self.turn, self.bridge
        ids = {"request_id": turn.request_id, "session_key": turn.session_key}
        turn.seq = bridge._publish_subagent_live_usage(
            msg, **ids, seq=turn.seq, usage_ledger=self._subagents,
        )
        turn.seq = bridge._observe_llm_response(
            msg, **ids, seq=turn.seq,
            response_tracker=self._responses, usage_ledger=self._subagents,
        )
        before = (turn.seq, self._snapshot_text)
        turn.seq, self._assistant_usage, self._snapshot_text = bridge._on_assistant_message(
            msg, **ids, seq=turn.seq,
            tool_names_by_id=turn.tool_names,
            tool_arguments_by_id=turn.tool_arguments,
            latest_assistant_usage=self._assistant_usage,
            assistant_snapshot_text=self._snapshot_text,
            usage_ledger=self._subagents,
            response_tracker=self._responses,
        )
        if (turn.seq, self._snapshot_text) != before:
            self.progressed = True
        turn.seq = self._usage.publish(turn.seq, assistant_usage=self._assistant_usage)

    async def _on_tool_results(self, msg: UserMessage) -> None:
        turn = self.turn
        self._responses.on_user_message(msg)  # TASK-2114
        turn.seq = await self.bridge._on_user_message_tool_results(
            msg,
            request_id=turn.request_id,
            session_key=turn.session_key,
            seq=turn.seq,
            tool_names_by_id=turn.tool_names,
            tool_arguments_by_id=turn.tool_arguments,
            turn_screenshot_assets=turn.screenshot_assets,
            screenshot_artifacts_by_tool_use_id=turn.screenshot_artifacts,
            usage_ledger=self._subagents,
            liveness=self._workers,
            private_session=self.req.private_session,
            task_turn_capability=self.req.task_turn_capability,
        )
        # The watchdog observed this message before returning it, so
        # active_tools is current.
        turn.phase.on_tool_results(
            len(self._watchdog.active_tools), worker=msg.parent_tool_use_id,
        )

    # -- the end of the run --------------------------------------------------

    def _usage_inputs(self) -> dict:
        return {
            "actual_model": self.turn.actual_model,
            "model": self.turn.route.model,
            "bot_context_window": self.req.context_window,
            "compact_threshold": self.req.compact_threshold,
            "latest_assistant_usage": self._assistant_usage,
            "latest_stream_usage": self._usage.stream_usage,
        }

    def interrupted_usage(self) -> dict | None:
        """What the run used so far, when no result reports it."""
        return self.bridge._compute_interrupted_usage(**self._usage_inputs())

    def used_so_far(self) -> tuple[dict | None, dict | None]:
        """This refused run's request totals and cost, handed over once: the
        provider's cost counter then starts again for the next run."""
        reported = self.bridge.proxy.reported_costs.pop(self.turn.request_id, None)
        cost = self._result_usage if reported is None else {
            "total_cost_usd": reported, "cost_source": "provider_reported",
        }
        return self._usage.request_totals(), cost

    async def _on_result(self, msg: ResultMessage) -> bool:
        turn, session, usage = self.turn, self.turn.session, self._usage
        result_usage, _, _ = self.bridge._compute_result_usage(
            msg, **self._usage_inputs(), cost_baseline_usd=self._cost_baseline_usd,
        )
        turn.interrupted_usage = self._result_usage = apply_provider_reported_cost(
            self.bridge.proxy, turn.request_id, result_usage,
        )
        if turn.cancelled:
            return True
        if self._run.consume_replaced_result(msg):
            self._on_steer_boundary()
            return False
        terminal_error = result_message_error(msg, fallback=self._api_last_error)
        if terminal_error is not None:
            raise terminal_error

        result_session_id = getattr(msg, "session_id", None)
        if result_session_id:
            self.session_id = result_session_id
            self._prompt_cache.bind_session(self.session_id)
            if session.replaced_by(self.session_id):
                session.session_start = "clean"
        final_usage: list[dict | None] = [None]
        ids = {"request_id": turn.request_id, "session_key": turn.session_key}
        turn.seq = await self.bridge._finalize_result_message(
            msg, **ids, **self._usage_inputs(),
            seq=turn.seq,
            text_parts=turn.text_parts,
            assistant_snapshot_text=self._snapshot_text,
            api_retry_count=self._api_retry_count,
            api_last_error=self._api_last_error,
            cost_baseline_usd=self._cost_baseline_usd,
            capture_usage=lambda captured: final_usage.__setitem__(0, captured),
            request_record=usage.request_record(),
            prompt_cache=self._prompt_cache.snapshot(),
            estimate_reasoning=usage.reasoning_tokens,
            limits=usage.limits,
            compact_status=self._compact_status,
            compact_error_msg=self._compact_error,
            continued_after_compaction=usage.continued_after_compaction,
            turn_session_id=self.session_id,
            turn_screenshot_assets=turn.screenshot_assets,
            reset_ack=self._reset_ack(),
        )
        self._done_emitted = True
        turn.terminal_published = True
        # Keep the SDK input alive for the bounded control read; closing it
        # early closes the CLI's control channel. close() releases it before
        # teardown, even on timeout or post-DONE cancellation.
        turn.seq = await self.bridge._publish_post_done_context(
            self._client, **ids, seq=turn.seq,
            model=turn.actual_model, final_usage=final_usage[0],
            use_proxy=turn.route.use_proxy,
            session_start=session.session_start if self.session_id else None,
            session_id=self.session_id,
            thinking_by_message=usage.thinking_by_message(),
            limits=usage.limits,
            continued_after_compaction=usage.continued_after_compaction,
        )
        return True

    def _on_steer_boundary(self) -> None:
        """The interrupted query ended and its replacement comes next.

        Tools still open at the interrupt boundary will never receive SDK
        tool_result blocks. Close their UI cards honestly before the
        replacement query starts emitting events.
        """
        turn = self.turn
        self._responses.on_query_replaced()
        for tool_use_id, tool_name in list(turn.tool_names.items()):
            turn.publish(
                AgentEventKind.TOOL_END,
                tool_name=tool_name,
                tool_arguments=turn.tool_arguments.get(tool_use_id, {}),
                tool_use_id=tool_use_id,
                tool_result=STEER_INTERRUPTED_TOOL_RESULT,
                tool_error=True,
            )
        turn.tool_names.clear()
        turn.tool_arguments.clear()
        turn.interrupted_usage = None
        logger.info(
            "Drained steer interrupt boundary: request_id=%s session=%s",
            turn.request_id, turn.session_key,
        )

    def _reset_ack(self) -> dict | None:
        req = self.req
        if not (req.bridge_reset_action == "reset_follow_up"
                and req.thread_session_id and self.session_id):
            return None
        return {"thread_session_id": req.thread_session_id,
                "provider_session_id": self.session_id,
                "clean_start": False,
                **seed_receipt(req.inject_messages)}

    def _finish(self) -> None:
        """The stream ended: publish the turn's DONE unless the result did."""
        turn = self.turn
        if turn.cancelled:
            # EOF during disconnect is cancellation, not success.
            self.publish_aborted()
            return
        if not self._done_emitted:
            # Some providers end at an AssistantMessage snapshot; clean EOF
            # still needs a terminal event for persistence.
            text = "".join(turn.text_parts)
            if self._snapshot_text.startswith(text):
                text = self._snapshot_text
            # Surface retry errors when the turn ends empty
            if not text and self._api_retry_count > 0:
                text = retry_exhausted_text(self._api_retry_count, self._api_last_error)
            # Always publish — even if the text is empty. An empty
            # ASSISTANT_DONE is far better than no DONE at all, which causes
            # timeout + vanishing bubble.
            # TASK-2286: a successful EOF turn still binds its reset.
            self._publish_done(text, reset_ack=self._reset_ack())
            logger.info(
                "EOF fallback ASSISTANT_DONE: chars=%d request_id=%s session=%s",
                len(text), turn.request_id, turn.session_key,
            )
        turn.terminal_published = True

    def publish_aborted(self) -> None:
        """End the turn with what it has: it was stopped."""
        self.aborted = True
        text = "".join(self.turn.text_parts)
        if self._snapshot_text.startswith(text):
            text = self._snapshot_text
        self._publish_done(text)
        self.turn.terminal_published = True

    def _publish_done(self, text: str, *, reset_ack: dict | None = None) -> None:
        if self._done_emitted:
            return
        turn = self.turn
        turn.interrupted_usage = turn.interrupted_usage or self.interrupted_usage()
        extra_raw = {"new_session_ack": reset_ack} if reset_ack else None
        turn.publish(
            AgentEventKind.ASSISTANT_DONE,
            text=text, model=turn.actual_model,
            token_usage=self._usage.with_totals(turn.interrupted_usage),
            attachments=turn.screenshot_assets or None,
            extra_raw=turn.cancelled_raw() if self.aborted else extra_raw,
        )
        self._done_emitted = True

    async def close(self, terminal: RunTerminalLatch) -> None:
        """Release the CLI's input, deregister the run and tear the client down."""
        with self._access:
            await self._close(terminal)

    async def _close(self, terminal: RunTerminalLatch) -> None:
        turn, bridge = self.turn, self.bridge
        # Always release SDK input and pending steer waiters, including
        # EOF/abort/error paths (TASK-269).
        self._turn_done.set()
        if self._usage.limits is not None:
            self._usage.limits.stop_read()
        if self._run is not None:
            self._run.mark_completed()
        # Pop only if the registry still points at our client; a successor may
        # already own the slot.
        queue = bridge._session_queue
        if (turn.session_key and self._run is not None
                and queue.get_active_client(turn.session_key) is self._run):
            queue.pop_active_client(turn.session_key)
        if self.teardown is None:
            return
        # TASK-1232 P4: the one bounded teardown, inside the session lock; a
        # repeated cancel waits for it (PE1).
        try:
            await self.teardown.run_owned()
        finally:
            # TASK-3162: the CLI is gone; close its browser tabs in an owned
            # task so cancellation can't skip it.
            from .proxy import browser_sessions
            browser_sessions.schedule_close(self._browser_key)
            if self._run is not None:
                # TASK-1300: a held steer the run never settled is published
                # uncertain, before the run's ``done``.
                self._run.release_unstarted(self.teardown.outcome)
            terminal.record(self.teardown)
            if bridge._run_teardowns.get(turn.request_id) is self.teardown:
                del bridge._run_teardowns[turn.request_id]


__all__ = ["SendAttempt"]
