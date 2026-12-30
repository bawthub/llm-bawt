"""SDK query setup + tool-loop message handlers for the Claude send path
(TASK-623).

Extracted from ``ClaudeSendMixin._handle_send``. These are verbatim moves of
cohesive sub-blocks of the message loop:

* ``_build_sdk_env`` — proxy-vs-direct environment for the SDK subprocess.
* ``_emit_subagent_task_events`` — the sub-agent (Task*) lifecycle branch.
* ``_on_assistant_message`` — AssistantMessage tool_use / snapshot handling.
* ``_on_user_message_tool_results`` — UserMessage tool_result (TOOL_END) handling.

Each threads the mutable ``seq`` counter in and out so ordering is byte-identical
to the pre-split loop; dicts / lists (``tool_names_by_id``,
``turn_screenshot_assets``) are mutated in place exactly as before. Composed onto
``ClaudeSendMixin`` so ``self._publish_event`` etc. resolve on the assembled
instance.
"""

from __future__ import annotations

import copy

import asyncio
import logging
import os
import time
import warnings
from collections.abc import AsyncIterable

from agent_bridge.computer_lock import CLAUDE_TOOLS, claude_mcp_servers
from agent_bridge.events import AgentEventKind
from agent_bridge.mcp_call_context import LOCAL_MODEL_HEADER, MCP_TASK_TURN_CONTEXT_ENV
from claude_agent_sdk import ClaudeAgentOptions, StreamEvent
from claude_agent_sdk.types import (
    HookMatcher,
    TaskNotificationMessage,
    TaskProgressMessage,
    TaskStartedMessage,
    TaskUpdatedMessage,
    ToolResultBlock,
    ToolUseBlock,
)

from claude_code_bridge.tool_events import normalize_tool_result

from .background_tasks import LEVEL_SUBTYPE
from .context_env import compact_window_env, prompt_cache_ttl_env, proxy_context_window_env
from .native_auth import LegacyNativeRoute, NativeAuthRoute
from .proxy.request_context import (
    ProxyRequestContext,
    custom_header_env,
    durable_conversation_identity,
)
from .send_errors import is_auth_failure_text
from .skill_context import skill_context_tokens
from .response_tracker import ResponseRecord, ResponseTracker
from .subagent_usage import SubagentUsage
from .turn_phase import TurnPhaseTracker
from .worker_liveness import WorkerLiveness

logger = logging.getLogger("claude_code_bridge.bridge")

# The SDK repeats this advisory on every turn; it is configuration, not an
# event, so show it once per process (TASK-2225).
warnings.filterwarnings("once", message=r"can_use_tool will not be invoked")


class _BoundedStarts(dict):
    """tool_use_id -> monotonic start, for tool_end ms; bounded so a call
    that never ends can't grow it without limit."""

    def __setitem__(self, key, value):
        if len(self) >= 4096:
            self.pop(next(iter(self)))
        super().__setitem__(key, value)


_TOOL_STARTED_AT: dict[str, float] = _BoundedStarts()


class ClaudeStreamMixin:
    """SDK env construction + per-message tool-loop handlers."""

    @staticmethod
    def _make_prompt_input(user_content) -> tuple[AsyncIterable, asyncio.Event]:
        """Create one streaming SDK prompt and its completion gate.

        The input generator must remain open until the response loop finishes so
        the SDK's bidirectional tool-permission channel stays available.
        """
        turn_done = asyncio.Event()

        async def _prompt():
            yield {
                "type": "user",
                "message": {"role": "user", "content": user_content},
                "parent_tool_use_id": None,
                "session_id": "default",
            }
            await turn_done.wait()

        return _prompt(), turn_done

    def _on_api_retry_status(
        self,
        data: dict,
        *,
        session_key: str,
        phase_tracker: TurnPhaseTracker | None,
    ) -> tuple[int, str]:
        """Record one SDK API retry; return ``(attempt, last_error)``.

        TASK-1074: the retry is shown as a transient ``retrying`` phase, never
        as text in the assistant reply (that leaked into persisted history).
        """
        attempt = data.get("attempt", 0)
        max_retries = data.get("max_retries", 10)
        err_status = data.get("error_status", "?")
        err_text = data.get("error", "unknown")
        last_error = f"HTTP {err_status}: {err_text}"
        logger.warning(
            "API retry %d/%d: status=%s error=%s session=%s",
            attempt, max_retries, err_status, err_text, session_key,
        )
        status_int = err_status if isinstance(err_status, int) else None
        # A direct credential 401 gets one silent force-fetch/retry; showing a
        # retry before that self-heal succeeds is a false alarm. Generic
        # 429/5xx retries remain visible.
        is_auth_retry = is_auth_failure_text(str(err_text), status=status_int)
        if phase_tracker is not None and not is_auth_retry:
            phase_tracker.on_api_retry(
                attempt=attempt, max_attempts=max_retries, error_status=err_status,
            )
        return attempt, last_error

    def _uses_claude_oauth_gateway(self) -> bool:
        """Keep standalone env/file credentials on the legacy direct path."""
        return bool(self.proxy.base_url and os.environ.get("LLM_BAWT_API_URL"))

    def _oauth_gateway_base_url(self, route: NativeAuthRoute) -> str | None:
        """The gateway URL when this bridge runs one and ``route`` may use it."""
        if route.oauth_gateway_eligible and self._uses_claude_oauth_gateway():
            # TASK-3033: a later Claude account has its own gateway path.
            return f"{self.proxy.base_url}/claude-oauth{getattr(route, 'gateway_suffix', '')}"
        return None

    def _build_sdk_env(
        self,
        *,
        use_proxy: bool,
        model: str,
        subagent_model: str | None,
        force_refresh: bool,
        bot_id: str,
        session_key: str,
        thread_session_id: str | None,
        request_id: str,
        context_window: int | None = None,
        compact_threshold: int | None = None,
        responses_transport: str | None = None,
        openrouter_provider: dict | None = None,
        local_base_url: str | None = None,
        strict_tools: bool = False,
        apply_patch: str | None = None,
        native_route: NativeAuthRoute | None = None,
        skill_selection: str | None = None,
        prompt_cache_ttl: str | None = None,
        injected_skills: str | None = None,
        room_freeze: str | None = None,
        access_path: str | None = None,
    ) -> dict:
        """Build the environment dict handed to ``ClaudeAgentOptions(env=...)``.

        ``native_route`` is the turn's resolved endpoint route; None on a
        native turn means a legacy command with no ``access_path``.
        """
        # TASK-2683: vendor telemetry and error reporting off unless the
        # operator opted back in (see agent_bridge.harness_telemetry).
        from agent_bridge.harness_telemetry import claude_telemetry_env

        from llm_bawt import secret_files

        # The SDK overlays this on the bridge's own environment, so a bot's
        # `env` would print the bridge's secrets into stored tool output. The
        # credential route below sets the one its turn uses.
        sdk_env = {**dict.fromkeys(secret_files.NAMES, ""), **claude_telemetry_env()}
        # TASK-3964: under bypassPermissions the CLI otherwise tells the model
        # to read and edit files through Bash, whose edits the changes panel
        # can't see. 0 drops that note and restores the Bash tool's own "use
        # the dedicated tools" line. The variable is undocumented; unset, a
        # vendor rollout decides. Verified on 2.1.357 by diffing requests.
        sdk_env["CLAUDE_CODE_THRIFTY_SONIC"] = "0"
        # TASK-4044: the CLI otherwise asks the model to name each new session.
        # The app titles its own chats and nothing reads that name, and on a
        # local server the extra request runs before the reply. Verified on
        # 2.1.357 by recording requests.
        sdk_env["CLAUDE_CODE_DISABLE_TERMINAL_TITLE"] = "1"
        # Force Task/Agent subagents to run SYNCHRONOUSLY. CLI 2.1.x
        # backgrounds agents by default: the tool returns immediately,
        # the model ends its turn ("agents launched, standing by"),
        # and the CLI re-invokes the model via task-notification when
        # they finish — emitting a SECOND ResultMessage. This bridge
        # is one-send-one-turn: it finalizes on the FIRST ResultMessage
        # and disconnect()s the client, which kills the subprocess and
        # orphans every still-running subagent, so their results are
        # lost and the user sees a dead-end turn. With this flag the
        # CLI awaits agent completion in-turn (verified live on
        # 2.1.191: flag on → tool_result carries the agent's answer,
        # single ResultMessage; flag off → "running in background"
        # stub + task-notification + second ResultMessage).
        # TASK-595: by default subagents may run in the background;
        # ``ClaudeActiveRun`` then holds the first result and finishes on the
        # task-notification turn. ``LLM_BAWT_CLAUDE_BACKGROUND_TASKS=0`` turns
        # that off and restores the synchronous behavior above.
        if not background_tasks_enabled():
            sdk_env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = "1"
        # TASK-1691: the skills this turn's system prompt already carries, for
        # the harness hooks (``skill_hooks``) to count as loaded.
        from .skill_hooks import injected_skills_env

        sdk_env.update(injected_skills_env(injected_skills))
        # TASK-1692: the user is in the room; the git hook blocks commit/push.
        from agent_bridge.bridge_prompts import hook_prompts_env

        from .skill_hooks import HOOK_PROMPT_KEYS, room_freeze_env

        sdk_env.update(room_freeze_env(room_freeze))
        # The hooks run in their own processes, so saved edits of their texts
        # travel in the env (TASK-3975).
        sdk_env.update(hook_prompts_env(HOOK_PROMPT_KEYS))
        if use_proxy:
            sdk_env["ANTHROPIC_BASE_URL"] = self.proxy.base_url  # type: ignore[assignment]
            # The SDK still requires *some* auth token to send; the
            # proxy ignores it. Use a sentinel that obviously isn't
            # a real Anthropic key so logs don't confuse anyone.
            sdk_env["ANTHROPIC_AUTH_TOKEN"] = "proxy-routed"
            # CLAUDE_CODE_OAUTH_TOKEN takes precedence over
            # ANTHROPIC_AUTH_TOKEN inside the CLI; clear it so
            # the SDK doesn't fall back to api.anthropic.com.
            sdk_env["CLAUDE_CODE_OAUTH_TOKEN"] = ""
            from agent_bridge.skill_selection import (
                ManagedSelection,
                claude_skill_names,
                proxy_skill_scope,
            )

            # The durable DB thread is the canonical conversation boundary.
            # Normal app dispatch always supplies it; the request id is a
            # non-prompt fallback for legacy/direct bridge commands.
            managed_skills = ManagedSelection.from_field(skill_selection)
            skill_widen, skill_disabled = proxy_skill_scope(managed_skills)
            conversation_id = durable_conversation_identity(
                bot_id=bot_id,
                session_key=session_key,
                thread_session_id=thread_session_id or request_id,
            )
            sdk_env["ANTHROPIC_CUSTOM_HEADERS"] = custom_header_env(
                ProxyRequestContext(
                    request_id=request_id,
                    provider=model.partition("/")[0],
                    bot_id=bot_id,
                    conversation_id=conversation_id,
                    responses_transport=responses_transport,
                    openrouter_provider=openrouter_provider,
                    local_base_url=local_base_url,
                    access_path=access_path,
                    strict_tools=strict_tools,
                    apply_patch=apply_patch,
                    skill_names=claude_skill_names(managed_skills),
                    # TASK-1550: a deny-list selection widens like ambient,
                    # minus its explicit disables; an allow-list stays exact.
                    skill_scope_ambient=skill_widen,
                    skill_disabled=skill_disabled,
                )
            )
            # TASK-546: Override every internal/subagent model selector with a
            # provider-qualified model the proxy accepts.  The generic
            # CLAUDE_CODE_SUBAGENT_MODEL covers inherited/default workers, but
            # an Agent call with ``model="opus"`` (or sonnet/haiku/fable) is
            # resolved through the corresponding ANTHROPIC_DEFAULT_* variable
            # and otherwise becomes a bare ``claude-*`` ID.  Bare IDs cannot be
            # routed by the multi-provider proxy and fail with HTTP 400.
            #
            # If subagent_model is not configured, use the main model.  Tier
            # names are Claude-specific and have no portable meaning for a
            # proxy provider, so all tiers deliberately map to that one model.
            effective_subagent_model = subagent_model or model
            sdk_env["ANTHROPIC_SMALL_FAST_MODEL"] = effective_subagent_model
            sdk_env["CLAUDE_CODE_SUBAGENT_MODEL"] = effective_subagent_model
            for tier in ("HAIKU", "FABLE", "SONNET", "OPUS"):
                sdk_env[f"ANTHROPIC_DEFAULT_{tier}_MODEL"] = effective_subagent_model
            # Tell the CLI the real window for proxy-routed models it doesn't
            # recognise, so auto-compaction fires BEFORE the upstream silently
            # truncates (see context_env for the verified failure mode).
            sdk_env.update(proxy_context_window_env(context_window))
            logger.debug(
                "Routing turn through proxy: model=%s base=%s "
                "subagent_model=%s",
                model, self.proxy.base_url, effective_subagent_model,
            )
        else:
            # Native Anthropic: the endpoint's access path picks the credential
            # (TASK-1295). Under OAuth the CLI stays in native OAuth mode
            # (models, beta headers, signed thinking, tools unchanged), and the
            # gateway's loopback transport replaces the bootstrap bearer on
            # EVERY HTTP request, including after tools.
            route = native_route or LegacyNativeRoute()
            sdk_env.update(
                route.env(
                    force_refresh=force_refresh,
                    gateway_base_url=self._oauth_gateway_base_url(route),
                )
            )
            # Native only: proxy upstreams have their own (or no) prompt cache,
            # so the TTL knob is not sent where it has no verified meaning.
            sdk_env.update(prompt_cache_ttl_env(prompt_cache_ttl))
            # TASK-3670: without this the API sends a string tool argument
            # (a Bash command, a file body) whole after the model finishes
            # writing it, so the tool box can't show it as it is written.
            # The CLI drops the flag on its own if an endpoint refuses it.
            sdk_env["CLAUDE_CODE_ENABLE_FINE_GRAINED_TOOL_STREAMING"] = "1"
        # Both paths: the app-resolved compact threshold drives when the CLI
        # auto-compacts (the CLI caps it at the model's window).
        sdk_env.update(compact_window_env(compact_threshold))
        return sdk_env

    def _build_agent_options(
        self,
        *,
        model: str,
        system_prompt: str | None,
        disallowed_tools,
        resume_id,
        sdk_env: dict,
        settings_path,
        bot_effort: str | None,
        bot_max_turns: int | None,
        can_use_tool_cb,
        pre_tool_use_cb,
        post_tool_use_cb,
        stderr,
        task_turn_capability: str | None = None,
        skill_selection: str | None = None,
        remote_mcp: tuple[str, ...] = (),
        run_id: str | None = None,
        fork_session: bool = False,
        computer_locked: bool = False,
        slash_command: bool = False,
    ) -> ClaudeAgentOptions:
        """Construct per-attempt options with isolated capability and MCP headers.

        ``computer_locked``: this turn may not touch the computer (TASK-4073).
        ``slash_command``: the message is a CLI command, which a verbatim
        prompt would not run.
        """
        # Shell helpers resolve Git attribution using this opaque bearer. The SDK
        # merges env over os.environ, so an absent capability must explicitly
        # clear any inherited value. Never mutate the caller's reusable sdk_env.
        sdk_env = dict(sdk_env)
        sdk_env[MCP_TASK_TURN_CONTEXT_ENV] = task_turn_capability or ""
        mcp_servers = copy.deepcopy(self._mcp_servers) if self._mcp_servers else {}
        lock_options: dict = {}
        if computer_locked:
            mcp_servers = claude_mcp_servers(mcp_servers)
            lock_options = {
                "tools": list(CLAUDE_TOOLS),
                "strict_mcp_config": True,  # no servers from the CLI's own files
                # Otherwise the CLI reads the file behind any "@/path" in a message.
                "verbatim_prompts": not slash_command,
            }
        # TASK-3162: route the browser through the local proxy so the run's
        # Playwright session is closed at teardown (the CLI never closes it).
        playwright = mcp_servers.get("playwright")
        if run_id and self.proxy.base_url and isinstance(playwright, dict) and playwright.get("url"):
            from .proxy import browser_sessions

            browser_sessions.configure(str(playwright["url"]))
            playwright["url"] = browser_sessions.run_url(self.proxy.base_url, run_id)
        bawthub = mcp_servers.get("bawthub")
        if (model.startswith("local/") and isinstance(bawthub, dict)
                and bawthub.get("type") == "http"):
            bawthub["headers"] = {**(bawthub.get("headers") or {}), LOCAL_MODEL_HEADER: "1"}
        if task_turn_capability:
            if isinstance(bawthub, dict) and bawthub.get("type") == "http":
                headers = dict(bawthub.get("headers") or {})
                headers["X-LLM-Bawt-Task-Turn-Context"] = task_turn_capability
                bawthub["headers"] = headers
            # TASK-2610: granted remote servers, this turn only, via the gateway.
            if isinstance(bawthub, dict) and bawthub.get("url"):
                from agent_bridge.remote_mcp import claude_servers
                mcp_servers.update(claude_servers(
                    remote_mcp, mcp_servers, str(bawthub["url"]), task_turn_capability))
        from agent_bridge.skill_selection import (
            ManagedSelection,
            claude_skill_denials,
            claude_skill_options,
            claude_skill_settings,
        )

        selection = ManagedSelection.from_field(skill_selection)
        skill_denials = claude_skill_denials(selection)
        if skill_denials:
            disallowed_tools = [*(disallowed_tools or []), *skill_denials]
        return ClaudeAgentOptions(
            **claude_skill_options(selection),
            model=model,
            # TASK-1318: the CLI records the system prompt when a session
            # starts (and on the first turn after a manual /compact) and
            # ignores a changed prompt on resume. llm-bawt therefore pins
            # the prompt per session and sends the pinned bytes every turn,
            # so what is logged is what the model holds. The regression is
            # tests/test_system_prompt_pin_sdk.py (make test-sdk-probe).
            system_prompt=system_prompt,
            cwd=self._cwd,
            disallowed_tools=disallowed_tools,
            permission_mode=self._permission_mode,
            include_partial_messages=True,
            resume=resume_id,
            fork_session=fork_session,
            add_dirs=self._add_dirs if self._add_dirs else [],
            stderr=stderr,
            env=sdk_env,
            settings=claude_skill_settings(selection, settings_path, shell=not computer_locked),
            **lock_options,
            effort=bot_effort,
            # Opt into summarized reasoning text. On Opus 4.7+ the
            # thinking display defaults to "omitted" — the model
            # thinks but Anthropic streams empty thinking blocks
            # (signature only), so the UI reasoning lane (TASK-301)
            # had nothing to render on the Anthropic-direct path.
            # "summarized" returns a readable summary as
            # thinking_delta text (raw CoT is never exposed on
            # Opus). Proxy-routed models synthesize their own
            # thinking and are unaffected by this flag.
            thinking={"type": "adaptive", "display": "summarized"},
            max_turns=bot_max_turns,
            mcp_servers=mcp_servers,
            can_use_tool=can_use_tool_cb,
            # TASK-292: matcher=None → fires for every tool. The hook
            # (not can_use_tool) is the sole approval gate.
            hooks={
                "PreToolUse": [
                    HookMatcher(matcher=None, hooks=[pre_tool_use_cb]),
                ],
                "PostToolUse": [
                    HookMatcher(
                        matcher=None,
                        hooks=[post_tool_use_cb],
                    ),
                ],
                "PostToolUseFailure": [
                    HookMatcher(matcher=None, hooks=[(self._make_external_failure_hook(remote_mcp) if remote_mcp
                                                 else self._make_external_failure_hook())]),
                ],
            },
            # The SDK's stdio reader defaults to a 1 MiB JSON buffer
            # (claude_agent_sdk subprocess_cli _DEFAULT_MAX_BUFFER_SIZE).
            # A single Playwright screenshot or large browser_snapshot
            # tool-result blows past that and the reader raises
            # SDKJSONDecodeError mid-stream, which the bridge surfaces
            # as an ERROR event and the app turns into a hard
            # RuntimeError — i.e. the bot's turn silently dies. Raise
            # the ceiling so those results flow; screenshots are then
            # offloaded to the media store below.
            max_buffer_size=32 * 1024 * 1024,
        )

    def _emit_subagent_task_events(
        self, msg, *, request_id: str, session_key: str, seq: int,
        usage_ledger: SubagentUsage | None = None,
        liveness: WorkerLiveness | None = None,
    ) -> int:
        """Publish structured sub-agent lifecycle events; return the new ``seq``."""
        ledger = usage_ledger if usage_ledger is not None else SubagentUsage()
        # ── Sub-agent task lifecycle (TASK-344) ──
        # The SDK emits TaskStarted/Progress/Updated/
        # Notification messages (SystemMessage subclasses)
        # when the Agent or Workflow tool spawns sub-agents.
        # Detect them and publish structured events so the
        # app→frontend pipeline can show live progress.
        if isinstance(msg, TaskStartedMessage):
            ledger.register_task(msg.tool_use_id, msg.task_id, msg.description or "")
            seq += 1
            logger.info(
                "Sub-agent started: task_id=%s desc=%s tool_use_id=%s",
                msg.task_id, msg.description, msg.tool_use_id,
            )
            self._publish_event(
                request_id, session_key, seq,
                kind=AgentEventKind.SUBAGENT_STARTED,
                tool_use_id=msg.tool_use_id,
                extra_raw={
                    "task_id": msg.task_id,
                    "description": msg.description or "",
                    "task_type": getattr(msg, "task_type", None),
                    "uuid": getattr(msg, "uuid", ""),
                },
            )
        elif isinstance(msg, TaskProgressMessage):
            seq += 1
            usage = msg.usage if isinstance(msg.usage, dict) else {}
            self._publish_event(
                request_id, session_key, seq,
                kind=AgentEventKind.SUBAGENT_PROGRESS,
                tool_use_id=msg.tool_use_id,
                tool_name=getattr(msg, "last_tool_name", None),
                extra_raw={
                    "task_id": msg.task_id,
                    "description": msg.description or "",
                    "usage": ledger.for_event(msg.tool_use_id, usage),
                },
            )
        elif isinstance(msg, TaskUpdatedMessage):
            # Status updates (running, paused, etc.) —
            # surface as SUBAGENT_PROGRESS with the status.
            if msg.status:
                status, failure = (
                    liveness.stop_status(msg.task_id, msg.status)
                    if liveness is not None else (msg.status, None)
                )
                if status == "completed":
                    # TASK-2367: provisional until a notification settles it or
                    # the next level frame shows the task and its children gone.
                    ledger.background.hold_update(msg.task_id)
                    status = "running"
                seq += 1
                self._publish_event(
                    request_id, session_key, seq,
                    kind=AgentEventKind.SUBAGENT_PROGRESS,
                    # task_updated has no tool_use_id; a bridge stop knows its
                    # host call, so the UI can end that exact card.
                    tool_use_id=failure["tool_use_id"] if failure else None,
                    extra_raw={
                        "task_id": msg.task_id,
                        "status": status,
                        **({"failure": failure} if failure else {}),
                    },
                )
        elif isinstance(msg, TaskNotificationMessage):
            ledger.background.settle(msg.task_id)
            if msg.status != "completed":
                ledger.background.discard(msg.task_id)
            elif ledger.background.defer_done(msg.task_id, msg):
                # TASK-2367: paused on its own background work, not finished.
                seq += 1
                logger.info(
                    "Sub-agent waiting on background work: task_id=%s tool_use_id=%s",
                    msg.task_id, msg.tool_use_id,
                )
                self._publish_event(
                    request_id, session_key, seq,
                    kind=AgentEventKind.SUBAGENT_PROGRESS,
                    tool_use_id=msg.tool_use_id,
                    extra_raw={"task_id": msg.task_id, "status": "running"},
                )
                return seq
            # Called through the class: test emitters supply only _publish_event.
            seq = ClaudeStreamMixin._publish_subagent_done(
                self, msg, request_id=request_id, session_key=session_key, seq=seq,
                ledger=ledger, liveness=liveness,
            )
        elif getattr(msg, "subtype", None) == LEVEL_SUBTYPE:
            for released in ledger.background.observe_level(getattr(msg, "data", None)):
                seq = ClaudeStreamMixin._publish_subagent_done(
                    self, released, request_id=request_id, session_key=session_key, seq=seq,
                    ledger=ledger, liveness=liveness,
                )
            for task_id in ledger.background.release_updates():
                seq += 1
                self._publish_event(
                    request_id, session_key, seq,
                    kind=AgentEventKind.SUBAGENT_PROGRESS,
                    tool_use_id=None,
                    extra_raw={"task_id": task_id, "status": "completed"},
                )
        return seq

    def _publish_subagent_done(
        self, msg, *, request_id: str, session_key: str, seq: int,
        ledger: SubagentUsage, liveness: WorkerLiveness | None,
    ) -> int:
        """Publish one SUBAGENT_DONE for ``msg`` (a TaskNotificationMessage)."""
        seq += 1
        usage = msg.usage if isinstance(msg.usage, dict) else {}
        # TASK-1148: a bridge liveness stop is a timeout, not a user stop.
        status, failure = (
            liveness.stop_status(msg.task_id, msg.status, msg.tool_use_id)
            if liveness is not None else (msg.status, None)
        )
        logger.info(
            "Sub-agent done: task_id=%s status=%s tool_use_id=%s",
            msg.task_id, status, msg.tool_use_id,
        )
        self._publish_event(
            request_id, session_key, seq,
            kind=AgentEventKind.SUBAGENT_DONE,
            tool_use_id=msg.tool_use_id,
            text=getattr(msg, "summary", "") or "",
            extra_raw={
                "task_id": msg.task_id,
                "status": status,
                "output_file": getattr(msg, "output_file", ""),
                "usage": ledger.for_event(msg.tool_use_id, usage, terminal=True),
                **({"failure": failure} if failure else {}),
            },
        )
        return seq

    @staticmethod
    def _host_parent(msg, usage_ledger: SubagentUsage | None) -> str | None:
        """One resolution path for TOOL_START and TOOL_END parents."""
        parent = getattr(msg, "parent_tool_use_id", None)
        return usage_ledger.host_parent(parent) if usage_ledger is not None else parent

    def _publish_subagent_live_usage(
        self, msg, *, request_id: str, session_key: str, seq: int,
        usage_ledger: SubagentUsage,
    ) -> int:
        """Publish changed provider usage on the response that reports it."""
        if isinstance(msg, StreamEvent):
            # TASK-2169: Responses-backed proxies report real usage only in
            # the subagent's message_delta, never on its AssistantMessages.
            updates = usage_ledger.live_stream_updates(msg.event, msg.parent_tool_use_id)
        else:
            updates = usage_ledger.live_updates(msg)
        for parent, task_id, description, usage in updates:
            seq += 1
            self._publish_event(
                request_id, session_key, seq,
                kind=AgentEventKind.SUBAGENT_PROGRESS,
                tool_use_id=parent,
                extra_raw={
                    "task_id": task_id,
                    "description": description,
                    "usage": usage,
                },
            )
        return seq

    def _publish_llm_response(
        self, record: ResponseRecord | None, *, request_id: str, session_key: str, seq: int,
    ) -> int:
        """TASK-2110: publish a changed per-response record; return the new ``seq``."""
        if record is None:
            return seq
        seq += 1
        self._publish_event(
            request_id, session_key, seq,
            kind=AgentEventKind.LLM_RESPONSE,
            parent_tool_use_id=record.host_parent,
            extra_raw=record.payload(),
        )
        return seq

    def _observe_llm_response(
        self, msg, *, request_id: str, session_key: str, seq: int,
        response_tracker: ResponseTracker, usage_ledger: SubagentUsage | None,
    ) -> int:
        """Record an AssistantMessage's response before its tools are published.

        Kept apart from ``_on_assistant_message`` so this bookkeeping event never
        counts as a model side effect (tool call or answer text).
        """
        return self._publish_llm_response(
            response_tracker.on_assistant_message(
                msg, host_parent=self._host_parent(msg, usage_ledger), seq=seq + 1,
            ),
            request_id=request_id, session_key=session_key, seq=seq,
        )

    def _on_assistant_message(
        self,
        msg,
        *,
        request_id: str,
        session_key: str,
        seq: int,
        tool_names_by_id: dict,
        tool_arguments_by_id: dict,
        latest_assistant_usage: dict | None,
        assistant_snapshot_text: str,
        usage_ledger: SubagentUsage | None = None,
        response_tracker: ResponseTracker | None = None,
    ) -> tuple[int, dict | None, str]:
        """Handle an AssistantMessage; return
        ``(seq, latest_assistant_usage, assistant_snapshot_text)``."""
        # Capture per-iteration usage — overwrites on
        # each internal API call so the LAST one wins,
        # giving the UI the model's true final view
        # of the context (not a cumulative sum).
        # TASK-2272: a worker's snapshot (parent_tool_use_id set) keeps its tool
        # bookkeeping below but never replaces the parent's usage or answer text.
        is_child = bool(getattr(msg, "parent_tool_use_id", None))
        am_usage = getattr(msg, "usage", None)
        if not is_child and isinstance(am_usage, dict) and am_usage:
            latest_assistant_usage = am_usage
        # When this AssistantMessage is a sub-agent's inner
        # activity, the SDK stamps parent_tool_use_id with the
        # spawning Agent/Workflow tool's id. Thread it onto the
        # TOOL_START so the UI can nest this tool card under the
        # parent Agent card. None for top-level calls (TASK-344).
        # TASK-1095: resolved through the ledger so a SendMessage-resumed
        # agent nests under the live resume call, not its closed spawn card.
        parent_tuid = self._host_parent(msg, usage_ledger)
        # TASK-2110: the provider response id groups this snapshot's tools. The
        # caller records the response first (see _observe_llm_response).
        response_id: str | None = None
        if response_tracker is not None and response_tracker.record(
            getattr(msg, "message_id", None)
        ) is not None:
            response_id = msg.message_id
        snapshot_parts: list[str] = []
        for block in getattr(msg, "content", []):
            if isinstance(block, ToolUseBlock):
                seq += 1
                tu_id = getattr(block, "id", None)
                if tu_id:
                    tool_names_by_id[tu_id] = block.name
                    tool_arguments_by_id[tu_id] = (
                        dict(block.input) if isinstance(block.input, dict) else {}
                    )
                # QDIAG (TASK-413): record when the MODEL
                # actually emits an AskUserQuestion tool_use
                # block. Pair this with the "QDIAG can_use_tool
                # ENTER" line below: block-seen WITHOUT a
                # matching ENTER == the bridge/SDK dropped the
                # question (control-channel wedge on a resumed
                # turn); block NOT seen at all == the model
                # narrated the question in prose without calling
                # the tool. Split model-vs-pipeline for real.
                if self._is_ask_user_question(block.name):
                    logger.info(
                        "QDIAG model-emitted AskUserQuestion "
                        "tool_use_id=%s session=%s parent=%s — "
                        "expect a matching 'QDIAG can_use_tool "
                        "ENTER' next",
                        tu_id, session_key, parent_tuid,
                    )
                # TOOLMAP (TASK-414): the id the bridge stamps
                # on TOOL_START. Must equal the TOOL_END
                # tool_use_id for the same call; if the
                # frontend can't heal a card, compare this
                # id against the "tool_end" line and the
                # frontend "TOOLMAP" orphan line.
                _TOOL_STARTED_AT[tu_id] = time.monotonic()
                logger.debug(
                    "tool_start req=%s tool=%s tool_use=%s parent=%s session=%s",
                    request_id, block.name, tu_id, parent_tuid, session_key,
                )
                self._publish_event(
                    request_id, session_key, seq,
                    kind=AgentEventKind.TOOL_START,
                    tool_name=block.name,
                    tool_arguments=block.input if isinstance(block.input, dict) else {},
                    tool_use_id=tu_id,
                    parent_tool_use_id=parent_tuid,
                    # TASK-1095: this bridge's PreToolUse hook reports the real
                    # execution start, so the UI may show the call as queued
                    # until TOOL_EXECUTING arrives.
                    extra_raw={
                        "exec_tracked": True,
                        **({"response_id": response_id} if response_id else {}),
                    },
                )
                continue
            btype = getattr(block, "type", None)
            if isinstance(block, dict):
                btype = block.get("type")
            if btype == "text":
                if isinstance(block, dict):
                    btext = block.get("text", "")
                else:
                    btext = getattr(block, "text", "") or ""
                if btext:
                    snapshot_parts.append(str(btext))
        if snapshot_parts and not is_child:
            # Separate text blocks are separate narration beats — join with a
            # paragraph break, not "" (which glues "…Palworld.Grabbing coords…").
            assistant_snapshot_text = "\n\n".join(snapshot_parts)
        return seq, latest_assistant_usage, assistant_snapshot_text

    async def _on_user_message_tool_results(
        self,
        msg,
        *,
        request_id: str,
        session_key: str,
        seq: int,
        tool_names_by_id: dict,
        turn_screenshot_assets: list[dict],
        screenshot_artifacts_by_tool_use_id: dict[str, list[dict]],
        tool_arguments_by_id: dict | None = None,
        usage_ledger: SubagentUsage | None = None,
        liveness: WorkerLiveness | None = None,
        private_session: str | None = None,
    ) -> int:
        """Handle a UserMessage's tool_result blocks (TOOL_END); return ``seq``."""
        # Mirror of the AssistantMessage path: a sub-agent's
        # tool *result* arrives on a UserMessage carrying the
        # same parent_tool_use_id, so the TOOL_END nests under
        # the same parent Agent card as its TOOL_START.
        parent_tuid = self._host_parent(msg, usage_ledger)
        for block in getattr(msg, "content", []):
            if isinstance(block, ToolResultBlock):
                seq += 1
                result_content = block.content or ""
                # Persist Playwright screenshots to the
                # media store and collect a {asset_id,
                # kind} ref so the app can attach them to
                # the bot's reply (browsable per turn).
                # Never let an upload failure break the
                # turn — the inline image still reaches
                # the model regardless.
                # Refs for THIS tool result only — stamped on
                # the TOOL_END below so the UI can render the
                # screenshot inline in the tool card the moment
                # it exists (TASK-483), instead of only in the
                # end-of-turn grid.
                tool_end_attachments: list[dict] | None = None
                image_tool = tool_names_by_id.get(block.tool_use_id or "")
                card_only = self._opens_picture(
                    image_tool, (tool_arguments_by_id or {}).get(block.tool_use_id or ""),
                )
                if isinstance(result_content, list) and (
                    card_only or self._is_image_result_tool(image_tool)
                ):
                    try:
                        tuid = block.tool_use_id or ""
                        cached_artifacts = screenshot_artifacts_by_tool_use_id.get(tuid)
                        if not cached_artifacts:
                            # A failed PostToolUse upload caches an empty list so
                            # the model gets an honest failure note. Retry here:
                            # Garage may have recovered before TOOL_END, and the
                            # existing UI/history path should still get its image.
                            cached_artifacts = await self._persist_screenshot_artifacts(
                                result_content, session_key, block.tool_use_id, private_session,
                            )
                            if tuid:
                                screenshot_artifacts_by_tool_use_id[tuid] = cached_artifacts
                        refs = self._artifact_refs(cached_artifacts)
                        if not card_only:
                            known_ids = {
                                ref.get("asset_id") for ref in turn_screenshot_assets
                                if isinstance(ref, dict)
                            }
                            turn_screenshot_assets.extend(
                                ref for ref in refs if ref.get("asset_id") not in known_ids
                            )
                        tool_end_attachments = refs or None
                    except Exception:
                        logger.warning(
                            "Screenshot persist failed (tool_use_id=%s)",
                            block.tool_use_id, exc_info=True,
                        )
                # TASK-594 (reversed): persist/report ONLY what the
                # model actually ingested. When the harness truncates
                # oversized tool output, ``block.content`` IS the
                # <persisted-output> wrapper (~2KB preview + file path)
                # the model consumed. We keep it verbatim instead of
                # re-hydrating the full on-disk file, so DB/history and
                # the token badge reflect real model-facing cost — not
                # the untruncated result the model never saw.
                # TASK-1148: the CLI reports a bridge-stopped resume as an
                # unflagged "interrupted" result. The model also received the
                # PostToolUse liveness note, so the card/history show both and
                # the call is marked failed.
                worker_stop = liveness.stop_for_tool(block.tool_use_id) if liveness else None
                if worker_stop is not None:
                    note = worker_stop.parent_note()
                    result_content = (
                        [*result_content, {"type": "text", "text": note}]
                        if isinstance(result_content, list)
                        else f"{result_content}\n\n{note}".lstrip()
                    )
                result_payload = normalize_tool_result(result_content)
                result_data = result_payload.to_dict()
                if (
                    tool_names_by_id.get(block.tool_use_id or "") == "Skill"
                    and not getattr(block, "is_error", False)
                ):
                    tokens = skill_context_tokens(
                        (tool_arguments_by_id or {}).get(block.tool_use_id or ""),
                    )
                    if tokens is not None:
                        result_data["skill_context_tokens"] = tokens
                # TOOLMAP (TASK-414): log the id the bridge
                # stamps on TOOL_END. The frontend heals a
                # running card by call_id; the bridge only
                # emits tool_use_id here (no call_id — the SDK
                # ToolResultBlock has none). If a start/end
                # tool_use_id pair diverges, or the app fails
                # to translate id→call_id, the card orphans on
                # "running". Pair this with the frontend
                # "TOOLMAP" console line and the TOOL_START log
                # below (grep both for the same tool_use_id).
                _started = _TOOL_STARTED_AT.pop(block.tool_use_id or "", None)
                logger.info(
                    "tool_end req=%s tool=%s tool_use=%s parent=%s session=%s ms=%s error=%s",
                    request_id,
                    tool_names_by_id.get(block.tool_use_id or "", "unknown"),
                    block.tool_use_id,
                    parent_tuid,
                    session_key,
                    int((time.monotonic() - _started) * 1000) if _started else "na",
                    bool(getattr(block, "is_error", False)),
                )
                self._publish_event(
                    request_id, session_key, seq,
                    kind=AgentEventKind.TOOL_END,
                    # NB: the SDK's ToolResultBlock does
                    # not echo the tool *name* — only the
                    # tool_use_id linking back to the
                    # originating ToolUseBlock.  Surface
                    # both: tool_use_id in its proper
                    # field, and a placeholder name so
                    # legacy consumers still see something.
                    tool_name=tool_names_by_id.get(
                        block.tool_use_id or "", block.tool_use_id or "unknown"
                    ),
                    tool_arguments=(tool_arguments_by_id or {}).get(
                        block.tool_use_id or "", {}
                    ),
                    tool_use_id=block.tool_use_id,
                    parent_tool_use_id=parent_tuid,
                    tool_result=result_payload.preview,
                    tool_result_payload=result_data,
                    # The SDK marks failed tool runs with
                    # is_error on the ToolResultBlock — the
                    # single authoritative failure signal.
                    # Thread it so the UI can tint the card.
                    tool_error=bool(getattr(block, "is_error", False)) or worker_stop is not None,
                    # Screenshot refs for this tool call so the
                    # UI can show the image inline immediately
                    # (TASK-483). turn_screenshot_assets still
                    # flushes on ASSISTANT_DONE for history.
                    attachments=tool_end_attachments,
                )
                if block.tool_use_id:
                    tool_names_by_id.pop(block.tool_use_id, None)
                    if tool_arguments_by_id is not None:
                        tool_arguments_by_id.pop(block.tool_use_id, None)
        return seq


def background_tasks_enabled() -> bool:
    """True unless the deployment turns background subagents off (TASK-595, TASK-3813)."""
    import os

    return os.environ.get("LLM_BAWT_CLAUDE_BACKGROUND_TASKS", "").strip().lower() not in (
        "0", "false", "no", "off")
