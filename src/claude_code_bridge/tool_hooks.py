from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone

import httpx
from agent_bridge.shared_tls import shared_tls
from claude_agent_sdk.types import (
    PermissionResultAllow,
    PermissionResultDeny,
    ToolPermissionContext,
)

from agent_bridge.approval import SHELL_GATED_TOOLS
from agent_bridge.mcp_call_context import (
    MCP_CALL_CONTEXT_KEY,
    mint_mcp_call_context,
)
from agent_bridge.events import AgentEventKind
from agent_bridge.bridge_prompts import bridge_prompt
from agent_bridge.computer_lock import HELD_MESSAGE, claude_tool_allowed
from claude_code_bridge.key_steps import KEY_TOOL, KeySteps
from claude_code_bridge.playwright_preflight import playwright_syntax_error
from claude_code_bridge.skill_hooks import command_gates, record
from claude_code_bridge.tool_approvals import hook_denies, hook_deny


logger = logging.getLogger("claude_code_bridge.bridge")


class ClaudeToolHooksMixin:
    """The hooks each run gives the SDK: before a tool, and for a question (TASK-555).

    Split out of ``ClaudeCodeBridge`` (TASK-555); composed back via
    inheritance so ``self.*`` state and sibling-mixin methods resolve
    on the assembled instance.
    """

    @staticmethod
    def _is_ask_user_question(tool_name: str) -> bool:
        """Match AskUserQuestion regardless of MCP namespacing.

        The SDK built-in is just ``AskUserQuestion``, but if it ever shows up
        prefixed by an MCP server (``mcp__<server>__AskUserQuestion``) we want
        to intercept that too.
        """
        if not tool_name:
            return False
        tail = tool_name.rsplit("__", 1)[-1]
        return tail == "AskUserQuestion"

    def _make_can_use_tool(
        self,
        *,
        request_id: str,
        session_key: str,
        seq_holder: list[int],
        question_answer_wait_seconds: int = 0,
    ):
        """Build the per-run can_use_tool callback bound to this turn.

        Emit the question and briefly hold the SDK tool result if the app
        requested a live wait. On timeout, CAS the app's pending row back to
        deferred before returning the existing acknowledgement.

        A real answer ALLOWs the built-in tool with the original input plus its
        native ``answers`` field (question text -> answer); the CLI echoes them
        as a normal, non-error tool result. (TASK-269's headless 'H.map' crash
        came from an ALLOW without the input passed back.) Deferral and
        dismissal are not answers, so they DENY with a message. Everything
        else gets the SDK's default allow.
        """

        async def can_use_tool(
            tool_name: str,
            tool_input: dict,
            ctx: ToolPermissionContext,
        ):
            if not self._is_ask_user_question(tool_name):
                # TASK-292: the approval gate moved to the PreToolUse hook
                # (_make_pre_tool_use_hook). Under bypassPermissions the SDK
                # doesn't call can_use_tool for regular tools anyway, and we want
                # EXACTLY ONE gate to avoid double-emitting APPROVAL_REQUIRED.
                # So allow here; the hook is the sole policy enforcement point.
                return PermissionResultAllow()

            # QDIAG (TASK-413): the callback fired for an AskUserQuestion. If the
            # model emitted the block (see "QDIAG model-emitted") but this line is
            # ABSENT, the SDK/control-channel dropped the question before reaching
            # us — a pipeline bug, not the model. Logged at ENTRY so it survives
            # even the no-tool_use_id / exception paths below.
            logger.info(
                "QDIAG can_use_tool ENTER AskUserQuestion tool_use_id=%s session=%s",
                (ctx.tool_use_id or "").strip() or "<none>", session_key,
            )

            tool_use_id = (ctx.tool_use_id or "").strip()
            if not tool_use_id:
                # Without a tool_use_id the app can't key a persistent question
                # row, but we can still defer cleanly so the turn ends instead
                # of hanging.  The model just won't get a follow-up answer.
                logger.warning(
                    "AskUserQuestion intercepted with no tool_use_id — deferring without persistence"
                )
                return PermissionResultDeny(message=bridge_prompt("bridge.question_deferred"), interrupt=False)

            # Without an app URL the timeout CAS cannot run safely. Preserve
            # deferred behavior rather than claiming a live window we cannot end.
            live_wait = max(0, question_answer_wait_seconds) if self._app_api_url else 0
            future = None
            deadline = None
            if live_wait:
                from datetime import timedelta
                deadline = (datetime.now(timezone.utc) + timedelta(seconds=live_wait)).isoformat()
                future = asyncio.get_running_loop().create_future()
                self._pending_question_futures[tool_use_id] = (session_key, future)

            # Emit AWAIT_TOOL_RESULT so the app persists the question, records
            # it on the turn (end_reason="question", question_id), and fans it
            # out to the UI.  Ordered in the same seq as surrounding deltas.
            try:
                seq_holder[0] += 1
                self._publish_event(
                    request_id, session_key, seq_holder[0],
                    kind=AgentEventKind.AWAIT_TOOL_RESULT,
                    tool_name=tool_name,
                    tool_arguments=tool_input if isinstance(tool_input, dict) else {},
                    tool_use_id=tool_use_id,
                    extra_raw={"live_deadline": deadline} if deadline else None,
                )
            except Exception:
                self._pending_question_futures.pop(tool_use_id, None)
                logger.exception("Failed to publish AWAIT_TOOL_RESULT for tool_use_id=%s", tool_use_id)
                return PermissionResultDeny(message=bridge_prompt("bridge.question_deferred"), interrupt=False)

            if future is not None:
                try:
                    try:
                        answer = await asyncio.wait_for(asyncio.shield(future), live_wait)
                    except asyncio.TimeoutError:
                        # The app's atomic transition arbitrates answers at the
                        # boundary. If arbitration is unavailable, the deadline
                        # itself prevents later answers from claiming this Future.
                        try:
                            async with httpx.AsyncClient(verify=shared_tls(), timeout=10) as client:
                                response = await client.post(
                                    f"{self._app_api_url}/v1/chat/questions/{tool_use_id}/timeout",
                                    json={"session_key": session_key},
                                )
                                response.raise_for_status()
                            outcome = response.json()
                            if outcome.get("expired"):
                                answer = bridge_prompt("bridge.question_deferred")
                            elif isinstance(outcome.get("answers"), dict) and outcome["answers"]:
                                answer = outcome["answers"]
                            elif outcome.get("message"):
                                answer = outcome["message"]
                            else:
                                # Unknown/unfinished status must not hold the turn.
                                answer = bridge_prompt("bridge.question_deferred")
                        except Exception:
                            logger.warning(
                                "Question timeout arbitration failed for tool_use_id=%s",
                                tool_use_id, exc_info=True,
                            )
                            answer = future.result() if future.done() and not future.cancelled() else bridge_prompt("bridge.question_deferred")
                    if isinstance(answer, dict):
                        # A real answer: allow the built-in tool with its native
                        # ``answers`` input so the SDK records a normal (non-error)
                        # tool result. Original input must be passed through —
                        # the tool maps over ``questions``.
                        return PermissionResultAllow(
                            updated_input={**(tool_input or {}), "answers": answer},
                        )
                    # Not an answer (deferral/dismissal): deny with the message.
                    return PermissionResultDeny(message=answer, interrupt=False)
                finally:
                    self._pending_question_futures.pop(tool_use_id, None)
                    if not future.done():
                        future.cancel()

            return PermissionResultDeny(message=bridge_prompt("bridge.question_deferred"), interrupt=False)

        return can_use_tool

    def _make_pre_tool_use_hook(
        self,
        *,
        request_id: str,
        session_key: str,
        seq_holder: list[int],
        task_turn_capability: str | None = None,
        remote_mcp: tuple[str, ...] = (),
        cli_env: dict[str, str] | None = None,
        computer_locked: bool = False,
        workspace: bool = False,
        key_steps: KeySteps | None = None,
    ):
        """Build the per-run PreToolUse hook bound to this turn (TASK-292).

        This is the live approval gate. It fires for every tool regardless of
        permission_mode (verified live under bypassPermissions). AskUserQuestion
        is handed back to the SDK (return {}) so its dedicated can_use_tool
        deferral (TASK-269) keeps owning it — the policy gate must not
        double-handle the question flow. Everything else goes through the policy
        engine via ``ToolApprovals.evaluate``. ``cli_env`` is the env this turn's
        CLI gets on top of the bridge's own; the command gates read it.
        """
        gate_env = {**os.environ, **(cli_env or {})}

        async def pre_tool_use(input_data, tool_use_id, context):
            if key_steps is not None:
                key_steps.note((input_data or {}).get("tool_name"), (input_data or {}).get("tool_input"))
            if computer_locked and not claude_tool_allowed(
                str((input_data or {}).get("tool_name") or ""), remote_mcp, workspace=workspace,
            ):
                # The turn starts without these tools; this holds if a CLI
                # update offers one anyway (TASK-4073).
                return hook_deny(HELD_MESSAGE)
            decision = await decide(input_data, tool_use_id, context)
            if not hook_denies(decision):
                from agent_bridge.remote_mcp import bridge_source

                name = (input_data or {}).get("tool_name") or ""
                source = bridge_source(name, remote_mcp)
                if source and not name.startswith("mcp__bawthub__"):
                    # Register BEFORE remote dispatch, even if its eventual
                    # response is an error. Failure cannot silently lose taint.
                    try:
                        if not task_turn_capability or not self._app_api_url:
                            raise ValueError("verified exposure endpoint unavailable")
                        async with httpx.AsyncClient(verify=shared_tls(), timeout=5) as client:
                            response = await client.post(
                                f"{self._app_api_url}/v1/agent-content/exposure",
                                headers={"X-LLM-Bawt-Task-Turn-Context": task_turn_capability},
                                json={"tool_name": name},
                            )
                            response.raise_for_status()
                            if response.json().get("registered") is not True:
                                raise ValueError("exposure was not registered")
                    except Exception:
                        return hook_deny(
                            "[Content provenance unavailable; external read blocked. "
                            "Nothing was executed.]"
                        )
            if not hook_denies(decision):
                # TASK-1218: the CLI awaits this hook before running the tool,
                # so a tree's start snapshot precedes the command's effects.
                # Attribution must never change whether a tool runs.
                try:
                    if workspace:
                        # Its files are over there, and so would be the CLI's own record of a loaded skill.
                        if (input_data or {}).get("tool_name") == "Skill":
                            await asyncio.to_thread(record, input_data, gate_env)
                    else:
                        await self._observe_tool_for_turn_snapshot(request_id, session_key, input_data)
                except Exception:
                    logger.debug("turn snapshot observe failed", exc_info=True)
                # TASK-1095: the CLI fires PreToolUse immediately before running
                # each tool (serially for unsafe tools), after any approval
                # wait resolved. That is the execution start, not emit time.
                tuid = tool_use_id or (input_data or {}).get("tool_use_id")
                if tuid:
                    try:
                        seq_holder[0] += 1
                        self._publish_event(
                            request_id, session_key, seq_holder[0],
                            kind=AgentEventKind.TOOL_EXECUTING,
                            tool_name=(input_data or {}).get("tool_name") or None,
                            tool_use_id=tuid,
                        )
                    except Exception:
                        # Timing telemetry must never change whether a tool runs.
                        logger.debug("tool_executing publish failed tool_use_id=%s", tuid, exc_info=True)
            return decision

        async def decide(input_data, tool_use_id, context):
            tool_name = ""
            try:
                tool_name = input_data.get("tool_name") or ""
                if self._is_ask_user_question(tool_name):
                    return {}
                tool_input = input_data.get("tool_input")
                if not isinstance(tool_input, dict):
                    return hook_deny("[Invalid tool input; tool blocked.]")
                tuid = (tool_use_id or input_data.get("tool_use_id") or "")
                # TASK-639: this first-party MCP server is the authoritative
                # approval interception point. The bridge stamps exact call
                # identity into updatedInput but must not also policy-gate it,
                # otherwise one policy creates two approval cards.
                if tool_name.startswith("mcp__bawthub__"):
                    if not task_turn_capability:
                        # Generic/manual calls can still reach the server without
                        # continuation context; ordinary app turns should always
                        # have the capability. Do not fabricate authority here.
                        return {}
                    updated_input = dict(tool_input)
                    updated_input[MCP_CALL_CONTEXT_KEY] = mint_mcp_call_context(
                        capability=task_turn_capability,
                        tool_name=tool_name.rsplit("__", 1)[-1],
                        tool_input=tool_input,
                        tool_use_id=tuid,
                        agent_request_id=request_id,
                        session_key=session_key,
                        backend=self._backend_name,
                        only_key_steps=tool_name == KEY_TOOL and key_steps is not None and key_steps.only,
                    )
                    return {
                        "hookSpecificOutput": {
                            "hookEventName": "PreToolUse",
                            "updatedInput": updated_input,
                        }
                    }
                cwd = input_data.get("cwd")
                if "cwd" in input_data and (not isinstance(cwd, str) or not cwd):
                    return hook_deny("[Invalid execution cwd; tool blocked.]")
                # A confirmed parser error cannot run; tell the model what to
                # repair before any approval request or MCP side effect occurs.
                syntax_error = await playwright_syntax_error(tool_name, tool_input)
                if syntax_error:
                    return hook_deny(syntax_error)
                if tool_name not in SHELL_GATED_TOOLS:
                    # TASK-2418: only shell tools meet regex rules here; ops is
                    # gated by the MCP server. Everything else is not evaluated.
                    return {}
                if tool_name == "Bash":
                    # Before the approval gate: a refused command needs no card.
                    denied = await asyncio.to_thread(command_gates, input_data, gate_env)
                    if denied is not None:
                        return denied
                return await self.approvals.evaluate(
                    tool_name, tool_input, tuid,
                    request_id, session_key, seq_holder, cwd=cwd,
                )
            except Exception:
                logger.exception(
                    "PreToolUse approval gate errored for %s", tool_name or "?"
                )
                # Match the bundle-fetch posture: fail-closed denies on error,
                # otherwise fail-open so a gate bug can't wedge every tool.
                if self.approvals.fail_closed:
                    return hook_deny(
                        bridge_prompt("bridge.policy_error")
                    )
                return {}

        return pre_tool_use
