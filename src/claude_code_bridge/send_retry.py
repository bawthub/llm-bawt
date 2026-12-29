"""Whether a failed run of a turn is tried again, and on what."""

from __future__ import annotations

import asyncio
import logging

from agent_bridge.bridge_prompts import bridge_prompt

from ._bridge_helpers import _is_cli_crash
from .route_switch import RouteSwitch
from .secondary_fallback import is_usage_exhausted, mark_transcript, plan_flip, prompt_text
from .send_attempt import SendAttempt
from .send_errors import AuthRetryPolicy, TerminalSDKResultError, is_auth_failure_text
from .send_turn import SendTurn
from .send_usage import LiveUsagePublisher
from .turn_watchdog import TurnWatchdogTimeout

logger = logging.getLogger("claude_code_bridge.bridge")


class TurnRetry:
    """At most one retry of each kind per turn, tried in this order: a fresh
    credential, a fresh SDK session, the bot's secondary route (TASK-2836).
    The secondary run is the turn's last."""

    def __init__(self, turn: SendTurn) -> None:
        self._turn = turn
        self._auth = AuthRetryPolicy()
        self._fresh_session_used = False
        self._secondary_used = False
        self._pending_flip: tuple[Exception, SendAttempt] | None = None

    async def next_attempt(self) -> SendAttempt:
        """Build the next run: the turn from scratch, or its continuation on
        the secondary route."""
        turn = self._turn
        content = turn.user_content
        if self._pending_flip is None:
            turn.forget_tools()
        else:
            error, failed = self._pending_flip
            self._pending_flip = None
            content = await self._flip(error, failed)
        # Only now: a move that is refused ends the turn with what the failed run used.
        turn.interrupted_usage = None
        attempt = SendAttempt(turn, content)
        await attempt.prepare(force_refresh=self._auth.attempted)
        return attempt

    async def checkpoint(self, attempt: SendAttempt) -> None:
        """Note where the transcript ends before the prompt is sent."""
        if self._may_flip():
            attempt.mark = await asyncio.to_thread(
                mark_transcript, self._turn.session.resume_id,
            )

    def _may_flip(self) -> bool:
        turn = self._turn
        return bool(
            turn.req.secondary_route and not self._secondary_used and not turn.session.forking
        )

    async def _flip(self, error: Exception, failed: SendAttempt) -> str | list[dict]:
        """Move the turn to the secondary route, or raise the original error.

        Decided only here: the failed run's teardown has finished, so its CLI
        has exited and its transcript is final.
        """
        turn = self._turn
        outcome = getattr(failed.teardown, "outcome", None)
        plan = await asyncio.to_thread(
            plan_flip, mark=failed.mark, turn_session_id=failed.session_id,
            cli_exited=getattr(outcome, "exited", None),
            prompt=prompt_text(turn.user_content),
        )
        if plan is None or turn.cancelled:
            raise error
        target = turn.req.secondary_route or {}
        route = turn.route.secondary(turn.bridge, turn.request_id, target)
        if route is None:
            raise error
        refused = turn.route
        turn.use_route(route)
        turn.route = route.resolve(target.get("access_path_provider"))
        totals, cost = failed.used_so_far()
        turn.route_switch = RouteSwitch.between(
            refused, route, totals=totals, cost=cost, endpoint_id=target.get("endpoint_id"),
        )
        # Before the next run is set up: a turn that ends during its setup still reports the split.
        turn.live_usage = LiveUsagePublisher(
            turn.bridge, turn.request_id, turn.session_key, turn.actual_model, route.model,
            turn.req.context_window, route_switch=turn.route_switch,
        )
        self._auth = AuthRetryPolicy()
        turn.session.resume_id = plan.resume_id
        turn.session.session_start = None
        logger.warning(
            "Quota exhausted for %s; continuing on secondary model %s "
            "(resume=%s nudge=%s)",
            turn.request_id, route.model, plan.resume_id, plan.nudge,
        )
        return bridge_prompt("bridge.fallback_continue") if plan.nudge else turn.user_content

    async def allows(self, error: Exception, attempt: SendAttempt) -> bool:
        """Set up another run after ``error``; False means the turn has failed."""
        turn = self._turn
        # Acknowledged OR uncertain steering is progress too: a fresh
        # original-prompt replay would discard that input.
        progressed = attempt.progressed or attempt.steering_attempted
        if self._secondary_used:
            return False

        # Legacy direct path only: the OAuth gateway already owns
        # request-level recovery; never replay its turn.
        auth_failure = (
            error.credential_error
            if isinstance(error, TerminalSDKResultError)
            else is_auth_failure_text("\n".join([str(error), *attempt.stderr_lines]))
        )
        if self._auth.claim(
            is_auth_failure=auth_failure,
            direct_anthropic=(
                not turn.route.use_proxy
                and turn.bridge._oauth_gateway_base_url(turn.route.native_route) is None
            ),
            model_side_effects=progressed,
        ):
            logger.warning(
                "Auth failure for %s; force-fetching broker token and retrying once",
                turn.request_id,
            )
            # The first attempt may have emitted only a bridge-owned retry
            # notice. It is not assistant content and must not survive into
            # the successful retry's final message.
            turn.text_parts.clear()
            return True

        # Retry fresh only before any model output or tools. Tool-only turns
        # have progress even without text.
        retryable_timeout = isinstance(error, TimeoutError) and (
            not isinstance(error, TurnWatchdogTimeout) or error.retry_fresh_session
        )
        if (
            not self._fresh_session_used
            and not turn.text_parts
            and not progressed
            and (_is_cli_crash(error) or retryable_timeout)
        ):
            self._fresh_session_used = True
            logger.warning(
                "%s for %s; clearing session and retrying fresh",
                "timeout" if isinstance(error, TimeoutError) else "CLI crash (exit code 1)",
                turn.request_id,
            )
            if attempt.stderr_lines:
                logger.warning("Captured stderr before retry: %s", attempt.stderr_lines)
            await turn.session.restart(turn.bridge, turn.req, turn.route.model)
            return True

        # The bot's secondary Claude route; next_attempt decides whether the
        # transcript allows it.
        if self._may_flip() and is_usage_exhausted(error):
            self._secondary_used = True
            self._pending_flip = (error, attempt)
            turn.text_parts.clear()
            return True
        return False


__all__ = ["TurnRetry"]
