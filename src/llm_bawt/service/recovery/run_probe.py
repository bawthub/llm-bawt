"""Ask, or tell, the bridge a turn was published to about that exact run."""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


class BridgeRunProbe:
    """Asks the bridge a turn was published to whether its request still exists.

    One ``run.status`` RPC, addressed to the turn's recorded ``agent_backend``
    only: a bridge that never received the request would also answer
    ``not_found``, so a turn without a recorded backend is never probed. The
    reply parser (``RunStatusReply.from_wire``) refuses a reply from any other
    backend, which is what ``backend_matched`` asserts.

    The timeout covers a bridge restarting alongside the app: its consumer
    group reads the command once it is back and answers from its new boot.
    """

    TIMEOUT_SECONDS = 60.0

    def __init__(self, subscriber: Callable[[], Any] | None = None, *, timeout_seconds: float = TIMEOUT_SECONDS):
        if subscriber is None:
            from ...agent_backends.agent_bridge import get_agent_subscriber

            subscriber = get_agent_subscriber
        self._subscriber = subscriber
        self.timeout_seconds = timeout_seconds

    async def status(self, *, backend: str | None, session_key: str | None, request_id: str | None,
                     label: Any = None) -> Any:
        """The one ``run.status`` call: the ``RunStatusReply``, or ``None``.

        A reply is returned only when the addressed backend answered with a v1
        reply. No backend, no transport, a timeout, an error or a malformed
        reply all prove nothing and are ``None``.
        """
        from agent_bridge.run_status import RUN_STATUS_METHOD, RunStatusReply, RunStatusReplyError

        subscriber = self._subscriber() if backend else None
        if subscriber is None:
            return None
        try:
            # The outer deadline also covers publishing the command: send_rpc's
            # own timeout starts only once its XADD returns (review r1 A1/B1).
            async with asyncio.timeout(self.timeout_seconds):
                wire = await subscriber.send_rpc(
                    RUN_STATUS_METHOD, {"sessionKey": session_key, "requestId": request_id},
                    f"run_status_{uuid.uuid4().hex}", timeout_s=self.timeout_seconds, backend=backend,
                )
            return RunStatusReply.from_wire(wire, backend=backend)
        except TimeoutError:
            logger.info("run.status for %s: no reply within %.0fs", label, self.timeout_seconds)
        except RunStatusReplyError as exc:
            logger.warning("run.status for %s: malformed reply: %s", label, exc)
        except Exception as exc:
            logger.warning("run.status for %s failed: %s", label, exc)
        return None

    async def abort(self, *, backend: str, session_key: str, request_id: str) -> Any:
        """One backend-matched ``chat.abort`` for *request_id*: the ``AbortReply``, or ``None``.

        Takes at most ``ABORT_RPC_TIMEOUT_S`` in all, publication included
        (the bridge replies after the run's teardown), not this probe's
        timeout. The abort takes effect on the bridge whether or not the reply
        arrives, so ``None`` (no subscriber, timeout, error, malformed reply)
        is logged and nothing more.
        """
        from agent_bridge.abort_contract import ABORT_RPC_TIMEOUT_S, AbortReply, AbortReplyError

        subscriber = self._subscriber()
        if subscriber is None:
            return None
        try:
            async with asyncio.timeout(ABORT_RPC_TIMEOUT_S):
                wire = await subscriber.send_rpc(
                    "chat.abort", {"sessionKey": session_key, "requestId": request_id},
                    f"abort_{uuid.uuid4().hex}", timeout_s=ABORT_RPC_TIMEOUT_S, backend=backend,
                )
            return AbortReply.from_wire(wire, backend=backend)
        except AbortReplyError as exc:
            logger.warning("chat.abort for %s: malformed reply: %s", request_id, exc)
        except Exception as exc:
            logger.warning("chat.abort for %s unconfirmed: %s", request_id, type(exc).__name__)
        return None
