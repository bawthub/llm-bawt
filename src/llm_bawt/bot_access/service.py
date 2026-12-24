"""Bot-bound proof the MCP server signs for the app's HTTP API.

Never minted from an MCP argument: the signer passes the bot and user it
verified itself, and the proof is bound to one operation and its exact body.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from agent_bridge.mcp_call_context import canonical_invocation_hash
from cryptography.fernet import InvalidToken

from llm_bawt.service.providers.crypto import _get_fernet
from .policy import BotAccessError, TrustedCaller

SERVICE_HEADER = "X-LLM-Bawt-MCP-Service"
SERVICE_TTL_SECONDS = 120


@dataclass(frozen=True)
class ServicePrincipal:
    bot_id: str
    user_id: str | None

    def caller(self) -> TrustedCaller:
        caller = TrustedCaller(self.bot_id, self.user_id, "service")
        caller.validate()
        return caller

    def mint(self, name: str, arguments: dict) -> str:
        caller = self.caller()
        payload = {
            "purpose": "mcp-service", "version": 1,
            "bot_id": caller.bot_id, "user_id": caller.user_id,
            "invocation": canonical_invocation_hash(name, arguments),
        }
        return _get_fernet().encrypt(json.dumps(payload, sort_keys=True).encode()).decode("ascii")


def open_service_capability(token: str, name: str, arguments: dict) -> TrustedCaller:
    try:
        signer = _get_fernet()
        raw = signer.decrypt(token.encode("ascii"), ttl=SERVICE_TTL_SECONDS)
        payload = json.loads(raw)
        if (not isinstance(payload, dict) or payload.get("purpose") != "mcp-service"
                or type(payload.get("version")) is not int or payload["version"] != 1
                or payload.get("invocation") != canonical_invocation_hash(name, arguments)):
            raise ValueError("invalid service capability")
        expires = signer.extract_timestamp(token.encode("ascii")) + SERVICE_TTL_SECONDS
        caller = TrustedCaller(payload["bot_id"], payload["user_id"], "service", expires)
        caller.validate()
        return caller
    except (InvalidToken, ValueError, TypeError, KeyError, UnicodeError, AttributeError):
        raise BotAccessError("caller_unavailable") from None
