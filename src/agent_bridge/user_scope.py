"""Which user a bridge event belongs to, without a hard-coded default user.

Bridge session keys are ``<bot>:<user>``, plus ``:<scope>`` for a run beside
the main one. When a key carries no user, the
deployment's ``LLM_BAWT_DEFAULT_USER`` is used; with neither, the result is
empty and the caller decides (usually: skip the user-scoped publish).
"""
from __future__ import annotations

import os

DEFAULT_USER_ENV = "LLM_BAWT_DEFAULT_USER"


def configured_default_user() -> str:
    """The deployment's default user id, or ``""`` when none is configured."""
    return (os.getenv(DEFAULT_USER_ENV) or "").strip()


def session_bot(session_key: str | None) -> str:
    """The bot part of ``session_key``, or ``""``."""
    return (session_key or "").strip().split(":", 1)[0]


def session_user(session_key: str | None, explicit: str | None = None) -> str:
    """The explicit user, else the user part of ``session_key``, else the configured default."""
    user = (explicit or "").strip()
    if user:
        return user
    # ``bot:user`` or ``bot:user:scope`` (a side chat or quota fallback).
    parts = (session_key or "").split(":")
    if len(parts) > 1 and parts[1].strip():
        return parts[1].strip()
    return configured_default_user()
