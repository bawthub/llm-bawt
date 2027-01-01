"""First-party MCP tools that always wait for the person's Approve (TASK-3038).

Unlike ``ops_run`` (cards created by the ops catalog), these tools have a fixed
gate: every call becomes the existing durable, continuation-capable MCP card,
and Approve runs the exact stored call through ``call_approved_tool``. The card
goes to the person, never to an approver bot. The one exception is a tool in
``CONSENTED``, whose call may run at once on the person's own request or setting.
"""
from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Callable
from typing import Any

from agent_bridge.mcp_call_context import canonical_invocation_hash

from ..approvals.gated_titles import gated_effect, gated_title


class GateRefused(Exception):
    """The call can't be put to the person as it stands; no card was filed."""


def _email_prompt(arguments: dict[str, Any]) -> str:
    def names(value: Any) -> str:
        items = [value] if isinstance(value, str) else list(value or [])
        return ", ".join(str(item) for item in items) or "nobody"

    lines = [f"Send this email to {names(arguments.get('to'))}?"]
    if arguments.get("cc"):
        lines.append(f"CC: {names(arguments.get('cc'))}")
    subject = str(arguments.get("subject") or "").strip()
    lines.append(f"Subject: {subject}" if subject else "Subject: (none)")
    if arguments.get("reply_to_uid"):
        lines.append(f"In reply to: {arguments.get('reply_summary')}")
    # The whole message as it will go out: compose refuses longer bodies.
    lines.append(f"From: {arguments.get('from_address')}")
    lines += ["", str(arguments.get("body") or "").rstrip(), "",
              f"-- \nSent by {str(arguments.get('bot_id') or '').strip() or 'an assistant'}, an AI assistant."]
    return "\n".join(lines)


def _bind_email(arguments: dict[str, Any]) -> dict[str, Any]:
    """Pin the approval to today's mailbox and a body the card shows in full."""
    from llm_bawt.integrations import email_account
    from llm_bawt.utils.config import config

    if len(str(arguments.get("body") or "")) > email_account.MAX_BODY_CHARS:
        raise GateRefused(f"body_too_long: at most {email_account.MAX_BODY_CHARS} characters")
    try:
        account = email_account.require_account(config)
    except email_account.EmailError as exc:
        raise GateRefused(str(exc)) from None
    supplied = str(arguments.get("from_address") or "").strip()
    if supplied and supplied.lower() != account.address.lower():
        raise GateRefused("account_changed: the connected mailbox is " + account.address)
    bound = {**arguments, "from_address": account.address}
    if arguments.get("reply_to_uid"):
        # Resolve the thread now, so the card shows what the reply joins and the
        # replay refuses if that uid later names another message.
        try:
            parent = email_account.parent_info(account, str(arguments["reply_to_uid"]),
                                               folder=str(arguments.get("folder") or "INBOX"))
        except email_account.EmailError as exc:
            raise GateRefused(str(exc)) from None
        bound["reply_message_id"] = parent["message_id"]
        bound["reply_summary"] = f"{parent['subject']} (from {parent['from']})"
        if not str(arguments.get("subject") or "").strip():
            bound["subject"] = parent["reply_subject"]
    return bound


def _youtube_delete_prompt(arguments: dict[str, Any]) -> str:
    return (f"Delete this private YouTube video?\n\n{arguments.get('approved_title')}\n"
            f"https://studio.youtube.com/video/{arguments.get('video_id')}/edit\n\n"
            "This can't be undone.")


def _bind_youtube_delete(arguments: dict[str, Any]) -> dict[str, Any]:
    """Refuse unless the video is private now, and show its real title on the card."""
    from llm_bawt.integrations.connections import IntegrationConnections, IntegrationError
    from llm_bawt.integrations.youtube import YouTube
    from llm_bawt.utils.config import config

    try:
        video = YouTube(IntegrationConnections(config)).get_video(str(arguments.get("video_id") or ""))
    except IntegrationError as exc:
        raise GateRefused(str(exc)) from None
    if video.get("status", {}).get("privacyStatus") != "private":
        raise GateRefused("youtube_delete_not_private: only private videos can be deleted")
    return {"video_id": video["id"], "approved_title": video.get("snippet", {}).get("title") or "(untitled)"}


def _provider_key_prompt(arguments: dict[str, Any]) -> str:
    from .provider_key_tools import prompt

    return prompt(arguments)


def _bind_provider_key(arguments: dict[str, Any]) -> dict[str, Any]:
    from .provider_key_tools import bind

    return bind(arguments)


def _provider_key_consent(arguments: dict[str, Any], caller_context: dict[str, Any]) -> Callable[[], None] | None:
    from .provider_key_tools import consent, give_back

    request = consent(arguments, caller_context)
    return functools.partial(give_back, request) if request else None


def _admin_change_prompt(arguments: dict[str, Any]) -> str:
    from .admin_change_tools import prompt

    return prompt(arguments)


def _bind_admin_change(arguments: dict[str, Any]) -> dict[str, Any]:
    from .admin_change_tools import bind

    return bind(arguments)


def _admin_change_consent(arguments: dict[str, Any], caller_context: dict[str, Any]) -> Callable[[], None] | None:
    """With "Let bots change admin settings" on, an admin has already said yes."""
    from .admin_change_tools import said_yes_already

    return (lambda: None) if said_yes_already(
        caller_context["user_id"], arguments["method"], arguments["path"]) else None


# tool name -> (severity, prompt builder, argument binder); its title is in approvals.gated_titles
GATED_TOOLS: dict[str, tuple[str, Any, Any]] = {
    "email_send": ("high", _email_prompt, _bind_email),
    "youtube_delete_video": ("high", _youtube_delete_prompt, _bind_youtube_delete),
    "provider_key": ("high", _provider_key_prompt, _bind_provider_key),
    "admin_change": ("high", _admin_change_prompt, _bind_admin_change),
}
# Tools that skip the card when the person has already said yes: in their own
# message, or with a setting.
# Each returns None, or what to call if the tool then fails.
CONSENTED: dict[str, Callable[[dict[str, Any], dict[str, Any]], Callable[[], None] | None]] = {
    "provider_key": _provider_key_consent,
    "admin_change": _admin_change_consent,
}


def request_id(backend: str, tool_use_id: str, invocation_hash: str) -> str:
    """Deterministic per tool use, so a transport retry finds the same card."""
    identity = f"{backend}\0{tool_use_id}\0{invocation_hash}"
    return "mcp-appr-" + hashlib.sha256(identity.encode()).hexdigest()[:40]


def bound_arguments(name: str, received: dict[str, Any], caller_context: dict[str, Any]) -> dict[str, Any]:
    """The call with server-owned facts added (the sending mailbox), as the person sees it."""
    # The card and the signature name the sender: never take another bot's word for it.
    if "bot_id" in received and str(received["bot_id"] or "").strip().lower() != caller_context["bot_id"]:
        raise GateRefused("caller_mismatch: bot_id must be your own bot slug")
    return GATED_TOOLS[name][2](dict(received))


def record_gate(store, name: str, arguments: dict[str, Any], caller_context: dict[str, Any]) -> dict[str, Any]:
    """Commit the card row for a bound call and return the interceptor's outcome with its card.

    The approved replay is then the exact call the person saw.
    """
    severity, prompt_for, _bind = GATED_TOOLS[name]
    title = gated_title(name, arguments)
    invocation_hash = canonical_invocation_hash(name, arguments)
    row, created = store.mcp.record_mcp_request(
        request_id=request_id(caller_context["backend"], caller_context["tool_use_id"], invocation_hash),
        tool_use_id=caller_context["tool_use_id"], mcp_server="bawthub",
        bot_id=caller_context["bot_id"], user_id=caller_context["user_id"],
        turn_id=caller_context["turn_id"], backend=caller_context["backend"], tool_name=name,
        tool_arguments=arguments, subject=title,
        grant_key=invocation_hash, policy_id=None, severity=severity, prompt=prompt_for(arguments),
        invocation_hash=invocation_hash,
        caller_context_json=json.dumps(caller_context, ensure_ascii=False, sort_keys=True),
        operations_snapshot=None, continuation_capable=True, trigger_message_id=caller_context.get("trigger_message_id"),
        session_key=caller_context.get("session_key"), with_created=True,
    )
    if row.tool_name != name or row.invocation_hash != invocation_hash:
        raise ValueError("approval request belongs to a different invocation")
    return {
        "status": "approval_required", "created": created, "singleton": False,
        "approval_request_id": row.id, "tool": name, "subject": row.subject,
        "continuation_capable": bool(row.continuation_capable),
        "card": {
            "_type": "tool_approval_required", "request_id": row.id,
            "tool_use_id": row.tool_use_id, "turn_id": row.turn_id,
            "trigger_message_id": row.trigger_message_id, "bot_id": row.bot_id,
            "user_id": row.user_id, "tool_name": name, "arguments": arguments,
            "subject": row.subject, "label": title, "effect": gated_effect(name, arguments), "prompt": row.prompt,
            "severity": row.severity, "policy_id": None, "session_key": row.session_key or "",
            "provider": row.backend, "request_kind": "mcp",
            "continuation_capable": bool(row.continuation_capable), "delegated": False,
        },
    }
