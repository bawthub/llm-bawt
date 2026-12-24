"""Who may see and decide another bot's ops approval card (TASK-1609, TASK-1661).

One rule for every approver-facing path: the ``/v1/ops-approvals`` list, the
exact-ID read and resolve, the approver fan-out pump, the delivery claim fence
and the approver chat card. A bot is an eligible approver of a card when, right
now:

* it holds the ``approve_ops`` grant;
* the tag snapshot is available (fail closed when it isn't);
* the card is a first-party ``ops_run`` card of the same user;
* the requester is not a private bot, and did not ask from a private session
  (TASK-4030: the notice would save its words in the approver's chat);
* the requester is not the approver itself.

Exact-ID recovery additionally accepts a fully validated coordinator-owned
release deploy card. A synthetic ``ops`` requester is visible only when its
stored HTTP operator parent was verified; callers must explicitly opt in.
Listing, fanout and history retain their MCP-only defaults.

Masking (``display_args``) is redaction, not authorization: callers check this
first and only then render.
"""
from __future__ import annotations

import json

from ..approval_models import KIND_MCP, OPS_RUN_TOOL
from ..bot_tags import BehaviorTag, grants
from ..bot_tags.facade import BotTags
from ..sessions.persistence import is_private_session
from .approval_continuation_session import approval_origin_session


def is_ops_card(row) -> bool:
    """A first-party ``ops_run`` approval card."""
    return row.request_kind == KIND_MCP and row.tool_name == OPS_RUN_TOOL


def _release_card(row) -> bool:
    # OpsService imports the fanout/eligibility path during initialization.
    # Load the release validator only when a fully initialized route needs it.
    from ..ops.release_approval import is_release_deploy_card

    return is_release_deploy_card(row)


def card_visible(row, *, user_id: str, tags, operator_request: bool = False) -> bool:
    """Same-user/non-private visibility; synthetic ops needs verified linkage.

    ``operator_request`` is only supplied after validating the durable HTTP
    operator parent. It never exempts a known private bot named ``ops``.
    """
    return (row is not None and row.user_id == user_id and tags.available
            and not is_private_session(approval_origin_session(row))
            and (not tags.has(row.bot_id, BehaviorTag.PRIVATE)
                 or (operator_request and _release_card(row) and row.bot_id == "ops"
                     and row.bot_id not in tags.known_bots)))


# TASK-1489: operations only the user decides. No ``approve_ops`` bot can see,
# read or resolve their cards; the user's own approval UI is unaffected.
USER_ONLY_OPERATIONS = frozenset({"llm-bawt.freeze"})


def _card_slugs(row) -> set:
    """Operation slugs a card names: its bound snapshot and its tool arguments."""
    slugs = set()
    for raw, path in ((getattr(row, "operations_snapshot_json", None), ("operation", "slug")),
                      (getattr(row, "tool_arguments_json", None), ("operation",))):
        try:
            value = json.loads(raw or "null")
            for key in path:
                value = value[key]
        except (TypeError, ValueError, KeyError, IndexError):
            continue
        if isinstance(value, str):
            slugs.add(value)
    return slugs


def is_user_only_card(row) -> bool:
    """An ``ops_run`` card for an operation only the user may decide."""
    return row is not None and is_ops_card(row) and bool(_card_slugs(row) & USER_ONLY_OPERATIONS)


def approver_eligible(*, holds: bool, tags, row, approver: str, user_id: str,
                      release_deploy_validated: bool = False, operator_request: bool = False) -> bool:
    """Whether ``approver`` may decide a card; release gates require validation.

    Defaults deliberately preserve the MCP-only fanout/listing contract.
    """
    return (holds and not is_user_only_card(row)
            and card_visible(row, user_id=user_id, tags=tags, operator_request=operator_request)
            and (is_ops_card(row) or (release_deploy_validated and _release_card(row)))
            and row.bot_id != approver)


def holder_and_tags(conn, bot: str):
    """Whether ``bot`` holds ``approve_ops`` now, and the tag snapshot, on ``conn``."""
    return grants.holds_grant(conn, bot, BehaviorTag.APPROVE_OPS), BotTags().snapshot(conn)


def eligible_on(conn, *, approver: str, row, user_id: str) -> bool:
    """``approver_eligible`` evaluated live on ``conn`` (claim fence, pump, history)."""
    holds, tags = holder_and_tags(conn, approver)
    return approver_eligible(holds=holds, tags=tags, row=row, approver=approver, user_id=user_id)
