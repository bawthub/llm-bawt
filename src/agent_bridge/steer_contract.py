"""Wire contract for app-rendered steer prompts (TASK-1300).

Every model-facing word of a steer comes from the prompt registry
(``chat.steer.next_aside`` and ``chat.steer.interrupt_replacement``). The app
renders them, because only the app can read the registry, and sends the
results on ``chat.steer``. The bridge adds no wording of its own.

``chat.steer`` fields:

``framed_message``
    The exact text the model receives. On ``priority=next`` it is the CLI
    command content. On ``priority=now`` it is the whole replacement query.
``interrupt_item``
    ``priority=next`` only: this message rendered as one item of an
    interruption. If an escalation later sweeps the command, the bridge replays
    this string. It is rendered when the steer is sent because only the app
    knows the sender's label.
``next_frame``
    ``priority=next`` only: the frame of ``framed_message`` with
    :data:`STEER_ITEMS_SLOT` in the place of the message. Messages that wait
    together reach the model as one (TASK-5186): the bridge fills this with
    their interrupt items, in send order (:func:`render_together`). ``spoken``
    is ``"1"`` when the user said the message on a call; its frame then wins.
``interrupt_frame``
    Escalation only: the ``chat.steer.interrupt_replacement`` frame, rendered
    with :data:`STEER_ITEMS_SLOT` in the place of its item list. The bridge
    substitutes the swept items, in send order, joined with
    :data:`STEER_ITEMS_SEPARATOR`.

``attachments``
    Optional JSON list of images that ride the steer (TASK-774), in the same
    ``{"mimeType": "image/...", "content": "<base64>"}`` form a normal send
    carries. Sent only to a run pinned with the ``images`` steer capability;
    :func:`parse_steer_attachments` is the bridge-side reader.

``system``-origin steers (the quiesce request) are already final registry
text: ``message`` is sent verbatim and the fields are optional. For any other
origin a bridge that gets no framing refuses with :data:`STEER_UNFRAMED`
before anything reaches the CLI.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

FRAMED_MESSAGE_FIELD = "framed_message"
INTERRUPT_ITEM_FIELD = "interrupt_item"
NEXT_FRAME_FIELD = "next_frame"
SPOKEN_FIELD = "spoken"
INTERRUPT_FRAME_FIELD = "interrupt_frame"
ATTACHMENTS_FIELD = "attachments"
# TASK-3406: app-owned JSON ({content, session_id, attachment_ids}) for a user
# ``next`` steer. The bridge keeps it opaque and returns it only on a
# ``stop_sweep`` cancellation, so the app can queue the message as the next
# turn without waiting for its own history write.
READMIT_FIELD = "readmit"
# TASK-4901: on a cancel's reply. The whole message taken back, in the same form,
# or null when the run doesn't have it.
TAKEN_BACK_FIELD = "taken_back"
# TASK-3806: "1" on a ``bot``-origin steer (a durable delivery) whose message
# the user wrote, e.g. speech on a call. The delivery row still settles it, but
# the user may interrupt for it or cancel it like a message they typed.
USER_AUTHORED_FIELD = "user_authored"
# TASK-4901: on a user's ``next`` steer that may share a message with their next
# one. The value names their waiting message it was drawn as part of, or is
# JOIN_ANY (whichever waits) or JOIN_NONE (drawn by itself; a later one may still
# join it). The reply's ``joined_to`` names the message it joined (null when that
# one isn't the newest waiting) and ``duplicate`` marks a repeat of an
# id the run already has. A joined message's lifecycle events carry
# ``joined_to`` too; the message it joined speaks for both.
JOIN_FIELD = "join"
JOIN_ANY = "any"
JOIN_NONE = "none"

# Bounds on steer images; the app refuses beyond them before any RPC.
MAX_STEER_IMAGES = 8

STEER_ITEMS_SLOT = "<<steer_items>>"
STEER_ITEMS_SEPARATOR = "\n\n"

STEER_UNFRAMED = "steer_unframed"

# The run already handed its final ResultMessage to the send handler and is
# finalizing or tearing down (TASK-1344). Nothing can serve a steer there: the
# CLI would run it as an unseen follow-up. Raised before anything reaches the
# CLI, so it is a definite non-delivery; callers send the message as a fresh
# turn, the same as a steer to an idle bot.
STEER_RUN_FINISHING = "run_finishing"

# TASK-1243: the run's backend cannot steer at all, or
# can steer but not with the asked priority (``now``, escalate, cancel of a
# queued message). Refused before anything reaches the model, by the app from
# the run's pinned capabilities (``llm_bawt.steer_capabilities``) or by the
# bridge as its backstop, so both are definite non-deliveries: callers send
# the message as a fresh turn.
STEER_UNSUPPORTED_TRANSPORT = "steer_unsupported_transport"
STEER_PRIORITY_UNSUPPORTED = "steer_priority_unsupported"
# TASK-774: the run steers but cannot take images with it. Definite: the
# caller sends the message (with its images) as the next turn instead.
STEER_IMAGES_UNSUPPORTED = "steer_images_unsupported"
# App-side, before any RPC: something attached is not a picture (a PDF, say) or
# no longer resolves. A turn of its own takes files too.
STEER_ATTACHMENT_UNRESOLVED = "steer_attachment_unresolved"
STEER_CAPABILITY_REFUSALS = frozenset(
    {STEER_UNSUPPORTED_TRANSPORT, STEER_PRIORITY_UNSUPPORTED, STEER_IMAGES_UNSUPPORTED}
)

# ``steer_lifecycle`` event states (the CLI's ``command_lifecycle`` frames,
# plus the bridge's own ``uncertain``) and the rejection proofs that a
# command can never run. Published by ``claude_code_bridge.active_run``;
# the app re-queues a bot delivery only on a proven rejection.
LIFECYCLE_STARTED = frozenset({"started", "completed"})
LIFECYCLE_REJECTED = frozenset({"cancelled", "discarded", "refused"})
LIFECYCLE_UNCERTAIN = "uncertain"
PROOF_CLI_TERMINAL = "cli_terminal"
PROOF_SWEEP_RECEIPT = "sweep_receipt"
NOT_RUN_PROOFS = frozenset({PROOF_CLI_TERMINAL, PROOF_SWEEP_RECEIPT})
# TASK-3406: a user's queued steer that Stop's sweep proved never started.
# Distinct from the user's own Cancel: the app runs it as the next turn.
PROOF_STOP_SWEEP = "stop_sweep"
# TASK-3806: the user cancelled their own durable steer before it started. Not
# in NOT_RUN_PROOFS: the app cancels the delivery instead of re-queueing it.
PROOF_USER_CANCEL = "user_cancel"


def render_interrupt(frame: str, items: list[str]) -> str:
    """Fill an app-rendered interruption frame with its swept items."""
    if STEER_ITEMS_SLOT not in frame:
        raise RuntimeError(STEER_UNFRAMED)
    return frame.replace(STEER_ITEMS_SLOT, STEER_ITEMS_SEPARATOR.join(items))


class WaitingMessage(Protocol):
    """What :func:`render_together` needs of a message a bridge still holds."""

    framed: str
    item: str
    frame: str
    spoken: bool


def render_together(waiting: Sequence[WaitingMessage]) -> str:
    """The one text for every message waiting for the model (TASK-5186).

    A message by itself goes exactly as the app framed it. Several share one
    frame, each naming its sender; a spoken one's frame wins, because the
    caller hears nothing until the bot answers.
    """
    if len(waiting) == 1:
        return waiting[0].framed
    framed_by = next((one for one in reversed(waiting) if one.spoken), waiting[-1])
    return render_interrupt(framed_by.frame, [one.item for one in waiting])


def parse_steer_attachments(raw: str | None) -> list[dict]:
    """The steer's images from the ``attachments`` field (empty when absent).

    Raises ``ValueError`` on a malformed payload, so the steer is refused
    rather than delivered without the images the sender attached.
    """
    if not raw:
        return []
    import json

    try:
        items = json.loads(raw)
    except ValueError as exc:
        raise ValueError("chat.steer attachments are not valid JSON") from exc
    if not isinstance(items, list) or len(items) > MAX_STEER_IMAGES:
        raise ValueError("chat.steer attachments must be a list of at most %d images" % MAX_STEER_IMAGES)
    images: list[dict] = []
    for item in items:
        mime = item.get("mimeType") if isinstance(item, dict) else None
        content = item.get("content") if isinstance(item, dict) else None
        if not (isinstance(mime, str) and mime.startswith("image/") and isinstance(content, str) and content):
            raise ValueError("chat.steer attachment must be an image with base64 content")
        images.append({"mimeType": mime, "content": content})
    return images
