"""Receipt for a delivery whose policy resets the session: a bot's task or a bare API reset."""
from __future__ import annotations

from uuid import NAMESPACE_URL, uuid5

from .intent import NewSessionIntent, NewSessionResult, Origin
from .reset_proof import ResetProof, require

RESET_POLICIES = frozenset({"reset_retain_history", "reset_without_history"})


class BotPolicyReceipt:
    """Commit one provider-backed reset receipt, never rewriting the task answer."""

    @staticmethod
    def ensure(engine, record) -> NewSessionResult:
        """Prove the exact turn, lineage and provider key, then commit the receipt.

        Raises ResetUnproven naming the failed check, or ReceiptPending.
        """
        require(record.session_policy in RESET_POLICIES and record.delivery_mode == "turn",
                "the delivery did not ask for a reset")
        require(record.reset_status in {"ROTATED", "COMPLETED"} and record.new_session_id,
                "the session was never rotated")
        ack = record.metadata.get("new_session_provider_ack")
        require(isinstance(ack, dict) and ack.get("provider") in {"claude-code", "codex"},
                "the bridge never acknowledged the reset")
        require(ack.get("thread_session_id") == record.new_session_id,
                "the bridge acknowledged another session")
        provider_key = ack.get("provider_session_id")
        raw = record.metadata.get("new_session_intent")
        # A reset-only delivery has one app-authored bubble, not a task answer.
        standalone = isinstance(raw, dict) and raw.get("origin") in {Origin.CONTEXT_API, Origin.SESSION_API}
        if standalone:
            intent = BotPolicyReceipt._standalone_intent(record, raw)
            BotPolicyReceipt._require_standalone_ack(record, ack)
            author, user_id = intent.author, intent.user_id
        else:
            require(isinstance(provider_key, str) and provider_key,
                    "the bridge named no provider session")
            author, user_id = record.author, None
        with engine.begin() as conn:
            proof = ResetProof(conn, record, bot_id=record.target_bot_id, author=author,
                               user_id=user_id, ack=ack)
            row, payload = proof.row, proof.payload
            require(row["transport_accepted_at"] is not None, "the bridge never accepted the delivery")
            require((row["new_session_id"], row["old_session_id"])
                    == (record.new_session_id, record.old_session_id)
                    and proof.new_session_id == record.new_session_id,
                    "the command is not in the new session")
            require(payload.get("assistant_message_id") == row["turn_assistant_id"],
                    "the reply is not the one this delivery reserved")
            messages = payload.get("messages") or []
            if standalone:
                require(payload.get("inter_bot_reset_only") is True
                        and messages == [{"role": "user", "content": "/new"}]
                        and proof.delivery_metadata.get("new_session_intent") == raw,
                        "the delivery is not a bare reset")
            supplied = messages[-1].get("content") if messages and isinstance(messages[-1], dict) else None
            require(supplied and proof.command["content"] == supplied,
                    "the saved command is not the one delivered")
            proof.require_lineage([record.old_session_id] if record.old_session_id else [])
            # A bare reset's first commit must prove the current provider binding.
            # Its receipt stays valid after a normal turn binds the clean session.
            if not (standalone and proof.replayed):
                bound = proof.bound_key(ack["provider"])
                require(bound == provider_key if provider_key else not bound,
                        "the new session is bound to another provider session")
            return proof.complete(
                receipt_id=str(uuid5(NAMESPACE_URL, f"new-session-policy-receipt:{record.id}")),
                bubble_id=None if standalone else str(
                    uuid5(NAMESPACE_URL, f"new-session-policy-message:{record.id}")),
                provider_key=provider_key, old_session_id=record.old_session_id, rotation=True,
            )

    @staticmethod
    def _standalone_intent(record, raw: dict) -> NewSessionIntent:
        from .lifecycle import NewSessionLifecycle

        try:
            intent = NewSessionLifecycle._decode(raw)
        except (TypeError, ValueError):
            intent = None
        require(intent is not None and record.message == "/new" and intent.follow_up is None
                and intent.bot_id == record.target_bot_id and intent.author == record.author
                and intent.expected_session_id
                and intent.expected_session_id == record.old_session_id,
                "the reset request does not match its delivery")
        return intent

    @staticmethod
    def _require_standalone_ack(record, ack: dict) -> None:
        provider_key = ack.get("provider_session_id")
        clean = provider_key is None and ack.get("clean_start") is True
        if record.session_policy == "reset_without_history":
            require(clean, "the bridge did not start clean")
            return
        # Retained history resumes a seeded provider session; retaining an
        # empty history is a clean start the receipt proved seeded nothing.
        require((isinstance(provider_key, str) and provider_key)
                or (clean and ack.get("seeded_count") == 0 and ack.get("seed_digest")),
                "the bridge did not restore the history")
