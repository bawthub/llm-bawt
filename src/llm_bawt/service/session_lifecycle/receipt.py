"""Persist bridge reset evidence, then commit one application-authored receipt.

A model's text or a DELIVERED transport flag alone is never reset evidence.
The bridge's terminal reset acknowledgement is bound to its deterministic
request, delivery, and newly rotated thread before a receipt can be recorded.
"""
from __future__ import annotations

import json
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import text

from agent_bridge.maintenance import is_new_command

from ...memory.session_reset_lineage import SessionResetLineage
from ..chat_message_text import last_user_text
from .intent import NewSessionIntent, NewSessionResult, Origin
from .reset_proof import ResetProof, require, reset_confirmation


class NewSessionReceipt:
    @staticmethod
    def frozen_text(engine, *, turn_id: str) -> str | None:
        """The confirmation a bare reset turn must commit as its only reply.

        The bridge acknowledges, restores and binds the successor before its
        final event, so this text is already settled when the turn ends. A
        follow-up's reply is the model's answer, and a reset without a recorded
        acknowledgement has nothing to confirm: both return None.
        """
        with engine.connect() as conn:
            row = conn.execute(text("""
                SELECT s.session_metadata FROM inter_bot_deliveries d
                JOIN sessions s ON s.id=d.metadata_json->'new_session_provider_ack'->>'thread_session_id'
                WHERE d.turn_id=:turn AND d.delivery_mode='turn'
                  AND (d.payload_json->>'inter_bot_reset_only'='true'
                       OR (d.metadata_json->'new_session_intent'->>'origin'
                               IN ('chat_command', 'scheduler')
                           AND d.payload_json->>'inter_bot_typed_follow_up' IS DISTINCT FROM 'true'))
            """), {"turn": turn_id}).mappings().one_or_none()
        return reset_confirmation(row["session_metadata"]) if row is not None else None

    @staticmethod
    def typed_intent(record) -> NewSessionIntent | None:
        """Reconstruct a persisted typed or scheduled command, not model prose."""
        raw = record.metadata.get("new_session_intent")
        if (not isinstance(raw, dict)
                or raw.get("origin") not in {Origin.CHAT_COMMAND, Origin.SCHEDULER}
                or record.session_policy != "continue"):
            return None
        from .execution import NewSessionExecution
        from .lifecycle import NewSessionLifecycle

        follow_up = NewSessionExecution.typed_follow_up(record.message)
        if not is_new_command(record.message):
            return None
        intent = NewSessionLifecycle._decode(raw)
        if (intent.bot_id != record.target_bot_id or intent.author != record.author
                or intent.follow_up != follow_up):
            raise ValueError("typed reset provenance does not match its delivery")
        return intent

    @staticmethod
    def record_provider_ack(engine, *, request_id: str, bot_id: str, event) -> bool:
        """Store an exact bridge ack before continuing the canonical stream."""
        ack = event.raw.get("new_session_ack") if isinstance(event.raw, dict) else None
        if (not isinstance(ack, dict) or event.run_id != request_id
                or event.provider not in {"claude-code", "codex"}):
            return False
        # A bridge-side seed failure must never become a successful reset.
        if not (ack.get("clean_start") or ack.get("provider_session_id")):
            return False
        if not isinstance(ack.get("thread_session_id"), str) or not ack["thread_session_id"]:
            return False
        digest = ack.get("seed_digest")
        count = ack.get("seeded_count")
        if digest is not None and (
            not isinstance(digest, str) or not digest
            or not isinstance(count, int) or isinstance(count, bool) or count < 0
        ):
            return False
        with engine.begin() as conn:
            result = conn.execute(text("""
                UPDATE inter_bot_deliveries
                SET metadata_json=jsonb_set(metadata_json, '{new_session_provider_ack}',
                                           CAST(:ack AS jsonb)), updated_at=now()
                WHERE status='DISPATCHING' AND delivery_mode='turn'
                  AND inter_bot_deliveries.payload_json->>'inter_bot_bridge_request_id'=:request_id
                  AND target_bot_id=:bot AND user_message_id=:message_id
                  AND metadata_json->'new_session_provider_ack' IS NULL
                  AND (
                    -- The ack names the exact seed it applied; it must be the
                    -- one the app bound to this delivery (TASK-1579). A seeded
                    -- start can never be acknowledged as a clean one.
                    (:seed_digest <> ''
                     AND metadata_json->'new_session_seed'->>'payload_digest'=:seed_digest
                     AND metadata_json->'new_session_seed'->>'count'=CAST(:seeded_count AS text)
                     AND (:seeded_count=0
                          OR (:clean_start=false AND :provider_session_id <> '')))
                    -- Pre-receipt bridges. Claude: a resumable session, or a
                    -- clean start where the app bound no seed. Codex never
                    -- seeded, so only where the app bound no seed.
                    OR (:seed_digest='' AND (
                        (:provider='claude-code'
                         AND ((:clean_start=false AND :provider_session_id <> '')
                              OR (:clean_start=true
                                  AND COALESCE(metadata_json->'new_session_seed'->>'count', '0')='0')))
                        OR (:provider='codex'
                            AND COALESCE(metadata_json->'new_session_seed'->>'count', '0')='0')))
                  )
                  AND (
                    (metadata_json->'new_session_intent'->>'origin'
                       IN ('scheduler', 'chat_command')
                       AND (:provider='claude-code'
                            OR (:provider='codex'
                                AND ((:clean_start=true AND :provider_session_id='')
                                     OR (:provider_session_id <> ''
                                         AND (payload_json->>'inter_bot_typed_follow_up'='true'
                                              OR :seeded_count > 0))))))
                    OR (session_policy IN ('reset_retain_history', 'reset_without_history')
                        AND reset_status='ROTATED' AND :provider IN ('claude-code', 'codex')
                        AND payload_json->>'session_id'=:thread_id
                        AND (
                          :provider_session_id <> ''
                          OR (payload_json->>'inter_bot_reset_only'='true'
                              AND metadata_json->'new_session_intent'->>'origin'
                                  IN ('context_api', 'session_api')
                              AND (session_policy='reset_without_history'
                                   -- Retaining an empty history is a clean start,
                                   -- provable only by a digest-bound receipt.
                                   OR (session_policy='reset_retain_history'
                                       AND :seed_digest <> '' AND :seeded_count=0))
                              AND :clean_start=true AND :provider_session_id='')
                        ))
                  )
            """), {"ack": json.dumps({**ack, "provider": event.provider}),
                    "request_id": request_id, "provider": event.provider,
                    "clean_start": ack.get("clean_start") is True,
                    "thread_id": ack["thread_session_id"],
                    "provider_session_id": str(ack.get("provider_session_id") or ""),
                    "seed_digest": digest or "",
                    "seeded_count": count if digest else -1,
                    "bot": bot_id,
                    "message_id": event.trigger_message_id or ""})
            return bool(result.rowcount)

    @staticmethod
    def ensure(engine, record, intent) -> NewSessionResult:
        """Prove a typed or scheduled reset, then commit its receipt.

        This transaction can be retried after an app crash. The turn already
        committed the app's confirmation as its reply (``frozen_text``); this
        only verifies it. Raises ResetUnproven naming the failed check, or
        ReceiptPending until that reply is in history.
        """
        chat = record.metadata.get("new_session_execution") == "chat"
        ack = record.metadata.get("new_session_provider_ack")
        require(ack is None if chat else isinstance(ack, dict),
                "a chat model's reset has a bridge acknowledgement" if chat
                else "the bridge never acknowledged the reset")
        require(intent.origin in {Origin.SCHEDULER, Origin.CHAT_COMMAND},
                "the reset was neither typed nor scheduled")
        with engine.begin() as conn:
            proof = ResetProof(conn, record, bot_id=intent.bot_id, author=intent.author,
                               user_id=intent.user_id, ack=ack)
            require((proof.delivery_metadata.get("new_session_execution") == "chat") == chat,
                    "the reset ran another way")
            require(proof.command["content"].strip() == record.message,
                    "the saved command is not the one delivered")
            new_id = proof.new_session_id
            require(new_id and new_id != intent.expected_session_id,
                    "the command is still in the old session")
            require(chat or new_id == ack.get("thread_session_id"),
                    "the bridge acknowledged another session")
            predecessor = intent.expected_session_id
            if intent.origin is Origin.CHAT_COMMAND:
                predecessor = NewSessionReceipt._typed_predecessor(proof)
            provider_key = (NewSessionReceipt._require_stateless(proof) if chat
                            else NewSessionReceipt._provider_key(proof, ack, intent))
            if intent.follow_up is not None:
                NewSessionReceipt._require_follow_up(proof, intent, chat, provider_key)
            return proof.complete(
                receipt_id=str(uuid5(NAMESPACE_URL, f"new-session-receipt:{record.id}")),
                bubble_id=None if intent.follow_up is None else str(
                    uuid5(NAMESPACE_URL, f"new-session-typed-follow-up:{record.id}")),
                provider_key=provider_key, old_session_id=predecessor, rotation=False,
            )

    @staticmethod
    def _typed_predecessor(proof) -> str | None:
        """The session this command rotated, proven by its claim and lineage.

        WAIT commands may sit behind another /new: the predecessor observed at
        enqueue is not the one this delivery rotates. Require the claim-time
        binding and the rotation's durable successor link to agree; SKIP
        scheduler fences stay unchanged.
        """
        require(proof.new_session_id == SessionResetLineage.delivery_successor_id(proof.record.id),
                "another reset made the new session")
        claim = proof.delivery_metadata
        predecessor = claim.get("new_session_claim_predecessor_id")
        require("new_session_claim_predecessor_id" in claim
                and (predecessor is None or (isinstance(predecessor, str) and predecessor)),
                "the claim did not record the previous session")
        proof.require_lineage([predecessor] if predecessor else [])
        return predecessor

    @staticmethod
    def _require_stateless(proof) -> None:
        """A stateless chat model has no provider session or reset ack.

        Its proof is the keyed lineage and exact completed transcript.
        """
        require(not proof.metadata.get("agent_session_keys"),
                "a chat model's new session is bound to a provider session")

    @staticmethod
    def _provider_key(proof, ack: dict, intent) -> str | None:
        provider, key = ack.get("provider"), ack.get("provider_session_id")
        require(provider in {"claude-code", "codex"}, "the bridge is not a known provider")
        bound = proof.bound_key(provider)
        if not key:
            # A clean reset defers provider minting until the next turn;
            # a stale key on the successor disproves the fresh binding.
            require(ack.get("clean_start") is True, "the bridge named no provider session")
            require(not bound, "the new session is bound to another provider session")
            return key
        if provider == "codex" and intent.follow_up is None:
            # Bare Codex /new mints a thread only to restore a seed
            # (TASK-1579); that key is proof only when the ack names
            # the exact non-empty seed this delivery bound (TASK-1787).
            seed = proof.delivery_metadata.get("new_session_seed")
            require(isinstance(seed, dict) and type(seed.get("count")) is int and seed["count"] > 0
                    and isinstance(seed.get("payload_digest"), str) and seed["payload_digest"]
                    and ack.get("seed_digest") == seed["payload_digest"]
                    and ack.get("seeded_count") == seed["count"],
                    "the bridge did not restore this reset's history")
        require(bound == key, "the new session is bound to another provider session")
        return key

    @staticmethod
    def _require_follow_up(proof, intent, chat: bool, provider_key) -> None:
        """The turn answered the task typed after /new; its receipt is a separate message."""
        from .execution import NewSessionExecution

        command = last_user_text(proof.payload.get("messages"))
        require(proof.payload.get("inter_bot_typed_follow_up") is True
                and isinstance(command, str) and command == proof.command["content"]
                and NewSessionExecution.typed_follow_up(command) == intent.follow_up,
                "the task sent is not the one typed")
        if chat:
            proof.require_bot_reply()
        else:
            require(isinstance(provider_key, str) and provider_key,
                    "the bridge named no provider session")
