"""One agent reset preparation sequence for streaming and nonstreaming turns.

Admission and durable reset-policy rotation already happened under the target
lock. This step assembles continuity before a typed /new rotates its durable
thread, then resolves the exact successor for the provider command.
"""
from __future__ import annotations

import logging
from copy import copy
from dataclasses import dataclass
from typing import Any

from agent_bridge.continuity import RESET_CONFIRMATION
from agent_bridge.maintenance import is_new_command, new_command_follow_up

from .intent import Continuity, Origin


@dataclass(frozen=True)
class AgentResetPlan:
    """Execution semantics; durable caller provenance remains on the delivery."""

    continuity: Continuity
    predecessor_session_id: str | None
    rotate_here: bool
    # TASK-3279: set when the previous turn ended near the compact threshold;
    # the turn then runs as a configured /new carrying the message unchanged.
    auto: Any = None

    @classmethod
    def from_request(cls, request: Any, user_prompt: str,
                     thread_binding: dict | None) -> AgentResetPlan | None:
        policy = getattr(request, "inter_bot_session_policy", None)
        if policy and policy != "continue":
            modes = {
                "reset_retain_history": Continuity.RETAIN,
                "reset_without_history": Continuity.CLEAN,
            }
            if policy not in modes:
                raise ValueError(f"unsupported reset policy: {policy}")
            return cls(modes[policy],
                       getattr(request, "inter_bot_seed_session_id", None), False)
        if (is_new_command(user_prompt)
                and not (thread_binding or {}).get("explicit_thread")):
            return cls(Continuity.CONFIGURED,
                       (thread_binding or {}).get("thread_session_id"), True)
        return None


@dataclass(frozen=True)
class PreparedNewSession:
    seed_messages: list | None
    thread_binding: dict | None
    rotated_id: str | None
    bridge_reset_action: str | None = None
    bridge_prompt: str | None = None
    # The one scope this configured /new summarized and seeded with; None when
    # no configured /new ran or the bot setting could not be resolved.
    history_scope: str | None = None
    # TASK-851: False when this reset deliberately carries no history (clean
    # reset or a prompt-owned seed), so an empty seed is not a starved one.
    report_empty_seed: bool = True
    # TASK-3279: the automatic fresh-session decision this turn executed.
    auto_new: Any = None
    # TASK-3395: the /new size this seed was built with (label, cap, clamped).
    seed_size: dict | None = None


@dataclass(frozen=True)
class PreparedChatSession:
    """A claimed stateless-chat reset, bound to its durable successor."""

    session_id: str
    follow_up: str | None
    # Set only after the owner-bound backend has COMMITTED this keyed rotation.
    # Neither request.session_id nor a guessed deterministic successor is proof.
    _service_owner: tuple[str, str, str] | None = None
    # TASK-3394: the automatic fresh-session decision this turn executed.
    auto_new: Any = None
    # TASK-3395: the app-authored reply to a bare /new, from the seed recorded
    # on the successor (the durable receipt checks the same text).
    confirmation: str = RESET_CONFIRMATION

    def service_turn_capability(
        self, *, bot_id: str, user_id: str, turn_id: str, trigger_message_id: str,
    ) -> str | None:
        """Reuse the existing signed format for this committed native reset only.

        This remains inside runtime SERVICE envelopes, never agent/task headers.
        A signing failure preserves the authoritative ownership-query fallback.
        """
        if self._service_owner != (self.session_id, bot_id, user_id):
            return None
        from ...task_turn_context import mint_task_turn_context

        try:
            return mint_task_turn_context(
                session_id=self.session_id, bot_id=bot_id, user_id=user_id,
                turn_id=turn_id, trigger_message_id=trigger_message_id,
            )
        except Exception:
            from ..logging import get_service_logger

            get_service_logger(__name__).warning("Could not sign committed chat reset context")
            return None


@dataclass
class NativeSelectedHistory:
    """One HTTP admission row and ONE capability for two native history windows.

    Never attached to a cached LLMBawt/MemoryClient, forwarded to inference, or
    renewed from a stale row. An expired supplied token reaches the existing
    service-envelope validation unchanged (and therefore fails closed).
    """

    owner: tuple[str, str, str]
    capability: str | None
    turn_id: str
    trigger_message_id: str
    _next_phase: str = "initial"

    @staticmethod
    def _matches(request: Any, llm_bawt: Any, owner: tuple, *,
                 bot_id: str, user_id: str, check_override: bool) -> bool:
        # No normalization here: disagreement with routing/principals disables
        # only the shortcut, never changes the destination or admission rules.
        if (not isinstance(owner, tuple) or len(owner) != 3
                or not all(isinstance(value, str) and value and value == value.strip() for value in owner)
                or owner != (getattr(request, "session_id", None), bot_id, user_id)
                or getattr(request, "bot_id", None) not in (None, bot_id)
                or getattr(request, "user", None) not in (None, user_id)):
            return False
        if any(getattr(request, name, None) for name in (
            "_internal_inter_bot_sender_id", "_internal_approval_claim",
            "inter_bot_delivery_id", "inter_bot_turn_id", "inter_bot_bridge_request_id",
            "inter_bot_claim_token", "inter_bot_timeout_seconds", "inter_bot_session_policy",
            "inter_bot_seed_session_id", "inter_bot_reset_only", "inter_bot_typed_follow_up",
            "parent_turn_id", "answered_question_id", "continuation_payload",
        )):
            return False
        model_type = llm_bawt.client.model_definition.get("type")
        if not model_type or model_type in ("agent_backend", "claude-code"):
            return False
        if check_override and getattr(llm_bawt, "_session_id_override", None) != owner[0]:
            return False
        history = getattr(llm_bawt, "history_manager", None)
        backend = getattr(history, "_db_backend", None)
        # Unknown adapters have no captured owner; a request alone cannot attest
        # one. The MCP adapter exposes its immutable ServicePrincipal here.
        if (getattr(backend, "bot_id", None), getattr(backend, "user_id", None)) != owner[1:]:
            return False
        for target in (llm_bawt, history):
            if (getattr(target, "bot_id", bot_id), getattr(target, "user_id", user_id)) != owner[1:]:
                return False
        memory_client = getattr(backend, "_memory_client", None)
        if memory_client is not None:
            from ...bot_access.service import ServicePrincipal

            principal = getattr(memory_client, "_service_principal", None)
            if (not isinstance(principal, ServicePrincipal)
                    or (principal.bot_id, principal.user_id) != owner[1:]
                    or (memory_client.bot_id, memory_client.user_id) != owner[1:]):
                return False
        return True

    @classmethod
    def take(cls, request: Any, llm_bawt: Any, *, bot_id: str, user_id: str,
             turn_id: str, trigger_message_id: str, is_agent_backend: bool,
             admission_claim: Any) -> NativeSelectedHistory | None:
        """Consume after effective model/tuple and ordinary admission resolve."""
        owner = getattr(request, "_http_selected_session_owner", None)
        request._http_selected_session_owner = None
        if (is_agent_backend or admission_claim is not None
                or not cls._matches(request, llm_bawt, owner,
                                    bot_id=bot_id, user_id=user_id, check_override=False)):
            return None
        from ...task_turn_context import mint_task_turn_context

        try:
            capability = mint_task_turn_context(
                session_id=owner[0], bot_id=bot_id, user_id=user_id,
                turn_id=turn_id, trigger_message_id=trigger_message_id,
            )
        except Exception:
            from ..logging import get_service_logger

            get_service_logger(__name__).warning("Could not sign HTTP selected history context")
            capability = None  # no retry at the final window
        return cls(owner, capability, turn_id, trigger_message_id)

    def history_context(self, request: Any, llm_bawt: Any, *, phase: str,
                        bot_id: str, user_id: str, turn_id: str, trigger_message_id: str):
        """Validate the actual destination and lifecycle at EACH history window."""
        from ...bot_access.service import bind_service_turn

        valid = (
            phase == self._next_phase and phase in ("initial", "final")
            and (turn_id, trigger_message_id) == (self.turn_id, self.trigger_message_id)
            and self._matches(request, llm_bawt, self.owner,
                              bot_id=bot_id, user_id=user_id, check_override=True)
        )
        self._next_phase = "final" if valid and phase == "initial" else "done"
        return bind_service_turn(self.capability if valid else None,
                                 _native_selected=valid and self.capability is not None)


class NewSessionExecution:
    @staticmethod
    def prepare_chat(
        service: Any, llm_bawt: Any, request: Any, *, bot_id: str,
        user_id: str, user_prompt: str,
    ) -> PreparedChatSession | None:
        """Summarize and rotate a claimed continuous chat /new, or the idle gap.

        The same durable delivery ID fences rotation and receipt. A selected
        archived thread treats /new as text, just like the agent path.
        """
        if getattr(request, "session_id", None):
            return None
        if not is_new_command(user_prompt):
            return NewSessionExecution._prepare_chat_auto(
                service, llm_bawt, request, bot_id=bot_id, user_id=user_id,
                user_prompt=user_prompt,
            )
        delivery_id = getattr(request, "inter_bot_delivery_id", None)
        if not delivery_id or not getattr(request, "inter_bot_claim_token", None):
            raise ValueError("chat /new requires a claimed durable delivery")
        from ..agent_new_rotation import delivery_new_predecessor
        from ...memory.session_reset_lineage import SessionResetLineage

        backend = getattr(getattr(llm_bawt, "history_manager", None), "_db_backend", None)
        get_session = getattr(backend, "get_session", None)
        if not callable(get_session):
            raise ValueError("chat /new cannot inspect its keyed successor")
        already_rotated = get_session(SessionResetLineage.delivery_successor_id(delivery_id)) is not None
        predecessor = delivery_new_predecessor(
            llm_bawt, bot_id=bot_id, user_id=user_id, delivery_id=delivery_id,
        )
        if predecessor is None and not already_rotated:
            getter = getattr(backend, "get_active_session", None)
            if not callable(getter):
                raise ValueError("chat /new cannot resolve its outgoing thread")
            active = getter(bot_id=bot_id, user_id=user_id)
            predecessor = (active or {}).get("id")
        if predecessor and not already_rotated:
            service._maybe_summarize_on_new(
                llm_bawt, bot_id, user_prompt,
                thread_binding={"thread_session_id": predecessor},
            )
        # TASK-3395: the seed this session starts from, selected like an
        # agent's (including a /new size) before rotation clears the pool.
        seed = None if already_rotated else NewSessionExecution._chat_seed(
            service, llm_bawt, bot_id, user_prompt,
        )
        successor = service._rotate_chat_session(
            llm_bawt, bot_id, idempotency_key=delivery_id,
            working_memory_mode=NewSessionExecution.working_memory_mode(service, delivery_id),
        )
        if successor != SessionResetLineage.delivery_successor_id(delivery_id):
            raise RuntimeError("chat /new did not bind its keyed successor")
        if seed is not None:
            from ..session_continuity import record_session_continuity

            record_session_continuity(
                llm_bawt, {"thread_session_id": successor}, seed["messages"],
                bot_id=bot_id, user_id=user_id, seed_size=seed["stats"].get("seed_size"),
                delivered=True,
            )
        # Rotation parameters come from the backend's captured owner, not the
        # request. Only that exact owner can attest the committed successor.
        # Unknown adapters retain the secure per-write ownership lookup.
        owner = (
            (successor, bot_id, user_id)
            if (getattr(backend, "bot_id", None), getattr(backend, "user_id", None))
            == (bot_id, user_id) else None
        )
        return PreparedChatSession(
            session_id=successor,
            follow_up=NewSessionExecution.typed_follow_up(user_prompt),
            _service_owner=owner,
            confirmation=NewSessionExecution._chat_confirmation(backend, successor),
        )

    @staticmethod
    def _chat_seed(service: Any, llm_bawt: Any, bot_id: str, user_prompt: str) -> dict | None:
        """A chat /new's continuity seed, as the agent seed builder selects it.

        A chat bot's first turn assembles the same rows inline; this records
        them (and any /new size, which its later turns read back) so the
        receipt reports what carried over. None when it cannot be built: the
        reset still runs, with the plain receipt.
        """
        from agent_bridge.maintenance import parse_new_command
        from ..routes.history import build_context_seed

        command = parse_new_command(user_prompt)
        try:
            return build_context_seed(
                bot_id, None, service, llm_bawt=llm_bawt,
                seed_size=command.seed if command else None,
            )
        except Exception:
            logging.getLogger(__name__).warning(
                "chat /new seed record failed for bot=%s", bot_id, exc_info=True,
            )
            return None

    @staticmethod
    def _chat_confirmation(backend: Any, session_id: str) -> str:
        """The receipt text the durable receipt will check, from the same record."""
        from .receipt import reset_confirmation

        getter = getattr(backend, "get_session", None)
        try:
            row = getter(session_id) if callable(getter) else None
        except Exception:
            row = None
        if not isinstance(row, dict):
            return RESET_CONFIRMATION
        return reset_confirmation(row.get("session_metadata"))

    @staticmethod
    def _prepare_chat_auto(
        service: Any, llm_bawt: Any, request: Any, *, bot_id: str,
        user_id: str, user_prompt: str,
    ) -> PreparedChatSession | None:
        """TASK-3394: the idle-gap fresh session, decided like an agent's.

        The turn runs exactly like a typed ``/new <message>``: summarize the
        outgoing session, rotate, answer the message in the new session. A
        delivered message rotates keyed to its delivery, so a redispatch
        lands in the same successor instead of rotating twice.
        """
        if (user_prompt or "").lstrip().startswith("/"):
            return None
        from .auto_new import auto_new_source_allowed, fresh_session_due

        if not auto_new_source_allowed(service, request):
            return None
        backend = getattr(getattr(llm_bawt, "history_manager", None), "_db_backend", None)
        from .auto_new import AutoNewDecision

        delivery_id = getattr(request, "inter_bot_delivery_id", None) or None
        successor = None
        decision = None
        if delivery_id:
            from ...memory.session_reset_lineage import SessionResetLineage

            get_session = getattr(backend, "get_session", None)
            keyed = SessionResetLineage.delivery_successor_id(delivery_id)
            if callable(get_session) and get_session(keyed) is not None:
                successor = keyed  # an earlier attempt already rotated
                decision = AutoNewDecision(0, 0, 0, 0, None, reason="idle_gap")
        if successor is None:
            decision = fresh_session_due(
                service, llm_bawt, bot_id=bot_id, user_id=user_id,
                backend_name="", thread_binding=None, is_agent=False,
            )
            if decision is None:
                return None
            getter = getattr(backend, "get_active_session", None)
            active = getter(bot_id=bot_id, user_id=user_id) if callable(getter) else None
            predecessor = (active or {}).get("id")
            if predecessor:
                service._maybe_summarize_on_new(
                    llm_bawt, bot_id, "/new",
                    thread_binding={"thread_session_id": predecessor},
                )
            from ...working_memory.session_state import PINNED

            successor = service._rotate_chat_session(
                llm_bawt, bot_id, working_memory_mode=(
                    NewSessionExecution.working_memory_mode(service, delivery_id)
                    if delivery_id else PINNED
                ),
                **({"idempotency_key": delivery_id} if delivery_id else {}),
            )
            if not successor:
                return None  # rotation failed and was logged; keep the session
            logging.getLogger(__name__).info(
                "idle-gap new session for chat bot=%s after %ss -> %s",
                bot_id, int(decision.idle_seconds or 0), successor,
            )
        owner = (
            (successor, bot_id, user_id)
            if (getattr(backend, "bot_id", None), getattr(backend, "user_id", None))
            == (bot_id, user_id) else None
        )
        return PreparedChatSession(
            session_id=successor, follow_up=user_prompt, _service_owner=owner,
            auto_new=decision,
        )

    @staticmethod
    def working_memory_mode(service: Any, delivery_id: str | None) -> str:
        """The successor mode of a durable /new, from its own persisted intent.

        Read like ``scheduled_history_scope``: only the server-stamped
        ``new_session_intent`` decides (docs/WORKING_MEMORY.md 10.1), never a
        request field. A /new without a delivery, or a bare harness client
        without a durable store, is a human /new and pins (N1).
        """
        from ...working_memory.session_state import PINNED
        from .lifecycle import NewSessionLifecycle

        if not delivery_id:
            return PINNED
        dispatcher = getattr(service, "_inter_bot_dispatcher", None)
        if dispatcher is None:
            return PINNED
        record = dispatcher.store.get(delivery_id)
        if record is None:
            raise ValueError("durable /new delivery is missing")
        return NewSessionLifecycle.working_memory_mode(record.metadata, record.session_policy)

    @staticmethod
    def scheduled_history_scope(service: Any, delivery_id: str | None) -> str | None:
        """A scheduled /new's continuity override, from its own durable intent.

        The scope comes only from the server-stamped ``new_session_intent``
        policy snapshot persisted at admission, never from request fields, so
        a later parameter edit or a public caller cannot change what an
        admitted reset carries. Every non-scheduler /new returns ``None``.
        """
        if not delivery_id:
            return None
        dispatcher = getattr(service, "_inter_bot_dispatcher", None)
        if dispatcher is None:
            # Bare harness clients have no durable store; deployed /new
            # deliveries are always dispatched through one.
            return None
        record = dispatcher.store.get(delivery_id)
        if record is None:
            raise ValueError("durable /new delivery is missing")
        raw = record.metadata.get("new_session_intent")
        if not isinstance(raw, dict) or raw.get("origin") != Origin.SCHEDULER:
            return None
        from .lifecycle import NewSessionLifecycle

        parameters = NewSessionLifecycle._decode(raw).scheduler_parameters
        return parameters.history_scope_override if parameters else None

    @staticmethod
    def typed_follow_up(user_prompt: str) -> str | None:
        """Parse an actual /new command, never a /newspaper-style task."""
        return new_command_follow_up(user_prompt)

    @staticmethod
    def bridge_messages(
        messages: list, bridge_prompt: str | None, original_command: str,
    ) -> list:
        """Keep the visible command and any model-only prefix/suffix separate."""
        if bridge_prompt is None:
            return messages
        if not messages or getattr(messages[-1], "role", None) != "user":
            raise ValueError("typed reset follow-up has no outbound user message")
        task = copy(messages[-1])
        start = task.content.find(original_command)
        if start < 0:
            raise ValueError("typed reset follow-up lost its original command")
        task.content = (task.content[:start] + bridge_prompt
                        + task.content[start + len(original_command):])
        return [*messages[:-1], task]

    @staticmethod
    def prepare_agent(
        service: Any, llm_bawt: Any, request: Any, *, bot_id: str,
        user_prompt: str, model_alias: str, thread_binding: dict | None,
        delivery_id: str | None, backend_name: str,
        prompt_record: Any = None, is_agent: bool = True,
    ) -> PreparedNewSession:
        plan = AgentResetPlan.from_request(request, user_prompt, thread_binding)
        if (plan is None and is_agent and not prompt_record and not delivery_id
                and not user_prompt.lstrip().startswith("/")):
            from .auto_new import (
                auto_new_source_allowed, fresh_session_due, replayed_auto_new, sent_by_person,
            )

            # TASK-3303: any source but retries/setup rotates. A delivery's
            # rotation is keyed to that delivery (like a delivered /new), so
            # a redispatch replays the same reset instead of a second one.
            inbound = getattr(request, "inter_bot_delivery_id", None)
            auto_user = getattr(llm_bawt, "user_id", None) or getattr(request, "user", None) or ""
            decision = None
            if auto_new_source_allowed(service, request):
                replay = replayed_auto_new(
                    service, llm_bawt, bot_id=bot_id, user_id=auto_user,
                    delivery_id=inbound, backend_name=backend_name,
                ) if inbound else None
                if replay is not None:
                    thread_binding, decision = replay
                else:
                    decision = fresh_session_due(
                        service, llm_bawt, bot_id=bot_id, user_id=auto_user,
                        backend_name=backend_name, thread_binding=thread_binding,
                        is_agent=True, from_person=sent_by_person(service, request),
                    )
            if decision is not None:
                delivery_id = inbound or None
                plan = AgentResetPlan(
                    Continuity.CONFIGURED,
                    (thread_binding or {}).get("thread_session_id"), True, auto=decision,
                )
                logging.getLogger(__name__).info(
                    "auto /new for bot=%s (%s): last turn ended at %s%% of compact "
                    "threshold %s, idle %ss",
                    bot_id, decision.reason, decision.percent_used,
                    decision.compact_threshold, int(decision.idle_seconds or 0),
                )
        typed_task = (
            NewSessionExecution.typed_follow_up(user_prompt)
            if delivery_id and getattr(request, "inter_bot_typed_follow_up", False)
            and plan and plan.rotate_here else None
        )
        if getattr(request, "inter_bot_typed_follow_up", False) and typed_task is None:
            raise ValueError("typed reset follow-up has invalid admission provenance")
        if typed_task is not None and backend_name not in {"claude-code", "codex"}:
            raise ValueError("typed reset follow-up needs a supported agent bridge")
        # Resolve one concrete scope per configured /new and hand the same value
        # to the summarize gate, the seed and the continuity receipt, so a
        # concurrent bot-setting edit cannot split them. Only a scheduled reset
        # can override the bot's scope. If the bot setting cannot be resolved to
        # a canonical scope, None keeps each consumer's established fallback.
        reset_scope = None
        if plan and plan.continuity is not Continuity.CLEAN and not prompt_record:
            from ...setting_definitions import HISTORY_SCOPES
            from ...utils.history import effective_history_scope

            if plan.continuity is Continuity.CONFIGURED:
                reset_scope = NewSessionExecution.scheduled_history_scope(service, delivery_id)
            try:
                resolved = effective_history_scope(llm_bawt.config_resolver, reset_scope)
            except Exception:
                resolved = None
            if resolved in HISTORY_SCOPES:
                reset_scope = resolved
        # Both configured /new and retained bot resets summarize the outgoing
        # thread before building a seed. The latter was already rotated at claim,
        # so point the summarizer at the fenced predecessor rather than the new
        # active session. Clean resets never inject either raw or summary context.
        if (plan and plan.continuity is not Continuity.CLEAN
                and (plan.rotate_here or plan.predecessor_session_id)):
            predecessor = (
                {"thread_session_id": plan.predecessor_session_id}
                if plan.predecessor_session_id else thread_binding
            )
            summarized = service._maybe_summarize_on_new(
                llm_bawt, bot_id, "/new", thread_binding=predecessor,
                history_scope=reset_scope,
            )
            # TASK-1216: a summaries-only seed cannot carry the just-ended
            # session until its summary lands. If the bounded summarize did not
            # finish, seed that turn with raw recent turns too, so the session
            # is never silently dropped. The bot's setting is untouched.
            if summarized is False and reset_scope == "summaries":
                logging.getLogger(__name__).warning(
                    "/new summary not ready for bot=%s; seeding raw recent "
                    "turns alongside summaries for this reset", bot_id,
                )
                reset_scope = "inline+summaries"
        from ..routes.history import build_context_seed, maybe_build_session_seed

        if prompt_record:
            from ..prompt_execution import build_prompt_seed

            seed = build_prompt_seed(service, llm_bawt, thread_binding)
        elif plan and plan.continuity is Continuity.RETAIN:
            seed = (
                build_context_seed(
                    bot_id, model_alias, service,
                    session_id=plan.predecessor_session_id, llm_bawt=llm_bawt,
                    history_scope=reset_scope,
                ).get("messages", [])
                if plan.predecessor_session_id else []
            )
        elif plan and plan.continuity is Continuity.CLEAN:
            seed = []
        else:
            # An automatic reset seeds exactly like a typed /new; only the
            # seed builder sees the command, the outbound prompt is unchanged.
            seed = maybe_build_session_seed(
                llm_bawt, bot_id, model_alias,
                "/new" if plan and plan.auto else user_prompt, service,
                thread_binding=thread_binding,
                history_scope=reset_scope,
            )
        seed_size = None
        if seed is not None and plan and not plan.auto and not prompt_record:
            from agent_bridge.maintenance import parse_new_command

            command = parse_new_command(user_prompt)
            if command and command.seed:
                assembly = getattr(llm_bawt.history_manager, "last_assembly", None) or {}
                seed_size = {**command.seed.to_dict(), **(assembly.get("seed_size") or {})}
        if is_agent and plan:
            # The seed is final here; bind it before any rotation side effect.
            NewSessionExecution.record_seed(
                service, getattr(request, "inter_bot_delivery_id", None) or delivery_id, seed,
            )
        rotated = None
        if is_agent and (plan is None or plan.rotate_here):
            rotated = service._maybe_rotate_agent_session(
                llm_bawt, bot_id, user_prompt, thread_binding=thread_binding,
                **({"delivery_id": delivery_id} if delivery_id else {}),
                **({"force": True} if plan is not None and plan.auto else {}),
            )
        if is_agent and plan and plan.rotate_here:
            from ..agent_new_rotation import bind_new_successor

            thread_binding = bind_new_successor(
                service, llm_bawt, rotated_id=rotated,
                delivery_id=delivery_id, backend_name=backend_name,
            )
        # The provider must not infer a policy reset from the follow-up text.
        # This action rides only the request-local bridge command, never the
        # shared bot config or model-visible prompt. Legacy /new-with-follow-up
        # retains its existing textual path until its reply contract migrates.
        bridge_action = None
        if is_agent and plan:
            standalone_policy = bool(
                getattr(request, "inter_bot_delivery_id", None)
                and getattr(request, "inter_bot_reset_only", False)
                and not plan.rotate_here
            )
            bare_command = plan.rotate_here and is_new_command(user_prompt) and new_command_follow_up(user_prompt) is None
            if (standalone_policy or bare_command) and backend_name in {"claude-code", "codex"}:
                bridge_action = "reset_only"
                # A standalone reset always states its seed: [] is a clean start.
                if seed is None:
                    seed = []
            elif ((typed_task is not None or not plan.rotate_here or plan.auto)
                  and backend_name in {"claude-code", "codex"}):
                bridge_action = "reset_follow_up"
        if is_agent and plan:
            # TASK-2080: a new session ends the house tenancy unless kept or
            # pinned; this reset's own command then publishes to the mansion.
            from ...house_lease import evict_for_reset

            evict_for_reset(
                service, llm_bawt, bot_id,
                delivery_id=getattr(request, "inter_bot_delivery_id", None) or delivery_id,
            )
        return PreparedNewSession(seed, thread_binding, rotated, bridge_action, typed_task,
                                  reset_scope,
                                  report_empty_seed=not (prompt_record or (
                                      plan and plan.continuity is Continuity.CLEAN)),
                                  auto_new=plan.auto if plan else None,
                                  seed_size=seed_size)

    @staticmethod
    def record_seed(service: Any, delivery_id: str | None, seed: list | None) -> None:
        """Bind a durable reset to the exact seed its bridge must acknowledge.

        The provider ack carries the digest and count of the seed it applied;
        the receipt accepts it only when they match this record (TASK-1579).
        A re-dispatch before any ack replaces the record, so a late ack from a
        superseded attempt cannot complete the reset.
        """
        if not delivery_id:
            return
        store = getattr(getattr(service, "_inter_bot_dispatcher", None), "store", None)
        if getattr(store, "engine", None) is None:
            # Bare harness clients have no durable store and no receipt.
            return
        from agent_bridge.continuity import continuity_digest

        applied = list(seed or [])
        record = {"payload_digest": continuity_digest(applied), "count": len(applied)}
        if not store.bind_new_session_seed(delivery_id, record):
            raise RuntimeError("reset seed could not be bound to its delivery")
