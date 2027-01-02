"""Prompt section renderers for BaseLLMBawt (TASK-1249 A1).

Each ``_sec_<name>`` method renders one section declared in
``prompt_manifest.PROMPT_MANIFEST`` (referenced there by name) and performs its
own gated ``builder.add_section``. ``BaseLLMBawt._walk_manifest`` drives them.
They live here, split out of ``base.py`` without behavior change, so the
orchestrator stays under the monolith gate as new sections are added.
"""

import logging
from typing import Any

from ..shared.rich_safe import SafeConsole as Console  # never raises (TASK-2434)
from ..shared.rich_safe import escape

from ..tools import get_tools_prompt
from ..prompts.template_text import render_template
from .conversation_gap import humanize_gap, previous_message_gap
from .prompt_builder import PromptBuilder, SectionPosition

logger = logging.getLogger(__name__)
console = Console()


def voice_rules_key(bot: Any, spoken_key: str) -> str | None:
    """The prompt for how this turn's reply is heard, if it is: Narrator tells the
    user a full one (TASK-4696); the bot's own voice reads a short one aloud."""
    if bot._narrated:
        return "chat.narrated_prefix"
    return spoken_key if bot._tts_mode else None


def call_note_key(bot: Any) -> str | None:
    """The line saying whether this turn is a call (TASK-5028): the voice rules are
    the same for a typed chat read aloud. chat.narrated_prefix already says it is."""
    if bot._narrated:
        return None
    if bot._in_call:
        return "chat.on_call_note"
    return "chat.read_aloud_note" if bot._tts_mode else None


class PromptSectionsMixin:
    """Section renderers; mixed into ``BaseLLMBawt``, which supplies state."""

    #: Set while building a prompt for a turn that may not come (TASK-5203).
    _practice = False

    # --- stable section renderers (walked by _walk_manifest, STABLE) --------
    def _sec_user_context(self, builder: PromptBuilder, prompt: str) -> None:
        """Section 1: User profile context."""
        if self.profile_manager:  # set only with a reachable DB (TASK-3442)
            try:
                # TASK-2723: shared traits plus this bot's own private ones.
                user_context = self.profile_manager.get_user_profile_summary(
                    self.user_id, viewer_bot_id=self.bot_id)
                if user_context:
                    builder.add_section(
                        "user_context",
                        f"## About the User\n{user_context}",
                        position=SectionPosition.USER_CONTEXT,
                        metadata={"source": "profile_db:user", "gate": "db_available & profile"},
                    )
                    if self.verbose:
                        # Profile text is untrusted: escape it (TASK-2434).
                        console.print(f"[dim]─── User Profile ({escape(str(self.user_id))}) ───[/dim]")
                        console.print(f"[cyan]{escape(str(user_context))}[/cyan]")
                        console.print(f"[dim]{'─' * 30}[/dim]")
            except Exception as e:
                logger.warning(f"Failed to load user profile: {e}")
        elif self.profile_name_reader:
            # TASK-2643: a bot without memory gets only the person's name.
            try:
                name_context = self.profile_name_reader.get_user_name_summary(self.user_id)
                if name_context:
                    builder.add_section(
                        "user_context",
                        f"## About the User\n{name_context}",
                        position=SectionPosition.USER_CONTEXT,
                        metadata={"source": "profile_db:user_name", "gate": "db_available & name-only"},
                    )
            except Exception as e:
                logger.warning(f"Failed to load user name: {e}")

    def _sec_user_guidance(self, builder: PromptBuilder, prompt: str) -> None:
        """TASK-893: the user's approved guidance, per turn so an approval,
        gate change or protection change reaches a reused owner's next turn.
        Dormant unless ``guidance_prompt_feed`` is on; fails closed."""
        try:
            if not (self._db_available and self.bot.requires_memory):
                return
            from ..memory import guidance_feed
            if self._resolve_setting(guidance_feed.SETTING) is not True:
                return
            from ..utils.db import get_shared_engine
            rendered = guidance_feed.load(get_shared_engine(self.config),
                                          bot_id=self.bot_id, user_id=self.user_id)
        except Exception:
            logger.warning("user guidance unavailable; section skipped", exc_info=True)
            return
        if rendered.body:
            builder.add_section(
                "user_guidance",
                rendered.body,
                position=SectionPosition.USER_CONTEXT,
                metadata={"source": "registry:guidance.preferences",
                          "gate": f"{guidance_feed.SETTING} & requires_memory & unprotected",
                          "provenance": rendered.provenance},
            )

    def _sec_bot_traits(self, builder: PromptBuilder, prompt: str) -> None:
        """Section 2: Bot personality traits."""
        if self.profile_manager:  # set only with a reachable DB (TASK-3442)
            try:
                bot_context = self.profile_manager.get_bot_profile_summary(self.bot_id)
                if bot_context:
                    builder.add_section(
                        "bot_traits",
                        f"## Your Developed Traits\n{bot_context}",
                        position=SectionPosition.BOT_TRAITS,
                        metadata={"source": "profile_db:bot", "gate": "db_available & profile"},
                    )
                    if self.verbose:
                        console.print(f"[dim]─── Bot Profile ({escape(str(self.bot_id))}) ───[/dim]")
                        console.print(f"[magenta]{escape(str(bot_context))}[/magenta]")
                        console.print(f"[dim]{'─' * 30}[/dim]")
            except Exception as e:
                logger.warning(f"Failed to load bot profile: {e}")

    def _sec_base_prompt(self, builder: PromptBuilder, prompt: str) -> None:
        """Section 3: Base bot prompt (or active persona override, TASK-477)."""
        base_prompt = self._resolve_base_prompt()
        _base_src = (
            "persona_override" if getattr(self.bot, "prompt_override_id", None)
            else "bot.system_prompt"
        )
        if base_prompt:
            builder.add_section(
                "base_prompt",
                base_prompt,
                position=SectionPosition.BASE_PROMPT,
                metadata={"source": _base_src, "gate": "always"},
            )

    def _sec_global_instructions(self, builder: PromptBuilder, prompt: str) -> None:
        """Section 6: Global behavioral instructions (memory-enabled bots only).

        TASK-490: the registry prompt chat.global_recall_guidance, bot-overridable.
        """
        # An agent bot's harness owns its tools; a chat bot may lack them.
        if self.bot.requires_memory and (
            self._prompt_bot_type == "agent" or self._offers_tool("context_recall")
        ):
            resolved = self.config_resolver.resolve_body(
                "chat.global_recall_guidance", scope_type="bot", scope_id=self.bot_id
            )
            if resolved is None or not resolved.body.strip():
                return
            builder.add_section(
                "global_instructions",
                resolved.body,
                position=SectionPosition.GLOBAL_INSTRUCTIONS,
                metadata={"source": f"registry:{resolved.source}", "gate": "requires_memory"},
            )

    # --- per-turn section renderers (walked by _walk_manifest, PER_TURN) -----
    def _sec_tools(self, builder: PromptBuilder, prompt: str) -> None:
        """Chat-model tool instructions (native agent harnesses own theirs)."""
        if self.tool_format != "none" and self.bot.uses_tools:
            tool_definitions = self._get_tool_definitions()
            if tool_definitions:
                tools_prompt = get_tools_prompt(
                    tools=tool_definitions,
                    tool_format=self.tool_format,
                )
                builder.add_section(
                    "tools",
                    tools_prompt,
                    position=SectionPosition.TOOLS,
                    metadata={"source": "generated:tools", "gate": "uses_tools"},
                )

    def _sec_client_context(self, builder: PromptBuilder, prompt: str) -> None:
        """Client-supplied system context (e.g. HA device list)."""
        if self._client_system_context:
            builder.add_section(
                "client_context",
                f"## Client Context\n{self._client_system_context}",
                position=SectionPosition.CLIENT_CONTEXT,
                metadata={"source": "client_runtime", "gate": "client_system_context"},
            )

    def _companion_memory_on(self) -> bool:
        return bool(self.bot.requires_memory) and self._resolve_setting("companion_memory") is True

    def _web_search_on(self) -> bool:
        return bool(self.bot.uses_search)

    def _companion_style_on(self) -> bool:
        return self._resolve_setting("companion_style") is True

    def _sec_companion_memories(self, builder: PromptBuilder, prompt: str) -> None:
        """What the bot remembers about this person (TASK-4089): the most
        important, always here. One to ask about now rides the per-turn context
        block on the current user message (``_turn_context_block``)."""
        self._due_follow_ups = []
        self._turn_follow_up = None
        if not (self._db_available and self._companion_memory_on()):
            return
        try:
            from datetime import UTC, datetime
            from zoneinfo import ZoneInfo

            from ..memory import companion_memories
            from ..user_time_zone import user_time_zone
            from ..utils.db import get_shared_engine
            with get_shared_engine(self.config).connect() as conn:
                kept = companion_memories.kept(conn, self.bot_id, self.user_id)
            zone = user_time_zone(self.config, self.user_id)
            today = datetime.now(ZoneInfo(zone) if zone else UTC).date()
            self._due_follow_ups = companion_memories.follow_ups(kept, today)
            body = companion_memories.render_kept(kept, zone)
        except Exception:
            logger.warning("companion memories unavailable; section skipped", exc_info=True)
            return
        if body:
            builder.add_section(
                "companion_memories",
                body,
                position=SectionPosition.MEMORY_CONTEXT,
                metadata={"source": "companion_moments", "gate": "companion_memory & requires_memory"},
            )
        if self._due_follow_ups:
            resolved = self.config_resolver.resolve_body(
                "companion.follow_up", scope_type="bot", scope_id=self.bot_id)
            ask = resolved.body.strip() if resolved and resolved.body else ""
            if ask:
                self._turn_follow_up = "\n".join([ask, *(f"- {m['what']}" for m in self._due_follow_ups)])

    def _mark_follow_ups_sent(self) -> None:
        """Record that this turn carried them, so the bot asks once."""
        if self._practice or not getattr(self, "_turn_follow_up", None):
            return
        try:
            from ..memory import companion_memories
            from ..utils.db import get_shared_engine
            with get_shared_engine(self.config).begin() as conn:
                companion_memories.mark_mentioned(conn, self.bot_id, [m["id"] for m in self._due_follow_ups])
        except Exception:
            logger.warning("follow-ups could not be marked as sent", exc_info=True)

    def _sec_companion_upset(self, builder: PromptBuilder, prompt: str) -> None:
        """TASK-2725 step 6: a companion's note for a turn that sounds upset.
        Rides the per-turn context block, not the system prompt."""
        from ..memory.companion_mood import sounds_upset

        self._turn_upset_note = None
        if not (self._companion_style_on() and sounds_upset(prompt)):
            return
        resolved = self.config_resolver.resolve_body(
            "companion.user_upset", scope_type="bot", scope_id=self.bot_id)
        if resolved and resolved.body and resolved.body.strip():
            self._turn_upset_note = resolved.body.strip()

    def _turn_context_block(self) -> str | None:
        """Per-turn context stamped onto the outbound copy of the current user
        message (TASK-2722's block): the gap note, then what to ask about now
        and the note for an upset turn. Stable background stays in the system
        prompt."""
        parts = [
            getattr(self, name, None)
            for name in ("_turn_gap_note", "_turn_follow_up", "_turn_upset_note")
        ]
        parts = [p for p in parts if p]
        return "\n\n".join(parts) or None

    def _sec_companion_base(self, builder: PromptBuilder, prompt: str) -> None:
        """TASK-2725: talking like a companion (registry ``companion.base``, bot-overridable)."""
        if self._companion_style_on():
            self._add_registry_section(builder, "companion_base", ["companion.base"], "companion_style")

    def _sec_memory_guidance(self, builder: PromptBuilder, prompt: str) -> None:
        """How the bot's memory works, and its tools on turns that offer them."""
        if self._companion_memory_on():
            keys = ["companion.memory_guidance"]
            if self._offers_tool("companion_remember"):
                keys.append("companion.memory_tools")
            self._add_registry_section(builder, "memory_guidance", keys, "companion_memory & requires_memory")

    def _add_registry_section(self, builder: PromptBuilder, name: str, keys: list[str], gate: str) -> None:
        found = [self.config_resolver.resolve_body(key, scope_type="bot", scope_id=self.bot_id) for key in keys]
        bodies = [r.body.strip() for r in found if r and r.body and r.body.strip()]
        if bodies:
            builder.add_section(
                name,
                "\n".join(bodies),
                position=SectionPosition.GLOBAL_INSTRUCTIONS,
                metadata={"source": "registry:" + next(r.source for r in found if r), "gate": gate},
            )

    def _sec_dream_guidance(self, builder: PromptBuilder, prompt: str) -> None:
        """How to treat [Dream] entries (registry ``chat.dream_guidance``, TASK-4061).

        Shown whenever the bot has had one, even if dreams are off by now. The
        tool's line needs no dream yet: without it a bot that never had one says
        it can't dream, or makes one up (TASK-4517).
        """
        reader = getattr(getattr(self, "memory", None), "get_short_term_manager", None)
        if not (self._db_available and callable(reader)):
            return
        try:
            has_dream = reader().has_dream(user_id=self.user_id)
        except Exception as e:  # noqa: BLE001 - never fail a turn over this
            logger.warning("Dream check failed for bot %s: %s", self.bot_id, e)
            return
        keys = ["chat.dream_guidance"] if has_dream else []
        if self._offers_tool("dreams", or_search=True):
            keys.append("chat.dream_tool")
        self._add_registry_section(builder, "dream_guidance", keys, "has had a dream, or has the dreams tool")

    def _sec_selfie_guidance(self, builder: PromptBuilder, prompt: str) -> None:
        """Whether the bot can send selfies (TASK-4121), and if not, what is missing.

        ``chat.selfie_guidance`` when it can. Otherwise a prompt for each thing
        the user has to add (TASK-4501): told nothing, a bot makes up a face,
        or says it can never have one. Nothing for a bot that couldn't use
        ``generate_image`` with both in place.
        """
        portrait = self._has_portrait()
        if self._offers_tool("generate_image", or_search=not portrait):
            keys = ["chat.selfie_guidance"] if portrait else ["chat.no_portrait_guidance"]
        elif self._lacks_image_provider():
            keys = ["chat.no_image_provider_guidance", *([] if portrait else ["chat.no_portrait_guidance"])]
        else:
            return
        parts: list[str] = []
        sources: list[str] = []
        for key in keys:
            resolved = self.config_resolver.resolve_body(key, scope_type="bot", scope_id=self.bot_id)
            if not (resolved and resolved.body and resolved.body.strip()):
                continue
            try:
                parts.append(render_template(resolved.body.strip(), {"bot_slug": self.bot_id}))
            except KeyError:
                logger.warning("%s has an unknown placeholder; skipped", key)
                continue
            sources.append(f"{key}:{resolved.source}")
        if parts:
            builder.add_section(
                "selfie_guidance",
                "\n\n".join(parts),
                position=SectionPosition.GLOBAL_INSTRUCTIONS,
                metadata={"source": f"registry:{', '.join(sources)}",
                          "gate": "has a portrait" if portrait else "has no portrait"},
            )

    def _sec_tts_output(self, builder: PromptBuilder, prompt: str) -> None:
        """TTS output instructions (chat bots only — manifest applies_to gates
        out agent backends, which use a per-turn user-message voice prefix
        instead; injecting TTS into both system prompt AND user message would
        double-dose the constraint and cripple tool chaining)."""
        if key := voice_rules_key(self, "chat.tts_output_instructions"):
            resolved = self.config_resolver.resolve_body(key)
            tts_body = resolved.body if resolved else None
            if tts_body:
                builder.add_section(
                    "tts_output",
                    tts_body,
                    position=SectionPosition.CUSTOM,
                    metadata={
                        "source": f"registry:{resolved.source}",
                        "gate": f"{'narrated' if self._narrated else 'tts_mode'} & not agent_backend",
                    },
                )

    def _resumed_after_gap(self) -> float | None:
        """Seconds since the previous message when it is past
        ``conversation_gap_hours`` (TASK-2722's signal), else None."""
        if getattr(self, "_ha_mode", False):
            return None
        try:
            threshold_hours = float(self._resolve_setting("conversation_gap_hours") or 0)
        except (TypeError, ValueError):
            return None
        if threshold_hours <= 0:
            return None
        gap_seconds = previous_message_gap(self._latest_conversation_rows())
        if gap_seconds is None or gap_seconds < threshold_hours * 3600:
            return None
        return gap_seconds

    def _sec_conversation_gap(self, builder: PromptBuilder, prompt: str) -> None:
        """Fresh-conversation note (TASK-2722, chat bots only): when the message
        before this turn is older than ``conversation_gap_hours``, tell the bot
        the real time apart and how to open. Computed from history timestamps
        at context time; no idle job or stored marker.

        The text rides the outbound copy of the current user message
        (``_turn_gap_note``), not the system prompt: buried under a long
        history, a system-prompt note was ignored (Mira, 2026-12-02)."""
        self._turn_gap_note = None
        gap_seconds = self._resumed_after_gap()
        if gap_seconds is None:
            return
        parts: list[str] = []
        sources: list[str] = []
        note = self.config_resolver.resolve_body(
            "chat.conversation_gap_note", scope_type="bot", scope_id=self.bot_id
        )
        if note and note.body and note.body.strip():
            try:
                parts.append(render_template(note.body.strip(), {
                    "gap": humanize_gap(gap_seconds),
                    "working_memory": self._gap_working_memory(),
                }).strip())
                sources.append(f"note:{note.source}")
            except KeyError:
                logger.warning("chat.conversation_gap_note has an unknown placeholder; skipped")
        opener = self.config_resolver.resolve_body(
            "chat.conversation_opener", scope_type="bot", scope_id=self.bot_id
        )
        if opener and opener.body and opener.body.strip():
            parts.append(opener.body.strip())
            sources.append(f"opener:{opener.source}")
        if self._companion_style_on():
            # TASK-2725 M6: companion.resumed joins this note rather than
            # adding a second, system-prompt one.
            resumed = self.config_resolver.resolve_body(
                "companion.resumed", scope_type="bot", scope_id=self.bot_id
            )
            if resumed and resumed.body and resumed.body.strip():
                parts.append(resumed.body.strip())
                sources.append(f"companion.resumed:{resumed.source}")
        if parts:
            self._turn_gap_note = "\n\n".join(parts)
            logger.info(
                "conversation_gap: bot=%s gap=%ss sources=%s",
                self.bot_id, int(gap_seconds), ",".join(sources),
            )

    def _chat_working_memory_on(self) -> bool:
        """Working memory is enabled for this chat bot (policy gate, fails closed)."""
        if not getattr(self, "_db_available", False):
            return False
        try:
            from ..utils.db import get_shared_engine
            from ..working_memory.policy import WorkingMemoryPolicy

            return WorkingMemoryPolicy(get_shared_engine(self.config)).describe(self.bot_id).tools_allowed
        except Exception:
            logger.warning("working memory policy unreadable for %s", self.bot_id, exc_info=True)
            return False

    def _gap_working_memory(self) -> str:
        """The gap note's ``{working_memory}`` value (TASK-2987); "" when off."""
        user_id = getattr(self.history_manager, "user_id", None)
        if not (user_id and self._chat_working_memory_on()):
            return ""
        try:
            from ..utils.db import get_shared_engine
            from ..working_memory.render import render_gap_list

            return render_gap_list(get_shared_engine(self.config), bot_id=self.bot_id, user_id=user_id)
        except Exception:
            logger.warning("working memory gap list unavailable for %s", self.bot_id, exc_info=True)
            return ""

    def _sec_chat_working_memory(self, builder: PromptBuilder, prompt: str) -> None:
        """TASK-2987: how a chat bot maintains its working memory (registry
        ``chat.working_memory_guidance``), when it is enabled for the bot."""
        if not (self._chat_working_memory_on() and self._offers_tool("working_memory_create")):
            return
        resolved = self.config_resolver.resolve_body(
            "chat.working_memory_guidance", scope_type="bot", scope_id=self.bot_id
        )
        body = resolved.body if resolved else None
        if body and body.strip():
            builder.add_section(
                "chat_working_memory",
                body,
                position=SectionPosition.WORKING_MEMORY,
                metadata={"source": f"registry:{resolved.source}", "gate": "working_memory policy & chat"},
            )

    def _latest_conversation_rows(self) -> list:
        """Last stored user/assistant rows for this bot and user, independent
        of the loaded context window; the loaded pool is the fallback when the
        backend has no such read."""
        hm = self.history_manager
        backend = getattr(hm, "_db_backend", None)
        reader = getattr(backend, "latest_conversation_rows", None)
        user_id = getattr(hm, "user_id", None)
        if callable(reader) and user_id:
            try:
                return reader(user_id=user_id)
            except Exception as e:  # noqa: BLE001 - note is best-effort
                logger.warning("conversation_gap: stored-turn read failed: %s", e)
        return list(hm.messages)

    def _sec_agent_global_prompt(self, builder: PromptBuilder, prompt: str) -> None:
        """Agent global prompt (agent backends only — manifest applies_to gates
        out chat bots). Rides the cacheable prefix; bot-scoped resolve falls
        back to the global default; an empty body injects nothing."""
        resolved = self.config_resolver.resolve_body(
            "agents.global_prompt", scope_type="bot", scope_id=self.bot_id
        )
        agent_global_body = resolved.body if resolved else None
        # TASK-2127: install-only notes ride right after the shared prompt.
        notes = self.config_resolver.resolve_body(
            "agents.install_notes", scope_type="bot", scope_id=self.bot_id
        )
        if notes and notes.body and notes.body.strip():
            agent_global_body = "\n\n".join(
                part for part in (agent_global_body, notes.body.strip()) if part)
        if agent_global_body:
            builder.add_section(
                "agent_global_prompt",
                agent_global_body,
                position=SectionPosition.GLOBAL_INSTRUCTIONS,
                metadata={
                    "source": f"registry:{(resolved or notes).source}",
                    "gate": "agent_backend",
                },
            )

    def _sec_tag_context(self, builder: PromptBuilder, prompt: str) -> None:
        """TASK-1249 bot-tag section (agent backends only): this bot's role-tag
        instructions and the family roster, rendered into the operator's
        ``agents.tag_context`` template (the product default ships a body; an
        empty override injects nothing). A template or data
        failure skips the section; it never fails the prompt build."""
        from ..bot_tags.context import TEMPLATE_KEY, load_tag_context

        try:
            resolved = self.config_resolver.resolve_body(
                TEMPLATE_KEY, scope_type="bot", scope_id=self.bot_id
            )
        except Exception:
            logger.warning("tag context: template %s unreadable; section skipped",
                           TEMPLATE_KEY, exc_info=True)
            return
        template = resolved.body if resolved else None
        if not template or not template.strip():
            return
        try:
            from ..utils.db import get_shared_engine

            def instructions(key: str) -> str | None:
                found = self.config_resolver.resolve_body(key)
                return found.body if found else None

            context = load_tag_context(
                get_shared_engine(self.config), self.config, self.bot_id, instructions
            )
            body = template.format(**context.variables())
        except (KeyError, IndexError, ValueError) as exc:
            logger.warning("tag context: template %s does not render: %s", TEMPLATE_KEY, exc)
            return
        except Exception:
            logger.warning("tag context: facts unavailable; section skipped", exc_info=True)
            return
        if not body.strip():
            return
        metadata = {
            "source": f"registry:{resolved.source}",
            "gate": "agent_backend & agents.tag_context template",
        }
        if context.flags:
            metadata["provenance"] = list(context.flags)
        builder.add_section(
            "tag_context",
            body,
            position=SectionPosition.GLOBAL_INSTRUCTIONS,
            metadata=metadata,
        )

    def _sec_injected_skills(self, builder: PromptBuilder, prompt: str) -> None:
        """TASK-1309 injected skills (agent backends only): the SKILL.md bodies
        assigned to this bot in 'inject' mode, admitted under the token caps.
        Fails closed: any error omits the section; it never fails the build.
        The resolution is kept as ``_skill_resolution`` so the turn pins the
        same manifest this section rendered (None when it failed).
        ``_injected_skill_refs`` names the skills whose bodies were added; it
        stays empty whenever the section is not (TASK-1691)."""
        from ..skills.prompts import ENTRY_KEY, PREAMBLE_KEY, render_section
        from ..skills.resolver import INJECT
        from ..skills.service import SkillService
        from ..utils.db import get_shared_engine

        self._skill_resolution = None
        self._injected_skill_refs = ()
        try:
            engine = get_shared_engine(self.config)
            resolution = SkillService.from_config(engine, self.config).resolve_bot(self.bot_id)
            self._skill_resolution = resolution
            injected = resolution.injected if resolution is not None else ()
            if not injected:
                return
            preamble = self.config_resolver.resolve_body(
                PREAMBLE_KEY, scope_type="bot", scope_id=self.bot_id)
            entry = self.config_resolver.resolve_body(
                ENTRY_KEY, scope_type="bot", scope_id=self.bot_id)
            body = render_section(
                preamble.body if preamble else "", entry.body if entry else "",
                [(e.ref, e.base_dir, e.body_text) for e in injected])
            manifest = resolution.manifest()
        except Exception:
            logger.warning("injected skills unavailable; section skipped", exc_info=True)
            return
        if not body.strip():
            return
        builder.add_section(
            "injected_skills",
            body,
            position=SectionPosition.GLOBAL_INSTRUCTIONS,
            metadata={
                "source": "skills.resolve",
                "gate": "agent_backend & inject exceptions",
                "refs": [e.ref for e in injected],
                "tokens": resolution.injected_tokens,
                "manifest_sha": manifest["manifest_sha"] if manifest else None,
                # Injected assignments left out of this render, and why.
                "skipped": [{"ref": e.ref, "reason": e.reason} for e in resolution.entries
                            if e.mode == INJECT and not e.applied],
            },
        )
        self._injected_skill_refs = tuple(e.ref for e in injected)

    def _sec_working_memory(self, builder: PromptBuilder, prompt: str) -> None:
        """TASK-1281 working-memory section, rendered per turn by the dispatch path."""
        if self._working_memory_section:
            builder.add_section(
                "working_memory",
                self._working_memory_section,
                position=SectionPosition.WORKING_MEMORY,
                metadata={"source": "working_memory.render", "gate": "working_memory policy"},
            )
