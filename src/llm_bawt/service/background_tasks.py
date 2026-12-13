"""Background task processing mixin.

Extracted from background_service.py — handles all _process_* methods
for profile maintenance, history summarization and housekeeping jobs.
"""

from __future__ import annotations

import asyncio
import time

from .http_errors import client_error_text
from .logging import get_service_logger
from .tasks import Task, TaskResult, TaskStatus, TaskType

log = get_service_logger(__name__)

class BackgroundTasksMixin:
    """Mixin providing background task processing for BackgroundService.

    Isolation contract (TASK-1358): every job runs whole on ``_bg_executor``.
    Handlers are plain sync methods: they may block (LLM calls, embeddings,
    DB, object store) because they never run on the app event loop, and they
    must not submit work to ``_bg_executor`` themselves (a bounded pool
    waiting on itself deadlocks). A new task type = a sync ``_process_*``
    method plus an entry in ``TASK_HANDLERS``.
    """

    TASK_HANDLERS: dict[TaskType, str] = {
        TaskType.PROFILE_MAINTENANCE: "_process_profile_maintenance",
        TaskType.HISTORY_SUMMARIZATION: "_process_history_summarization",
        TaskType.MEDIA_ASSETS_GC: "_process_media_assets_gc",
        TaskType.TOOL_RESULT_GC: "_process_tool_result_gc",
        TaskType.HARNESS_VERSION_CHECK: "_process_harness_version_check",
        TaskType.PLAYGROUND_EXPIRY: "_process_playground_expiry",
        TaskType.THREAD_AUTO_ARCHIVE: "_process_thread_auto_archive",
        TaskType.GUIDANCE_RUN: "_process_guidance_run",
        TaskType.HISTORY_COMPACTION: "_process_history_compaction",
    }

    async def process_task(self, task: Task) -> TaskResult:
        """Process a single background task on the job pool, off the event loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._bg_executor, self._run_task, task)

    def _run_task(self, task: Task) -> TaskResult:
        """Run one task to a TaskResult. Executes on a ``_bg_executor`` thread."""
        start_time = time.time()
        task_type_str = task.task_type.value

        log.debug(f"Processing task {task.task_id[:8]} ({task_type_str})")

        try:
            handler_name = self.TASK_HANDLERS.get(task.task_type)
            if handler_name is None:
                raise ValueError(f"Unknown task type: {task.task_type}")
            result = getattr(self, handler_name)(task)

            elapsed_ms = (time.time() - start_time) * 1000
            log.task_completed(task.task_id, task_type_str, elapsed_ms, result)

            return TaskResult(
                task_id=task.task_id,
                status=TaskStatus.COMPLETED,
                result=result,
                processing_time_ms=elapsed_ms,
            )

        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            log.task_failed(task.task_id, task_type_str, str(e), elapsed_ms)
            return TaskResult(
                task_id=task.task_id,
                status=TaskStatus.FAILED,
                # Served by GET /v1/tasks/{id}; driver text stays in the log.
                error=client_error_text(e, f"Background task {task.task_id} failed", "Task failed"),
                processing_time_ms=elapsed_ms,
            )

    def _process_profile_maintenance(self, task: Task) -> dict:
        """Process profile maintenance - curate candidate facts into a cited diff.

        Makes no model call when the entity has no candidate facts.
        """
        from ..memory.profile_maintenance import ProfileCurationService
        from ..profiles import STATUS_CANDIDATE, EntityType
        from ..runtime_settings import resolve_job_model

        entity_id = task.payload.get("entity_id", task.user_id)
        entity_type = task.payload.get("entity_type", "user")
        dry_run = task.payload.get("dry_run", False)

        # Reuse the process-wide ProfileManager singleton — see TASK-202.
        # Each ProfileManager owns its own 5-connection pool, so creating
        # one per task on the executor leaks connections.
        from .dependencies import get_profile_manager
        profile_manager = get_profile_manager(self.config)
        kind = EntityType.USER if entity_type == "user" else EntityType.BOT
        if not profile_manager.attributes_with_status(kind, entity_id, (STATUS_CANDIDATE,)):
            return {"entity_id": entity_id, "candidates": 0, "applied": [], "rejected": [],
                    "error": None}

        requested_model = (
            task.payload.get("model")
            or resolve_job_model(self.config, "profile_maintenance_model")
            or resolve_job_model(self.config, "maintenance_model")
        )
        if not requested_model:
            from .maintenance_health import record_unconfigured
            record_unconfigured("profile_maintenance", "maintenance_model", fallback=False)
            return {"error": "No model configured for profile maintenance"}

        # Job models are global, not bot models. Resolving through the task's
        # agent bot overrides this setting with its chat endpoint; the background
        # factory instead resolves the requested model with the chat harness.
        llm_client, model_to_use = self._get_background_client(
            model_override=requested_model, job="profile_maintenance",
            allow_fallback=not task.payload.get("model"),
        )
        if not llm_client:
            return {"error": f"Profile maintenance model '{requested_model}' is unavailable as a background client"}
        log.info(f"🔧 Profile maintenance: {entity_type}/{entity_id} (model={model_to_use})")

        # Remote API call (grok/openai background client). Already on the
        # bounded background pool via process_task, never the default pool
        # interactive turns use (bot stall 2026-06-15, TASK-274/283).
        result = ProfileCurationService(profile_manager, llm_client).run(
            entity_id, entity_type, dry_run)

        return {
            "entity_id": result.entity_id,
            "candidates": result.candidates,
            "applied": result.applied,
            "rejected": result.rejected,
            "error": result.error,
        }

    def _process_history_summarization(self, task: Task) -> dict:
        """Process proactive history summarization for a bot."""
        from ..memory.summarization import (
            HistorySummarizer,
            summarize_session_with_client,
        )
        from ..runtime_settings import resolve_job_model

        bot_id = task.bot_id or self._default_bot
        # TASK-610: Tier-1 job params from the ONE global dict (model + trigger
        # below). model=None => inherit maintenance_model, as before.
        job = {**self.config.resolve_summarization_job(), **{
            key: task.payload[key] for key in (
                "session_gap_seconds", "min_messages_per_session",
                "protected_recent_turns", "trigger_tokens",
            ) if key in task.payload
        }}
        requested_model = (
            task.payload.get("model")
            or job.get("model")
            or resolve_job_model(self.config, "maintenance_model")
        )
        use_heuristic_fallback = bool(task.payload.get("use_heuristic_fallback", True))
        max_tokens_per_chunk = int(task.payload.get("max_tokens_per_chunk", 4000))

        # Use isolated background client — never interferes with main chat model
        client, model_alias = self._get_background_client(
            model_override=requested_model, job="history_summarization",
            allow_fallback=not task.payload.get("model"),
            heuristic_fallback=use_heuristic_fallback,
        )

        # TASK-858: size the prompt off the job model's REAL context window.
        # This used to inherit summarize_session_with_client's conservative
        # 6000-token default, so a 1M-context job model still refused any
        # session over ~6.3k tokens and left it heuristic forever.
        from ..memory.summarization_limits import resolve_summarization_limits
        job_max_prompt_tokens, _job_max_chunk_tokens = resolve_summarization_limits(
            self.config, model_alias,
        )

        def summarize_with_loaded_client(session) -> str | None:
            # TASK-857: the shared unit — same function the /new pre-seed uses.
            return summarize_session_with_client(
                session, client, self.config,
                bot_id=bot_id,
                max_prompt_tokens=job_max_prompt_tokens,
            )

        # Create a settings resolver for per-bot summarization tunables
        from ..runtime_settings import RuntimeSettingsResolver
        from ..bots import BotManager
        bot_manager = BotManager(self.config)
        bot_obj = bot_manager.get_bot(bot_id) or bot_manager.get_default_bot()
        resolver = RuntimeSettingsResolver(config=self.config, bot=bot_obj, bot_id=bot_id)

        # Trigger budget: how much recent raw conversation to keep verbatim
        # before older sessions get folded into summaries.  This is the
        # summarization *trigger*, NOT the chat model's full context window.
        # Tying it to the model window (128K for grok) pushed the threshold so
        # high that summaries effectively stopped being generated.
        # TASK-610: sourced from the global Tier-1 job dict (was a per-bot
        # runtime setting — trigger is a global job param, not bot-aware).
        trigger_tokens = int(job.get("trigger_tokens") or 0)
        if trigger_tokens > 0:
            max_context_tokens = trigger_tokens
        else:
            # Legacy opt-out: derive the budget from the model context window.
            max_context_tokens = 0
            if model_alias:
                # TASK-609: single Tier-2 budget authority
                _, _, max_context_tokens = self.config.resolve_context_budget(model_alias)
        summarizer = HistorySummarizer(
            self.config,
            bot_id=bot_id,
            summarize_fn=summarize_with_loaded_client,
            settings_getter=resolver.resolve,
            max_context_tokens=max_context_tokens,
            **({"job_parameters": job} if any(key in task.payload for key in (
                "session_gap_seconds", "min_messages_per_session",
                "protected_recent_turns", "trigger_tokens",
            )) else {}),
        )
        # TASK-3189: a compacting chat bot's live threads compact at turn end.
        from ..memory.session_compaction import job_skipped_threads
        summarizer.skip_session_ids = job_skipped_threads(self.config, bot_obj, resolver.resolve, summarizer)

        # Remote API call — already on the bounded bg pool via process_task
        # (TASK-283), kept off the default interactive pool (TASK-274).
        result = summarizer.summarize_eligible_sessions(
            use_heuristic_fallback=use_heuristic_fallback,
            max_tokens_per_chunk=max_tokens_per_chunk,
        )

        if model_alias:
            from .maintenance_fallback import served_model
            result["model"] = served_model(client, model_alias)
        result["used_heuristic_fallback"] = use_heuristic_fallback

        # TASK-2725 step 3: a companion's summaries that left the prompt window
        # fold into weekly and monthly digests instead of vanishing.
        if client is not None and resolver.resolve("companion_memory", False) is True:
            result["companion_digests"] = self._roll_up_companion_digests(
                summarizer, client, bot_id, resolver)
            result["companion_moments"] = self._extract_companion_moments(summarizer, client, bot_id)

        # Summary writes change context composition; invalidate cached history views
        # for this bot so next request reloads from DB immediately.
        # Snapshot: this runs on a job thread while the event loop may add
        # cache entries.
        for key, llm_bawt in list(self._llm_bawt_cache.items()):
            if key[1] != bot_id:
                continue
            invalidate = getattr(llm_bawt, "invalidate_history_cache", None)
            if callable(invalidate):
                invalidate()

        return result

    def _process_history_compaction(self, task: Task) -> dict:
        """Summarize a chat bot's oldest raw turns at turn end (TASK-3189)."""
        from ..memory.session_compaction import CompactionWindow, compact_thread
        from ..memory.summarization import HistorySummarizer, summarize_session_with_client
        from ..memory.summarization_limits import resolve_summarization_limits
        from ..runtime_settings import resolve_job_model

        bot_id, user_id = task.bot_id, task.user_id
        try:
            requested = self.config.resolve_summarization_job().get("model") or resolve_job_model(
                self.config, "maintenance_model")
            client, model_alias = self._get_background_client(
                model_override=requested, job="history_summarization", allow_fallback=True,
            )
            if client is None:
                log.info("Compaction skipped for %s: no usable maintenance model", bot_id)
                return {"skipped": "no maintenance model"}
            max_prompt_tokens, _ = resolve_summarization_limits(self.config, model_alias)
            summarizer = HistorySummarizer(
                self.config, bot_id=bot_id,
                summarize_fn=lambda session: summarize_session_with_client(
                    session, client, self.config, bot_id=bot_id,
                    max_prompt_tokens=max_prompt_tokens,
                ),
            )
            payload = task.payload
            result = compact_thread(
                summarizer, user_id, payload.get("session_id"),
                CompactionWindow(int(payload["threshold"]), int(payload["target"])),
                protected_recent_turns=summarizer.protected_recent_turns,
            )
            if result["summaries_created"] or result["errors"]:
                log.info(
                    "Compacted thread %s for %s/%s: %s messages into %s summaries%s",
                    result["session_id"], bot_id, user_id, result["messages_summarized"],
                    result["summaries_created"],
                    f" ({len(result['errors'])} errors)" if result["errors"] else "",
                )
            if result["summaries_created"]:
                for key, llm_bawt in list(self._llm_bawt_cache.items()):
                    invalidate = getattr(llm_bawt, "invalidate_history_cache", None)
                    if key[1] == bot_id and callable(invalidate):
                        invalidate()
            return result
        finally:
            pending = getattr(self, "_compaction_pending", None)
            if pending is not None:
                pending.discard((bot_id, user_id))

    def _roll_up_companion_digests(self, summarizer, client, bot_id: str, resolver) -> dict:
        from ..memory import companion_digests
        from ..setting_definitions import setting_default

        try:
            backend = summarizer._backend
            return companion_digests.roll_up(
                backend.engine, backend._messages_table_name, bot_id,
                keep_recent=int(resolver.resolve("summary_count", setting_default("summary_count", 5))),
                write=lambda build: companion_digests.write_digest(client, self.config, bot_id, build),
            )
        except Exception as e:  # noqa: BLE001 - digests never fail the summary job
            log.warning("Companion digest rollup failed for %s: %s", bot_id, e)
            return {"error": str(e)}

    def _extract_companion_moments(self, summarizer, client, bot_id: str) -> dict:
        from datetime import UTC, datetime

        from ..memory import companion_moments

        try:
            backend = summarizer._backend
            return companion_moments.extract_new_turns(
                backend.engine, backend._messages_table_name, bot_id,
                ask=lambda transcript, told_on, known: companion_moments.ask_model(
                    client, self.config, bot_id, transcript, told_on, known),
                now=datetime.now(UTC),
                add_profile=lambda user_id, facts, source_id: self._add_profile_candidates(
                    bot_id, user_id, facts, source_id),
            )
        except Exception as e:  # noqa: BLE001 - moments never fail the summary job
            log.warning("Companion moment extraction failed for %s: %s", bot_id, e)
            return {"error": str(e)}

    def _add_profile_candidates(self, bot_id: str, user_id: str, facts: list,
                                source_message_id: str) -> int:
        """Record a companion's learned user facts for profile curation (TASK-2935).

        They land as candidates, never live, so the 30-minute profile curation
        decides what joins the profile. A trait learned with a personal (chat)
        bot stays private to that bot (TASK-2723).
        """
        from ..bots import BotManager
        from ..profiles import EntityType
        from .dependencies import get_profile_manager

        bot = BotManager(self.config).get_bot(bot_id)
        owner = bot.slug if bot is not None and bot.bot_type == "chat" else None
        manager = get_profile_manager(self.config)
        for fact in facts:
            manager.add_candidate(
                EntityType.USER, user_id, fact.category, fact.key, fact.value,
                confidence=fact.confidence, source="companion", source_message_id=source_message_id,
                idempotent=True, owner_bot_id=owner)
        return len(facts)

    def _process_media_assets_gc(self, task: Task) -> dict:
        """Garbage-collect orphan ``media_assets`` rows + their blobs (TASK-231).

        Delegates to :func:`llm_bawt.service.jobs.media_gc.run_media_gc`
        (synchronous Postgres + filesystem ops, on the job pool).
        """
        from .jobs.media_gc import run_media_gc

        grace_days = int(task.payload.get("grace_days", 7))
        dry_run = bool(task.payload.get("dry_run", False))
        return run_media_gc(self.config, grace_days=grace_days, dry_run=dry_run)

    def _process_tool_result_gc(self, task: Task) -> dict:
        """Prune transient overflow tool-result blobs + legacy rows (TASK-594).

        Delegates to :func:`llm_bawt.service.jobs.tool_result_gc.run_tool_result_gc`
        (synchronous Postgres + object-store deletes, on the job pool).
        """
        from .jobs.tool_result_gc import run_tool_result_gc

        retention_days = int(task.payload.get("retention_days", 14))
        dry_run = bool(task.payload.get("dry_run", False))
        return run_tool_result_gc(self.config, retention_days=retention_days, dry_run=dry_run)

    def _process_thread_auto_archive(self, task: Task) -> dict:
        """Archive active threads idle past the configured age (TASK-261)."""
        from .jobs.thread_auto_archive import run_thread_auto_archive

        return run_thread_auto_archive(self.config, days=int(task.payload.get("days", 30)))

    def _process_guidance_run(self, task: Task) -> dict:
        """One committing guidance run for the job's bot/person pair (TASK-893).

        Records at most a pending proposal; the cursor advances only in the
        same transaction as a successful draft or no-change outcome."""
        from llm_bawt.approval_mcp_store import _SENTINEL_IDENTITIES
        from llm_bawt.approval_models import BOT_RESOLVER_PREFIX
        from llm_bawt.memory import guidance, guidance_run
        from llm_bawt.memory.history_read_cursor import ensure_schema
        from llm_bawt.utils.db import get_shared_engine

        user_id = (task.user_id or "").strip()
        if (not user_id or user_id.lower() in {*_SENTINEL_IDENTITIES, "system"}
                or user_id.lower().startswith(BOT_RESOLVER_PREFIX)):
            raise ValueError("guidance_run needs a person's user_id")
        engine = get_shared_engine(self.config)
        if engine is None:
            raise RuntimeError("guidance_store_unavailable")
        with engine.begin() as conn:
            ensure_schema(conn)
            guidance.ensure_schema(conn)
        result = dict(guidance_run.run_pair(
            engine, bot_id=task.bot_id, user_id=user_id,
            max_evidence=int(task.payload.get("max_evidence", 200)),
            dry_run=False, proposed_by="guidance-schedule",
        ))
        proposal = result.get("proposal") or {}
        status = proposal.get("status")
        if status == "pending":
            # Same topic the operator route publishes; thread-safe mark + nudge.
            from . import state_events
            state_events.mark(self, state_events.GUIDANCE)
        elif status in ("invalid_draft", "rejected", "aborted"):
            # Nothing committed and the cursor did not move: report it as a failure.
            result["error"] = (f"guidance draft {status}: "
                               f"{proposal.get('error') or proposal.get('reason') or 'no detail'}")[:500]
        return result

    def _process_playground_expiry(self, task: Task) -> dict:
        """Purge Playground Trash past its retention; retry blob deletes (TASK-2195)."""
        from ..playground.service import get_playground, trash_days

        return get_playground(self.config).sweep(trash_days(self.config))

    def _process_harness_version_check(self, task: Task) -> dict:
        """Compare pinned agent-harness packages with PyPI (TASK-1975)."""
        from .jobs.harness_version_check import run_harness_version_check

        p = task.payload
        return run_harness_version_check(
            self.config,
            constraints_path=p.get("constraints_path"),
            packages=p.get("packages"),
            agent_bot_id=p.get("agent_bot_id"),
            priority=str(p.get("priority", "MEDIUM")),
        )
