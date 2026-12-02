"""Background task processing mixin.

Extracted from background_service.py — handles all _process_* methods
for compaction, embeddings, meaning updates, maintenance, profile
maintenance, history summarization, and memory extraction.
"""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime, timezone

from .http_errors import client_error_text
from .logging import get_service_logger
from .tasks import Task, TaskResult, TaskStatus, TaskType

log = get_service_logger(__name__)

#: A failed extraction batch is retried this many times in total; the last
#: attempt falls back to heuristics and closes the batch either way, so one
#: poison batch can't hold a bot's extraction forever (TASK-2214).
MAX_EXTRACTION_ATTEMPTS = 3


class ExtractionBatchFailed(RuntimeError):
    """A batch failed and was left unprocessed for the next run."""


class _ExtractionAttempts:
    """Failed-attempt counts per (bot, user, oldest unprocessed message).

    Unprocessed messages are fetched oldest first, so a batch that keeps
    failing keeps the same head id. Counts live in process memory: a restart
    resets them, which costs at most another bounded round of retries.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[tuple[str, str, str], int] = {}

    def prior(self, key: tuple[str, str, str]) -> int:
        with self._lock:
            return self._counts.get(key, 0)

    def record_failure(self, key: tuple[str, str, str]) -> int:
        with self._lock:
            self._counts[key] = self._counts.get(key, 0) + 1
            return self._counts[key]

    def clear(self, key: tuple[str, str, str]) -> None:
        with self._lock:
            self._counts.pop(key, None)


_extraction_attempts = _ExtractionAttempts()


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
        TaskType.MEANING_UPDATE: "_process_meaning_update",
        TaskType.MEMORY_MAINTENANCE: "_process_maintenance",
        TaskType.PROFILE_MAINTENANCE: "_process_profile_maintenance",
        TaskType.HISTORY_SUMMARIZATION: "_process_history_summarization",
        TaskType.MEMORY_EXTRACTION: "_process_memory_extraction",
        TaskType.MEDIA_ASSETS_GC: "_process_media_assets_gc",
        TaskType.TOOL_RESULT_GC: "_process_tool_result_gc",
        TaskType.HARNESS_VERSION_CHECK: "_process_harness_version_check",
        TaskType.PLAYGROUND_EXPIRY: "_process_playground_expiry",
        TaskType.THREAD_AUTO_ARCHIVE: "_process_thread_auto_archive",
        TaskType.GUIDANCE_RUN: "_process_guidance_run",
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

    def _process_meaning_update(self, task: Task) -> dict:
        """Process a meaning update task (via MCP tools)."""
        bot_id = task.bot_id
        payload = task.payload
        memory_id = payload.get("memory_id")
        if not memory_id:
            return {"updated": False, "reason": "No memory_id provided"}

        memory_client = self.get_memory_client(bot_id)
        if not memory_client:
            return {"updated": False, "reason": "Memory client unavailable"}

        success = memory_client.update_memory_meaning(
            memory_id=memory_id,
            intent=payload.get("intent"),
            stakes=payload.get("stakes"),
            emotional_charge=payload.get("emotional_charge"),
            recurrence_keywords=payload.get("recurrence_keywords"),
            updated_tags=payload.get("updated_tags"),
        )
        return {"updated": bool(success), "memory_id": memory_id}

    def _process_maintenance(self, task: Task) -> dict:
        """Process a unified memory maintenance task.

        Uses a cached LLM client if available, otherwise runs without LLM.
        Will NOT load a new model to avoid VRAM conflicts.
        """
        bot_id = task.bot_id
        payload = task.payload

        from llm_bawt.memory_switch import memory_system_enabled
        if not memory_system_enabled(self.config, bot_id):
            return {"skipped": True, "reason": "Memory system disabled (memory_system_enabled=false)"}

        memory_client = self.get_memory_client(bot_id)
        if not memory_client:
            return {"error": "Memory client unavailable"}

        return memory_client.run_maintenance(
            run_consolidation=payload.get("run_consolidation", True),
            run_recurrence_detection=payload.get("run_recurrence_detection", True),
            run_decay_pruning=payload.get("run_decay_pruning", False),
            run_orphan_cleanup=payload.get("run_orphan_cleanup", False),
            dry_run=payload.get("dry_run", False),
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

    def _extract_from_summaries(
        self,
        summarization_results: list[dict],
        bot_id: str,
        user_id: str,
        parameters: dict | None = None,
    ) -> dict:
        """Extract facts from newly created summaries using an API model.

        Called after ``summarize_eligible_sessions()`` completes.  Only
        processes results where ``created`` is ``True``.

        Args:
            summarization_results: Result dicts from ``HistorySummarizer``
            bot_id: Bot whose memories are being updated
            user_id: User identity for memory storage

        Returns:
            Stats dict with extraction outcome.
        """
        from ..memory.extraction.service import MemoryExtractionService, MemoryAction

        extraction_client, extraction_model = self._get_background_client(
            job="summary_fact_extraction", allow_fallback=True,
        )
        use_llm = extraction_client is not None

        if not use_llm:
            return {
                "summaries_processed": 0,
                "facts_extracted": 0,
                "facts_stored": 0,
                "extraction_method": "skipped",
            }

        extraction_service = MemoryExtractionService(llm_client=extraction_client)
        memory_client = self.get_memory_client(bot_id, user_id)

        if not memory_client:
            log.warning("No memory client available — skipping extraction")
            return {
                "summaries_processed": 0,
                "facts_extracted": 0,
                "facts_stored": 0,
                "extraction_method": "skipped",
            }

        parameters = parameters or {}
        min_importance = parameters.get(
            "min_importance", getattr(self.config, "MEMORY_EXTRACTION_MIN_IMPORTANCE", 0.5),
        )
        profile_enabled = parameters.get(
            "profile_enabled", getattr(self.config, "MEMORY_PROFILE_ATTRIBUTE_ENABLED", True),
        )

        total_facts = 0
        total_stored = 0
        summaries_processed = 0
        skipped_no_human = 0

        for result in summarization_results:
            if not result.get("created", False):
                continue

            summary_text = result.get("summary_text")
            summary_id = result.get("summary_id")
            session_start = result.get("session_start", 0)
            session_end = result.get("session_end", 0)

            if not summary_text or not summary_id:
                continue

            try:
                from ..memory.postgresql import PostgreSQLMemoryBackend
                from ..memory.summary_extraction_policy import (
                    summary_allows_extraction,
                    summary_has_human_source,
                )

                backend = PostgreSQLMemoryBackend(self.config, bot_id=bot_id)
                if not summary_allows_extraction(backend, summary_id):
                    continue
                if not summary_has_human_source(backend, summary_id):
                    # TASK-1727: bot-only session, nothing to learn about the user.
                    log.info(f"[Extraction] Summary {summary_id[:8]}: no human-authored source — skipping")
                    skipped_no_human += 1
                    self._mark_summary_extracted(bot_id, summary_id)
                    continue
                facts = extraction_service.extract_from_summary(
                    summary_text=summary_text,
                    session_start=session_start,
                    session_end=session_end,
                    summary_id=summary_id,
                    use_llm=use_llm,
                )

                summaries_processed += 1
                total_facts += len(facts)

                log.info(
                    f"[Extraction] Summary {summary_id[:8]}: "
                    f"{len(facts)} facts extracted from: {summary_text[:200]}"
                )

                if not facts:
                    log.info(f"[Extraction] Summary {summary_id[:8]}: no facts found — skipping")
                    self._mark_summary_extracted(bot_id, summary_id)
                    continue

                # Filter by importance
                pre_filter = len(facts)
                facts = [f for f in facts if f.importance >= min_importance]
                if not facts:
                    log.info(
                        f"[Extraction] Summary {summary_id[:8]}: "
                        f"all {pre_filter} facts below importance threshold ({min_importance})"
                    )
                    self._mark_summary_extracted(bot_id, summary_id)
                    continue

                # Deduplicate against existing memories
                existing_memories = memory_client.list_memories(limit=100, min_importance=0.0)

                if existing_memories:
                    actions = extraction_service.determine_memory_actions(
                        new_facts=facts,
                        existing_memories=existing_memories,
                    )
                else:
                    actions = [MemoryAction(action="ADD", fact=f) for f in facts]

                target_ids = {m["id"] for m in existing_memories}
                updated_ids = {a.target_memory_id for a in actions if a.action == "UPDATE"}
                written_sources: set[int] = set()
                persisted_ids: set[str] = set()
                for action in actions:
                    if action.action == "DELETE":
                        continue  # Deferred until its replacement actually persists.
                    fact = action.fact
                    if not fact:
                        continue
                    if action.action == "UPDATE" and action.target_memory_id not in target_ids:
                        continue

                    try:
                        tag_str = ",".join(fact.tags)
                        if action.action == "ADD":
                            log.info(
                                f"[Extraction] ADD: '{fact.content}' "
                                f"[{tag_str}] importance={fact.importance:.2f}"
                            )
                            stored = memory_client.add_memory(
                                content=fact.content,
                                tags=fact.tags,
                                importance=fact.importance,
                                source_message_ids=fact.source_message_ids,
                            )
                            if stored is None:
                                raise RuntimeError("extraction memory was not stored")
                            persisted_ids.add(stored if isinstance(stored, str) else stored.id)
                            total_stored += 1
                        elif action.action == "UPDATE" and action.target_memory_id:
                            log.info(
                                f"[Extraction] UPDATE ({action.target_memory_id[:8]}): "
                                f"'{fact.content}' [{tag_str}] importance={fact.importance:.2f}"
                            )
                            updated = memory_client.update_memory(
                                memory_id=action.target_memory_id,
                                content=fact.content,
                                importance=fact.importance,
                                tags=fact.tags,
                                source_message_ids=fact.source_message_ids,
                            )
                            if updated is None:
                                continue
                            total_stored += 1

                        # Profile attribute extraction
                        if action.action in ("ADD", "UPDATE"):
                            written_sources.add(id(action.source_fact or fact))
                        if action.action in ("ADD", "UPDATE") and profile_enabled:
                            from ..mcp_server.extraction import extract_profile_attributes_from_fact
                            extract_profile_attributes_from_fact(
                                fact=fact,
                                user_id=user_id,
                                config=self.config,
                                enabled=profile_enabled,
                                bot_id=bot_id,
                            )
                    except Exception as e:
                        log.warning(f"Failed to process memory action {action.action}: {e}")

                for action in actions:
                    if (action.action != "DELETE" or action.target_memory_id not in target_ids
                            or action.target_memory_id in updated_ids
                            or action.target_memory_id in persisted_ids
                            or id(action.source_fact) not in written_sources):
                        continue
                    try:
                        memory_client.delete_memory(memory_id=action.target_memory_id)
                    except Exception as e:
                        log.warning(f"Failed to delete obsolete memory: {e}")

                # Mark summary as extracted (crash recovery marker)
                self._mark_summary_extracted(bot_id, summary_id)

            except Exception as e:
                log.error(f"Failed to extract from summary {summary_id[:8]}: {e}")
                continue

        log.info(
            f"[Extraction] Done: {summaries_processed} summaries processed, "
            f"{total_facts} facts extracted, {total_stored} stored"
        )

        return {
            "summaries_processed": summaries_processed,
            "summaries_skipped_no_human": skipped_no_human,
            "facts_extracted": total_facts,
            "facts_stored": total_stored,
            "extraction_method": extraction_model or "heuristic",
        }

    def _mark_summary_extracted(self, bot_id: str, summary_id: str) -> None:
        """Set ``extracted_at`` in a summary's metadata for crash recovery."""
        try:
            memory_client = self.get_memory_client(bot_id, "system")
            if not memory_client:
                return
            backend = getattr(memory_client, "_backend", None) or getattr(memory_client, "backend", None)
            if not backend or not hasattr(backend, "engine"):
                return
            from sqlalchemy import text as sa_text
            from ..memory.postgresql import _sanitize_table_name
            with backend.engine.connect() as conn:
                conn.execute(
                    sa_text("""
                        UPDATE messages
                        SET summary_metadata = jsonb_set(
                            COALESCE(summary_metadata::jsonb, '{}'::jsonb),
                            '{extracted_at}',
                            to_jsonb(:ts)
                        )
                        WHERE bot_id = :bot_id AND id = :sid AND role = 'summary'
                    """),
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "sid": summary_id,
                        "bot_id": _sanitize_table_name(bot_id),
                    },
                )
                conn.commit()
        except Exception as e:
            log.debug(f"Failed to mark summary {summary_id[:8]} as extracted: {e}")

    def _process_history_summarization(self, task: Task) -> dict:
        """Process proactive history summarization and extraction for a bot."""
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

        # Phase 2: Extract memories from newly created summaries
        # For profile attribute extraction, use the actual human user — not the
        # technical "system" user_id that history summarization jobs carry.
        profile_user_id = task.user_id
        if not profile_user_id or profile_user_id == "system":
            profile_user_id = getattr(self.config, "DEFAULT_USER", None) or "system"
        from llm_bawt.memory_switch import memory_system_enabled
        if memory_system_enabled(self.config, bot_id):
            extraction_results = self._extract_from_summaries(
                result.get("results", []),
                bot_id=bot_id,
                user_id=profile_user_id,
                parameters=task.payload,
            )
        else:
            extraction_results = {"skipped": True, "reason": "Memory system disabled (memory_system_enabled=false)"}
        result["extraction"] = extraction_results

        # TASK-2725 step 3: a companion's summaries that left the prompt window
        # fold into weekly and monthly digests instead of vanishing.
        if client is not None and resolver.resolve("companion_memory", False) is True:
            result["companion_digests"] = self._roll_up_companion_digests(
                summarizer, client, bot_id, resolver)
            result["companion_moments"] = self._extract_companion_moments(
                summarizer, client, bot_id, result.get("results", []))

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

    def _extract_companion_moments(self, summarizer, client, bot_id: str, results: list[dict]) -> dict:
        from ..memory import companion_moments

        try:
            backend = summarizer._backend
            return companion_moments.extract_from_summaries(
                backend.engine, backend._messages_table_name, bot_id, results,
                ask=lambda transcript, told_on: companion_moments.ask_model(
                    client, self.config, bot_id, transcript, told_on),
            )
        except Exception as e:  # noqa: BLE001 - moments never fail the summary job
            log.warning("Companion moment extraction failed for %s: %s", bot_id, e)
            return {"error": str(e)}

    def _process_memory_extraction(self, task: Task) -> dict:
        """Extract memories from unprocessed conversation messages.

        Reads batches of unprocessed messages from the bot's message table,
        runs LLM-based fact extraction, stores resulting memories, and marks
        the source messages as processed.
        """
        bot_id = task.bot_id or self._default_bot
        batch_size = max(1, min(int(task.payload.get("batch_size", 50)), 1000))

        # Check config gate (TASK-2653: the global memory switch wins)
        from llm_bawt.memory_switch import memory_system_enabled
        if not memory_system_enabled(self.config, bot_id):
            return {"skipped": True, "reason": "Memory system disabled (memory_system_enabled=false)"}
        if not task.payload.get("extraction_enabled", getattr(self.config, "MEMORY_EXTRACTION_ENABLED", True)):
            return {"skipped": True, "reason": "Memory extraction disabled in config"}

        # Get a PostgreSQL backend directly for message table access.
        # MemoryClient may be in MCP server mode where _get_storage() is
        # unavailable, so we create the backend ourselves.
        #
        # NOTE on connection pooling (TASK-202): ``PostgreSQLMemoryBackend``
        # now shares a process-wide SQLAlchemy engine across all bots (see
        # ``memory.postgresql._get_shared_memory_engine``), so constructing
        # a backend here is cheap and we MUST NOT call engine.dispose() —
        # that would tear down the pool used by every other bot.
        from ..memory.postgresql import PostgreSQLMemoryBackend

        try:
            backend = PostgreSQLMemoryBackend(self.config, bot_id=bot_id)
        except Exception as e:
            return {"error": "Failed to create memory backend: " + client_error_text(
                e, "Memory extraction backend failed", "Backend unavailable")}

        # A system job is discovery, not an owner. Each owner gets an isolated
        # bounded batch and retry budget; one failure cannot starve the others.
        explicit_user = task.user_id if task.user_id and task.user_id != "system" else None
        owners = [explicit_user] if explicit_user else backend.get_unprocessed_message_users(limit=10)
        results, failures = [], []
        for owner in owners:
            try:
                results.append(self._extract_owned_memory_batch(task, backend, bot_id, owner, batch_size))
            except Exception as exc:
                failures.append(f"{owner}: {exc}")
        if failures:
            raise ExtractionBatchFailed("; ".join(failures))
        if explicit_user and results:
            return results[0]
        return {"bot_id": bot_id, "owners_processed": len(results),
                **{key: sum(result.get(key, 0) for result in results)
                   for key in ("messages_found", "facts_extracted", "facts_stored")}}

    def _extract_owned_memory_batch(self, task: Task, backend, bot_id: str,
                                    user_id: str, batch_size: int) -> dict:
        from ..memory.errors import MemoryUpdateDuplicateError
        from ..memory.extraction.service import ExtractionFailed, MemoryAction, MemoryExtractionService
        from ..memory.extraction.storage import ExtractionMemoryStore

        unprocessed = backend.get_unprocessed_messages(limit=batch_size, user_id=user_id)

        if not unprocessed:
            return {
                "bot_id": bot_id,
                "messages_found": 0,
                "facts_extracted": 0,
                "facts_stored": 0,
            }

        log.info(
            "[MemExtract] %s: %d unprocessed messages found",
            bot_id,
            len(unprocessed),
        )

        # TASK-1727: a window with no human-authored turn holds no user facts.
        # Close it out without building a client or paying for a call.
        from ..memory.speaker_attribution import human_user_turns_present

        if not human_user_turns_present(unprocessed):
            backend.mark_messages_processed([m["id"] for m in unprocessed])
            return {
                "skipped": True,
                "reason": "No human-authored messages in window",
                "bot_id": bot_id,
                "messages_found": len(unprocessed),
                "facts_extracted": 0,
                "facts_stored": 0,
            }

        # Use isolated background client for LLM calls
        extraction_client, extraction_model = self._get_background_client(
            model_override=task.payload.get("model"), job="memory_extraction",
            allow_fallback=not task.payload.get("model"), heuristic_fallback=True,
        )
        use_llm = extraction_client is not None

        extraction_service = MemoryExtractionService(llm_client=extraction_client)
        min_importance = task.payload.get(
            "min_importance", getattr(self.config, "MEMORY_EXTRACTION_MIN_IMPORTANCE", 0.5),
        )
        profile_enabled = task.payload.get(
            "profile_enabled", getattr(self.config, "MEMORY_PROFILE_ATTRIBUTE_ENABLED", True),
        )

        # Build conversation chunks for extraction — group consecutive messages
        conversation = [
            {"id": m["id"], "role": m["role"], "content": m["content"],
             "author_entity_type": m.get("author_entity_type"),
             "author_entity_id": m.get("author_entity_id")}
            for m in unprocessed
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        message_ids = [m["id"] for m in unprocessed]
        source_ids = set(message_ids)
        memory_client = ExtractionMemoryStore(backend, bot_id, user_id)

        # TASK-2214: a failed batch stays unprocessed and is retried. Every
        # attempt is strict (an LLM failure or unparseable reply is a
        # failure). The last one salvages what heuristics can find, closes
        # the batch and still reports the failure.
        attempt_key = (bot_id, str(user_id), str(message_ids[0]))
        attempt = _extraction_attempts.prior(attempt_key) + 1
        final_attempt = attempt >= MAX_EXTRACTION_ATTEMPTS
        failure: str | None = None
        failed_actions = 0

        total_facts = 0
        total_stored = 0

        if conversation:
            try:
                # Remote API call — already on the bounded bg pool via
                # process_task (TASK-283), off the default pool (TASK-274).
                try:
                    facts = extraction_service.extract_from_conversation(
                        messages=conversation,
                        use_llm=use_llm and extraction_service.llm_client is not None,
                        strict=True,
                    )
                except ExtractionFailed as e:
                    if not final_attempt:
                        raise
                    failure = f"LLM extraction failed, heuristics used: {e}"
                    facts = extraction_service.extract_from_conversation(
                        messages=conversation, use_llm=False,
                    )

                # Never let a hallucinated or cross-owner source authorize a
                # memory/profile write. Reject the whole unsupported fact.
                facts = [f for f in facts if f.importance >= min_importance
                         and f.source_message_ids
                         and set(f.source_message_ids).issubset(source_ids)]
                total_facts = len(facts)

                if facts:
                    # Deduplicate against existing memories
                    existing_memories = memory_client.list_memories(
                        limit=100, min_importance=0.0,
                    )

                    if existing_memories:
                        actions = extraction_service.determine_memory_actions(
                            new_facts=facts,
                            existing_memories=existing_memories,
                        )
                    else:
                        actions = [MemoryAction(action="ADD", fact=f) for f in facts]

                    written: list = []
                    failed_writes: set[int] = set()
                    target_ids = {m["id"] for m in existing_memories}
                    updated_ids = {a.target_memory_id for a in actions if a.action == "UPDATE"}
                    written_sources: set[int] = set()
                    persisted_ids: set[str] = set()
                    for action in actions:
                        if action.action == "DELETE":
                            continue  # Never delete before its replacement write.
                        fact = action.fact
                        if (not fact or not fact.source_message_ids
                                or not set(fact.source_message_ids).issubset(source_ids)):
                            continue
                        if action.action == "UPDATE" and action.target_memory_id not in target_ids:
                            continue
                        try:
                            tag_str = ",".join(fact.tags)
                            if action.action == "ADD":
                                log.info(
                                    "[MemExtract] ADD: '%s' [%s] importance=%.2f",
                                    fact.content,
                                    tag_str,
                                    fact.importance,
                                )
                                stored = memory_client.add_memory(
                                    content=fact.content,
                                    tags=fact.tags,
                                    importance=fact.importance,
                                    source_message_ids=fact.source_message_ids[:5],
                                )
                                if stored is None:
                                    raise RuntimeError("extraction memory was not stored")
                                persisted_ids.add(stored if isinstance(stored, str) else stored.id)
                                total_stored += 1
                            elif action.action == "UPDATE" and action.target_memory_id:
                                log.info(
                                    "[MemExtract] UPDATE (%s): '%s'",
                                    action.target_memory_id[:8],
                                    fact.content,
                                )
                                updated = memory_client.update_memory(
                                    memory_id=action.target_memory_id,
                                    content=fact.content,
                                    importance=fact.importance,
                                    tags=fact.tags,
                                    source_message_ids=fact.source_message_ids[:5],
                                )
                                if updated is None:
                                    failed_writes.add(id(action.source_fact or fact))
                                    continue
                                total_stored += 1
                            if action.action in ("ADD", "UPDATE"):
                                written.append(fact)
                                written_sources.add(id(action.source_fact or fact))
                        except MemoryUpdateDuplicateError as e:
                            # Dedup, not a failed write: the fact already exists.
                            log.info("[MemExtract] UPDATE folded into a duplicate: %s", e)
                        except Exception as e:
                            failed_actions += 1
                            failed_writes.add(id(action.source_fact or fact))
                            log.warning(
                                "[MemExtract] Failed action %s: %s",
                                action.action,
                                e,
                            )

                    for action in actions:
                        if (action.action != "DELETE" or action.target_memory_id not in target_ids
                                or action.target_memory_id in updated_ids
                                or action.target_memory_id in persisted_ids
                                or id(action.source_fact) not in written_sources):
                            continue
                        try:
                            memory_client.delete_memory(memory_id=action.target_memory_id)
                        except Exception as e:
                            failed_actions += 1
                            log.warning("[MemExtract] Failed deferred DELETE: %s", e)

                    # Profile candidates. A retry can't rely on the memory
                    # actions: a fact whose memory landed on an earlier
                    # attempt now dedups away, though its profile write may
                    # have failed. So a retry offers every fact again, through
                    # an idempotent insert that skips ones already recorded.
                    if profile_enabled:
                        from ..mcp_server.extraction import (
                            extract_profile_attributes_from_fact,
                        )
                        retry = attempt > 1
                        profile_facts = facts if retry else written
                        for fact in profile_facts:
                            if id(fact) in failed_writes:
                                continue
                            try:
                                extract_profile_attributes_from_fact(
                                    fact=fact,
                                    user_id=user_id,
                                    config=self.config,
                                    raise_errors=True,
                                    idempotent=retry,
                                    enabled=profile_enabled,
                                    bot_id=bot_id,
                                )
                            except Exception as e:
                                failed_actions += 1
                                log.warning(
                                    "[MemExtract] Failed profile write: %s", e,
                                )

            except Exception as e:
                failure = f"extraction failed: {e}"
                log.error("[MemExtract] Extraction failed for %s: %s", bot_id, e)

        if failed_actions:
            writes = f"{failed_actions} memory write(s) failed"
            failure = f"{failure}; {writes}" if failure else writes

        if failure is not None and not final_attempt:
            # Leave the batch unprocessed. A retry re-runs dedup against the
            # memories that did get written, so partial writes aren't doubled.
            _extraction_attempts.record_failure(attempt_key)
            raise ExtractionBatchFailed(
                f"memory extraction for {bot_id} failed on attempt {attempt}/"
                f"{MAX_EXTRACTION_ATTEMPTS}; {len(message_ids)} message(s) left "
                f"unprocessed for retry: {failure}"
            )

        backend.mark_messages_processed(message_ids)
        _extraction_attempts.clear(attempt_key)

        if failure is not None:
            log.error(
                "[MemExtract] %s: giving up after %d attempts; %d message(s) closed "
                "without full extraction (first %s): %s",
                bot_id, attempt, len(message_ids), message_ids[0], failure,
            )
            raise ExtractionBatchFailed(
                f"memory extraction for {bot_id} gave up after {attempt} attempts; "
                f"{len(message_ids)} message(s) closed without full extraction: {failure}"
            )

        log.info(
            "[MemExtract] %s: %d messages processed, %d facts extracted, %d stored",
            bot_id,
            len(unprocessed),
            total_facts,
            total_stored,
        )

        return {
            "bot_id": bot_id,
            "messages_found": len(unprocessed),
            "facts_extracted": total_facts,
            "facts_stored": total_stored,
            "extraction_method": extraction_model or "heuristic",
        }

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
