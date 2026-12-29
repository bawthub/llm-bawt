"""The one place that sets up a ``HistorySummarizer``.

The scheduled job, the scheduler's "anything to do?" check, the preview and
manual routes, turn-end compaction and the ``/new`` pre-seed all build theirs
here, so they agree on the model, the trigger and which threads to leave alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..memory.summarization_limits import resolve_summarization_limits

if TYPE_CHECKING:
    from ..memory.summarization import HistorySummarizer
    from ..runtime_settings import RuntimeSettingsResolver

# Job settings one scheduled job may set for itself over the global ones.
_JOB_KEYS = ("session_gap_seconds", "min_messages_per_session",
             "protected_recent_turns", "trigger_tokens")


@dataclass(frozen=True)
class SummarizerSetup:
    summarizer: HistorySummarizer
    client: Any = None
    model_alias: str | None = None
    # What the model can take in one pass; 0 means sessions need no splitting.
    max_chunk_tokens: int = 0
    # The bot's settings; None when the caller picks the rows itself.
    settings: RuntimeSettingsResolver | None = None


def saved_job_settings(service: Any, bot_id: str) -> dict:
    """What the scheduled summary job would run ``bot_id`` with; empty when there is no job."""
    from sqlmodel import Session, select

    from ..bot_identities import WILDCARD_BOT_ID
    from ..utils.config import has_database_credentials
    from .dependencies import get_profile_manager
    from .job_parameters import JobParameterRegistry
    from .scheduler import JobType, ScheduledJob

    if not has_database_credentials(service.config):
        return {}
    with Session(get_profile_manager(service.config).engine) as session:
        saved = dict(session.exec(select(ScheduledJob.bot_id, ScheduledJob.config_json).where(
            ScheduledJob.job_type == JobType.HISTORY_SUMMARIZATION,
            ScheduledJob.bot_id.in_([bot_id, WILDCARD_BOT_ID]))).all())
    if not saved:
        return {}
    return JobParameterRegistry.resolve(
        JobType.HISTORY_SUMMARIZATION, saved.get(bot_id, saved.get(WILDCARD_BOT_ID)),
        config=service.config).model_dump(mode="json")


def build_history_summarizer(
    service: Any,
    bot_id: str,
    *,
    job: str = "history_summarization",
    model: str | None = None,
    overrides: dict | None = None,
    heuristic_fallback: bool = False,
    writes: bool = True,
    batch: bool = False,
    selects_sessions: bool = True,
    template_on_outage: bool = False,
) -> SummarizerSetup:
    """Build a summarizer for ``bot_id`` from the global summarization job settings.

    ``job`` names the health row model failures are recorded under. ``model`` is
    a caller-named model, which never switches to the backup. ``overrides`` is a
    scheduled job's own settings; a model saved there gives way to the bot's own
    choice (TASK-4776). ``writes=False`` is a dry run: no model is
    resolved unless the trigger depends on it. ``selects_sessions=False`` is for
    callers that name the thread to summarize, so no trigger or live-thread
    exclusion applies. ``template_on_outage`` is for a caller that needs a
    summary now: when the model can't be reached it gets the heuristic one,
    which the scheduled job replaces later. Without it an outage raises
    ``SummaryModelUnavailable`` and the messages stay unsummarized (TASK-3997).
    """
    from ..memory.session_compaction import job_skipped_threads
    from ..memory.summarization import (
        HistorySummarizer,
        SummaryModelUnavailable,
        summarize_session_with_client,
    )
    from ..memory.summarization_batch import summarize_sessions_with_client
    from ..runtime_settings import RuntimeSettingsResolver, resolve_job_model
    from .jobs.job_model import own_choice

    config = service.config
    params = {**config.resolve_summarization_job(),
              **{k: v for k, v in (overrides or {}).items() if k in _JOB_KEYS}}
    # The trigger is how much recent raw conversation stays verbatim, not the
    # model's window; 0 opts out and uses the window.
    trigger_tokens = int(params.get("trigger_tokens") or 0) if selects_sessions else 0
    model_sets_trigger = selects_sessions and trigger_tokens <= 0

    client = model_alias = None
    own = own_choice(config, bot_id)
    if not own:
        model = model or (overrides or {}).get("model")
    requested_model = (model or own or params.get("model")
                       or resolve_job_model(config, "maintenance_model"))
    if writes or model_sets_trigger:
        client, model_alias = service._get_background_client(
            model_override=requested_model,
            job=job, allow_fallback=not model, heuristic_fallback=heuristic_fallback,
            bot_id=bot_id,
        )
    if model_sets_trigger and model_alias:
        trigger_tokens = config.resolve_context_budget(model_alias)[2]

    options: dict[str, Any] = {}
    max_chunk_tokens = 0
    if writes:
        max_prompt_tokens, max_chunk_tokens = resolve_summarization_limits(config, model_alias)

        def summarize(session) -> str | None:
            try:
                if client is None and requested_model:
                    raise SummaryModelUnavailable(f"summary model '{requested_model}' can't be used")
                return summarize_session_with_client(
                    session, client, config, bot_id=bot_id, max_prompt_tokens=max_prompt_tokens)
            except SummaryModelUnavailable:
                if template_on_outage:
                    return None
                raise

        options["summarize_fn"] = summarize
        if batch:
            options["summarize_batch_fn"] = lambda sessions: summarize_sessions_with_client(
                sessions, client, config, bot_id=bot_id, model_alias=model_alias,
                max_prompt_tokens=max_prompt_tokens)

    summarizer = HistorySummarizer(
        config, bot_id=bot_id, max_context_tokens=trigger_tokens, job_parameters=params, **options)

    settings = None
    if selects_sessions:
        from ..bots import BotManager

        bots = BotManager(config)
        bot = bots.get_bot(bot_id) or bots.get_default_bot()
        settings = RuntimeSettingsResolver(config=config, bot=bot, bot_id=bot_id)
        # A compacting chat bot's live threads are folded at turn end instead.
        summarizer.skip_session_ids = job_skipped_threads(config, bot, settings.resolve, summarizer)
    return SummarizerSetup(summarizer, client, model_alias, max_chunk_tokens, settings)


def invalidate_bot_history(service: Any, bot_id: str) -> None:
    """Drop the bot's cached history after summary writes, so the next turn reloads it."""
    # Snapshot: a job thread runs this while the event loop may add cache entries.
    for key, llm_bawt in list(service._llm_bawt_cache.items()):
        invalidate = getattr(llm_bawt, "invalidate_history_cache", None)
        if key[1] == bot_id and callable(invalidate):
            invalidate()
