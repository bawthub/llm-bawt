"""Prompt scheduling safety for destructive bot maintenance."""
from __future__ import annotations

from sqlalchemy import inspect, text


class PromptPurgeGuard:
    """Use the caller's transaction; never create optional scheduling tables."""

    def __init__(self, conn, tables=None):
        self.conn = conn
        self.tables = set(tables if tables is not None else inspect(conn).get_table_names())

    def _json(self, column, key):
        if self.conn.dialect.name == "postgresql":
            return f"{column}->>'{key}'"
        return f"json_extract({column}, '$.{key}')"

    def guard(self, bot_ids):
        # Every writer that starts or edits a run locks its job row first, so
        # holding these bots' job rows until the enclosing purge ends keeps new
        # runs out without stalling other bots. A run that committed just before
        # fails the job's DELETE on its foreign key. A new or retargeted schedule
        # waits on the bot's admission lock, which the purge also holds
        # (``hold_target``). No transport cancellation.
        if self.conn.dialect.name == "postgresql" and "scheduled_jobs" in self.tables:
            for bot_id in sorted(bot_ids):
                self.conn.execute(text("SELECT id FROM scheduled_jobs WHERE bot_id=:bot ORDER BY id FOR UPDATE"),
                                  {"bot": bot_id})
        for bot_id in sorted(bot_ids):
            params = {"bot": bot_id}
            if {"prompt_occurrences", "scheduled_jobs"} <= self.tables:
                snapshot_bot = self._json("o.snapshot_json", "bot_id")
                blocked = self.conn.execute(text(f"""
                    SELECT 1 FROM prompt_occurrences o
                    JOIN scheduled_jobs j ON j.id=o.job_id
                    WHERE (j.bot_id=:bot OR {snapshot_bot}=:bot)
                      AND (o.state IS NULL OR o.state NOT IN
                           ('succeeded','failed','skipped','cancelled')) LIMIT 1
                """), params).first()
                if blocked:
                    raise ValueError(f"Cannot purge {bot_id}: prompt occurrences are active or unknown")
            if "inter_bot_deliveries" in self.tables:
                origin = self._json("metadata_json", "prompt_schedule")
                targets = ["target_bot_id=:bot"]
                if {"prompt_occurrences", "scheduled_jobs"} <= self.tables:
                    targets.append("id IN (SELECT o.delivery_id FROM prompt_occurrences o "
                                   "JOIN scheduled_jobs j ON j.id=o.job_id WHERE j.bot_id=:bot)")
                if "scheduled_jobs" in self.tables:
                    schedule_id = ("metadata_json->'prompt_schedule'->>'schedule_id'"
                                   if self.conn.dialect.name == "postgresql" else
                                   "json_extract(metadata_json, '$.prompt_schedule.schedule_id')")
                    targets.append(f"{schedule_id} IN (SELECT id FROM scheduled_jobs WHERE bot_id=:bot)")
                # An accepted delivery that failed may still be running at the
                # bridge, unless the scheduler has settled its run for good.
                unsettled = ""
                if "prompt_occurrences" in self.tables:
                    unsettled = ("AND id NOT IN (SELECT delivery_id FROM prompt_occurrences "
                                 "WHERE delivery_id IS NOT NULL AND state IN "
                                 "('succeeded','failed','skipped','cancelled'))")
                blocked = self.conn.execute(text(f"""
                    SELECT 1 FROM inter_bot_deliveries
                    WHERE ({' OR '.join(targets)}) AND {origin} IS NOT NULL
                      AND (status IS NULL OR status NOT IN ('DELIVERED','FAILED','CANCELLED')
                           OR (transport_accepted_at IS NOT NULL AND status != 'DELIVERED' {unsettled}))
                    LIMIT 1
                """), params).first()
                if blocked:
                    raise ValueError(f"Cannot purge {bot_id}: prompt deliveries are active or unknown")
