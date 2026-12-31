"""Once a day, ask what became of each bug report sent from here that is still open."""
from __future__ import annotations

import asyncio
import logging

from ...bug_reports import drafts
from ...bug_reports.service import ServiceError

log = logging.getLogger(__name__)
EVERY_SECONDS = 60 * 60


def run_once(engine) -> None:
    with engine.begin() as conn:
        drafts.tidy(conn)
        due = drafts.due(conn)
    for receipt, attempt in due:
        try:
            drafts.check(engine, receipt, attempt)
        except ServiceError:
            return  # not reachable now; the next pass asks again


async def run_bug_report_checks(engine) -> None:
    while True:
        try:
            await asyncio.to_thread(run_once, engine)
        except Exception as error:  # noqa: BLE001 - the next pass tries again
            log.warning("bug reports: checking failed (%s)", type(error).__name__)
        await asyncio.sleep(EVERY_SECONDS)
