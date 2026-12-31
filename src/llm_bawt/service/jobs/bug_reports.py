"""Fetch waiting reports, sort them, and tell the service what became of earlier ones."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable
from typing import Any

from ...bug_reports import store
from ...bug_reports.service import Connection, ServiceError, call, connection

log = logging.getLogger(__name__)

EVERY_SECONDS = 15 * 60
SORT_PROMPT = "bug_reports.sort"
#: Reports sorted in one pass, and earlier bugs each is compared with.
MAX_SORTED, MAX_CANDIDATES = 50, 60
#: How much of an earlier bug is shown beside its title.
CANDIDATE_CHARS = 300
SORT_TIMEOUT_SECONDS = 60.0
#: Failed calls in a row that mean the model itself is out.
MAX_ERRORS = 3
Ask = Callable[[str], str]


def collect(engine, where: Connection) -> int:
    """Move every waiting report here. The service forgets a text only once it is stored here."""
    after = count = 0
    while True:
        rows = call(where, "GET", f"/reports?after={after}").get("reports") or []
        if not rows:
            return count
        with engine.begin() as conn:
            kept = store.add(conn, rows)
        if kept:
            call(where, "POST", "/collected", {"receipts": kept})
        count += len(kept)
        after = max(int(row["seq"]) for row in rows)


def _ask(prompt: str) -> str:
    from ..schemas import RawCompletionRequest
    from ..utility_completion import complete_utility

    # Text in, text out: this call has no tools and no chat behind it.
    return complete_utility(RawCompletionRequest(prompt=prompt, max_tokens=1024, temperature=0.0),
                            timeout_seconds=SORT_TIMEOUT_SECONDS, caller="bug_reports").content


def _prompt(report: dict[str, Any], bugs: list[dict[str, Any]]) -> str:
    from ...prompts.text import prompt_text

    told = store.fields(report["body"])
    known = [{"number": n, "title": bug["title"], "happened": store.fields(bug["body"]).get("happened", "")[:CANDIDATE_CHARS]}
             for n, bug in enumerate(bugs, 1)]
    return prompt_text(SORT_PROMPT, variables={
        "report": json.dumps({key: told.get(key, "") for key in ("title", "asked", "happened", "expected", "error")},
                             ensure_ascii=False),
        "bugs": json.dumps(known, ensure_ascii=False)})


def _answer(raw: str, count: int) -> int | str | None:
    """``"junk"``, ``"new"`` or a listed bug's number; None for anything else a report talked it into."""
    said = re.sub(r"[\s\"'`.*]", "", raw).casefold()
    if said in ("junk", "new"):
        return said
    return int(said) if re.fullmatch(r"[0-9]{1,3}", said) and 1 <= int(said) <= count else None


def sort_new(engine, ask: Ask = _ask) -> bool:
    """Whether any report was waiting to be sorted."""
    with engine.connect() as conn:
        waiting = store.unsorted(conn, MAX_SORTED)
    unusable: list[str] = []
    errors, answered = 0, False
    for report in waiting:
        with engine.connect() as conn:
            bugs = store.candidates(conn, report, MAX_CANDIDATES)
        answer = None
        try:
            answer = _answer(ask(_prompt(report, bugs)), len(bugs))
            errors, answered = 0, True
        except Exception as error:  # noqa: BLE001 - this report, or no model right now
            log.warning("bug reports: a report couldn't be sorted (%s)", type(error).__name__)
            errors += 1
        with engine.begin() as conn:
            if answer is None:
                store.failed(conn, report["receipt"])
                unusable.append(report["receipt"])
            else:
                store.settle(conn, report, junk=answer == "junk",
                             same_as=bugs[answer - 1] if isinstance(answer, int) else None)
        if errors == MAX_ERRORS:
            break
    if answered:  # the model works, so what still fails is the report's own doing
        with engine.begin() as conn:
            store.give_up(conn, unusable)
    return bool(waiting)


def tell(engine, where: Connection) -> None:
    while True:
        with engine.connect() as conn:
            rows = store.untold(conn)
        if not rows:
            return
        call(where, "PUT", "/states", {"states": [
            {**row, "state": "received" if row["state"] == "new" else row["state"]} for row in rows]})
        with engine.begin() as conn:
            store.told(conn, rows)


def run_once(engine, ask: Ask = _ask, moved: Callable[[], None] = lambda: None) -> None:
    """One pass. ``moved`` tells open windows that the reports to review changed."""
    with engine.begin() as conn:
        store.tidy(conn)
    where = connection(engine)
    if where is None:
        return
    try:
        count = collect(engine, where)
        if count:
            log.info("bug reports: collected %d", count)
            moved()
        tell(engine, where)
    except ServiceError as error:
        log.warning("bug reports: the service didn't answer as expected (%s)", error.code)
    if sort_new(engine, ask):
        moved()


async def run_bug_report_collector(engine, moved: Callable[[], None]) -> None:
    while True:
        try:
            await asyncio.to_thread(run_once, engine, moved=moved)
        except Exception as error:  # noqa: BLE001 - the next pass tries again
            log.warning("bug reports: pass failed (%s)", type(error).__name__)
        await asyncio.sleep(EVERY_SECONDS)
