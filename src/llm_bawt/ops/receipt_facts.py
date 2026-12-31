"""What a bot is told about a finished ops job (TASK-4937).

The notice stays in the bot's conversation and is re-read on every later turn,
so it carries only what the bot acts on: what ran, how it ended and, after a
failure, the output that says why. ``ops_job_status`` returns the full record.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

#: Most output a notice carries; a failure's cause needs more room than a success.
OUTPUT_CHARS = 600
FAILED_OUTPUT_CHARS = 2_000
#: A longer argument (a test list, a script) is counted, not repeated.
ARGUMENT_CHARS = 200
SUCCEEDED = "succeeded"

# Lines a test runner prints for tests that passed, and warnings nobody acts on.
_PASSED = re.compile(
    r"^\s*(?:\[gw\d+\] \[ *\d+%\] PASSED .*|\S+\.py::\S+(?: PASSED(?: +\[ *\d+%\])?)?\s*"
    r"|# Subtest: .*|ok \d+\b.*|[✓✔] .*|# \(node:\d+\) \w*Warning: .*|# \(Use `node --trace-.*)$")
_WARNINGS_START = re.compile(r"^=+ warnings summary\b")
_WARNINGS_END = re.compile(r"^(?:-- Docs: |=+ (?!warnings summary))")
_YAML_START, _YAML_END = re.compile(r"^\s*---$"), re.compile(r"^\s*\.\.\.$")
_DIGEST = re.compile(r"\b([0-9a-f]{12})[0-9a-f]{52}\b")


def _clean(output: str) -> str:
    """``output`` without passing tests, warnings and repeated or blank lines."""
    kept: list[str] = []
    skipping: re.Pattern[str] | None = None
    after_ok = False
    for line in output.splitlines():
        if skipping is not None:
            if not skipping.match(line):
                continue
            ended, skipping = skipping, None
            if ended is _YAML_END or line.startswith("-- Docs: "):
                continue
        if _WARNINGS_START.match(line):
            skipping = _WARNINGS_END
            continue
        if after_ok and _YAML_START.match(line):
            skipping, after_ok = _YAML_END, False
            continue
        after_ok = bool(re.match(r"^\s*ok \d+\b", line))
        if _PASSED.match(line):
            continue
        line = line.rstrip()
        if kept and line == kept[-1]:
            continue
        kept.append(line)
    return _DIGEST.sub(r"\1", "\n".join(kept).strip())


def _scalars(record: Mapping[str, Any]) -> dict[str, Any]:
    """The short facts at the top of an operation's own JSON record."""
    return {key: value for key, value in record.items()
            if key not in ("schema", "job_id", "error_text") and value not in (None, "", [], {})
            and (isinstance(value, (int, float)) or len(json.dumps(value, default=str)) <= ARGUMENT_CHARS)
            and not isinstance(value, Mapping)}


def _output(raw: str, limit: int) -> tuple[Any, bool]:
    """The part of ``raw`` worth telling, and whether some of it was left out."""
    if raw.lstrip().startswith("{"):
        try:
            record = json.loads(raw)
        except ValueError:
            record = None
        if isinstance(record, dict):
            told = _scalars(record)
            return told, any(value not in (None, "", [], {}) for key, value in record.items()
                             if key not in told and key not in ("schema", "job_id", "error_text"))
    text = _clean(raw)
    if len(text) <= limit:
        return text, False
    # A whole number of lines, unless the last line alone is longer than that.
    tail = text[-limit:]
    return (tail.split("\n", 1)[1] if "\n" in tail else tail), True


def _argument(value: Any) -> Any:
    if len(json.dumps(value, ensure_ascii=False, default=str)) <= ARGUMENT_CHARS:
        return value
    if isinstance(value, (list, dict)):
        return f"{len(value)} items"
    return str(value)[:ARGUMENT_CHARS] + "…"


def _step(step: Mapping[str, Any]) -> dict[str, Any]:
    # Steps often run one operation on several targets, so the target says which.
    told = {"op": step.get("op"), "target": step.get("target"), "state": step.get("state")}
    if step.get("state") != SUCCEEDED:
        told |= {"reason": step.get("reason"), "rollback": step.get("rollback"),
                 "output_tail": _output(str(step.get("output_tail") or ""), OUTPUT_CHARS)[0]}
    return {key: value for key, value in told.items() if value not in (None, "", {})}


def receipt_facts(job: Mapping[str, Any]) -> dict[str, Any]:
    """The short form of a finished job's record from ``get_job_status``."""
    good = job.get("state") == SUCCEEDED and not job.get("error_text")
    output, cut = _output(str(job.get("output_tail") or ""), OUTPUT_CHARS if good else FAILED_OUTPUT_CHARS)
    facts = {
        "job_id": job.get("job_id"), "operation": job.get("operation"), "state": job.get("state"),
        "args": {key: _argument(value) for key, value in (job.get("args") or {}).items()},
        "exit_code": job.get("exit_code") or None, "error_text": job.get("error_text"),
        "steps": [_step(step) for step in (job.get("sequence") or {}).get("steps") or []],
        "output_tail": output, "output_cut": cut or None,
    }
    return {key: value for key, value in facts.items() if value not in (None, "", [], {})}


__all__ = ["receipt_facts"]
