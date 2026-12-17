"""TASK-3392: the release's tenant-pin gate, run before the release workflow is dispatched.

Mirrors BawtHub ``scripts/check_tenant_pins.py`` (TASK-3265) over the GitHub
API, because the app has no checkout of the released repository: a voice/moshi
pin whose pinned source predates a change to that image's inputs fails the
release's Gates job anyway, so refuse before spending a run on it. Anything
this check cannot read (a repository without the env file, a truncated diff,
a GitHub error) is left to the workflow's own gate step.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Callable
from typing import Any

ENV_FILE = "deploy/tenant.env.example"
VOICE_WORKFLOW = ".github/workflows/publish-tenant-voice.yml"
MOSHI_DOCKERFILE = "services/moshi-server/prebuilt.Dockerfile"
SOURCE_RE = re.compile(r"BawtHub source\s+([0-9a-f]{7,40})\b")

# (label, pin key, publish workflow)
GROUPS = (
    ("voice (POCKET/VOICE_BACKEND/CPU_STT)", "POCKET_IMAGE_REF", "publish-tenant-voice.yml"),
    ("moshi (MOSHI_IMAGE_REF)", "MOSHI_IMAGE_REF", "publish-moshi-server.yml"),
)


def pinned_source(env_text: str, key: str) -> str | None:
    lines = env_text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith(f"{key}="):
            block: list[str] = []
            j = index - 1
            while j >= 0 and lines[j].startswith("#"):
                block.insert(0, lines[j].lstrip("#").strip())
                j -= 1
            match = SOURCE_RE.search(" ".join(block))
            return match.group(1) if match else None
    return None


def voice_inputs(workflow_text: str) -> list[str] | None:
    match = re.search(r"pull_request:\s*\n\s*paths:\s*\n((?:\s*(?:-\s.*|#.*)\n)+)", workflow_text)
    if not match:
        return None
    paths = [m.group(1).strip().strip("'\"")
             for m in re.finditer(r"^\s*-\s+(\S+)", match.group(1), re.M)]
    return [p for p in paths if not p.startswith(".github/")]


def moshi_inputs(dockerfile_text: str) -> list[str]:
    base = MOSHI_DOCKERFILE.rsplit("/", 1)[0]
    paths = [MOSHI_DOCKERFILE]
    for line in dockerfile_text.splitlines():
        parts = line.split()
        if not parts or parts[0] != "COPY" or any(p.startswith(("--from", "<<")) for p in parts[1:]):
            continue
        paths += [f"{base}/{src.rstrip('/')}" for src in parts[1:-1] if not src.startswith("--")]
    return paths


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """git ``:(glob)`` pathspec: ``*`` stays in one directory, ``**`` crosses them,
    and a match on a directory covers everything below it."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    # Like git, only a wildcard-free pattern names a directory whose subtree it covers.
    literal = not any(c in pattern for c in "*?[")
    return re.compile("".join(out) + ("(?:/.*)?" if literal else ""))


def matching(paths: list[str], globs: list[str]) -> list[str]:
    regexes = [_glob_regex(g) for g in globs]
    return [p for p in paths if any(r.fullmatch(p) for r in regexes)]


def check(read_file: Callable[[str], str | None],
          changed_files: Callable[[str], list[str] | None],
          repository: str = "this repository") -> list[str] | None:
    """Errors in the script's words; ``[]`` when current; ``None`` when not applicable.

    ``read_file(path)`` reads at the released SHA (``None`` = absent);
    ``changed_files(base)`` lists paths changed base..SHA (``None`` = unknown).
    """
    env_text = read_file(ENV_FILE)
    if env_text is None:
        return None
    errors: list[str] = []
    for label, key, workflow in GROUPS:
        source = pinned_source(env_text, key)
        if source is None:
            errors.append(f"{label}: no 'BawtHub source <sha>' comment above {key} in {ENV_FILE}")
            continue
        if key == "POCKET_IMAGE_REF":
            text = read_file(VOICE_WORKFLOW)
            inputs = voice_inputs(text) if text is not None else None
        else:
            text = read_file(MOSHI_DOCKERFILE)
            inputs = moshi_inputs(text) if text is not None else None
        if inputs is None:
            continue  # the workflow's gate step reports what we cannot read
        changed = changed_files(source)
        if changed is None:
            continue
        hits = matching(changed, inputs)
        if hits:
            shown = "\n".join(f"    {p}" for p in hits[:20])
            errors.append(
                f"{label} is stale: its pinned source {source} predates image inputs changed since:\n"
                + shown
                + f"\n  Fix: dispatch {workflow} in {repository} for main (the full 40-char SHA of"
                f" {repository} main, not another repository's), then commit the new digests and the"
                f" 'from BawtHub source <sha>' comment in {ENV_FILE}."
            )
    return errors


def decode_contents(value: dict[str, Any]) -> str:
    return base64.b64decode(value.get("content") or "").decode("utf-8")
