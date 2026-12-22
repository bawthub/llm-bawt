#!/usr/bin/env python3
"""Every command the product tells a bot to run must exist in this image (TASK-3816).

usage: check-agent-commands.py PATH...

Reads tool text, prompts and the bundled skills, and fails when they name a
command that is neither on PATH nor shipped inside a bundled skill. Runs while
the agent-bridge image builds, against the files that image carries.

A command counts as named when it is
  - one of our own helpers (bh-*, bawt-*), in a code span or block, or anywhere
    in our Python source, where tool text names helpers without backticks; or
  - the first word of a code span or shell line, followed by a flag or a
    <placeholder> (prose, class names and code snippets never look like that).
"""
from __future__ import annotations

import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

TEXT = {".md", ".txt", ".py"}
OWN = re.compile(r"(?<![\w/.$-])(?:bh|bawt)-[a-z][a-z-]*[a-z](?![\w/.-])")
FENCE = re.compile(r"^[ \t]*```(\w*)[^\n]*\n(.*?)^[ \t]*```", re.S | re.M)
SPAN = re.compile(r"(`{1,2})([^`\n]+)\1")
SHELLS = {"bash", "sh", "shell", "console"}
CALL = re.compile(r"(?:\$ )?(?:[A-Z_]+=\S* )*([a-z][a-z0-9_-]*)((?: [^|;&]*)?)")
ARGUMENT = re.compile(r" \[?(?:--?[a-zA-Z]|--(?: |$)|<[a-z][^>]*>)", re.I)

# Named in text a bot reads, but not a program it runs inside the bridge.
ELSEWHERE = {
    "docker": "runs on the machine that hosts BawtHub",
    "systemd-run": "runs on the machine that hosts BawtHub",
    "claude": "the person's own Claude CLI, for signing in",
    "bawthub-gate": "the text of a git note",
    "startup": "a log line",
    "set": "a shell builtin",
    "switch": "short for git switch",
}
# Tooling for developing BawtHub itself. It works on the private source
# checkouts, which an installation does not have. Add a name only for that
# reason; a command an installed bot needs belongs in the image.
SOURCE_DEVELOPMENT = {
    "bawt-wt", "canonical-check", "commit-recon", "commit-slice", "gate-push",
    "heavy-queue", "skills-sync", "stranded-check",
}


def read(text: str, prose: bool) -> tuple[set[str], set[str]]:
    """The commands ``text`` tells its reader to run, and the words after them.

    ``prose`` also counts our own helpers named outside code formatting.
    """
    blocks = FENCE.findall(text)
    spans = [span for _, span in SPAN.findall(FENCE.sub("", text))]
    lines = [line for language, body in blocks if language in SHELLS for line in body.splitlines()]
    calls = [call for line in lines + spans if (call := CALL.match(line.strip()))]
    own = text if prose else "\n".join([body for _, body in blocks] + spans)
    return (set(OWN.findall(own)) | {call[1] for call in calls if ARGUMENT.search(call[2])},
            {word for call in calls for word in call[2].split()})


def scan(paths: list[Path]) -> dict[str, set[str]]:
    """Command name -> the files naming it."""
    found: dict[str, set[str]] = {}
    words: set[str] = set()
    for root in paths:
        for path in [root] if root.is_file() else sorted(root.rglob("*")):
            if path.is_file() and path.suffix in TEXT:
                names, after = read(path.read_text(encoding="utf-8"), prose=path.suffix == ".py")
                words |= after
                for name in names:
                    found.setdefault(name, set()).add(str(path))
    # `start <repo>`, explained after `bawt-wt start`, is that command's
    # subcommand and not a program called start. Our helpers are never one.
    return {name: where for name, where in found.items() if "-" in name or name not in words}


def skill_scripts(paths: list[Path]) -> set[str]:
    """Commands a bundled skill carries itself (``<skill>/scripts/<name>``)."""
    return {p.name for root in paths if root.is_dir()
            for p in root.glob("*/scripts/*") if p.is_file()}


def missing(paths: list[Path], installed: Callable[[str], object] = shutil.which) -> dict[str, set[str]]:
    known = ELSEWHERE.keys() | SOURCE_DEVELOPMENT | skill_scripts(paths)
    return {name: where for name, where in scan(paths).items()
            if name not in known and not installed(name)}


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    paths = [Path(arg) for arg in argv]
    absent = [str(path) for path in paths if not path.exists()]
    if absent:
        print(f"no such path: {', '.join(absent)}", file=sys.stderr)
        return 2
    gaps = missing(paths)
    for name, where in sorted(gaps.items()):
        print(f"{name}: bots are told to run it, but this image does not have it "
              f"({', '.join(sorted(where)[:3])})", file=sys.stderr)
    if gaps:
        return 1
    print(f"Agent command check passed ({len(scan(paths))} commands named).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
