"""Tool-call-scoped changed-file capture.

File attribution comes from completed file-modifying tool calls, never from a
workspace-wide before/after diff.  The bridge snapshots only the declared
``file_path`` at TOOL_START and TOOL_END so the app can persist an exact,
per-tool before/after payload without attributing concurrent workspace changes
to the wrong turn.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sensitive_paths import is_sensitive_path, path_stat_signature

logger = logging.getLogger(__name__)

# Limits on one turn's changed files, for the bridge and the app alike.
MAX_FILES_PER_TURN = 300
MAX_BYTES_PER_SIDE = 1_048_576  # larger content is cut and marked truncated
FILE_MODIFYING_TOOLS = frozenset({"Edit", "Write", "NotebookEdit", "file_change"})


def canonical_tool_name(tool_name: str | None) -> str:
    """Return the leaf tool name (MCP-prefixed names remain compatible)."""
    return str(tool_name or "").rsplit("__", 1)[-1]


def is_file_modifying_tool(tool_name: str | None) -> bool:
    return canonical_tool_name(tool_name) in FILE_MODIFYING_TOOLS


def count_changed_lines(before: bytes | None, after: bytes | None) -> tuple[int | None, int | None]:
    """``(additions, deletions)`` as git counts them; ``None`` when unknown.

    Blocks on a git process, so never call it on an event loop. Python's difflib is
    no substitute: it takes seconds on a table with one changed column.
    """
    before, after = before or b"", after or b""
    if before == after:
        return 0, 0
    if not before or not after:
        lines = len((before or after).splitlines())
        return (0, lines) if before else (lines, 0)
    try:
        with tempfile.TemporaryDirectory(prefix="bawt-lines-") as folder:
            old, new = Path(folder, "before"), Path(folder, "after")
            old.write_bytes(before)
            new.write_bytes(after)
            result = subprocess.run(
                ("git", "diff", "--no-index", "--no-ext-diff", "--no-textconv", "--numstat",
                 "--", str(old), str(new)),
                capture_output=True, text=True, timeout=5, check=False, cwd=folder,
            )
        additions, deletions = result.stdout.split("\t")[:2]
        return int(additions), int(deletions)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, None


@dataclass(frozen=True)
class _FileSnapshot:
    exists: bool
    data: bytes | None
    binary: bool
    truncated: bool
    digest: str | None
    signature: tuple[int, ...] | None = None
    redacted: bool = False


@dataclass(frozen=True)
class _PendingCapture:
    tool_name: str
    arguments: dict[str, Any]
    absolute_path: Path
    repo_key: str
    repo_label: str
    repo_path: str
    in_repo: bool
    repo_root: Path | None
    before: _FileSnapshot
    metadata_only: bool = False


class ToolChangedFileCapture:
    """Capture only paths explicitly named by Edit/Write/NotebookEdit calls."""

    def __init__(self, *, cwd: str | Path, max_bytes_per_side: int = MAX_BYTES_PER_SIDE):
        self._cwd = Path(cwd).expanduser()
        self._max_bytes_per_side = max_bytes_per_side
        self._pending: dict[tuple[str, str], _PendingCapture] = {}
        self._pending_without_id: dict[tuple[str, str], list[_PendingCapture]] = {}
        self._baselines: dict[tuple[str, Path, bool], _FileSnapshot] = {}
        # Baseline keys already reported as changed: undoing that is news too.
        self._reported: set[tuple[str, Path, bool]] = set()

    @staticmethod
    def _key(request_id: str, tool_use_id: str | None) -> tuple[str, str] | None:
        if not request_id or not tool_use_id:
            return None
        return request_id, tool_use_id

    def start(
        self,
        *,
        request_id: str,
        tool_use_id: str | None,
        tool_name: str | None,
        arguments: dict[str, Any] | None,
    ) -> None:
        """Remember the declared file and its bytes immediately before execution."""
        key = self._key(request_id, tool_use_id)
        if not request_id or not is_file_modifying_tool(tool_name):
            return
        args = arguments if isinstance(arguments, dict) else {}
        # NotebookEdit names its target notebook_path, not file_path.
        raw_path = args.get("file_path") or args.get("notebook_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return
        try:
            absolute_path = self._resolve_path(raw_path)
            repo_root = self._find_repo_root(absolute_path)
            repo_label = repo_root.name if repo_root is not None else absolute_path.parent.name
            repo_key = "workspace"
            # Keep the exact normalized tool argument as the persistence key.
            # The app-side TOOL_END path sees this same value before the richer
            # bridge companion arrives, so both upserts converge on one row.
            repo_path = raw_path.replace("\\", "/")
            declared = Path(raw_path).expanduser()
            if not declared.is_absolute():
                declared = self._cwd / declared
            metadata_only = self._is_sensitive(declared) or self._is_sensitive(absolute_path)
            pending = _PendingCapture(
                tool_name=canonical_tool_name(tool_name),
                arguments=dict(args),
                absolute_path=absolute_path,
                repo_key=repo_key,
                repo_label=repo_label or repo_key,
                repo_path=repo_path,
                in_repo=repo_root is not None,
                repo_root=repo_root,
                before=self._baselines.setdefault(
                    (request_id, absolute_path, metadata_only),
                    self._read_snapshot(absolute_path, metadata_only=metadata_only),
                ),
                metadata_only=metadata_only,
            )
            if key is not None:
                self._pending[key] = pending
            else:
                self._pending_without_id.setdefault(
                    (request_id, canonical_tool_name(tool_name)), []
                ).append(pending)
        except Exception:
            logger.debug("tool changed-file capture failed to start", exc_info=True)

    def finish(
        self,
        *,
        request_id: str,
        tool_use_id: str | None,
        tool_name: str | None = None,
    ) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
        """Return ``(tool_name, arguments, captured_file)`` for one completed tool."""
        key = self._key(request_id, tool_use_id)
        pending = self._pending.pop(key, None) if key is not None else None
        if pending is None and request_id and is_file_modifying_tool(tool_name):
            pending_key = (request_id, canonical_tool_name(tool_name))
            queue = self._pending_without_id.get(pending_key)
            if queue:
                pending = queue.pop(0)
                if not queue:
                    self._pending_without_id.pop(pending_key, None)
        if pending is None:
            return None
        try:
            before = pending.before
            after = self._read_snapshot(pending.absolute_path, metadata_only=pending.metadata_only)
            if before.redacted or after.redacted:
                if before.redacted and after.redacted and before.signature == after.signature:
                    return None
                # A newly sensitive target must not expose an earlier baseline.
                before = _FileSnapshot(before.exists, None, False, True, None, redacted=True)
                after = _FileSnapshot(after.exists, None, False, True, None, redacted=True)
            reported_key = (request_id, pending.absolute_path, pending.metadata_only)
            if (
                before.exists == after.exists
                and before.binary == after.binary
                and before.digest == after.digest
                and not before.truncated
                and not after.truncated
                and reported_key not in self._reported
            ):
                return None
            self._reported.add(reported_key)
            additions, deletions = self._line_counts(before, after)
            if not before.exists and after.exists:
                change_kind = "added"
            elif not after.exists:  # including a file this turn created and removed
                change_kind = "deleted"
            else:
                change_kind = "modified"
            binary = before.binary or after.binary
            captured = {
                "repo_key": pending.repo_key,
                "repo_label": pending.repo_label,
                "path": pending.repo_path,
                "in_repo": pending.in_repo,
                "change_kind": change_kind,
                "additions": additions,
                "deletions": deletions,
                "binary": binary,
                "truncated": before.truncated or after.truncated,
                "content_type": None if binary or before.redacted or after.redacted else "text/plain; charset=utf-8",
                "before_b64": self._encode(before.data) if before.exists else None,
                "after_b64": self._encode(after.data) if after.exists else None,
                # TASK-1275 S2: raw evidence for app-side workspace identity.
                # The app resolves repo/workspace identity at persist time;
                # the bridge only reports what it observed at TOOL_END.
                "absolute_path": str(pending.absolute_path),
                "provenance": "tool",
                **self._git_facts(pending.repo_root),
            }
            return pending.tool_name, pending.arguments, captured
        except Exception:
            logger.debug("tool changed-file capture failed to finish", exc_info=True)
            return pending.tool_name, pending.arguments, {
                "repo_key": pending.repo_key,
                "repo_label": pending.repo_label,
                "path": pending.repo_path,
                "in_repo": pending.in_repo,
                "change_kind": "modified",
                "binary": False,
                "truncated": False,
            }

    def captured_paths(self, request_id: str) -> list[Path]:
        """Absolute paths this request's file tools declared (TASK-1218)."""
        return [path for key, path, _ in self._baselines if key == request_id]

    def discard_request(self, request_id: str) -> None:
        # list(): finish() pops from this dict on a worker thread.
        stale = [key for key in list(self._pending) if key[0] == request_id]
        for key in stale:
            self._pending.pop(key, None)
        stale_queues = [key for key in list(self._pending_without_id) if key[0] == request_id]
        for key in stale_queues:
            self._pending_without_id.pop(key, None)
        baseline_keys = [key for key in self._baselines if key[0] == request_id]
        for key in baseline_keys:
            self._baselines.pop(key, None)
            self._reported.discard(key)

    def _resolve_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = self._cwd / candidate
        return candidate.resolve(strict=False)

    @staticmethod
    def _git_facts(repo_root: Path | None) -> dict[str, str]:
        """Branch and HEAD of the checkout at TOOL_END; omitted when unknown."""
        if repo_root is None:
            return {}
        facts: dict[str, str] = {}
        for key, args in (
            ("git_head_sha", ("rev-parse", "--verify", "-q", "HEAD")),
            ("git_branch", ("symbolic-ref", "-q", "--short", "HEAD")),
        ):
            try:
                result = subprocess.run(
                    ("git", "-C", str(repo_root), *args),
                    capture_output=True, text=True, timeout=2, check=False,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            value = result.stdout.strip()
            if result.returncode == 0 and value:
                facts[key] = value
        return facts

    @staticmethod
    def _find_repo_root(path: Path) -> Path | None:
        current = path if path.is_dir() else path.parent
        for candidate in (current, *current.parents):
            if (candidate / ".git").exists():
                return candidate
        return None

    def _is_sensitive(self, path: Path) -> bool:
        root = self._find_repo_root(path)
        relative = str(path.relative_to(root)) if root is not None else str(path)
        if not is_sensitive_path(relative):
            return False
        tracked = False
        if root is not None:
            try:
                result = subprocess.run(
                    ("git", "-C", str(root), "--literal-pathspecs", "ls-files", "--error-unmatch", "--", relative),
                    capture_output=True, timeout=2, check=False,
                )
                tracked = result.returncode == 0
            except (OSError, subprocess.SubprocessError):
                pass  # Fail closed if the tracked-source exception cannot be proved.
        return is_sensitive_path(relative, tracked=tracked)

    def _read_snapshot(self, path: Path, *, metadata_only: bool = False) -> _FileSnapshot:
        if metadata_only or self._is_sensitive(path) or self._is_sensitive(path.resolve(strict=False)):
            signature = path_stat_signature(path)
            return _FileSnapshot(signature is not None, None, False, True, None, signature, True)
        try:
            if not path.is_file():
                return _FileSnapshot(False, None, False, False, None)
            with path.open("rb") as handle:
                data = handle.read(self._max_bytes_per_side + 1)
            truncated = len(data) > self._max_bytes_per_side
            if truncated:
                data = data[: self._max_bytes_per_side]
            binary = b"\0" in data[:8192]
            return _FileSnapshot(
                True,
                None if binary else data,
                binary,
                truncated,
                hashlib.sha256(data).hexdigest(),
            )
        except OSError:
            return _FileSnapshot(False, None, False, False, None)

    @staticmethod
    def _encode(data: bytes | None) -> str | None:
        if data is None:
            return None
        return base64.b64encode(data).decode("ascii")

    @staticmethod
    def _line_counts(before: _FileSnapshot, after: _FileSnapshot) -> tuple[int | None, int | None]:
        if before.binary or after.binary or before.data is None and before.exists or after.data is None and after.exists:
            return None, None
        return count_changed_lines(before.data, after.data)
