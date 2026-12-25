"""Summaries of the files a turn or a conversation changed.

``ChangedFilesStore`` holds the rows; this module turns them into what the UI
shows, and asks BawtHub which of the edits are already committed.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime
from typing import Any

from .commits import pending_summary, reconcile_files
from .store import IDENTITY_FIELDS, ChangedFilesStore, TurnChangedFile

_WORKTREE_SEGMENT = re.compile(r"/\.worktrees/([^/]+)/")

Chain = list[TurnChangedFile]


def serialize_changed_file(row: TurnChangedFile) -> dict[str, Any]:
    """Metadata-only shape for one changed file. No bytes; the client fetches
    content lazily by (turn_id, repo_key, path)."""
    from .decisions import snapshot_version
    from .defaults import default_ignored
    from agent_bridge.sensitive_paths import is_sensitive_path

    version = snapshot_version(row)
    has_before = bool(row.before_blob_key or row.before_sha256)
    has_after = bool(row.after_blob_key or row.after_sha256)
    return {
        # Real turn id so the client can lazily fetch this file's content by
        # (turn_id, repo_key, path) regardless of how the summary is keyed.
        "turn_id": row.turn_id,
        "repo_key": row.repo_key,
        "repo_label": row.repo_label,
        "path": row.path,
        "old_path": row.old_path,
        "change_kind": row.change_kind,
        "additions": row.additions,
        "deletions": row.deletions,
        "binary": row.binary,
        "truncated": row.truncated,
        # Whether a text diff is available to open. Binary and content-less
        # rows render as a non-clickable entry.
        "has_content": (not row.binary) and (has_before or has_after),
        # Metadata-only secret row (e.g. an ignored .env a bot touched): the
        # snapshot recorded a stat change but withheld every byte. Commit
        # scopes must never name it.
        # Check every spelling: a sensitive declared alias (.env symlink) can
        # resolve to an ordinary repo-relative target.
        "sensitive": not (has_before or has_after) and any(
            is_sensitive_path(p) for p in (row.path, row.repo_relative_path) if p
        ),
        "content_type": row.content_type,
        # None = unknown (legacy/fallback rows) — the UI treats only an explicit
        # False as "scratch file, not committable".
        "in_repo": row.in_repo,
        "created_at": (row.created_at.isoformat() if isinstance(row.created_at, datetime)
                       else str(row.created_at)),
        "before_sha256": row.before_sha256,
        "after_sha256": row.after_sha256,
        "snapshot_version": version,
        "ignored": row.ignored_version == version or (
            row.restored_version != version and default_ignored(
                provenance=row.provenance, path=row.repo_relative_path or row.path,
            )
        ),
        "commit_requested": row.commit_requested_at is not None,
        "commit_state": "not_applicable" if row.in_repo is False else "unknown",
        **{key: getattr(row, key, None) for key in IDENTITY_FIELDS},
    }


def build_turn_summary(turn_id: str, rows: list[TurnChangedFile]) -> dict[str, Any]:
    """Aggregate a turn's changed-file rows into one summary payload.

    Deduplicated already (unique per (turn_id, repo_key, path) in the table).
    Used verbatim as ``turn_complete.changed_files`` AND the read-API body.
    """
    files = [serialize_changed_file(r) for r in rows]
    counted = [f for f in files if not f["ignored"]]
    total_add = sum(f["additions"] or 0 for f in counted)
    total_del = sum(f["deletions"] or 0 for f in counted)
    summary = {
        "turn_id": turn_id,
        "files": files,
        "total_files": len(counted),
        "total_additions": total_add,
        "total_deletions": total_del,
    }
    if rows and all(row.commit_requested_at is not None for row in rows):
        summary["commit_requested"] = True
    return summary


def build_uncommitted_summary(rows: list[TurnChangedFile]) -> dict[str, Any]:
    """Collapse conversation rows to one file per repo/path, newest diff wins."""
    turn_ids = list(dict.fromkeys(row.turn_id for row in rows))
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row.repo_key, row.path)
        current = serialize_changed_file(row)
        previous = merged.get(key)
        if previous is not None:
            current["additions"] = (previous.get("additions") or 0) + (current.get("additions") or 0)
            current["deletions"] = (previous.get("deletions") or 0) + (current.get("deletions") or 0)
            current["old_path"] = previous.get("old_path") or current.get("old_path")
            if current.get("in_repo") is None:
                current["in_repo"] = previous.get("in_repo")
            if previous.get("change_kind") == "added" and current.get("change_kind") != "deleted":
                current["change_kind"] = "added"
        merged[key] = current
    files = list(merged.values())
    counted = [file for file in files if not file["ignored"]]
    return {
        "turn_id": turn_ids[-1] if turn_ids else "",
        "turn_ids": turn_ids,
        "files": files,
        "total_files": len(counted),
        "total_additions": sum(file.get("additions") or 0 for file in counted),
        "total_deletions": sum(file.get("deletions") or 0 for file in counted),
    }


def _net_zero_chain(files: list[dict[str, Any]]) -> bool:
    """Require a complete, same-workspace chain, not just equal endpoints."""
    def side(file: dict[str, Any], name: str) -> str | None:
        digest = file.get(f"{name}_sha256")
        if digest:
            return digest
        # Missing capture bytes are NOT proof of an absent file. Only explicit
        # create/delete semantics let two absent endpoints compare equal.
        absent_kind = "added" if name == "before" else "deleted"
        if name == "before" and file["change_kind"] == "deleted" and file.get("deletions") == 0:
            return ""  # created and removed in one turn: nothing was there to delete
        return "" if file["change_kind"] == absent_kind else None

    workspace = files[0].get("workspace_id") or files[0]["repo_key"]
    previous_after = None
    for index, file in enumerate(files):
        if (file.get("binary") or file.get("truncated") or file.get("old_path")
                or file["change_kind"] == "renamed"
                or file.get("commit_state") == "committed"
                or (file.get("workspace_id") or file["repo_key"]) != workspace):
            return False
        before, after = side(file, "before"), side(file, "after")
        if before is None or after is None or (index and before != previous_after):
            return False
        previous_after = after
    return side(files[0], "before") == previous_after


def turn_summaries(
    store: ChangedFilesStore, turn_ids: list[str], *, user_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Return {turn_id: summary}; a turn without changes is absent."""
    return {turn_id: build_turn_summary(turn_id, rows)
            for turn_id, rows in store.rows_for("turn_id", turn_ids, user_id=user_id).items()}


def turn_summary(store: ChangedFilesStore, turn_id: str, *, user_id: str | None = None) -> dict[str, Any]:
    return turn_summaries(store, [turn_id], user_id=user_id).get(turn_id) or build_turn_summary(turn_id, [])


def trigger_summaries(
    store: ChangedFilesStore, message_ids: list[str], *, user_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Return {trigger_message_id: summary} keyed by user message id.

    One trigger message maps to one turn, so each summary carries that turn's id.
    """
    summaries = {message_id: build_turn_summary(rows[0].turn_id, rows)
                 for message_id, rows in store.rows_for("trigger_message_id", message_ids, user_id=user_id).items()}
    if summaries:
        reconcile_files([file for summary in summaries.values() for file in summary["files"]])
    return summaries


def uncommitted_summaries(
    store: ChangedFilesStore, *, session_id: str | None, bot_id: str, user_id: str,
    anchor_turn_id: str | None = None,
) -> tuple[str | None, dict[str, Any], dict[str, Any]]:
    """The conversation's id, its uncommitted files, and those of its other turns."""
    resolved, rows = store.conversation_rows(
        session_id=session_id, anchor_turn_id=anchor_turn_id, bot_id=bot_id, user_id=user_id)
    if resolved is None:
        empty = build_uncommitted_summary([])
        return None, empty, empty
    history = [serialize_changed_file(row) for row in rows]
    reconcile_files(history)
    summary, other = summarize_uncommitted(
        rows, history,
        current_turn_id=anchor_turn_id or (rows[-1].turn_id if rows else None),
        foreign_edits=lambda chains: store.chains_with_foreign_edits(chains, bot_id=bot_id, user_id=user_id),
    )
    return resolved, summary, other


def _canonical_key(file: dict[str, Any]) -> tuple[str, str, str]:
    proof = file.get("commit_evidence") or {}
    # Separate task worktrees hold separate copies of a repo path; an
    # edit committed in one must not hide a dirty edit in another.
    worktree = _WORKTREE_SEGMENT.search(file["path"])
    return (proof.get("repo_id") or file["repo_key"],
            proof.get("repo_path") or file["path"],
            worktree.group(1) if worktree else "")


def summarize_uncommitted(
    rows: Chain, history: list[dict[str, Any]], *, current_turn_id: str | None,
    foreign_edits: Callable[[list[Chain]], set[int]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Full and other-turn summaries of ``rows``, oldest first.

    ``history`` is each row serialized, with its commit evidence filled in.
    ``foreign_edits`` returns ``id()`` of each chain someone else also edited.
    """
    evidence = {(f["turn_id"], f["repo_key"], f["path"]): f for f in history}

    def aggregate(
        selected: list[TurnChangedFile],
    ) -> tuple[dict[str, Any], dict[tuple[str, str, str], list[TurnChangedFile]]]:
        """The selection's files, plus the edit chains that cancel out."""
        summary = build_uncommitted_summary(selected)
        for file in summary["files"]:
            proof = evidence[(file["turn_id"], file["repo_key"], file["path"])]
            for key in ("commit_state", "commit_reason", "commit_evidence", "commit_requested"):
                if key in proof:
                    file[key] = proof[key]
        # Capture paths may use ~/dev or the absolute mount spelling. Git's
        # tracked repo ID + exact relative path is the canonical identity.
        canonical: dict[tuple[str, str, str], dict[str, Any]] = {}
        path_keys: dict[tuple[str, str], tuple[str, str, str]] = {}
        for file in summary["files"]:
            key = _canonical_key(file)
            path_keys[(file["repo_key"], file["path"])] = key
            previous = canonical.get(key)
            if previous is None or file["created_at"] >= previous["created_at"]:
                canonical[key] = file
        chains: dict[tuple[str, str, str], list[TurnChangedFile]] = {}
        for row in selected:
            # Evidence may be absent on older/budget-exceeded rows. Every
            # row feeding a merged path must follow that path's final key,
            # never split into a partial chain based on its own evidence.
            key = path_keys[(row.repo_key, row.path)]
            chains.setdefault(key, []).append(row)
        summary["files"] = canonical
        return summary, {
            key: chain for key, chain in chains.items()
            if _net_zero_chain([evidence[(row.turn_id, row.repo_key, row.path)] for row in chain])
        }

    def finish(summary: dict[str, Any], cancelled: dict[Any, list[TurnChangedFile]]) -> dict[str, Any]:
        summary["files"] = [
            file for key, file in summary["files"].items()
            if key not in cancelled or id(cancelled[key]) in kept
        ]
        return pending_summary(summary)

    # History remains browsable, including covered snapshots from older turns.
    # Latest snapshot decides actionable scope; an older unverified version
    # must not resurrect a file after its newer snapshot was committed.
    everything = aggregate(rows)
    others = aggregate([row for row in rows if row.turn_id != current_turn_id])
    # Someone else's edit in between means a cancelled-out chain still shows.
    kept = foreign_edits([*everything[1].values(), *others[1].values()])
    summary = finish(*everything)
    summary["history_files"] = history
    other = finish(*others)
    other["history_files"] = [f for f in history if f["turn_id"] != current_turn_id]
    return summary, other
