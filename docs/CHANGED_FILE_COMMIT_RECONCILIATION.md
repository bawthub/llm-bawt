# Changed-file commit reconciliation

## Authority

Turn snapshots remain immutable historical evidence. `commit_requested_at` means
only that a user requested an action; it never proves a successful commit.

The conversation aggregate and trigger-keyed history reads now annotate each file
with `commit_state`: `committed`, `pending`, `unknown`, or `not_applicable`.
`commit_evidence` contains tracked repository ID, relative path, checked HEAD and,
when proved, the commit hash. It makes **no push claim**.

The app has no repository mount. It posts bounded snapshot descriptors (hashes,
paths, capture time; no file contents) to BawtHub's internal-only
`POST /internal/changed-files/commit-evidence`. BawtHub resolves paths exclusively
through its tracked-repository catalog and read-only `/repos` mount. Explicit
capture-root mappings bridge container/host/tilde paths to that catalog; basename
and arbitrary suffix matching are not authority.

The verifier reads reachable first-parent commits after capture, checks exact
SHA-256 blob content, and requires an actual path transition. Deletion also needs
matching parent bytes; rename needs matching old bytes, new bytes and old-path
removal. Clean working-tree status alone proves nothing. Matching dirty bytes
not in HEAD are pending; missing, discarded, incomplete or unavailable evidence
is unknown. Errors never turn into success.

Conversation results retain `history_files` for every snapshot. Latest snapshots
control actionable scope (canonical repo ID/path where available), while older
snapshots retain their own content and commit evidence. `Commit all` excludes only
verified covered files (plus explicitly dismissed scratch files). Requested but
unverified files remain visible. The client no longer consumes the current-turn
Bash-output hash parser as commit authority. Completion/reconnect/focus invalidates
the conversation query; all visible turn cards share its evidence.

## Settings

- App setting: `BAWTHUB_TASK_ASSOCIATION_INTERNAL_URL`, BawtHub's internal listener, default `http://frontend-prod:3002`.
- BawtHub setting: `CHANGED_FILES_CAPTURE_ROOTS`, colon-separated mount roots;
  defaults to `/home/bridge/dev:~/dev` in
  `frontend/server/routes/changed-file-evidence.ts`. Additional host roots belong
  in that deployment setting, not a personal-home source default.

## Conservative bounds / limits

- At most 200 newest snapshot descriptors per read; older overflow stays unknown.
- Four Git workers, batch start budget 8 seconds, per-snapshot traversal deadline,
  2.5-second subprocess timeout, 100 first-parent path commits, 1 MiB file limit.
- Binary/truncated/content-less snapshots stay unknown.
- Exact content coverage is deliberately conservative: later combined edits that
  never existed as the exact captured blob cannot be claimed committed. No fuzzy
  hunk-overlap success. Earlier same-path snapshots remain browsable even when a
  newer committed snapshot removes that path from actionable scope.
- Same-second capture/commit ordering is ambiguous with Git's second-resolution
  timestamps; such evidence stays unverified rather than allowing a pre-capture
  commit to count. Clock skew can similarly cause conservative unknown results.
- Unmapped capture roots and relative paths without canonical identity fail closed.
- No durable Git evidence cache: refresh recomputes from current reachable history,
  so resets/history rewrites do not leave stale success records.
