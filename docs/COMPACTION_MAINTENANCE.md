# Messages sent during a `/compact`

What the summary itself is told to keep is in
[COMPACTION_POLICY.md](COMPACTION_POLICY.md).

## Supported entry points

- A text `/v1/chat/steer` submission against an explicit `/compact` turn is
  retained in the existing durable delivery outbox, not injected into the SDK.
  Both `now` and `next` user priorities become subsequent ordinary work.
- An actual `/compact` submitted through text steering against an ordinary turn
  is also queued as its own turn. Bridge send preflight therefore applies the
  default guidance to a bare command; custom instructions bypass that default.
- Unaccepted durable bot deliveries wait behind an explicit compact turn's
  publication barrier. Their original payload and stable recovery identities
  remain owned by the existing outbox, not a second queue implementation.
- The bridge rejects SDK injections into an explicit maintenance run, including
  the race where the app has already selected a steer. Definitive unaccepted
  maintenance errors allow existing fallback recovery. Accepted or ambiguous
  steers retain the SAME deterministic RPC; they must never become new turns.
- Classification is an actual leading `/compact` token, including whitespace and
  multiline suffixes, not ordinary prose mentioning the command.

## Acceptance, ordering, and recovery

The user route validates ownership through its existing checks and retains the
original user-message UUID, user author, source session, and exact received text.
The durable acceptance boundary is the outbox insert. The idempotency key combines
source turn and user-message UUID; retrying after source completion reattaches to
the same record rather than returning a stale-turn response that invites a fresh
send. The first stored payload wins even if a retry changes its text.

Eager history persistence uses that same UUID. A transient history error does not
undo acceptance: the dispatcher still wakes and normal dispatch repairs history.
A lifecycle notification exception is logged, not surfaced as a rejected durable
submission. The UI queued acknowledgment removes the optimistic interrupt anchor
while retaining its message identity; successor output uses normal turn events.
A delayed acknowledgment cannot regress an already-started/completed lifecycle.

Each unaccepted delivery captures a maintenance source in metadata at enqueue.
This read-only snapshot deliberately takes **no target advisory lock**: scheduled
prompt producers can already hold a job lock, whereas dispatch orders locks
`target -> job -> delivery`. Adding a target lock in enqueue would invert that
order. Claim rechecks the boundary under the existing target lock. Mutations to
an existing barrier also use that lock.

A terminal `turn_logs` row is insufficient: the app can wake the dispatcher before
publishing its ordinary `turn_complete`. Before claiming a successor, the
dispatcher publishes a canonical terminal snapshot and requires the Redis XADD
acknowledgment. Failure/None leaves work queued. Release records the matching
source ID; a new compaction discovered before claim establishes a new fence.

A crash after XADD but before the DB receipt can repeat the **same terminal
snapshot**, including turn/assistant-message IDs; it does not replay the work.
Different FIFO heads may also publish the same source snapshot. Existing frontend
assistant-ID deduplication is relied upon. This is at-least-once notification,
not a claim of exactly-once event delivery. Work execution inherits the existing
outbox's bounded recovery contract and deterministic bridge request IDs.

No-progress and failed-publication drains do not immediately wake themselves.
Real wake signals or the existing recovery sweep retry them, avoiding a hot loop.

## Limits

- This recognizes explicit `/compact` commands, not a compaction the CLI starts by
  itself inside an ordinary turn.
- It covers text steering and the delivery queue. Direct `/v1/chat/completions`
  requests, messages with attachments and `/new` don't wait for a compaction.
- A queued message can't be cancelled or escalated from the steer controls.

Tests: `tests/test_maintenance_queue.py`, `tests/test_maintenance_dispatch.py`.
