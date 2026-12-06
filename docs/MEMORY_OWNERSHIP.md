# History ownership activation

## Contract

A durable `memory_ownership_activations` row, keyed by canonical storage
identity, scopes a bot's message search and stats reads to the caller's own
sessions. Backend authority is immutable and per call, never stored on a cached
per-bot backend. Omitted authority is **not** operator authority. MCP resolves
the registered caller before touching storage; internal user-less clients and
service-credential HTTP operations remain operator calls.

Existing unmarked bots keep legacy behavior until an operator activates each
one. A genuinely new profile is marked in its creation transaction, including
direct/import creation. Rediscovery or partition recreation never marks an
existing profile. Retained data, conflicting storage identities and retired
aliases cannot silently become a fresh identity.

## Activating one bot

The helper is `python -m scripts.memory_ownership`. It has no all-bots/wildcard
mode and never auto-selects a user. Output is counts, refusal/remedy and status
only. Use the installation's approved database tooling; never put database
credentials on a command line.

1. **Plan**: `activate --bot <canonical-slug> --actor <operator-id>` is a dry
   run by default. Review refusals before applying.
2. **Attest only when justified**: `--attest-user <human-id>` records one human
   owner and refuses another proven human. Service/bot authors or guessed legacy
   sessions never prove a human owner. `--mark-only` activates without recording
   an owner, even with uncertain evidence; it is mutually exclusive with
   attestation and never an inference fallback.
3. **Apply**: repeat the exact command with `--apply`. Evidence and marking are
   one READ COMMITTED transaction under writer-excluding locks across profiles,
   sessions, live/forgotten messages and the marker table. The helper times out
   on unavailable locks instead of waiting. Repeated activation is a no-op.
4. **Verify**: `status` reports total profiles and unmarked counts.

## Lifecycle

Purge retains and inventories the activation record. HTTP creation refuses a
retained activation identity; do not delete the record to make a slug reusable.
A manual rename/move must carry the activation row to the new sanitized storage
identity in the same maintenance transaction as the data move.

## Verification map

- `test_memory_ownership_migration_pg.py`: inferred/attested/mark-only
  activation, legacy refusal, writer exclusion, idempotence and profile lifecycle.
