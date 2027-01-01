# Test suites

Use the Make targets below on a Unix runner with Python 3.12+, `uv`, and Docker
(for PostgreSQL). `make` and CI invoke the same `scripts/test_suite.py` runner.
It rejects concurrent suites on the same host and exits nonzero on failed
selection, missing PostgreSQL suites, PostgreSQL/local skips, or a slow unit.
Do not use `pytest -m ""`: that bypasses the external-target boundary.

Tests never touch the live database. The SQL suites start their own disposable
PostgreSQL; never point them, or a migration you are trying out, at the database
your install runs on.

### Bridge shells and the shared environment

The bridge's installed Bash PreToolUse hook rejects `uv run`, `uv sync`,
environment-changing `uv pip`/`pip` commands and environment creation when they
target the shared workspace's `llm-bawt/.venv`. Admission happens before uv or
Python starts: even a focused `uv run pytest tests/test_file.py` can otherwise
recreate that host-owned environment with a bridge-only interpreter.

This is not a blanket ban on pytest, ruff or uv. Use a task-local environment in
an isolated worktree, or the repository's Make target on the configured test
host. Existing-environment focused checks stay allowed; full suites run as the
`llm-bawt.test-run` ops job (bots) or `make test-all` (people). The hook follows the shell cwd,
`cd`, uv's directory/project options, explicit environment targets and common
shell wrappers. It is an accident guard, not a security boundary or a complete
shell interpreter. No dependency installation is performed by the hook.

| Command | Selection | Requirements |
| --- | --- | --- |
| `make test` | Hermetic unit tests, zero skips; lists the slowest cases | Python only |
| `make test-pg-acceptance` | All manifest-listed private SQL tests, zero skips | Docker with pinned pgvector image |
| `make test-offline-integration` | Real local HTTP/thread lifecycle and real SDK wire integration, zero skips | Loopback/in-memory transport |
| `make test-sdk-probe` | Optional installed SDK subprocess against fake localhost upstream, zero skips | Installed SDK CLI; never operational bot/provider |
| `make test-integration` | Private SQL, then local HTTP/thread tests | Docker + loopback |
| `make test-all` | **Every offline test exactly once**: unit, SQL, local | Docker + loopback, plus the maintainer's private word list; without that list it stops before any test |
| `make test-offline` | The same suites without the word-list check and the `host_only` tests: **use this on a fresh clone** | Docker + loopback |
| `make test-cov` | Hermetic coverage (not a latency gate) | Python only |
| `make test-profile` | Detailed hermetic setup/call/teardown timings | Python only |
| `make test-target NODES=tests/test_file.py::test_name` | Explicit offline target, no skips | Relevant private fixtures |
| `make test-rules` | `make lint`, and tests that read the whole repo (`RULE_CHECKS` in `tests/suite_manifest.py`; add new ones there). Every focused ops run also runs them and shows a failure as a warning | Private PostgreSQL |
| `make test-snapshot PATCHES="…"` | `test-all` (or `test-target` with `NODES`) on exactly BASE + patches in a throwaway worktree | Test host only; see below |
| `make test-stress [STRESS_BASE=origin/master] [REPEAT=10] [FILES="…"]` | Optional diagnostic: test files added or modified since `STRESS_BASE` forked, `REPEAT` times under CI's conditions | Linux, 2+ CPUs; see below |
| `make gate REV=<sha> AUTHOR=<bot>` / `make gate-receipt REV=<sha>` | The llm-bawt SHIP gate (`lint`, then `test-all`, on exactly `REV`) / its newest receipt | Test host only; see below |
| `make test-sweep` | One round of every offline test under CI's conditions | Docker + loopback |
| `make test-service` / `make test-paid` | **Refuse** until a disposable service/DB and credential scope are provisioned and verified | Never run against live :8642 |

## Slow and hung tests (TASK-4173)

A test that passes never fails the run for being slow: how long it takes
depends on what else the machine is doing. The unit suite lists its ten slowest
phases over 1 s for information. The limit that does fail a run is for hangs
(`tests/hang_watchdog.py`, limits in `pyproject.toml`): a test still running
after 60 s prints every thread's stack, and after 5 minutes its process ends
and the test is reported failed by name.

Fixtures that need a file-backed SQLite engine use
`tests/sqlite_support.py::fast_sqlite_engine`, which turns off per-commit fsync
(`PRAGMA synchronous = OFF`); that is the dominant cost of such fixtures on a
virtual disk and no test relies on durability across a power loss.

## CI's conditions on echo: the optional stress diagnostic (TASK-1457)

echo is fast enough that a timing-dependent test passes there and fails on
GitHub's 4-vCPU runner. `make test-stress` reruns the tests a push adds or
changes the way CI runs them: this process, its pytest workers and the private
PostgreSQL container pinned to 2 CPUs (the container through
`docker run --cpuset-cpus`, from `LLM_BAWT_TEST_PG_CPUSET`), with CI's worker
count read from the `make test-all` step's `env` in
`.github/workflows/tests.yml`, so the two can't drift. Each changed file runs in
the partition and with the flags `make test-all` gives it; a changed
integration test that isn't in a gate suite fails the step. Any failure in any
of the `REPEAT` rounds (default 10) fails it, naming the round and partition.
It is a diagnostic for chasing a suspected flake, not a push requirement:
repeated rounds only find a timing dependence by chance, and they cost minutes.

**SHIP gate.** An llm-bawt SHIP needs a PASSED `make gate REV=<tip> AUTHOR=<bot>`
receipt for the exact commit being pushed. It runs `make lint`, then
`make test-all`, on exactly `REV` in a throwaway worktree; a lint error fails it
before any test runs. `make gate-receipt REV=<tip>` prints the newest
such receipt and exits 0 only if it passed (1 failed, 2 none). A `PATCHES`
trial never counts, because it tested other bytes.

## Timing patterns the guard rejects (TASK-1457)

`tests/test_timing_guard.py` (scanner: `tests/timing_guard.py`) fails on the
two patterns behind most CI-only failures:

- **Hand-rolled `pg_stat_activity` polling.** PostgreSQL snapshots that view
  once per transaction, so a loop polling inside one keeps its first view. Wait
  for a lock with `tests/pg_lock_wait.py::wait_blocked_by(engine, holder_pid,
  worker)`.
- **A fixed upper bound on wall-clock time** (`assert elapsed < 0.5`,
  `assert time.monotonic() < deadline`). Prove the behaviour instead: an event
  or barrier, the call's own timeout result, a count of the work done, or, for
  asyncio code, `tests/virtual_clock.py::run`, whose clock jumps to the next
  timer so elapsed time is exact and takes no real time (`follow=[module]` makes
  a module's own `time` reads follow it).

A justified exception carries `# timing-ok: <reason>` on the statement or the
line above. The reason is what a reviewer judges: typically a hang guard on a
real thread, process or PostgreSQL lock whose bound is far from both the normal
cost and the failure it rules out.

## Exact-bytes gate: `make test-snapshot` (TASK-1137)

A checkout can carry uncommitted work, so `make test-all` there tests a mix.
`make test-snapshot` runs the same suite on a detached git
worktree outside `~/dev` (`~/.cache/llm-bawt-test-snapshot/wt/`) holding only
BASE plus the given patches, then removes it on every exit path, including
failure and interrupt. Run it on the configured host
(`ssh "${TEST_HOST:?}" 'cd ~/dev/llm-bawt && make test-snapshot …'`); it refuses
inside a container.

| Variable | Meaning |
| --- | --- |
| `PATCHES="/abs/one.patch /abs/two.patch"` | Apply these patch files in order with `git apply --index` (no fuzz; any reject fails the run). |
| `BASE=<commit>` | Default `HEAD`. |
| `AUTHOR=<bot>` | Recorded in the receipt. |
| `NODES="tests/…"` / `SUITE=offline\|target\|gate\|sweep` | `NODES` alone selects `test-target`; the default is `test-all`. `gate` is `lint`, then `test-all`, recorded as a SHIP receipt; `sweep` is `test-sweep`. |
| `LOCK_WAIT=<s>` | How long to wait for another suite to finish (default 1800). The runner lock is never bypassed. |

**Receipt.** Every run writes `runs/<run_id>/receipt.json` (status, exit, base,
each patch's sha256 and pinned copy, `diff_sha256`, changed files, runner and
pytest summary lines, log path) and prints the same summary. `diff_sha256` is
sha256 of `git diff BASE` in the snapshot: the pin reviewers use. Once committed
on BASE it equals sha256 of `git diff <commit>^ <commit>`. It is not the patch
file's sha256 (patch text carries its own headers); the receipt records both.
An interrupted or finished suite has its whole process group stopped, so no
descendant outlives the run holding the runner lock. The run id and
receipt path print first, so a caller that disconnects can read the receipt
later; the run continues without stdout. Exit codes: 0 passed, 1 failed /
patch rejected / error, 2 refused before testing, 130 interrupted. A patch that
changes the runner itself (`Makefile`, `scripts/test_suite.py`, `tests/conftest.py`,
…) is flagged in the receipt: that gate ran the patched runner. Run directories
are pruned after 14 days, so commit (or re-gate) a reviewed patch before then.

Only `.git/worktrees/<run_id>` metadata (and new blob objects) are written in
the canonical repository; the working tree, index, HEAD, branches and stash
are untouched. A snapshot left by a killed run is removed by the next run.

The required offline gate compares pytest's safe collection with the union of
three disjoint suites and reports selected counts before executing any test.
Markers alone decide the suite, so a new test needs no registration: `integration`
runs on the private PostgreSQL cluster, `integration` plus `offline_integration`
runs without one, and anything else is a unit test. `service`, `llm_call`, and
`external` are excluded; optional `sdk_probe` cases run with `make test-sdk-probe`
using fake local providers and never run implicitly. The unit gate now requires
zero skips; its former ten skips were opt-in SDK probes misclassified as units.
Raw pytest still has its historical hermetic default but is not a full gate.

The PostgreSQL fixture runs one pinned, networkless Docker container per pytest
session (one per xdist worker if workers are used), bound only to a
pytest-owned Unix socket with **no published port**. Its disposable PGDATA uses
a 512 MiB tmpfs per worker (at most 4 GiB with the default eight-worker cap),
removed with the container; PostgreSQL's fsync and commit settings are unchanged.
This avoids overlay-filesystem startup and schema-write costs without changing
the suite manifest, worker scheduling or host runner lock. An isolated ops gate's
externally provisioned sidecar storage is unaffected.
Each module receives its
own randomly named `_test` database; function-level schema/DB tests retain
independent transactions/databases. Only the `postgres` maintenance database
is used for CREATE/DROP DATABASE and connection identity checks. The DBAPI
connection guard and test-specific configuration remain mandatory; module DBs
are force-dropped after engine disposal, then the container stops. No test may
use an operational service or an inherited PostgreSQL address.

Current external-only tests are the CLI module (its subprocess targets are
hardcoded for an unverified service and can mutate real bot data) and the
read-only live-bot timeline parity class. Their `service`/`external` markers
make them explicit omissions from offline coverage. A paid-LLM target must
also be provisioned with separately scoped credentials before that suite can
be enabled. An explicit command that fails safely is preferable to one that
appears to pass by skipping every case or that contacts production.

For profiling, compare `make test-profile` and the unit gate on a quiet runner.
The initial default-suite sample (3,830 passed, 10 skipped, 404 deselected,
156.97 s) had 60 cases above 1 s when fixture time was included. A later
isolated host sample (3,832 passed, 10 skipped, 404 deselected, 46.93 s) had
only three: two real HTTP shutdowns (~2 s each, correctly classified as
local integration) and one delivery poll (~1 s, now driven by an event).
A real OpenAI-SDK-over-mock-HTTP wire test sometimes exceeded 1 s in later
runs; it is also local integration, not a pure unit.
Transient load should be measured again rather than treating a slow run as
proof that each test's own work takes a second.
