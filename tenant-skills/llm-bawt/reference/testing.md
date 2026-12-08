# Testing llm-bawt

Run the tests that exercise the change using the repo Make targets on the host from the host-visible task worktree:

```sh
make test-target NODES="tests/test_relevant.py"
```

From a bridge, run that command over SSH to the host, because the bridge has no pytest. Never export `GIT_DIR`/`GIT_WORK_TREE` for it: a test's `git init` then rewrites the shared checkout's config (TASK-2302), and the test suite now drops them anyway. If the tree's `.git` link names a bridge path the host can't see, the run prints a relative `gitdir:` line to write into `.git` instead; it resolves from both sides. In a house, plain `pytest <named files>` works in place. Keep host runs to named files or nodes; broad subsets and project-wide typechecks go through the heavy queue (see houses.md). Neither the queue nor a house can run the full unit suite or gate. Don't rebuild host dependencies inside a bridge. Use `make lint` when relevant. Add a meaningful regression for a bug fix when practical. Use existing deterministic test helpers rather than sleeps or tight wall-clock assertions.

A full suite runs as an ops job: `ops_run` the repo's `<repo>.test-run` operation (`llm-bawt.test-run`, `bawthub.test-run`) with the exact 40-character `commit` and a `suite` (`gate`), then end your turn. The job builds disposable containers at that commit, with a throwaway database where a suite needs one, and its receipt wakes you with the verdict. A commit that already passed the same suite reuses that receipt instead of rerunning. Don't launch suites as detached shells, `nohup` or SDK background commands, and don't poll or sleep-loop for a result. The bridge refuses suite-scale commands and points here. The integrator's publication gate is the same job with `suite=gate` on the batch tip; `gate-push` accepts its succeeded receipt for that exact SHA. Do not repeat a full suite for local iterations or at restart time when the exact receipt already exists. A test that still breaches its time budget after the in-run re-time is rerun once alone after the main run and judged on that time, so gate load alone can't fail it; the log shows both timings. Don't raise a budget for a load-only overrun (TASK-2303).

To cancel a host check, follow [Stopping jobs safely](../SKILL.md#stopping-jobs-safely) for safe PID/process-group or queue cancellation.

`make test-sdk-probe` tests real CLI protocol behavior when that boundary changes. A dev VM via BawtHub `make vm-push VM=<name> SRC=<worktree>` is useful for an actual tenant-flow change, not a mandatory extra check for every edit. Test-runner details and suite registration live in repo `docs/TESTING.md`.
