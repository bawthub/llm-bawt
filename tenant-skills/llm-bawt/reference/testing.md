# Testing

## Where tests run

In the user's repositories, use each repository's own test commands. Find them in the repository's contributing guide, agent instructions, `package.json` scripts, Makefile or CI configuration, and run them from the checkout or worktree that holds your change.

- Run the tests that cover the change first. Run the full suite when the repository asks for it or the change is broad.
- Add a regression test for a bug fix when practical. Wait on events or results in tests, not on sleeps or tight time limits.
- If a tool or dependency is missing, install it the way the repository documents. If you can't, tell the user which checks didn't run.
- Never point tests at the user's live database or services. Use the repository's test configuration or a disposable copy.
- Report the exact command and its result. Don't claim a check you didn't run.

## Tests that take a long time

A quiet command can outlast the [turn limits](../SKILL.md#long-running-work). For a suite that runs longer than a few minutes, either let the repository's CI run it, or start it detached with its output and exit code written to files:

```sh
mkdir -p <log-dir>
setsid nohup sh -c '<test command>; echo $? > <log-dir>/exit' > <log-dir>/run.log 2>&1 &
echo $! > <log-dir>/pid
```

Nothing wakes you when a detached run ends, so set one `<mcp>schedule_wakeup` for when it should be done, then end your turn. Don't poll. A run started inside the agent container stops if that container restarts: no exit file and no live process means it didn't finish. To cancel one, follow [Stopping jobs safely](../SKILL.md#stopping-jobs-safely).

## Checking a screen

Open the user's running app in the browser tools and check it at phone and desktop width. Take screenshots of what changed.
