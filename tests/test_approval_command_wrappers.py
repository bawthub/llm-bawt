"""TASK-2280 review: preserve execution contexts the old rm rule caught."""
import re
import time

import pytest

from llm_bawt.approvals.defaults import _DEFAULT_POLICIES


WRAPPERS = [
    "find . | xargs {command}",
    "find . | xargs -0 -r -n 2 {command}",
    "xargs -I{{}} -P4 {command}",
    "xargs --max-args=2 --delimiter '\\n' -- {command}",
    "find . -exec {command} {{}} +",
    "find . -name '*.o' -execdir {command} {{}} \\;",
    "({command})",
    "{{ {command}; }}",
    "for f in a; do {command}; done",
    "if true; then {command}; fi",
    "if false; then echo no; else {command}; fi",
    "if false; then echo no; elif {command}; then echo yes; fi",
    "timeout 5 {command}",
    "timeout --signal TERM --kill-after=1s 5.5m {command}",
    "nice {command}",
    "nice -n 5 {command}",
    "nice --adjustment=-5 -- {command}",
    "nohup {command}",
    "time -p {command}",
    "stdbuf -oL -e 0 {command}",
    "stdbuf --output=L -- {command}",
    "FOO=1 BAR='two words' {command}",
    "FOO= {command}",
    "cd /tmp && FOO=1 timeout 5 nice -n 2 {command}",
    "ssh host 'FOO=1 timeout 5 {command}'",
    "bash -c 'find . | xargs {command}'",
    "cd /tmp 2>/dev/null && {command}",
    "# note\n{command}",
    "x=$({command})",
    "while {command}; do :; done",
    "find . -name find -exec {command} \\;",
    "\\xargs {command}",
    # A path named find is an argument, however it is written.
    "find find -type f -exec {command} {{}} +",
    "find \\find -type f -exec {command} {{}} +",
    "find . -newer \\find -exec {command} {{}} +",
    "\\find . -exec {command} {{}} +",
    "find . -exec sudo \\find . -exec {command} {{}} + \\;",
    "bash -c 'find \\find -type f -exec {command} {{}} +'",
]


@pytest.mark.parametrize("category,command", [
    ("filesystem", "rm -rf x"), ("privilege", "sudo id"),
    ("filesystem", "\\rm -rf x"), ("privilege", "\\sudo id"),  # TASK-4528: skips aliases only
])
@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_execution_wrappers_are_command_positions(category, command, wrapper):
    rule = next(p for p in _DEFAULT_POLICIES if p["category"] == category)
    assert re.search(rule["pattern"], wrapper.format(command=command))


@pytest.mark.parametrize("command", [
    "echo 'find . | xargs rm -rf x'",
    "grep 'timeout 5 sudo id' fixture",
    "find . -name 'rm -rf' -print",
    "find . -name '-exec rm -rf' -print",
    "FOO='rm -rf x' echo safe",
    "xargs echo rm -rf x",
    "nice grep 'sudo id' fixture",
    "timeout 5 echo 'rm -rf x'",
    "stdbuf -oL printf '%s' 'sudo id'",
    "find . -exec echo 'rm -rf x' {} +",
    "{ echo 'rm -rf x'; }",
    "for f in a; do echo 'sudo id'; done",
    "xargs rm -- -rf",
    "FOO=1 rm ./prefix-rf",
    "\\rm ./x",
    "echo \\rm -rf x",
    "echo \\; \\rm -rf x",
    "grep '\\sudo id' fixture",
])
def test_wrapped_arguments_are_still_data(command):
    for rule in _DEFAULT_POLICIES[:2]:
        assert re.search(rule["pattern"], command) is None


@pytest.mark.parametrize("unit", [
    "find . -exec ", "\\find . -exec ", "find \\find -exec ", "find . -exec nice \\find ",
])
@pytest.mark.parametrize("prefix", ["", "bash -c '"])
def test_nested_finds_stay_linear(prefix, unit):
    """Reading each nested find two ways would double the work at every level."""
    for rule in _DEFAULT_POLICIES[:2]:
        started = time.monotonic()
        assert re.search(rule["pattern"], prefix + unit * 400) is None
        # timing-ok: hang detector; linear runs take ms, the exponential backtracking it guards against never finishes
        assert time.monotonic() - started < 1.0


def _force_push_rule() -> str:
    return next(p for p in _DEFAULT_POLICIES if p["category"] == "git")["pattern"]


@pytest.mark.parametrize("command", [
    "git push -f",
    "git push --force",
    "git push -f origin",
    "git push -f origin 2>/dev/null",
    "git push -o ci.skip -f origin",
    "git push --force --all origin",
    "git push origin main -f",
    "git push --force origin master",
    "git push origin +main",
    "git push --force-with-lease origin main",
    "git push -qf origin HEAD:main",
    "\\git push -f origin main",
    "git push -f origin HEAD:refs/heads/main",
    "git -C repo push -f",
    "cd x && git push -f origin main 2>&1 | tail -3",
    "ssh host 'git push -f origin main'",
    "ssh host 'git push -f'",
    # Codex review: targets a regex can't read might still be main.
    "git push -f origin ma\"in\"",
    "git push -f origin 'ma'in",
    "git push -f origin \\main",
    "git push -f origin {main,x}",
    "git push -f origin \"main\"",
    "git push -f origin \"refs/heads/*:refs/heads/*\"",
    "git push -f origin +refs/heads/*",
    "git push -f origin $BRANCH",
    "git push -f origin $(git branch --show-current)",
    "git push -f origin `git branch --show-current`",
    "git push -f origin HEAD",
    "git push -f origin @",
    "git push --mirror -f origin",
    # Codex re-review: shell quote removal still hands git a force flag.
    "git push \"-f\" origin main",
    "git push '--force' origin main",
    "git push -\\f origin main",
    "git push -\"f\" origin main",
    "git push '-f' origin",
    "git push '-f'",
])
def test_force_push_to_shared_or_unknown_branch_prompts(command):
    """TASK-3021: main/master, or no explicit branch, still needs approval."""
    assert re.search(_force_push_rule(), command)


@pytest.mark.parametrize("command", [
    # The real Air request: an amend plus a force-push of the bot's own branch.
    "ssh bawthub-host-1 'cd ~/dev/.worktrees/.wt-bawthub-caid-TASK-2 && "
    "git commit -q -a --amend --no-edit && "
    "git push -q -f origin caid/TASK-2-moshi-tts-url 2>&1 | tail -3'",
    "git commit -q -a --amend --no-edit",
    "git push -f origin nova/TASK-1-x",
    "git push --force-with-lease origin nova/TASK-1",
    "git push -u origin main-ish -f",
    "git push origin main",
    "git push origin feature && tail -f log",
    "git push origin x | cut -f 2",
    "git push origin main; rm -f x",
    "git push origin feature-f",
    "echo git-push -f origin main",
    "git push -f origin \"nova/TASK-1\"",
    "git push -f origin 'feature'",
    "ssh h 'git push -f origin feature'",
    "git push -f origin HEAD:nova/TASK-1",
    "git push -f origin feature > /tmp/log",
    "git push \"-f\" origin feature",
    "ssh h 'git push -q'",
])
def test_force_push_of_a_named_task_branch_or_later_f_flag_does_not_prompt(command):
    assert re.search(_force_push_rule(), command) is None


@pytest.mark.parametrize("command", [
    "git push " + "a " * 5000,
    "git push " + "-a " * 5000 + "x",
    "git push " + "'-a' " * 5000 + "x",
    "git push " + "-o x " * 3000 + "y",
    "git push " + "2>&1 " * 3000,
    "git push -f a b ; " * 2000,
])
def test_force_push_rule_stays_linear_on_long_commands(command: str):
    """Ambiguous option parses once backtracked exponentially on non-matches."""
    started = time.monotonic()
    re.search(_force_push_rule(), command)
    # timing-ok: hang detector; linear runs take ms, the exponential backtracking it guards against never finishes
    assert time.monotonic() - started < 1.0
