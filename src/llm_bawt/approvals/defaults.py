"""Starter approval policy catalog."""
from typing import Any

# Match literal shell words as units, so separators/flags inside quoted data do
# not become command positions. Possessive repetition prevents splitting a word
# (or exponential backtracking) when a later command does not match.
_SHELL_WORD = r"""(?:[^\s'"\\;&|()<>#]|'[^']*'|"(?:\\.|[^"\\])*"|\\[^\n])++"""
_COMMAND_SEPARATOR = r"(?:&&|\|\||[;|&\n])"
_BIN_PATH = r"(?:/(?:usr/)?bin/)?"
_SSH = (
    rf"{_BIN_PATH}ssh[ \t]+"
    r"(?:(?:-[46AaCfGgKkMNnqsTtVvXxYy]+|-[BbcDEeFIiJLlmOopQRSWw][ \t]*[^\s'\";&|]+)[ \t]+)*"
    r"[^\s'\"\\;&|()\-][^\s'\"\\;&|()]*[ \t]+"
)
_WRAPPER = (
    rf"(?:{_BIN_PATH}(?:command(?:[ \t]+--)?|exec)[ \t]+|"
    rf"{_BIN_PATH}env[ \t]+(?:[A-Za-z_][A-Za-z_0-9]*={_SHELL_WORD}[ \t]+)*|"
    rf"{_BIN_PATH}sudo[ \t]+(?:(?:-[nEHPS]+|-[ug][ \t]+{_SHELL_WORD})[ \t]+)*|{_SSH})"
)


def _shell_command_pattern(command: str) -> str:
    """Anchor a starter rule at literal commands, not arbitrary text.

    Supports command lists, common transparent wrappers and literal SSH/sh -c
    payloads. This is deliberately not a general shell parser (expansions,
    heredocs and dynamically constructed commands are outside this grammar).
    """
    def prefix(word: str) -> str:
        preceding = rf"{word}(?:[ \t]+{word})*[ \t]*{_COMMAND_SEPARATOR}[ \t]*"
        assignment = rf"[A-Za-z_][A-Za-z_0-9]*=(?:{word})?[ \t]+"
        # These programs execute a following argv. Consume only their options,
        # not arbitrary arguments (which would turn echo/grep data into code).
        xargs_option = (
            rf"(?:--(?:arg-file|delimiter|eof|max-lines|max-args|max-procs|replace|max-chars)"
            rf"(?:=|[ \t]+){word}|--[a-z-]+|-[adEILnPs](?:[ \t]*{word})|-[0oprtx]+)"
        )
        timeout_option = rf"(?:--(?:signal|kill-after)(?:=|[ \t]+){word}|-[sk][ \t]*{word}|--[a-z-]+|-[v]+)"
        argv_wrapper = (
            rf"{_BIN_PATH}(?:"
            rf"xargs[ \t]+(?:{xargs_option}[ \t]+)*(?:--[ \t]+)?|"
            rf"timeout[ \t]+(?:{timeout_option}[ \t]+)*(?:--[ \t]+)?[0-9]+(?:\.[0-9]+)?[smhd]?[ \t]+|"
            rf"nice[ \t]+(?:(?:-n[ \t]*[+-]?[0-9]+|--adjustment(?:=|[ \t]+)[+-]?[0-9]+|-[0-9]+)[ \t]+)?(?:--[ \t]+)?|"
            rf"(?:nohup|time)[ \t]+(?:-p[ \t]+)?(?:--[ \t]+)?|"
            rf"stdbuf[ \t]+(?:(?:-[ioe][ \t]*{word}|--(?:input|output|error)(?:=|[ \t]+){word})[ \t]+)+(?:--[ \t]+)?"
            rf")"
        )
        find_exec = rf"{_BIN_PATH}find[ \t]+(?:{word}[ \t]+)*?-(?:exec|execdir)[ \t]+"
        syntax = r"(?:\([ \t]*|\{[ \t]+|(?:do|then|else|elif)[ \t]+)"
        return rf"[ \t]*(?:{preceding}|{_WRAPPER}|{assignment}|{argv_wrapper}|{find_exec}|{syntax})*"

    def body(word: str, end: str) -> str:
        return prefix(word) + command.format(word=word, end=end)

    end = rf"(?=[ \t]|{_COMMAND_SEPARATOR}|\Z)"
    direct = body(_SHELL_WORD, end)
    # A quoted remote payload is shell code; a quoted echo/grep argument isn't.
    # Only literal payloads are handled here, without escaped outer quotes.
    remote = rf"(?:{_SSH}|{_BIN_PATH}(?:ba)?sh[ \t]+-[a-z]*c[ \t]+)"
    quoted = []
    for quote in ("'", '"'):
        other = '"' if quote == "'" else "'"
        word = rf"""(?:[^\s'"\\;&|()<>#]|{other}[^{other}{quote}]*{other})++"""
        quoted.append(remote + quote + body(word, rf"(?=[ \t]|{_COMMAND_SEPARATOR}|{quote})"))
    # The same command-list/wrapper prefix applies before the quoted wrapper.
    return rf"\A(?:{direct}|{prefix(_SHELL_WORD)}(?:{'|'.join(quoted)}))"


# `docker`/`docker compose` options before the subcommand. Only the listed ones
# take a separate value (--context, --config, --host, --log-level, --tlscert...,
# --file, --project-*, --profile, --progress, --env-file, --parallel, --ansi), so
# `docker inspect stop x` never reads `stop` as the subcommand. Prefixes keep the
# finished pattern within the store's size limit.
_DOCKER_OPTIONS = (
    r"(?:(?:co(?:mpose|ntainer)|"
    r"(?:-(?:[cHlfp]|-(?:con|ho|log|tls[ck]|fi|pro|env|pa|an)[a-z-]*)[ \t]+(?!-)|-){word})[ \t]+)*"
)

# Conservative default rule set (TASK-296). High/critical, shell-destructive only.
_STABLE_SHELL_DEFAULT_POLICIES: list[dict[str, Any]] = [
    {
        "id": "seed-agent-deny-local-prod-build",
        "backend_scope": "*", "tool_name": "Bash", "matcher_type": "regex",
        "pattern": _shell_command_pattern(
            rf"{_BIN_PATH}make[ \t]+(?:{{word}}[ \t]+)*?(?:rebuild-prod|snapshot-rebuild){{end}}"),
        "action": "deny", "severity": "critical", "category": "deploy", "order": 1,
    },
    {
        "id": "seed-agent-deny-direct-prod-container-mutation",
        "backend_scope": "*", "tool_name": "Bash", "matcher_type": "regex",
        "pattern": _shell_command_pattern(
            rf"{_BIN_PATH}docker[ \t]+{_DOCKER_OPTIONS}"
            r"(?:up|down|stop|start|restart|rm|kill|build)[ \t]+"
            r"(?:{word}[ \t]+)*?(?:bawthub-frontend-prod-1|frontend-prod){end}"),
        "action": "deny", "severity": "critical", "category": "deploy", "order": 2,
    },
]


_RM_OPTION = r"(?:-[a-zA-Z]*[rRf][a-zA-Z]*|--recursive|--force)"

# TASK-3021: a force-push prompts only where it can overwrite shared history:
# a main/master target, or no explicit refspec (the pushed branch is unknown).
# Bots routinely amend and force-push their own task branches. The match stays
# inside the `git push` segment, so a later `tail -f` or `rm -f` can't trip it.
# --force-with-lease is still a history rewrite and is treated like --force.
# Compact on purpose: the shared command-position helper alone nearly fills the
# 8192-character pattern limit, so this anchors at a word start instead and
# would also prompt on a quoted `echo 'git push -f origin main'`.
_GIT_WORD = r"[^\s;&|()<>]++"
# A closing quote also ends a word: the end of an ssh/sh -c payload.
_GIT_END = r"""(?=[ \t;&|\n)]|['"](?![^\s;&|])|\Z)"""
_GIT_PUSH_OPTION = (
    rf"(?:-o|--push-option|--repo|--receive-pack|--exec)[ \t]+{_GIT_WORD}"
    rf"|[0-9]*>>?(?:&[0-9-]+|[ \t]*{_GIT_WORD})|[0-9]*<[ \t]*{_GIT_WORD}|[\\'\"]*-{_GIT_WORD}"
)
# Atomic groups give every token exactly one parse; without them a long run of
# options backtracks exponentially when the command doesn't match.
_GIT_PUSH_ARG = rf"(?>{_GIT_PUSH_OPTION}|{_GIT_WORD})"
_GIT_PUSH_OPTIONS = rf"(?>(?:[ \t]+(?>{_GIT_PUSH_OPTION}))*)"
# A refspec the regex can read for sure: one plain word, optionally wrapped in
# quotes. Anything else (wildcards, variables, substitutions, split quoting like
# ma'in') could still name main, so it counts as an unknown target.
_GIT_PLAIN_REF = r"""(?:'[\w./+:@^~-]+'|"[\w./+:@^~-]+"|[\w./+:@^~-]+['"]?)"""
_GIT_FORCE_PUSH = (
    rf"(?<![^\s;&|('\"{{])(?:/usr/bin/|/bin/)?git"
    rf"(?:[ \t]+(?:-[Cc][ \t]+{_GIT_WORD}|--[a-z-]+(?:={_GIT_WORD})?))*[ \t]+push"
    # some argument forces: --force, --force-with-lease, -f/-qf, or +refspec;
    # an option with quoting or escapes inside ("-f", -\f, '--force') may be one
    rf"(?=(?:[ \t]+{_GIT_PUSH_ARG})*?[ \t]+(?:--force(?:-with-lease(?:=[^\s;&|]*)?)?"
    rf"|-[a-zA-Z]*f[a-zA-Z]*|['\"]?\+[^\s;&|]+"
    rf"|(?=[\\'\"]|[^\s;&|]*?[\\'\"][^\s;&|])[\\'\"]*-[^\s;&|]*){_GIT_END})"
    # and the target is main/master, HEAD (the current branch), a refspec the
    # regex can't read, or no refspec names the branch
    rf"(?:(?=(?:[ \t]+{_GIT_PUSH_ARG})*?[ \t]+['\"]?\+?(?:[^\s:;&|]*:)?"
    rf"(?:refs/heads/)?(?:main|master|HEAD|@)['\"]?{_GIT_END})"
    rf"|(?=(?:[ \t]+{_GIT_PUSH_ARG})*?[ \t]+(?!{_GIT_PUSH_OPTION})"
    rf"(?!{_GIT_PLAIN_REF}{_GIT_END}){_GIT_WORD})"
    rf"|(?={_GIT_PUSH_OPTIONS}(?:[ \t]+(?!-){_GIT_WORD})?"
    rf"{_GIT_PUSH_OPTIONS}[ \t]*(?:[;&|\n)]|['\"](?![^\s;&|])|\Z)))"
)


_DEFAULT_POLICIES: list[dict[str, Any]] = [
    {
        "backend_scope": "*", "tool_name": "Bash", "matcher_type": "regex",
        "pattern": _shell_command_pattern(
            rf"{_BIN_PATH}rm[ \t]+"
            r"(?:(?!(?:--|'--'|\"--\"){end}){word}[ \t]+)*"
            rf"(?:{_RM_OPTION}|'{_RM_OPTION}'|\"{_RM_OPTION}\"){{end}}"
        ),
        "action": "require_approval", "severity": "high", "category": "filesystem",
        "approval_prompt": "This will recursively/forcibly delete files. Approve?",
        "order": 10,
    },
    {
        "backend_scope": "*", "tool_name": "Bash", "matcher_type": "regex",
        "pattern": _shell_command_pattern(rf"{_BIN_PATH}sudo{{end}}"),
        "action": "require_approval", "severity": "high",
        "category": "privilege", "order": 20,
    },
    {
        "backend_scope": "*", "tool_name": "Bash", "matcher_type": "regex",
        "pattern": _GIT_FORCE_PUSH,
        "action": "require_approval", "severity": "high", "category": "git",
        "approval_prompt": "Force-push can overwrite remote history. Approve?",
        "order": 30,
    },
    {
        "backend_scope": "*", "tool_name": "Bash", "matcher_type": "regex",
        "pattern": r"(?i)\b(DROP\s+TABLE|DROP\s+DATABASE|TRUNCATE)\b",
        "action": "require_approval", "severity": "critical", "category": "database",
        "approval_prompt": "Destructive SQL. Approve?", "order": 40,
    },
    {
        "backend_scope": "*", "tool_name": "Bash", "matcher_type": "regex",
        "pattern": r"(mkfs|dd\s+.*of=/dev/|>\s*/dev/sd|chmod\s+-R\s+777|:\(\)\s*\{)",
        "action": "require_approval", "severity": "critical", "category": "system",
        "approval_prompt": "Potentially system-destroying command. Approve?", "order": 50,
    },
    {
        "backend_scope": "*", "tool_name": "Bash", "matcher_type": "regex",
        "pattern": r"(curl|wget)\b.*\|\s*(sudo\s+)?(ba)?sh\b",
        "action": "require_approval", "severity": "high", "category": "network",
        "approval_prompt": "Piping a remote script straight into a shell. Approve?",
        "order": 60,
    },
]


# Starter patterns replaced by a later default, mapped to their replacement.
# seed_defaults upgrades a row only while it still holds the old text exactly.
_SUPERSEDED_DEFAULT_PATTERNS: dict[str, str] = {
    # TASK-3021: `.*` crossed into later commands and every branch prompted.
    r"git\s+push\b.*(--force|-f)\b": next(
        p["pattern"] for p in _DEFAULT_POLICIES if p["category"] == "git"
    ),
    # TASK-3999: matched only at the start of a command or after one `cd ... &&`.
    r"(?i)^\s*(?:ssh\s+(?:-[a-z]+\s+)*[^\s;&|]+\s+['\"]?)?(?:cd\s+[^;&|]+\s*&&\s*)?make\s+(?:-o\s+version-release\s+)?(?:rebuild-prod|snapshot-rebuild)\b":
        _STABLE_SHELL_DEFAULT_POLICIES[0]["pattern"],
    r"(?i)^\s*(?:ssh\s+(?:-[a-z]+\s+)*[^\s;&|]+\s+['\"]?)?(?:cd\s+[^;&|]+\s*&&\s*)?docker\s+(?:(?:container\s+)?(?:stop|start|restart|rm|kill)\s+[^;&|]*\bbawthub-frontend-prod-1\b|compose\s+(?:-f\s+[^\s]+\s+)*(?:up|down|stop|restart|rm|build)\s+[^;&|]*\bfrontend-prod\b)":
        _STABLE_SHELL_DEFAULT_POLICIES[1]["pattern"],
}
