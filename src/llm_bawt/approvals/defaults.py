"""Starter approval policy catalog."""
import hashlib
from typing import Any

# The release, rm and sudo rules read a command the way a shell splits it: quoted
# text, escapes and comments are skipped whole, so a separator inside them never
# starts a command. Every token has one parse (possessive or atomic), so a long
# command that doesn't match fails fast. This is not a shell parser: expansions
# inside double quotes, heredocs and dynamically built commands are outside it.
_BLANK = r"(?:[ \t]|\\\n)"  # a backslash-newline continues the line
_GAP = rf"{_BLANK}++"
# What may precede a command's name: a backslash only skips shell aliases.
_BIN_PATH = r"\\?(?:/(?:usr/)?bin/)?"
_COMMAND_START = r"[;&|\n(`]"
# Where a word ends. Quotes count: they close a quoted name or an sh -c payload.
_WORD_END = r"""(?=[\s;&|()<>`'"\\]|\Z)"""


def _shell_command_pattern(command: str) -> str:
    """Anchor a starter rule at literal commands, not arbitrary text.

    ``command`` may use ``{gap}`` (blanks), ``{word}``, ``{arg}`` (one argument
    or redirection), ``{args}`` (any run of them), ``{end}`` (end of a word) and
    ``{copy}`` (keeps a group name unique: the rule appears twice).
    The command may follow anything that starts one (a separator, bracket or
    keyword), transparent wrappers, and a literal ssh or sh -c payload's quote.
    """
    def body(payload: bool) -> str:
        """The rule for a whole command, or for the text of a quoted payload."""
        if payload:  # opened by group q, whose quote also ends it
            quoted = r"""(?!(?P=q))(?:'[^'"]*+'|"[^'"]*+")|\\"[^"\\]*+\\\""""
            escaped, comment = r"""\\[^\n'"]""", r"#(?:(?!(?P=q)).)*+"
        else:
            quoted = r"""'[^']*+'|"(?:\\[\s\S]|[^"\\])*+\""""
            escaped, comment = r"\\[^\n]", r"#[^\n]*+"
        word = rf"""(?!#)(?:[^\s'"\\;&|()<>`]|{quoted}|{escaped}|(?<=\$)\([^()]*+\)|`[^`]*+`)++"""
        redirect = rf"[0-9]*(?:&>>?|[<>]{{1,3}}[&|]?){_BLANK}*+{word}"
        arg = rf"(?>{_BLANK}*+{redirect}|{_GAP}{word})"
        # Everything up to the command; a separator is where one can start.
        skipped = (
            rf"""(?:{quoted}|{escaped}|\\\n|(?<![^\s;&|(`'"]){comment}"""
            rf"""|(?<=[^\s;&|(`'"])#|[^'"\\#])"""
        )
        gap = _GAP
        ssh = (
            rf"{_BIN_PATH}ssh{gap}"
            rf"(?:(?:-[46AaCfGgKkMNnqsTtVvXxYy]+|-[BbcDEeFIiJLlmOopQRSWw]{_BLANK}*+[^\s'\";&|]+){gap})*"
            rf"[^\s'\"\\;&|()\-][^\s'\"\\;&|()]*{gap}"
        )
        # These programs run a following argv. Consume only their options, not
        # arbitrary arguments (which would turn echo/grep data into code).
        wrapper = (
            rf"(?:{_BIN_PATH}(?:command(?:{gap}--)?|exec){gap}"
            rf"|{_BIN_PATH}env{gap}(?:-i{gap})?"
            rf"|{_BIN_PATH}sudo{gap}(?:(?:-[nEHPS]+|-[ug]{gap}{word}){gap})*"
            rf"|{ssh}"
            rf"|[A-Za-z_]\w*=(?:{word})?{gap}"
            rf"|{redirect}{gap}"
            rf"|{_BIN_PATH}xargs{gap}(?:(?:"
            rf"--(?:arg-file|delimiter|eof|max-lines|max-args|max-procs|replace|max-chars)(?:=|{gap}){word}"
            rf"|--[a-z-]+|-[adEILnPs](?:{_BLANK}*+{word})|-[0oprtx]+){gap})*(?:--{gap})?"
            rf"|{_BIN_PATH}timeout{gap}(?:(?:--(?:signal|kill-after)(?:=|{gap}){word}"
            rf"|-[sk]{_BLANK}*+{word}|--[a-z-]+|-v+){gap})*(?:--{gap})?[0-9]+(?:\.[0-9]+)?[smhd]?{gap}"
            rf"|{_BIN_PATH}nice{gap}(?:(?:-n{_BLANK}*+[+-]?[0-9]+"
            rf"|--adjustment(?:=|{gap})[+-]?[0-9]+|-[0-9]+){gap})?(?:--{gap})?"
            rf"|{_BIN_PATH}(?:nohup|time){gap}(?:-p{gap})?(?:--{gap})?"
            rf"|{_BIN_PATH}stdbuf{gap}(?:(?:-[ioe]{_BLANK}*+{word}"
            rf"|--(?:input|output|error)(?:=|{gap}){word}){gap})+(?:--{gap})?"
            # One find per command: its scan passes over any nested find, and
            # parsing those as wrappers too would double the work at each level.
            rf"|(?P<exec{int(payload)}>-exec(?:dir)?{gap})"
            rf"|(?(exec{int(payload)})(?!)|{_BIN_PATH}find{gap}(?:{word}{gap})*?(?=-exec))"
            rf"|(?:[{{!]|do|then|else|elif|if|while|until){gap})"
        )
        position = rf"(?:{skipped}*?{_COMMAND_START})?{_BLANK}*+{wrapper}*"
        rule = command.replace("{gap}", gap).replace("{args}", arg + "*?").replace("{arg}", arg).replace(
            "{word}", word).replace("{end}", _WORD_END).replace("{copy}", str(int(payload)))
        if payload:
            return position + rule
        shell = rf"{_BIN_PATH}(?:ba)?sh{gap}(?:-[a-z]+{gap})*-[a-z]*c{gap}"
        return position + rf"(?:{rule}|(?:{ssh}|{shell})(?P<q>['\"]){body(payload=True)})"

    return r"\A" + body(payload=False)


def _name(names: str) -> str:
    """One of ``names`` as a whole argument, bare or quoted."""
    return rf"""[\\'"]*+(?:{names}){{end}}"""


# `docker`/`docker compose` options before the subcommand. Only the listed ones
# take a separate value (--context, --config, --host, --log-level, --tlscert...,
# --file, --project-*, --profile, --progress, --env-file, --parallel, --ansi), so
# `docker inspect stop x` never reads `stop` as the subcommand. Prefixes keep the
# finished pattern within the store's size limit.
_DOCKER_OPTIONS = (
    r"(?:(?>co(?:mpose|ntainer)|"
    rf"(?P<prod{{copy}}>--profile(?:=|{{gap}}){_name('prod')}['\"]?)|"
    r"(?:-(?:[cHlfp]|-(?:con|ho|log|tls[ck]|fi|pro|env|pa|an)[a-z-]*){gap}(?!-)|-){word}){gap})*"
)
_DOCKER_CHANGE = r"(?:up|down|stop|start|restart|rm|kill|build)"

# Conservative default rule set (TASK-296). High/critical, shell-destructive only.
_STABLE_SHELL_DEFAULT_POLICIES: list[dict[str, Any]] = [
    {
        "id": "seed-agent-deny-local-prod-build",
        "backend_scope": "*", "tool_name": "Bash", "matcher_type": "regex",
        "pattern": _shell_command_pattern(
            rf"{_BIN_PATH}make{{args}}{{gap}}{_name('rebuild-prod|snapshot-rebuild')}"),
        "action": "deny", "severity": "critical", "category": "deploy", "order": 1,
    },
    {
        "id": "seed-agent-deny-direct-prod-container-mutation",
        "backend_scope": "*", "tool_name": "Bash", "matcher_type": "regex",
        "pattern": _shell_command_pattern(
            rf"{_BIN_PATH}docker(?:-compose)?{{gap}}{_DOCKER_OPTIONS}{_DOCKER_CHANGE}"
            rf"(?:{{args}}{{gap}}{_name('bawthub-frontend-prod-1|frontend-prod')}"
            # the prod profile with no service named acts on all of it
            r"|(?(prod{copy})(?:{gap}(?:-{word}|[0-9]+(?![0-9<>])))*+[ \t]*+(?=[0-9]*[;&|\n)<>'\"]|\Z)|(?!)))"),
        "action": "deny", "severity": "critical", "category": "deploy", "order": 2,
    },
]


_RM_OPTION = r"(?:-[a-zA-Z]*[rRf][a-zA-Z]*|--recursive|--force)"

# TASK-3021: a force-push prompts only where it can overwrite shared history:
# a main/master target, or no explicit refspec (the pushed branch is unknown).
# Bots routinely amend and force-push their own task branches. The match stays
# inside the `git push` segment, so a later `tail -f` or `rm -f` can't trip it.
# --force-with-lease is still a history rewrite and is treated like --force.
# Compact on purpose: the shared command-position helper takes most of the
# 8192-character pattern limit, so this anchors at a word start instead and
# would also prompt on a quoted `echo 'git push -f origin main'`, with or
# without a backslash before git.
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
    rf"(?<![^\s;&|('\"{{]){_BIN_PATH}git"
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
            rf"{_BIN_PATH}rm(?:(?!{{gap}}['\"]?--['\"]?(?:{_BLANK}|\Z)){{arg}})*?"
            rf"{{gap}}['\"]?{_RM_OPTION}{{end}}"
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


# SHA-256 of every starter pattern a later default replaced. An untouched seeded
# row still holding one gets the current pattern of the same starter rule. The
# first rm and sudo patterns are left out on purpose: they are stricter than
# today's, and an update must never loosen a rule somebody relies on.
_SUPERSEDED_DEFAULT_PATTERNS = frozenset({
    "df39309a84e83bf739f409b50179ff3dd2d4cf047a16eae1da86a337434c9c35",  # deny-local-prod-build
    "15d053c27a973e4b9e65cb853d1b8065ef47727dbf7a7a0dfffd158522336c44",  # deny-direct-prod-container-mutation
    "801a46a3df027316252fa3da40597dbdcac7da4f0c58be565defae46ce85349c",  # deny-local-prod-build
    "a4b508e66a3f5968d3889e8dc44a0843e154f86029a44883eebc39f25f3673aa",  # deny-direct-prod-container-mutation
    "08ae159ce118606e0ed1bfc2572bf0fc9e726d8b71f6943655ac265f7f7f02ce",  # deny-direct-prod-container-mutation
    "09463b681f9a4550281399f82a919552c9f76460dbcc6ffe46b8c1de969f7543",  # filesystem
    "7c35bdec308baf049fddbba8f19e8274eecad7d60eed7c472fed0297f5e23412",  # privilege
    "b653c321c8e3fbdf42b0473309ae7bf2bf7d46e8f63480b8ef9f759b8a4f784f",  # git
    "623382228702f199fe75095ddaec0cd4e60f3110f6332a75d51c663a9efd0c2d",  # git
    "812152e5cb699fed0fc988ee7bb79a037da75bea1291d8016d386ad00034f3ac",  # git
    "c219819057c368881b5292dc8d4c3ecc41bc47fdc932b81c1f9cbe72bbc456cf",  # deny-local-prod-build
    "97f9e8109b92f993f9710df4926eccf9dbe10e3c288639d330844fd480e2c603",  # deny-direct-prod-container-mutation
    "8b27dd574cf526041ec905b32c9994fdd9f3a93607b7df53ff53a3dd8eaa498f",  # filesystem
    "6025370a8afaf53297d079f2b045e85f5373388fdf0ef141b7e6816a50e7ba38",  # privilege
    "6827650669e1312724fad498cd356917de47d33009aacb8b6cf41e42c0c8ea3b",  # git
})


def current_default_pattern(policy_id: str, category: str | None, pattern: str) -> str | None:
    """The pattern replacing a superseded starter rule's, or None to leave it."""
    if hashlib.sha256(pattern.encode()).hexdigest() not in _SUPERSEDED_DEFAULT_PATTERNS:
        return None
    for default in (*_STABLE_SHELL_DEFAULT_POLICIES, *_DEFAULT_POLICIES):
        if default["id"] == policy_id if "id" in default else default["category"] == category:
            return default["pattern"]
    return None
