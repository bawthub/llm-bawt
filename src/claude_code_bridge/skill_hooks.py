"""Hooks that track which skills a Claude session has in context (TASK-1691).

They run in the bridge, wherever the CLI itself runs (``context_hooks``):

* :func:`record` (PostToolUse, Skill): appends the loaded skill to a
  per-session marker file.
* :func:`resume_reminder` (SessionStart, compact): warns that skills loaded
  with the Skill tool did not survive the lossy summary. Injected skills did:
  the system prompt is sent again on every turn.

:func:`command_gates` runs inside the bridge's own PreToolUse hook
(``tool_hooks``). :func:`git_gate` denies a mutating git command until a
git-relevant skill is in context: loaded with the Skill tool this session, or
injected into this turn's system prompt (:data:`INJECTED_SKILLS_ENV`).
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path

logger = logging.getLogger(__name__)

#: Comma-separated refs whose SKILL.md bodies this turn's system prompt carries.
INJECTED_SKILLS_ENV = "LLM_BAWT_INJECTED_SKILLS"
#: Per-session marker of skills loaded with the Skill tool.
MARKER_DIR = Path("/tmp")
MARKER_PREFIX = "claude-skills-loaded-"
#: Skills that carry the git rules for a repo this harness commits to.
GIT_SKILLS = frozenset({"git-commits", "skill-creation", "llm-bawt", "bawthub"})
#: Mutating git subcommands. Read-only ones (status/diff/log/show) pass.
MUTATING_GIT_SUBCOMMANDS = frozenset({
    "commit", "push", "pull", "am", "reset", "rebase", "merge", "stash",
    "cherry-pick", "revert"})
#: Git global options that consume the following word as their value.
_GIT_OPTS_WITH_ARG = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace",
                                "--super-prefix", "--config-env", "--list-cmds"})
#: Words that run the rest of a segment as a command.
_COMMAND_PREFIXES = frozenset({"sudo", "env", "command", "exec", "nohup", "time", "nice",
                               "builtin", "xargs"})
_SHELLS = frozenset({"sh", "bash", "zsh", "dash"})
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
#: Fallback when the command does not tokenize (unbalanced quotes): any
#: mutating subcommand word anywhere after a ``git`` word.
_FALLBACK = re.compile(
    r"(?:^|[^\w-])git\b.*?(?<![\w-])(" + "|".join(sorted(MUTATING_GIT_SUBCOMMANDS))
    + r")(?![\w-])", re.S)
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
#: Registry keys of the texts these hooks answer with; the bridge puts the
#: saved ones in the CLI's env.
HOOK_PROMPT_KEYS = ("bridge.git_skill_required", "bridge.room_freeze_git", "bridge.skills_dropped",
                    "bridge.skills_dropped_injected", "bridge.host_environment_blocked",
                    "bridge.admin_password_needed", "bridge.admin_password_maybe",
                    "bridge.windows_sudo_unneeded", "bridge.windows_sudo_refused")



def injected_skills_env(field: str | None) -> dict[str, str]:
    """The env naming the command's injected skills; ``{}`` when none.

    ``field`` is the command's ``INJECTED_FIELD``. An invalid ref raises
    ``SkillSelectionError`` so the turn fails visibly.
    """
    from agent_bridge.skill_selection import injected_field

    refs = [ref for ref in (field or "").split(",") if ref]
    return {INJECTED_SKILLS_ENV: injected_field(refs)} if refs else {}


def injected_skills(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = env.get(INJECTED_SKILLS_ENV) or ""
    return tuple(ref for ref in (part.strip() for part in raw.split(",")) if ref)


def _marker(data: Mapping) -> Path:
    """Per-context marker: a Task sub-agent shares its parent's session_id but
    has its own context, so key by ``agent_id`` too (TASK-2286)."""
    sid = str(data.get("session_id") or "")
    name = sid if _SESSION_ID.fullmatch(sid) else "nosession"
    agent = str(data.get("agent_id") or "")
    if agent:
        name += f"-agent-{agent if _SESSION_ID.fullmatch(agent) else 'unknown'}"
    return MARKER_DIR / f"{MARKER_PREFIX}{name}"


def record(data: Mapping, env: Mapping[str, str]) -> dict | None:
    skill = (data.get("tool_input") or {}).get("skill")
    if isinstance(skill, str) and skill.strip():
        with _marker(data).open("a") as handle:
            handle.write(skill.strip() + "\n")
    return None


def _loaded(data: Mapping) -> set[str]:
    try:
        return set(_marker(data).read_text().split())
    except OSError:
        return set()


def room_freeze_env(state: str | None) -> dict[str, str]:
    """The env carrying the command's room freeze state; ``{}`` when none.

    An unknown value is ignored rather than failing the user's turn.
    """
    from agent_bridge.room_freeze import ROOM_FREEZE_ENV, ROOM_FREEZE_STATES

    return {ROOM_FREEZE_ENV: state} if state in ROOM_FREEZE_STATES else {}


def _deny(reason: str) -> dict:
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                   "permissionDecision": "deny",
                                   "permissionDecisionReason": reason}}


def _segments(command: str, *, preserve_scopes: bool = False) -> list[list[str]]:
    """Split a shell command into simple-command word lists.

    Separators (``;``, ``&``, ``|``, newlines, parentheses for subshells and
    ``$(...)``) end a segment. Quoted words stay whole. Raises ``ValueError``
    when the command does not tokenize.
    """
    import shlex

    text = command.replace("`", " ; ").replace("\n", " ; ")
    lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>")
    lexer.whitespace_split = True
    segments: list[list[str]] = [[]]
    for token in lexer:
        if token and set(token) <= set(";&|()"):
            if preserve_scopes:
                for char in token:
                    if char in "()":
                        segments.extend([[char], []])
            segments.append([])
        elif token != "$":
            segments[-1].append(token)
    return [seg for seg in segments if seg]


def _git_subcommand(words: list[str]) -> str | None:
    """The subcommand of ``git [global options] <sub>``, or None."""
    i = 1
    while i < len(words):
        word = words[i]
        if word in _GIT_OPTS_WITH_ARG:
            i += 2
        elif word.startswith("-"):
            i += 1
        else:
            return word
    return None


#: Shell reserved words that can precede a command in the same segment.
_RESERVED_PREFIXES = frozenset(
    {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "}", "time"}
)


def _segment_mutates(words: list[str], depth: int) -> bool:
    i = 0
    while i < len(words) and (_ASSIGNMENT.match(words[i]) or words[i] in _RESERVED_PREFIXES):
        i += 1
    if i < len(words) and words[i] in _COMMAND_PREFIXES:
        # Prefix options may take values (``sudo -u x``): run from the first
        # git or shell word after the prefix.
        rest = [j for j in range(i + 1, len(words))
                if words[j].rsplit("/", 1)[-1] in _SHELLS | {"git"}]
        i = rest[0] if rest else len(words)
    words = words[i:]
    if not words:
        return False
    program = words[0].rsplit("/", 1)[-1]
    if program in _SHELLS and depth < 3:
        for j, word in enumerate(words[1:-1], start=1):
            if word.startswith("-") and not word.startswith("--") and "c" in word:
                return _command_mutates(words[j + 1], depth + 1)
        return False
    return program == "git" and _git_subcommand(words) in MUTATING_GIT_SUBCOMMANDS


def _substitution_end(command: str, start: int, closer: str) -> int:
    """Index of the ``closer`` ending a substitution body (or ``len``).

    Quotes, escapes and nested parentheses inside the body do not end it.
    """
    level, quote, j = 0, "", start
    while j < len(command):
        ch = command[j]
        if ch == "\\" and quote != "'":
            j += 2
            continue
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif closer == ")" and ch == "(":
            level += 1
        elif ch == closer:
            if not level:
                return j
            level -= 1
        j += 1
    return len(command)


def _quoted_substitutions(command: str) -> list[str]:
    """Bodies of ``$(...)`` and backticks inside double quotes.

    Those still execute, but shlex hides them inside one word. Single-quoted
    text is literal and is skipped.
    """
    bodies: list[str] = []
    i, quote = 0, ""
    while i < len(command):
        ch = command[i]
        if ch == "\\" and quote != "'":
            i += 2
            continue
        if quote == "'":
            quote = "" if ch == "'" else quote
        elif ch == "'" and not quote:
            quote = "'"
        elif ch == '"':
            quote = "" if quote == '"' else '"'
        elif quote == '"' and (command.startswith("$(", i) or ch == "`"):
            start = i + (2 if ch == "$" else 1)
            closer = ")" if ch == "$" else "`"
            j = _substitution_end(command, start, closer)
            bodies.append(command[start:j])
            i = j + 1
            continue
        i += 1
    return bodies


def _command_mutates(command: str, depth: int = 0) -> bool:
    """Whether a shell command runs a mutating git subcommand (TASK-2272/2286)."""
    if depth < 3 and any(_command_mutates(body, depth + 1)
                         for body in _quoted_substitutions(command)):
        return True
    try:
        segments = _segments(command)
    except ValueError:
        return bool(_FALLBACK.search(command))
    return any(_segment_mutates(seg, depth) for seg in segments)


def git_gate(data: Mapping, env: Mapping[str, str]) -> dict | None:
    from agent_bridge.bridge_prompts import hook_prompt
    from agent_bridge.room_freeze import GIT_LOCKED_STATES, ROOM_FREEZE_ENV

    command = (data.get("tool_input") or {}).get("command")
    if not isinstance(command, str) or not _command_mutates(command):
        return None
    if env.get(ROOM_FREEZE_ENV) in GIT_LOCKED_STATES:
        return _deny(hook_prompt(env, "bridge.room_freeze_git"))
    if GIT_SKILLS & (set(injected_skills(env)) | _loaded(data)):
        return None
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                   "permissionDecision": "deny",
                                   "permissionDecisionReason": hook_prompt(
                                       env, "bridge.git_skill_required")}}


def command_gates(data: Mapping, env: Mapping[str, str]) -> dict | None:
    """The first deny from the git, shared-environment and admin-password gates.

    They are accident guards, so a broken one is logged and lets the command run.
    """
    from .admin_password_gate import admin_password_gate
    from .environment_guard import environment_gate

    for gate in (git_gate, environment_gate, admin_password_gate):
        try:
            denied = gate(data, env)
        except Exception:
            logger.exception("%s failed; the command is allowed", gate.__name__)
            continue
        if denied is not None:
            return denied
    return None


def resume_reminder(data: Mapping, env: Mapping[str, str]) -> dict | None:
    if data.get("source") != "compact":
        return None
    # TASK-2272: compaction drops tool-loaded skill bodies, so their markers no
    # longer prove the skill is in context. Resume is lossless.
    try:
        _marker(data).unlink()
    except OSError:
        pass
    from agent_bridge.bridge_prompts import hook_prompt

    injected = injected_skills(env)
    text = hook_prompt(
        env, "bridge.skills_dropped_injected", injected=", ".join(injected)) if injected \
        else hook_prompt(env, "bridge.skills_dropped")
    return {"hookSpecificOutput": {"hookEventName": "SessionStart",
                                   "additionalContext": text}}


#: What bridges before this one wrote into the CLI's settings: untracked host
#: scripts, then commands of this package. The bridge runs these hooks itself now.
RETIRED_SCRIPTS = ("skill-load-record.sh", "git-skill-gate.sh", "session-resume-reminder.sh")
RETIRED_MODULES = ("claude_code_bridge.skill_hooks", "claude_code_bridge.compact_hook")


def _is_retired(hook: object) -> bool:
    command = hook.get("command") if isinstance(hook, dict) else None
    if not isinstance(command, str):
        return False
    return (any(f" -m {module}" in command for module in RETIRED_MODULES)
            or any(command.endswith("/.claude/hooks/" + script) for script in RETIRED_SCRIPTS))


def without_retired_hooks(settings: dict) -> dict:
    """``settings`` without the hook commands older bridges saved there.

    Every other hook stays in place; a group or event left empty is dropped.
    """
    hooks = settings.get("hooks")
    if not isinstance(hooks, dict):
        return dict(settings)
    updated = {}
    for event, groups in hooks.items():
        kept_groups = []
        for group in groups if isinstance(groups, list) else ():
            own = group.get("hooks") if isinstance(group, dict) else None
            kept = [hook for hook in own if not _is_retired(hook)] if isinstance(own, list) else own
            if kept or kept == own:
                kept_groups.append(group if kept == own else {**group, "hooks": kept})
        if not isinstance(groups, list) or kept_groups == groups:
            updated[event] = groups
        elif kept_groups:
            updated[event] = kept_groups
    return {**settings, "hooks": updated}
