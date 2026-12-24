"""Resolve a turn's skills: a managed selection, or ambient.

A managed selection (TASK-1309) is the skill list the app pinned for the
session (``llm_bawt.skills``). Without one, the harness discovers its ambient
skills unchanged.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

#: Command field carrying a :class:`ManagedSelection`.
SELECTION_FIELD = "skill_selection"
#: Command field naming the skills whose bodies the turn's system prompt
#: carries (TASK-1691), comma-separated. Independent of any selection.
INJECTED_FIELD = "injected_skills"
#: The settings sources the Claude CLI loads when none are named. Passing
#: ``skills`` makes the SDK default them to user+project only, which would
#: silently drop local settings (hooks, permissions) for a managed bot.
CLAUDE_DEFAULT_SETTING_SOURCES = ("user", "project", "local")
#: Manifest ``basis`` for a catalog-minus-disables selection (TASK-1550).
DENY_BASIS = "deny"


class SkillSelectionError(ValueError):
    """A managed selection that cannot be applied; the turn fails closed."""


@dataclass(frozen=True)
class ManagedSelection:
    """The skills one managed session may use, by ambient ref (directory name).

    Built from the resolver's manifest (``SkillResolution.manifest``); its
    ``entries`` are the applied skills, available and injected alike.

    ``disabled`` is set only for a deny-list manifest (``basis: "deny"``, the
    catalog minus explicit disables). Such a session keeps the harness's own
    skills (bundled/plugin) that nobody disabled (TASK-1550); ``None`` is an
    explicit allow-list and stays exact.
    """

    refs: tuple[str, ...]
    manifest_sha: str
    disabled: tuple[str, ...] | None = None

    @classmethod
    def from_manifest(cls, manifest: Mapping) -> ManagedSelection:
        from .skill_sources import _REF

        entries = manifest.get("entries") if isinstance(manifest, Mapping) else None
        sha = manifest.get("manifest_sha") if isinstance(manifest, Mapping) else None
        if not isinstance(entries, list) or not isinstance(sha, str) or not sha:
            raise SkillSelectionError("skill selection needs entries and a manifest_sha")
        refs = [entry.get("ref") if isinstance(entry, Mapping) else None for entry in entries]
        if not all(isinstance(ref, str) and _REF.fullmatch(ref) for ref in refs):
            raise SkillSelectionError("skill selection has an invalid ref")
        disabled = None
        if manifest.get("basis") == DENY_BASIS:
            raw = manifest.get("disabled")
            if not isinstance(raw, list) or not all(
                isinstance(ref, str) and _REF.fullmatch(ref) for ref in raw
            ):
                raise SkillSelectionError("deny-list skill selection has an invalid disabled list")
            disabled = tuple(dict.fromkeys(raw))
        return cls(tuple(dict.fromkeys(refs)), sha, disabled)

    @classmethod
    def from_field(cls, raw: str | None) -> ManagedSelection | None:
        """Parse the command field; absent means unmanaged, malformed raises."""
        if raw is None or raw == "":
            return None
        try:
            data = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise SkillSelectionError("skill selection is not JSON") from exc
        return cls.from_manifest(data)

    def to_field(self) -> str:
        data: dict = {"entries": [{"ref": ref} for ref in self.refs],
                      "manifest_sha": self.manifest_sha}
        if self.disabled is not None:
            data["basis"] = DENY_BASIS
            data["disabled"] = list(self.disabled)
        return json.dumps(data, separators=(",", ":"))


def injected_field(refs) -> str:
    """The :data:`INJECTED_FIELD` value; an invalid ref raises."""
    from .skill_sources import _REF

    refs = list(refs)
    if not all(isinstance(ref, str) and _REF.fullmatch(ref) for ref in refs):
        raise SkillSelectionError("injected skills have an invalid ref")
    return ",".join(dict.fromkeys(refs))


def legacy_claude_skill_roots() -> tuple[Path, ...]:
    """Legacy CLI discovery roots (the bootstrap default links ~/.claude/skills).

    A skill-source store's ``SKILL_SOURCES_CURRENT`` replaces the configured
    path while it resolves to a directory, matching the bridge's link.
    """
    current = os.environ.get("SKILL_SOURCES_CURRENT")
    if current:
        try:
            if Path(current).resolve(strict=True).is_dir():
                return (Path(current),)
        except OSError:
            pass
    configured = os.environ.get("CLAUDE_CODE_SKILLS_PATH")
    return tuple(
        Path(value) for value in configured.split(os.pathsep) if value
    ) if configured else (Path.home() / ".claude" / "skills",)


def claude_skill_names(selection: ManagedSelection | None = None) -> tuple[str, ...]:
    """Return the exact Skill selectors available to one Claude CLI run.

    A managed selection already carries its authoritative selector list.
    Legacy/ambient runs discover the direct children of Claude's skill
    directory, matching the CLI's own ``<name>/SKILL.md`` convention.
    """
    if selection is not None:
        return tuple(selection.refs)

    names: set[str] = set()
    for root in legacy_claude_skill_roots():
        try:
            for child in root.iterdir():
                if child.is_dir() and (child / "SKILL.md").is_file():
                    names.add(child.name)
        except OSError:
            continue
    return tuple(sorted(names))


def claude_skill_options(selection: ManagedSelection | None = None) -> dict:
    if selection is None:
        return {}
    if selection.disabled is not None:
        # Deny-list: every skill the CLI knows (its bundled ones included),
        # with the explicit disables refused by claude_skill_denials().
        return {"skills": "all",
                "setting_sources": list(CLAUDE_DEFAULT_SETTING_SOURCES)}
    # ``skills`` filters the listing and allow-lists Skill(name); an empty
    # list hides every skill. Settings sources stay the CLI's own.
    return {"skills": list(selection.refs),
            "setting_sources": list(CLAUDE_DEFAULT_SETTING_SOURCES)}


def proxy_skill_scope(selection: ManagedSelection | None) -> tuple[bool, tuple[str, ...]]:
    """(widen with advertised skills, explicit disables) for the proxy.

    Ambient and deny-list runs widen; an explicit allow-list stays exact.
    """
    if selection is None:
        return True, ()
    if selection.disabled is not None:
        return True, selection.disabled
    return False, ()


#: Skills the Claude CLI bundles (TASK-3280); names that no longer exist are
#: ignored by the CLI.
CLAUDE_BUNDLED_SKILLS = (
    "claude-api", "code-review", "dataviz", "fewer-permission-prompts", "init",
    "keybindings-help", "loop", "plugin-authoring", "run", "schedule",
    "security-review", "simplify", "update-config", "workflow-authoring",
)


def claude_skill_settings(selection: ManagedSelection | None,
                          settings_path: str | None, *, shell: bool = True) -> str | None:
    """The CLI ``--settings`` value: the settings file plus ``skillOverrides``.

    A deny-list's disables become ``"off"`` overrides, which remove the skill
    from the model's listing; the ``Skill(ref)`` denials alone only refuse the
    call, so every disabled skill's description was still sent (TASK-3280).
    Skills bundled with the Claude CLI are listed by name only: bots rarely
    use them and their descriptions cost ~2.4k tokens per session, but they
    stay invocable.

    Only the overrides go inline: the settings file can hold secrets (env)
    and argv is visible in process listings. The file still loads as the
    CLI's user settings source (every run keeps "user" in its sources), so
    its hooks and permissions are unchanged. A skill the file already
    overrides gets no name-only default, so the file's choice stands.

    ``shell=False`` stops the CLI running the ``!`command` `` lines a skill's
    text may hold, which it otherwise does itself when the skill loads.
    """
    own: dict = {}
    if settings_path:
        try:
            loaded = json.loads(Path(settings_path).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            loaded = None
        if isinstance(loaded, dict) and isinstance(loaded.get("skillOverrides"), dict):
            own = loaded["skillOverrides"]
    overrides = {name: "name-only" for name in CLAUDE_BUNDLED_SKILLS if name not in own}
    if selection is not None and selection.disabled:
        overrides.update({ref: "off" for ref in selection.disabled})
    settings: dict = {"skillOverrides": overrides}
    if not shell:
        settings["disableSkillShellExecution"] = True
    return json.dumps(settings, separators=(",", ":"))


def claude_skill_denials(selection: ManagedSelection | None = None) -> list[str]:
    """``disallowed_tools`` rules refusing a deny-list selection's disables."""
    if selection is None or not selection.disabled:
        return []
    return [f"Skill({ref})" for ref in selection.disabled]
