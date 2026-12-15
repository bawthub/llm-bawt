"""Render ONE Compose service in a sealed one-shot container. STANDARD LIBRARY ONLY (TASK-1518).

Compose is the declared configuration of a Compose-managed target, but neither
the app image nor the stdlib-only ops worker ships the Compose CLI or the
project files. Both therefore ask the Docker daemon to run a digest-pinned
Docker CLI image with:

* no network, no Docker socket, a read-only root filesystem, every capability
  dropped and ``no-new-privileges``;
* the logging driver ``none``, so rendered values never reach daemon logs, and
  output read once through ``attach``;
* exactly one read-only bind: the target's own Compose working directory, at
  the same path, so relative paths and the project ``.env`` resolve as they do
  for the operator. Both directory and files come from the target's Compose
  labels and must match the catalog spec's file names. It may not equal, hold
  or sit inside any path the CLI trusts (``RENDER_TRUSTED_ROOTS``);
* an empty ``noexec`` tmpfs as the CLI's ``DOCKER_CONFIG``: no contexts,
  credential helpers, aliases or user plugins from anywhere;
* a fixed argv (``compose -p … -f … config``) run under ``env -i``: the
  renderer image's own environment (notably ``HOME=/root``) never reaches
  interpolation (TASK-1476). Compose sees only a fixed ``PATH``, the pinned
  image reference for the image overlay (none for a Compose-built target) and
  the spec's declared ``interpolation_env`` (e.g. the operator's ``HOME``,
  deployment data owned by the catalog row). Anything else a Compose file
  references is unset and refuses.

The container is removed (with its anonymous volumes) in every outcome.
Renderer stderr is never echoed: it can carry interpolated values. Only fixed
error codes, exit status and the names of unset variables are reported.
An unset variable fails closed. The operator's shell may have supplied it when
the target was created, and the renderer cannot reproduce that shell.
"""
from __future__ import annotations

import json
import posixpath
import re
from urllib.parse import urlencode

# The container itself is sealed_container's, shared with the TASK-1474 source
# check. OPS_JOB_LABEL is re-exported for the target selectors.
if __package__:
    from .sealed_container import OPS_JOB_LABEL, SealedContainer, SealedRunError  # noqa: F401
    from .sealed_container import demux_streams as demux_bytes
else:  # standalone immutable worker
    from sealed_container import OPS_JOB_LABEL, SealedContainer, SealedRunError  # noqa: F401
    from sealed_container import demux_streams as demux_bytes

RENDER_LABEL = "llm-bawt.ops.compose-render"
RENDER_ROLE = "compose-render"
MAX_RENDER_BYTES = 4 * 1024 * 1024
# TASK-3292: an image pin written into .env is a digest reference or a bare
# image ID (a rollback to an untagged image), nothing a shell could misread.
PIN_VALUE = re.compile(r"(?:[a-z0-9][a-z0-9._/:-]{0,254}@)?sha256:[0-9a-f]{64}")
# Replace every ``VAR=`` line (append one if none), keep every other line
# byte for byte, then rename the copy over .env. A symlinked .env is refused.
_PIN_SCRIPT = (
    'set -eu; umask 077; k="$1"; v="$2"; f=.env; t=""; '
    'trap \'[ -n "$t" ] && rm -f "$t"\' EXIT HUP INT TERM; '
    '[ -f "$f" ] && [ ! -L "$f" ] || exit 3; '
    'mode="$(stat -c %a "$f")"; '
    't="$(mktemp .env.ops-pin.XXXXXX)"; '
    'awk -v k="$k" -v v="$v" \'index($0, k "=") == 1 { print k "=" v; n++; next } { print } '
    'END { if (!n) print k "=" v }\' "$f" > "$t" || exit 4; '
    'chmod "$mode" "$t" && mv -f "$t" "$f" || exit 5; t=""'
)
_PROJECT = "com.docker.compose.project"
_WORKING_DIR = "com.docker.compose.project.working_dir"
_CONFIG_FILES = "com.docker.compose.project.config_files"
SAFE_PATH = re.compile(r"/[A-Za-z0-9._/-]{1,255}")
COMPOSE_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,126}\.ya?ml")
MAX_COMPOSE_FILES = 4
RENDER_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# The CLI's config dir (contexts, credential helpers, aliases, user plugins) is
# an EMPTY noexec tmpfs the renderer container gets at create time: nothing the
# image or the project ships can be there (TASK-1476, review DESIGN cmvsde44e).
RENDER_DOCKER_CONFIG = "/run/llm-bawt-render/docker"
# Every path the docker CLI, its loader or its plugins resolve code or config
# from, inventoried in the pinned renderer image (docker:28.5 / Alpine musl):
# PATH dirs (/usr/local/{s,}bin, /usr/{s,}bin, /{s,}bin), the system plugin
# dirs (/usr/local/libexec/docker/cli-plugins, /usr/{local/,}lib/docker/
# cli-plugins, /usr/libexec/...), the musl loader and libs (/lib, /usr/lib,
# /usr/local/lib), /etc, the config tmpfs under /run, the image HOME /root,
# and kernel/devices. The project bind lands at its own path, so a project dir
# equal to, above or below any of these would shadow it and is refused.
RENDER_TRUSTED_ROOTS = ("/bin", "/sbin", "/lib", "/lib64", "/usr", "/etc", "/run", "/var", "/tmp", "/root",
                        "/dev", "/proc", "/sys", RENDER_DOCKER_CONFIG)
_ENV_VALUE = re.compile(r"[A-Za-z0-9._/:@-]{1,255}")
# A CLOSED allowlist (review r1 Blocker): the renderer executes docker with the
# project bound, so a name like LD_PRELOAD, DOCKER_* or COMPOSE_* would let a
# catalog row run project code or redirect the CLI before the source check.
# Only process-environment identity Compose cannot read from the project
# ``.env`` is declarable. Path-valued names must be clean absolute paths.
_PATH_NAMES = frozenset({"HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"})
INTERPOLATION_NAMES = _PATH_NAMES | {"USER", "LOGNAME"}
# The image variable carries only the bound image ref, but its NAME is catalog
# data too: never one that steers the loader or the docker/compose CLI.
_CONTROL_PREFIXES = ("LD_", "DOCKER_", "COMPOSE_", "BUILDKIT_", "GODEBUG", "GOTRACEBACK", "SSL_",
                     "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")
_UNSET = re.compile(r'time="[^"]*" level=warning msg="The \\"([A-Za-z_][A-Za-z0-9_]{0,127})\\" '
                    r'variable is not set\. Defaulting to a blank string\."')


class ComposeError(ValueError):
    """Fixed code plus optional NAMES (variables/keys); never a value."""

    def __init__(self, code: str, names=(), *, detail: str = ""):
        self.code = code
        self.names = sorted(set(names))
        text = code
        if self.names:
            text += ": " + ", ".join(self.names)
        if detail:
            text += f" ({detail})"
        super().__init__(text)


def validate_interpolation_env(config: dict) -> dict:
    """``compose_config.interpolation_env`` (optional): the only variables besides
    the image variable Compose may interpolate. Allowlisted names, plain values."""
    value = config.get("interpolation_env", {})
    if not isinstance(value, dict):
        raise ValueError("compose_config.interpolation_env must be an object")
    for name, item in value.items():
        if name not in INTERPOLATION_NAMES or name == config.get("image_variable"):
            raise ValueError("compose_config.interpolation_env names must be one of "
                             + ", ".join(sorted(INTERPOLATION_NAMES)))
        if not isinstance(item, str) or not _ENV_VALUE.fullmatch(item):
            raise ValueError(f"compose_config.interpolation_env.{name} is invalid")
        if name in _PATH_NAMES and not working_dir_valid(item):
            raise ValueError(f"compose_config.interpolation_env.{name} must be a clean absolute path")
    return value


# TASK-2386: bootstrap secrets (the root key and DB credentials) no longer live
# in the project ``.env``. They rest in a root-owned volume, one Compose env
# file per name, which only the sealed renderer mounts (read-only). The volume,
# its mount point and the names are code constants, never catalog data, and a
# target declares the subset it receives in ``compose_config.compose_secrets``.
# Argv carries only paths; values exist inside the renderer and in the
# in-memory rendered config, exactly as ``.env`` values always have.
COMPOSE_SECRETS_RENDER_LABEL = "llm-bawt.ops.compose-secrets-render"  # worker capability
COMPOSE_SECRETS_VOLUME = "llm-bawt-compose-secrets"
COMPOSE_SECRETS_DIR = "/run/compose-secrets"
COMPOSE_SECRET_NAMES = frozenset({"LLM_BAWT_SECRET_KEY", "LLM_BAWT_POSTGRES_PASSWORD",
                                  "POSTGRES_PASSWORD", "DATABASE_URL",
                                  # TASK-2379: Redis AUTH (the URL embeds the password).
                                  "LLM_BAWT_REDIS_PASSWORD", "LLM_BAWT_REDIS_URL"})


def validate_compose_secrets(config: dict) -> tuple[str, ...]:
    """``compose_config.compose_secrets`` (optional): the bootstrap secret NAMES
    this target receives, a non-empty subset of :data:`COMPOSE_SECRET_NAMES`."""
    if "compose_secrets" not in config:
        return ()
    value = config["compose_secrets"]
    if (not isinstance(value, list) or not value or len(set(value)) != len(value)
            or not all(isinstance(n, str) and n in COMPOSE_SECRET_NAMES for n in value)):
        raise ValueError("compose_config.compose_secrets must be distinct names from "
                         + ", ".join(sorted(COMPOSE_SECRET_NAMES)))
    if set(value) & (set(config.get("interpolation_env") or {}) | {config.get("image_variable")}):
        raise ValueError("compose_config.compose_secrets overlaps another declared variable")
    return tuple(sorted(value))


def compose_secret_args(config: dict, project_dir: str) -> list[str]:
    """Global ``docker compose`` options loading the declared secrets.

    ``--env-file`` replaces Compose's implicit ``<project>/.env``, so that file
    is named first and keeps supplying every non-secret value; each declared
    name's own file comes after it and wins. Undeclared names are never loaded,
    so a target can't receive another target's secret (input boundary)."""
    names = validate_compose_secrets(config)
    if not names:
        return []
    args = ["--env-file", posixpath.join(project_dir, ".env")]
    for name in names:
        args += ["--env-file", f"{COMPOSE_SECRETS_DIR}/{name}.env"]
    return args


def compose_secret_mounts(names: tuple[str, ...]) -> tuple[tuple[str, str, str], ...]:
    """Mount exactly the declared names' files, one volume subpath each.

    The renderer never sees the rest of the secrets volume: a compose file
    could otherwise read an undeclared name's file through its own readers
    (``env_file``, ``label_file``, ``configs``...), not just ``--env-file``."""
    return tuple((COMPOSE_SECRETS_VOLUME, f"{name}.env", f"{COMPOSE_SECRETS_DIR}/{name}.env") for name in names)


def check_compose_secrets(config: dict, rendered: dict, service: str) -> None:
    """Output boundary: every declared secret reaches the target non-empty and
    only under its own name.

    Compose silently drops a bare ``- NAME`` passthrough whose value is unset,
    so presence is checked here, not left to the unset-variable warning. A
    declared value found anywhere else in the target service (another env
    name, a label, the command, ...) is refused: output classifiers see names,
    so they could not catch one secret aliased under another name. Errors name
    variables only, never a value."""
    names = validate_compose_secrets(config)
    if not names:
        return
    target = (rendered.get("services") or {}).get(service)
    if not isinstance(target, dict):
        raise ComposeError("renderer_output_invalid", detail="target service missing")
    env = target.get("environment") or {}
    if not isinstance(env, dict):
        raise ComposeError("renderer_output_invalid", detail="target environment")
    missing = [n for n in names if not isinstance(env.get(n), str) or not env[n]]
    if missing:
        raise ComposeError("compose_secret_missing", missing)
    rest = {**target, "environment": {k: v for k, v in env.items() if k not in names}}
    blob = json.dumps(rest, sort_keys=True)
    aliased = [n for n in names if json.dumps(env[n])[1:-1] in blob]
    if aliased:
        raise ComposeError("compose_secret_aliased", aliased)


# TASK-2406: a target whose label ends in Compose files OUTSIDE its project (an
# agent house: ``<deployment>/houses/houses.compose.json`` plus the env file
# that service reads). The catalog row declares one directory and the file
# names in it; each file is bound into the renderer read-only as a SINGLE
# file at its own path (never the directory), with missing-source creation
# off. These are generated deployment files, not published source: the git
# source guard keeps covering the in-project files, and the overlay's effect
# is bound by the approval's rendered/desired fingerprints, which the worker
# re-renders and compares before anything stops.
OVERLAY_RENDER_LABEL = "llm-bawt.ops.compose-overlay-render"  # worker capability
OVERLAY_COMPOSE_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,126}\.(?:ya?ml|json)")
OVERLAY_ENV_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,126}\.env")
MAX_OVERLAY_FILES = 3
MAX_OVERLAY_COMPOSE_FILES = 2
MAX_ADOPT_FILES = MAX_COMPOSE_FILES + MAX_OVERLAY_COMPOSE_FILES + 1


def overlay_paths(config: dict) -> tuple[list[str], list[str]]:
    """``(compose file paths in order, env file paths)`` the row declares, or
    two empty lists. Raises ValueError for an invalid declaration.

    ``overlay_root`` is a clean absolute directory that may not overlap any
    path the renderer trusts, the secrets mount or its config dir; the project
    overlap is checked against the bound project in :func:`overlay_mounts`."""
    if "overlay_files" not in config and "overlay_root" not in config:
        return [], []
    root, names = config.get("overlay_root"), config.get("overlay_files")
    if not working_dir_valid(root) or any(_overlaps(root, r) for r in (*RENDER_TRUSTED_ROOTS, COMPOSE_SECRETS_DIR)):
        raise ValueError("compose_config.overlay_root must be a clean absolute path outside every trusted path")
    if (not isinstance(names, list) or not 1 <= len(names) <= MAX_OVERLAY_FILES
            or len(set(names)) != len(names) or not all(isinstance(n, str) for n in names)):
        raise ValueError(f"compose_config.overlay_files must be 1-{MAX_OVERLAY_FILES} distinct file names")
    compose = [n for n in names if OVERLAY_COMPOSE_FILE.fullmatch(n)]
    env = [n for n in names if OVERLAY_ENV_FILE.fullmatch(n)]
    if len(compose) + len(env) != len(names) or not 1 <= len(compose) <= MAX_OVERLAY_COMPOSE_FILES:
        raise ValueError("compose_config.overlay_files must name 1-2 Compose files (.yml/.yaml/.json) "
                         "and optional .env files")
    return [posixpath.join(root, n) for n in compose], [posixpath.join(root, n) for n in env]


def validate_adopt_paths(config: dict) -> list[str]:
    """``compose_config.adopt_files`` for an overlay target: an exact earlier
    label list, absolute paths, matched only and never bound or read."""
    if "adopt_files" not in config:
        return []
    value = config["adopt_files"]
    if (not isinstance(value, list) or not 1 <= len(value) <= MAX_ADOPT_FILES or len(set(value)) != len(value)
            or not all(working_dir_valid(p) for p in value)):
        raise ValueError("compose_config.adopt_files must be distinct clean absolute paths")
    # TASK-2590: without a declared overlay, adopt_files is the exact earlier
    # (overlay-carrying) label list to DETACH from; compose_source keeps only
    # its in-project head and refuses anything else.
    return value


def overlay_mounts(config: dict, project_dir: str) -> tuple[str, ...]:
    """Every declared overlay file, to bind read-only one by one."""
    compose, env = overlay_paths(config)
    if compose and _overlaps(config["overlay_root"], project_dir):
        raise ValueError("compose_config.overlay_root must not overlap the Compose project")
    return (*compose, *env)


def _within(path: str, root: str) -> bool:
    """``path`` is ``root`` or below it (both clean absolute paths)."""
    return path == root or path.startswith(root.rstrip("/") + "/")


def _overlaps(a: str, b: str) -> bool:
    return _within(a, b) or _within(b, a)


def renderer_env(config: dict, image_ref: str, project_dir: str) -> list[str]:
    """The renderer's whole environment, ``env -i`` arguments: a fixed PATH and
    DOCKER_CONFIG, the image variable (if any) and the declared ``interpolation_env``.

    review r2 / review r1: the docker CLI loads plugins from its config dir
    (``$HOME/.docker`` unless DOCKER_CONFIG is set) before the system ones, and
    the project is bound at its own path. DOCKER_CONFIG is therefore an empty
    tmpfs, the project may not overlap any trusted path in either direction,
    and no declared path may be the bound project or under it."""
    if not working_dir_valid(project_dir) or any(_overlaps(project_dir, root) for root in RENDER_TRUSTED_ROOTS):
        raise ValueError("Compose project directory overlaps a path the renderer trusts")
    interpolation = validate_interpolation_env(config)
    for name, value in interpolation.items():
        if name in _PATH_NAMES and _within(value, project_dir):
            raise ValueError(f"compose_config.interpolation_env.{name} must not be inside the Compose project")
    declared = [f"{name}={value}" for name, value in sorted(interpolation.items())]
    variable = config.get("image_variable")
    if variable and (variable == "PATH" or variable in INTERPOLATION_NAMES
                     or variable.startswith(_CONTROL_PREFIXES)):
        raise ValueError("compose_config.image_variable must not be an execution-control name")
    # TASK-2765: the compose file refuses to load without this non-secret
    # marker, which only scripts/compose-secrets and this renderer set.
    return [f"PATH={RENDER_PATH}", f"DOCKER_CONFIG={RENDER_DOCKER_CONFIG}", "LLM_BAWT_COMPOSE_GUARD=1",
            *([f"{variable}={image_ref}"] if variable else []), *declared]


def created_from(container: dict) -> str:
    """The checkout the container was created from (its Compose working_dir label)."""
    return (container.get("Config", {}).get("Labels") or {}).get(_WORKING_DIR) or ""


def sibling_project_dir(api, container: dict) -> str:
    """TASK-1995: the checkout the target SHOULD come from: the working_dir
    every other running container of its Compose project was created from.

    Config files are not compared: a different overlay list in the same tree is
    that container's own choice. No sibling, or siblings that disagree, is a
    refusal, never a guess. A container with the project label but no
    working_dir was not created by Compose (an ops worker or other run of an
    image built with that label inherits it) and is not a sibling."""
    project = (container.get("Config", {}).get("Labels") or {}).get(_PROJECT) or ""
    if not project:
        raise ComposeError("compose_source_unresolved", detail="target has no Compose project label")
    rows = api.request("GET", "/containers/json?" + urlencode(
        {"filters": json.dumps({"label": [f"{_PROJECT}={project}"], "status": ["running"]})}))
    dirs = {(row.get("Labels") or {}).get(_WORKING_DIR) for row in rows or []
            if row.get("Id") != container.get("Id")} - {None, ""}
    if not dirs:
        raise ComposeError("compose_source_unresolved", detail="no other running container in the Compose project")
    if len(dirs) > 1:
        raise ComposeError("compose_source_unresolved",
                           detail="the Compose project's other containers disagree on their checkout")
    (project_dir,) = dirs
    if not working_dir_valid(project_dir):
        raise ComposeError("compose_source_unresolved", detail="sibling working directory label")
    return project_dir


def compose_source(spec: dict, container: dict, project_dir: str | None = None) -> dict:
    """Project directory and files the target is rendered from, as the spec allows.

    ``project_dir`` (TASK-1995) is the checkout it should come from; the same
    file names are taken from there. Omitted, the target's own checkout."""
    labels = container.get("Config", {}).get("Labels") or {}
    working_dir = labels.get(_WORKING_DIR) or ""
    files = (labels.get(_CONFIG_FILES) or "").split(",")
    names = spec["compose_config"].get("compose_files")
    if not working_dir_valid(working_dir):
        raise ComposeError("compose_source_invalid", detail="working directory label")
    try:
        overlay, _env = overlay_paths(spec["compose_config"])
    except ValueError as exc:
        raise ComposeError("compose_source_invalid", detail=str(exc)) from None
    if overlay:
        # The external tail is never rebased onto a sibling checkout.
        return _overlay_source(spec["compose_config"], working_dir, project_dir or working_dir, files, overlay)
    if names is None and spec["compose_config"].get("adopt_files"):
        files = _detach_overlay(spec["compose_config"], working_dir, files)
    if project_dir is not None and project_dir != working_dir:
        if not label_files_valid(working_dir, files):
            raise ComposeError("compose_source_invalid", detail="config files label")
        files = [posixpath.join(project_dir, posixpath.basename(f)) for f in files]
        working_dir = project_dir
    if names is None:
        # TASK-1474: which overlays an install layers is that install's own
        # choice, so the spec names none. The files still must be distinct
        # Compose basenames directly in the working directory, and the bound
        # list is shown on the approval card.
        if not label_files_valid(working_dir, files):
            raise ComposeError("compose_source_invalid", detail="config files label")
    else:
        expected = [posixpath.join(working_dir, name) for name in names]
        adopt = spec["compose_config"].get("adopt_files")
        # TASK-1801: a target created from an earlier file list (pocket-tts was
        # brought up locally-built, without the image overlay) is adopted onto
        # the catalog's list. Only that exact earlier list is accepted; the
        # target is always RENDERED from the catalog's files, and the swap
        # relabels the new container with them, so adoption happens once.
        if files != expected and not (adopt and files == [posixpath.join(working_dir, n) for n in adopt]):
            raise ComposeError("compose_source_invalid", detail="config files differ from the catalog spec")
        files = expected
    return {"project_dir": working_dir, "compose_files": files}


def _detach_overlay(config: dict, label_dir: str, files: list) -> list:
    """TASK-2590: a binding with no overlay but ``adopt_files`` detaches a
    target created with a deployment overlay. Only when the label is EXACTLY
    that list, made of in-project files followed by one or more files outside
    the project, are the outside files dropped; the in-project head must pass
    the ordinary label check. Any other label is returned unchanged (and is
    then judged as before), so the detach happens once."""
    adopt = validate_adopt_paths(config)
    if files != adopt:
        return files
    head = []
    for f in files:
        if posixpath.dirname(f) != label_dir:
            break
        head.append(f)
    tail = files[len(head):]
    if not head or not tail or any(_within(f, label_dir) for f in tail):
        raise ComposeError("compose_source_invalid", detail="adopt_files is not an in-project list plus an overlay")
    return head


def _overlay_source(config: dict, label_dir: str, project_dir: str, files: list, overlay: list) -> dict:
    """TASK-2406: the label is in-project files (the install's own choice,
    validated as before) followed by EXACTLY the declared overlay Compose
    files; or, once, the exact earlier list in ``adopt_files``, whose leading
    in-project files are kept. Rendered from the in-project files (rebased
    onto ``project_dir``) plus the declared overlay, never anything else."""
    adopt = validate_adopt_paths(config)
    if files[len(files) - len(overlay):] == overlay:
        head = files[:len(files) - len(overlay)]
    elif adopt and files == adopt:
        head = []
        for f in files:
            if posixpath.dirname(f) != label_dir:
                break
            head.append(f)
    else:
        raise ComposeError("compose_source_invalid", detail="config files differ from the catalog overlay")
    if not label_files_valid(label_dir, head):
        raise ComposeError("compose_source_invalid", detail="config files label")
    head = [posixpath.join(project_dir, posixpath.basename(f)) for f in head]
    return {"project_dir": project_dir, "compose_files": [*head, *overlay]}


def overlay_files_valid(config: dict, project_dir: str, files: list) -> bool:
    """A bound source's file list: in-project files, then the declared overlay."""
    try:
        overlay, _env = overlay_paths(config)
    except ValueError:
        return False
    if not overlay:
        return label_files_valid(project_dir, files)
    return (files[len(files) - len(overlay):] == overlay
            and label_files_valid(project_dir, files[:len(files) - len(overlay)]))


def working_dir_valid(working_dir: str) -> bool:
    """A Compose working-directory label safe to bind read-only at the same path."""
    return (isinstance(working_dir, str) and bool(SAFE_PATH.fullmatch(working_dir))
            and posixpath.normpath(working_dir) == working_dir and working_dir != "/"
            and ".." not in working_dir.split("/"))


def label_files_valid(working_dir: str, files: list) -> bool:
    return (1 <= len(files) <= MAX_COMPOSE_FILES and len(set(files)) == len(files)
            and all(isinstance(f, str) and posixpath.dirname(f) == working_dir
                    and COMPOSE_FILE.fullmatch(posixpath.basename(f)) for f in files))


def unescape_dollars(value):
    """Undo Compose's ``$$`` escape in rendered strings (TASK-1697).

    ``docker compose config`` re-emits every literal ``$`` as ``$$`` so its
    output stays loadable; Compose itself unescapes when it creates the
    container. A renderer that hands the JSON straight to the Engine must do the
    same, or a ``CMD-SHELL`` ``$$?`` reaches the shell as its PID.
    """
    if isinstance(value, str):
        return value.replace("$$", "$")
    if isinstance(value, list):
        return [unescape_dollars(v) for v in value]
    if isinstance(value, dict):
        # Keys too: Compose escapes a label key `a$b` as `a$$b`.
        return {unescape_dollars(k): unescape_dollars(v) for k, v in value.items()}
    return value


def renderer_argv(spec: dict, source: dict, *, hash_only: bool) -> list[str]:
    argv = ["compose", *compose_secret_args(spec["compose_config"], source["project_dir"]),
            "-p", spec["compose_project"]]
    for path in source["compose_files"]:
        argv += ["-f", path]
    service = spec["compose_service"]
    return argv + (["config", "--hash", service] if hash_only else ["config", "--format", "json", service])


def demux_streams(raw: bytes) -> tuple[str, str]:
    """(stdout, stderr) text of Docker's multiplexed non-TTY attach stream."""
    out, err = demux_bytes(raw)
    return out.decode(errors="replace"), err.decode(errors="replace")


class ComposeRenderer:
    """Render the spec's service. ``api`` is the worker's stdlib DockerAPI shape:
    ``request(method, path, body=..., raw=...)`` plus ``attach_stream(id)``."""

    def __init__(self, api, spec: dict, *, tag: str):
        if not re.fullmatch(r"[a-z0-9]{1,32}", tag):
            raise ValueError("renderer tag must be short lowercase alphanumerics")
        self.api = api
        self.spec = spec
        self.tag = tag

    def render(self, source: dict, image_ref: str) -> dict:
        """``{"config": <rendered project JSON>, "hash": <compose config hash>}``."""
        raw = self._run(source, image_ref, renderer_argv(self.spec, source, hash_only=False))
        try:
            config = json.loads(raw)
        except ValueError:
            raise ComposeError("renderer_output_invalid") from None
        if not isinstance(config, dict):
            raise ComposeError("renderer_output_invalid")
        config = unescape_dollars(config)
        check_compose_secrets(self.spec.get("compose_config") or {}, config, self.spec.get("compose_service"))
        line = self._run(source, image_ref, renderer_argv(self.spec, source, hash_only=True)).strip()
        match = re.fullmatch(re.escape(self.spec["compose_service"]) + r" ([0-9a-f]{64})", line)
        if not match:
            raise ComposeError("renderer_output_invalid", detail="config hash")
        return {"config": config, "hash": match.group(1)}

    def project(self, source: dict, project: str) -> dict:
        """The WHOLE rendered project, every profile included (TASK-1439 T2c):
        a container-removal check must see every service that could claim a
        name, not only one service or the active profiles. No injected env;
        the declared secrets load only so their names resolve as they do for
        the target itself."""
        argv = ["compose", *compose_secret_args(self.spec["compose_config"], source["project_dir"]), "-p", project]
        for path in source["compose_files"]:
            argv += ["-f", path]
        raw = self._run(source, "", argv + ["--profile", "*", "config", "--format", "json"])
        try:
            config = json.loads(raw)
        except ValueError:
            raise ComposeError("renderer_output_invalid") from None
        if not isinstance(config, dict) or not isinstance(config.get("services"), dict):
            raise ComposeError("renderer_output_invalid")
        return config

    def write_pin(self, source: dict, image_ref: str) -> None:
        """TASK-3292: persist ``image_ref`` as the image variable's line in the
        project's ``.env``, so a later plain ``compose up`` or reconcile keeps
        the deployed image instead of an older pin. Atomic: the edited copy is
        written beside it as the file's owner, given its mode, then renamed
        over it. Values are never read back into the worker."""
        variable = (self.spec.get("compose_config") or {}).get("image_variable")
        if not variable:
            return
        if not PIN_VALUE.fullmatch(image_ref or ""):
            raise ComposeError("pin_value_invalid")
        project_dir = source["project_dir"]
        if not working_dir_valid(project_dir):
            raise ComposeError("compose_source_invalid", detail="working directory")
        sealed = SealedContainer(self.api, self.spec["compose_config"]["renderer_image"], role=RENDER_ROLE,
                                 tag=self.tag, labels={RENDER_LABEL: "1"})
        try:
            status, raw = sealed.run(entrypoint=["stat"], cmd=["-c", "%u:%g", ".env"],
                                     env=[f"PATH={RENDER_PATH}"], directory=project_dir, max_bytes=256)
        except SealedRunError as exc:
            raise ComposeError(f"pin_{exc.kind}") from None
        owner = demux_streams(raw)[0].strip()
        if status != 0 or not re.fullmatch(r"[0-9]{1,10}:[0-9]{1,10}", owner) or owner.startswith("0:"):
            raise ComposeError("pin_env_unreadable", detail="no .env owned by a regular user")
        try:
            status, raw = sealed.run(entrypoint=["sh"], cmd=["-c", _PIN_SCRIPT, "pin", variable, image_ref],
                                     env=[f"PATH={RENDER_PATH}"], directory=project_dir, max_bytes=4096,
                                     writable_dir=True, user=owner)
        except SealedRunError as exc:
            raise ComposeError(f"pin_{exc.kind}") from None
        if status != 0:
            raise ComposeError("pin_write_failed", detail=f"exit {status}")

    def declared_image(self, source: dict) -> str:
        """The service's image as Compose resolves it from the project's own
        files and ``.env``, with no injected image variable (TASK-3292)."""
        raw = self._run(source, "", renderer_argv(self.spec, source, hash_only=False), inject_image=False)
        try:
            image = json.loads(raw)["services"][self.spec["compose_service"]]["image"]
        except (ValueError, KeyError, TypeError):
            raise ComposeError("renderer_output_invalid") from None
        return image if isinstance(image, str) else ""

    def _check_overlay_files(self, sealed, source: dict, overlay: tuple) -> None:
        """Every overlay bind must be a regular file as the daemon mounted it:
        a bind source that is (or links to) a directory would expose its whole
        subtree to Compose's readers. Checked in its own sealed run with the
        same binds, right before the render; a swap between the two is the
        same residual as any other host file read later by Compose."""
        try:
            status, raw = sealed.run(entrypoint=["find"], cmd=[*overlay, "-maxdepth", "0", "-type", "f"],
                                     env=[f"PATH={RENDER_PATH}"], directory=source["project_dir"],
                                     max_bytes=64 * 1024, ro_bind_files=overlay)
        except SealedRunError as exc:
            raise ComposeError(f"renderer_{exc.kind}") from None
        stdout, _stderr = demux_streams(raw)
        if status != 0 or stdout.splitlines() != list(overlay):
            raise ComposeError("compose_source_invalid", detail="an overlay file is not a regular file")

    def _run(self, source: dict, image_ref: str, argv: list[str], *, inject_image: bool = True) -> str:
        sealed = SealedContainer(self.api, self.spec["compose_config"]["renderer_image"], role=RENDER_ROLE,
                                 tag=self.tag, labels={RENDER_LABEL: "1"})
        # A Compose-built target (TASK-1474) has no image overlay to inject.
        env = renderer_env(self.spec["compose_config"], image_ref, source["project_dir"])
        if not inject_image:
            variable = self.spec["compose_config"].get("image_variable")
            env = [e for e in env if not (variable and e.startswith(variable + "="))]
        secrets = validate_compose_secrets(self.spec["compose_config"])
        try:
            overlay = overlay_mounts(self.spec["compose_config"], source["project_dir"])
        except ValueError as exc:
            raise ComposeError("compose_source_invalid", detail=str(exc)) from None
        if overlay:
            self._check_overlay_files(sealed, source, overlay)
        try:
            # ``env -i``: Docker ``Env`` would only add to the image's own (HOME=/root).
            status, raw = sealed.run(entrypoint=["env", "-i", *env, "docker"], cmd=argv, env=[],
                                     directory=source["project_dir"], max_bytes=MAX_RENDER_BYTES,
                                     empty_dirs=(RENDER_DOCKER_CONFIG,),
                                     ro_volume_files=compose_secret_mounts(secrets), ro_bind_files=overlay)
        except SealedRunError as exc:
            raise ComposeError(f"renderer_{exc.kind}") from None
        stdout, stderr = demux_streams(raw)
        unset, unexpected = set(), False
        for line in stderr.splitlines():
            if not line.strip():
                continue
            match = _UNSET.fullmatch(line.strip())
            if match:
                unset.add(match.group(1))
            else:
                unexpected = True
        if status != 0:
            raise ComposeError("renderer_failed", detail=f"exit {status}")
        if unset:
            raise ComposeError("unset_compose_variable", unset)
        if unexpected:
            raise ComposeError("renderer_warning")
        return stdout
