"""Is the app's bind-mounted source exactly a commit? STANDARD LIBRARY ONLY (TASK-1474).

The llm-bawt app runs its source from bind mounts of the operator's checkout,
so recreating the container runs whatever bytes the checkout holds. The
same-image reconcile therefore refuses unless every byte the container can
import or execute from a source mount is the checkout's ``HEAD`` commit, and
the app (not this module) proves that commit is the published branch head.

The catalog spec names the container's mount destinations in two disjoint
lists, ``source_mounts`` and ``data_mounts``. :func:`source_plan` classifies
every mount the recreated container will have, checks how each source mount
maps into the Compose project directory, and refuses a runtime environment
that could load code from elsewhere. :class:`SourceChecker` then runs fixed
``git`` argv in one :class:`sealed_container.SealedContainer` session (no
network, read-only bind of the project directory, ``noexec`` scratch tmpfs):

1. the project directory is the repository's top level; ``HEAD`` is a commit;
2. the real index carries no assume-unchanged/skip-worktree flag on source;
3. a FRESH index from ``HEAD`` (the operator's index is never trusted) shows
   no tracked change anywhere in the repository;
4. no untracked or ignored file lives under a source path, except
   ``__pycache__`` while Python is told to keep bytecode elsewhere
   (``PYTHONPYCACHEPREFIX`` outside every mount, or inside a tmpfs the
   recreated container gets new and empty);
5. ``HEAD`` holds only regular files under each source path (no symlink,
   no gitlink) and at least one;
6. every one of those files, and every Compose file, hashed RAW
   (``--no-filters``: a clean filter or ``text``/``eol`` attribute cannot
   launder it) equals its ``HEAD`` blob.

Steps 3 and 6 overlap on purpose: status catches type changes and deletions;
the raw hash catches content a filter would hide. Git's stderr is never read
back and any path shown is sanitised. Any unexpected exit or output is
``source_unverifiable``: this check only ever fails closed.
"""
from __future__ import annotations

import hashlib
import json
import posixpath
import re
import stat

if __package__:
    from .compose_render import ComposeError, SAFE_PATH, overlay_paths
    from .sealed_container import SealedContainer, SealedRunError
else:  # standalone immutable worker
    from compose_render import ComposeError, SAFE_PATH, overlay_paths
    from sealed_container import SealedContainer, SealedRunError

SOURCE_FIELDS = ("source_repository", "source_branch", "source_mounts", "data_mounts", "env_names")
SOURCE_CHECK_LABEL = "llm-bawt.ops.source-check"
SOURCE_ROLE = "source-check"
REPOSITORY = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9._-]{1,100}")
_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
SHA = re.compile(r"[0-9a-f]{40}")
MAX_MOUNTS = 32
PYCACHE_PREFIX = "PYTHONPYCACHEPREFIX"
PYCACHE_DIR = "__pycache__"
MAX_SHOWN = 5
_SHOWN = re.compile(r"[A-Za-z0-9._/%-]{1,160}")

# ── the runtime environment is DEFAULT-DENY (TASK-1474 design cmvrac8sn) ────
# The shell running server.sh, the dynamic loader, CPython, uv and git all
# take code, configuration or search paths from the environment, and the
# effective environment includes the bot-writable checkout's ``.env``. A
# deny-list of dangerous names kept missing families (BASH_FUNC_uv%% was the
# last), so every name must be classified instead:
#
# * a variable NAME is ``[A-Z][A-Z0-9_]*`` (Bash imports functions only from
#   names like ``BASH_FUNC_uv%%``), and no value starts with ``() {``;
# * :data:`PRODUCT_ENV` names the image's and the product's own runtime
#   variables, each with a value rule;
# * every other name must be listed in the spec's ``env_names``: data the app
#   reads (keys, URLs, ports). Their values are never checked or shown, and
#   ``env_names`` may not name a product variable or anything in
#   :data:`RESERVED_ENV`/:data:`RESERVED_PREFIXES` (defense in depth: the
#   human approving the card sees the list, the guardrail stops the obvious).
ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,127}")
MAX_ENV_NAMES = 256
_FUNCTION_VALUE = "() {"
_FLAG = re.compile(r"[0-9A-Za-z]{0,8}")
_DIGITS = re.compile(r"[0-9]{1,6}")
_USER_ID = re.compile(r"(?:[1-9][0-9]{0,9})?")
_TOKEN = re.compile(r"[A-Za-z0-9._+-]{0,128}")
_LANG = re.compile(r"[A-Za-z0-9_.@-]{1,64}")
_TZ = re.compile(r"[A-Za-z0-9_+-]{1,64}(?:/[A-Za-z0-9_+-]{1,64}){0,3}")
_HOSTNAME = re.compile(r"[A-Za-z0-9.-]{0,253}")
_NV_LIST = re.compile(r"[a-z0-9-]{1,32}(?:,[a-z0-9-]{1,32}){0,15}")
_NV_PACKAGE = re.compile(r"[A-Za-z0-9._+=~-]{1,128}")
_NV_REQUIRE = re.compile(r"[A-Za-z0-9._,<>= -]{1,4096}")
BRIDGE_NODE_PRELOAD = "/usr/local/libexec/bridge-node-check-preload.cjs"
BRIDGE_NODE_OPTIONS = f"--require={BRIDGE_NODE_PRELOAD}"
BRIDGE_UV_CACHE_DIR = "/home/bridge/dev/.uv-cache"
BRIDGE_PNPM_STORE = "/home/bridge/dev/.pnpm-store"
# TASK-2406: product variables whose names npm/pnpm define in lower case.
# Each is matched exactly; no other lower-case name is a plain variable here.
LOWERCASE_PRODUCT_ENV = frozenset({"npm_config_store_dir"})
RESERVED_ENV = frozenset({
    "ENV", "BASH_ENV", "SHELLOPTS", "BASHOPTS", "IFS", "CDPATH", "GLOBIGNORE", "PS1", "PS2", "PS3", "PS4",
    "PROMPT_COMMAND", "HOME", "PATH", "SHELL", "TMPDIR", "TERMINFO", "TERMINFO_DIRS", "HOSTALIASES",
    "LOCALDOMAIN", "RES_OPTIONS", "LOCPATH", "NLSPATH", "TZDIR", "LANGUAGE", "VIRTUAL_ENV", "CONDA_PREFIX",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "HTTP_PROXY", "HTTPS_PROXY",
    "ALL_PROXY", "NO_PROXY", "HF_MODULES_CACHE", "HF_HUB_CACHE", "TRANSFORMERS_CACHE",
    "SENTENCE_TRANSFORMERS_HOME",
})
RESERVED_PREFIXES = ("BASH_", "LD_", "DYLD_", "PYTHON", "UV_", "GIT_", "GCONV_", "GLIBC_", "MALLOC_",
                     "OPENSSL_", "LC_", "XDG_", "PIP_", "NODE_", "PERL", "RUBY", "JAVA_")


def _outside(path: str, mounts) -> bool:
    """``path`` is clean and neither on, under nor holding a mount."""
    return _clean_path(path) and not any(_within(path, d) or _within(d, path) for d in mounts)


def _in_fresh_tmpfs(path: str, mounts, fresh) -> bool:
    """``path`` is clean and on or under exactly one mount, which is a tmpfs
    the recreated container gets new and empty (TASK-2406).

    A read-only container (an agent house) has no writable layer, so its
    bytecode prefix lives on a tmpfs. Like the writable layer that
    :func:`_outside` trusts, that tmpfs holds nothing when the new process
    starts, so no forged ``.pyc`` can be waiting in it. Any other mount on,
    under or holding the path still refuses."""
    related = [d for d in mounts if _within(path, d) or _within(d, path)]
    return (_clean_path(path) and len(related) == 1 and related[0] in fresh
            and _within(path, related[0]))


def _path_list(value: str, mounts) -> bool:
    """A search path: every entry absolute and normalised. An empty or
    relative entry means the working directory, so it refuses.

    An entry under a mount is refused (``PATH=/app/storage/bin:…`` would let
    server.sh's unqualified ``uv`` run anything, TASK-1474 r1 B2), with one
    exception (TASK-1476): TRAILING entries under read-only data mounts, such
    as an agent bridge's shared helper scripts. Last on the path they resolve
    only names nothing before them provides, and the container cannot write
    them. ``mounts`` maps each destination to whether it is a read-only data
    mount."""
    entries = value.split(":")
    if not all(_clean_path(entry) for entry in entries):
        return False
    # A mount nested below an entry counts too: a read-only entry with a
    # writable mount inside it is writable (TASK-1476 r1 B2).
    under = [[d for d in mounts if _within(entry, d) or _within(d, entry)] for entry in entries]
    first = next((i for i, found in enumerate(under) if found), len(entries))
    return all(found and all(mounts[d] for d in found) for found in under[first:])


def _home(value: str, mounts) -> bool:
    """A home directory owned by the image: clean, and neither a mount nor
    under one. Mounts below it are classified like any other mount."""
    return _clean_path(value) and not any(_within(value, d) for d in mounts)


def _locale(value: str, _mounts) -> bool:
    return bool(_LANG.fullmatch(value)) and value not in (".", "..")


# The product's own runtime variables: the base image's and the Compose
# files'. Nothing else may steer the runtime.
PRODUCT_ENV = {
    "PATH": _path_list,
    "HOME": _home,  # TASK-1476: the agent bridge image sets it
    PYCACHE_PREFIX: _outside,
    "HF_HOME": _outside,  # transformers adds $HF_HOME/modules to sys.path
    # TASK-1476: older codex bridges EXECUTE this binary (TASK-3990 dropped the
    # setting), and installs may still set it, so it stays a runtime variable
    # (never opaque data): the image's own file, outside every mount.
    "CODEX_BIN": _outside,
    # TASK-2097: the agent bridge image marks itself and preloads its fixed
    # node-check script. Exactly these values: any other NODE_OPTIONS (or
    # NODE_* name) can load arbitrary code and stays refused.
    "BAWT_AGENT_BRIDGE": lambda v, _m: v == "1",
    "NODE_OPTIONS": lambda v, m: v == BRIDGE_NODE_OPTIONS and _outside(BRIDGE_NODE_PRELOAD, m),
    "PYTHONUNBUFFERED": lambda v, _m: bool(_FLAG.fullmatch(v)),
    "PYTHONDONTWRITEBYTECODE": lambda v, _m: bool(_FLAG.fullmatch(v)),
    "UV_HTTP_TIMEOUT": lambda v, _m: bool(_DIGITS.fullmatch(v)),
    # The user docker/run-as-app-user.py runs the container as; empty = the
    # data folders' owner. That script refuses 0.
    **{name: (lambda v, _m: bool(_USER_ID.fullmatch(v))) for name in ("LLM_BAWT_UID", "LLM_BAWT_GID")},
    # TASK-1474 (BawtHub backend image). UV_LOCKED only ever asserts the
    # lock: 0/false would let `uv run` resolve afresh, so they stay refused.
    "UV_COMPILE_BYTECODE": lambda v, _m: v in ("0", "1", "true", "false"),
    "UV_LOCKED": lambda v, _m: v in ("1", "true"),
    # `uv run` executes the Python it finds here: the image's own, never a mount's.
    "UV_PYTHON_INSTALL_DIR": _outside,
    # TASK-2134 (agent bridge): uv's cache on the dev filesystem so task
    # worktree venvs reflink instead of copying. Exactly this path: it sits on
    # the bridge's writable data mount, beside venvs and source the bots can
    # already write, so it adds no write surface. Any other value is refused.
    "UV_CACHE_DIR": lambda v, _m: v == BRIDGE_UV_CACHE_DIR,
    "UV_LINK_MODE": lambda v, _m: v == "clone",
    # TASK-2406 (agent house): pnpm's shared store, the same rule as
    # UV_CACHE_DIR: exactly this path on the bridge's writable dev mount.
    "npm_config_store_dir": lambda v, _m: v == BRIDGE_PNPM_STORE,
    # TASK-2406: the house preview's mode flag. A closed set of plain words;
    # it selects library behaviour, never a file to load. Other NODE_* names
    # stay refused.
    "NODE_ENV": lambda v, _m: v in ("development", "production", "test"),
    "HOSTNAME": lambda v, _m: bool(_HOSTNAME.fullmatch(v)),
    "LANG": _locale,
    "TZ": lambda v, _m: bool(_TZ.fullmatch(v)),
    **{name: (lambda v, _m: bool(_TOKEN.fullmatch(v)))
       for name in ("DEBIAN_FRONTEND", "GPG_KEY", "PYTHON_VERSION", "PYTHON_SHA256")},
    # TASK-1844 (the NVIDIA CUDA base image of a GPU service). The loader
    # path is code-loading: every entry the image's own, outside every mount.
    "LD_LIBRARY_PATH": lambda v, m: all(_outside(entry, m) for entry in v.split(":")),
    # Container-toolkit hints, inert under native CDI (runtime runc), and the
    # image's version/package labels: closed value shapes only.
    "NVIDIA_VISIBLE_DEVICES": lambda v, _m: bool(_NV_LIST.fullmatch(v)),
    "NVIDIA_DRIVER_CAPABILITIES": lambda v, _m: bool(_NV_LIST.fullmatch(v)),
    "NVIDIA_REQUIRE_CUDA": lambda v, _m: bool(_NV_REQUIRE.fullmatch(v)),
    **{name: (lambda v, _m: bool(_NV_PACKAGE.fullmatch(v)))
       for name in ("NVARCH", "NVIDIA_PRODUCT_NAME", "CUDA_VERSION", "NCCL_VERSION", "NV_CUDA_CUDART_VERSION",
                    "NV_CUDA_LIB_VERSION", "NV_NVTX_VERSION", "NV_LIBNPP_VERSION", "NV_LIBNPP_PACKAGE",
                    "NV_LIBCUSPARSE_VERSION", "NV_LIBCUBLAS_PACKAGE_NAME", "NV_LIBCUBLAS_VERSION",
                    "NV_LIBCUBLAS_PACKAGE", "NV_LIBNCCL_PACKAGE_NAME", "NV_LIBNCCL_PACKAGE_VERSION",
                    "NV_LIBNCCL_PACKAGE")},
}


def reserved_env_name(name: str) -> bool:
    return name in PRODUCT_ENV or name in RESERVED_ENV or name.startswith(RESERVED_PREFIXES)
HASH_CHUNK = 256
MAX_CAPTURE_FILES = 4096
MAX_CAPTURE_BYTES = 64 * 1024 * 1024
_REGULAR = ("100644", "100755")
_GIT_ENV = ["GIT_CONFIG_NOSYSTEM=1", "HOME=/nonexistent", "XDG_CONFIG_HOME=/nonexistent",
            "GIT_LITERAL_PATHSPECS=1", "GIT_TERMINAL_PROMPT=0", "GIT_OPTIONAL_LOCKS=0",
            "GIT_ATTR_NOSYSTEM=1", "GIT_PAGER=cat", "LC_ALL=C"]
_FRESH_INDEX = "GIT_INDEX_FILE=/tmp/index"


class SourceStateError(ComposeError):
    """Fixed code plus sanitised path NAMES (at most :data:`MAX_SHOWN`)."""

    def __init__(self, code: str, names=(), *, detail: str = ""):
        names = sorted(set(names))
        shown = [n if _SHOWN.fullmatch(n) else "<unprintable>" for n in names[:MAX_SHOWN]]
        if len(names) > MAX_SHOWN:
            detail = f"{len(names)} paths" + (f"; {detail}" if detail else "")
        super().__init__(code, shown, detail=detail)


#: Joins the refusals in one :class:`SourceStateRefusals` message.
REFUSAL_SEPARATOR = " | "


class SourceStateRefusals(SourceStateError):
    """Every refusal one check found, in check order (TASK-1639).

    A bind used to stop at the first guard, so a cutover window paid a full
    commit cycle per refusal. ``code``/``names`` stay the first refusal's, so
    callers keyed on a code see what they always saw; the text lists all."""

    def __init__(self, refusals):
        self.refusals = list(refusals)
        first = self.refusals[0]
        self.code, self.names = first.code, first.names
        ValueError.__init__(self, f"{len(self.refusals)} refusals: "
                            + REFUSAL_SEPARATOR.join(str(r) for r in self.refusals))


def raise_refusals(refusals) -> None:
    """Raise nothing, the one refusal, or all of them together."""
    flat = [r for item in refusals for r in getattr(item, "refusals", [item])]
    if len(flat) == 1:
        raise flat[0]
    if flat:
        raise SourceStateRefusals(flat)


def _clean_path(value) -> bool:
    return (isinstance(value, str) and bool(SAFE_PATH.fullmatch(value)) and value != "/"
            and posixpath.normpath(value) == value and ".." not in value.split("/"))


def _within(path: str, root: str) -> bool:
    """``path`` is ``root`` or below it."""
    return path == root or path.startswith(root.rstrip("/") + "/")


def valid_branch(branch) -> bool:
    return (isinstance(branch, str) and bool(_BRANCH.fullmatch(branch)) and ".." not in branch
            and "//" not in branch and not branch.endswith(("/", ".", ".lock"))
            and not any(part.startswith(".") for part in branch.split("/")))


HOME_PREFIX = "${HOME}/"
# Stands in for an undeclared HOME so a seed still validates; a mount it names
# matches no real destination, so the plan refuses it as unclassified.
_UNSET_HOME = "/nonexistent-home"


def resolved_data_mounts(spec: dict) -> list:
    """TASK-2469: ``data_mounts`` with a leading ``${HOME}/`` replaced by the
    row's declared ``compose_config.interpolation_env.HOME``, the same value
    Compose interpolates (for an identical-path ``${HOME}/dev`` mount)."""
    value = spec["data_mounts"]
    if not isinstance(value, list):
        return value
    config = spec.get("compose_config")
    env = config.get("interpolation_env") if isinstance(config, dict) else None
    home = env.get("HOME") if isinstance(env, dict) else None
    home = home if _clean_path(home) else _UNSET_HOME
    return [home + "/" + p[len(HOME_PREFIX):] if isinstance(p, str) and p.startswith(HOME_PREFIX) else p
            for p in value]


def validate_source_spec(spec: dict) -> None:
    """The source fields of an app spec; raises ValueError."""
    validate_compose_source_spec(spec)
    lists = {}
    for key in ("source_mounts", "data_mounts"):
        value = resolved_data_mounts(spec) if key == "data_mounts" else spec[key]
        if (not isinstance(value, list) or len(value) > MAX_MOUNTS or len(set(value)) != len(value)
                or not all(_clean_path(p) for p in value)):
            raise ValueError(f"{key} must be distinct absolute normalised container paths")
        lists[key] = value
    sources, data = lists["source_mounts"], lists["data_mounts"]
    if not sources:
        raise ValueError("source_mounts must name at least one destination")
    for path in sources:
        if any(other != path and _within(path, other) for other in sources):
            raise ValueError("a source mount may not sit inside another source mount")
        if any(_within(path, d) or _within(d, path) for d in data):
            raise ValueError("source and data mounts must be disjoint, neither inside the other")
    names = spec["env_names"]
    if (not isinstance(names, list) or len(names) > MAX_ENV_NAMES or len(set(map(str, names))) != len(names)
            or not all(isinstance(n, str) and ENV_NAME.fullmatch(n) for n in names)):
        raise ValueError(f"env_names must be at most {MAX_ENV_NAMES} distinct variable names ([A-Z][A-Z0-9_]*)")
    reserved = sorted(n for n in names if reserved_env_name(n))
    if reserved:
        raise ValueError("env_names may not name a runtime or product variable: "
                         + ", ".join(reserved[:MAX_SHOWN]) + (f" (+{len(reserved) - MAX_SHOWN})"
                                                             if len(reserved) > MAX_SHOWN else ""))


def _mount_destinations(container: dict, image: dict, desired: dict) -> set:
    """Every destination the RECREATED container has, plus the current one's.

    The recreated container takes the desired Compose mounts and tmpfs mounts
    and the image's own ``VOLUME`` declarations. The current container's
    mounts are included so a stray mount fails before the swap."""
    host = container.get("HostConfig") or {}
    destinations = set(desired["mounts"]) | set(desired.get("tmpfs") or {})
    destinations |= {m.get("Target") for m in host.get("Mounts") or []}
    destinations |= {raw.split(":")[1] for raw in host.get("Binds") or [] if raw.count(":") >= 1}
    destinations |= {m.get("Destination") for m in container.get("Mounts") or []}
    destinations |= set(host.get("Tmpfs") or {})
    destinations |= set((image.get("Config") or {}).get("Volumes") or {})
    return {d if isinstance(d, str) else "" for d in destinations}


def source_plan(spec: dict, source: dict, container: dict, image: dict, desired: dict) -> dict:
    """``{"paths": [repo-relative source paths], "compose_files": [names], "bytecode_ok": bool}``.

    Raises :class:`SourceStateError` for a mount or environment the source
    check cannot vouch for, listing every such refusal at once (TASK-1639).
    The sealed source check never runs on a refused plan. Values are never
    reported, only names."""
    found = []
    sources, data = spec["source_mounts"], resolved_data_mounts(spec)
    destinations = _mount_destinations(container, image, desired)
    shadowed = [d for d in destinations if d not in sources
                and any(_within(posixpath.normpath(d or "/"), s) for s in sources)]
    if shadowed:
        found.append(SourceStateError("source_mount_shadowed", shadowed))
    unclassified = [d for d in destinations if d not in sources and d not in data and d not in shadowed]
    if unclassified:
        found.append(SourceStateError("source_mount_unclassified", unclassified))
    missing = [s for s in sources if s not in desired["mounts"]]
    if missing:
        found.append(SourceStateError("source_mount_missing", missing))
    project = source["project_dir"]
    paths = []
    for destination in sources:
        if destination in missing:
            continue
        mount = desired["mounts"][destination]
        host = mount.get("source")
        if (mount.get("type") != "bind" or not _clean_path(host) or host == project
                or not _within(host, project)):
            found.append(SourceStateError("source_mount_invalid", [destination],
                                          detail="not a bind inside the project"))
            continue
        rel = posixpath.relpath(host, project)
        if ".git" in rel.split("/"):
            found.append(SourceStateError("source_mount_invalid", [destination], detail="inside the git directory"))
            continue
        paths.append(rel)
    env = {**dict(e.partition("=")[::2] for e in (image.get("Config") or {}).get("Env") or []),
           **desired["env"]}
    # destination -> is a read-only data mount after the recreate
    mounts = {d: d in data and (desired["mounts"].get(d) or {}).get("read_only") is True
              for d in destinations if d}
    # A tmpfs the recreated container declares (not also a bind, volume or
    # image VOLUME there) starts empty (TASK-2406).
    image_volumes = set((image.get("Config") or {}).get("Volumes") or {})
    fresh = {d for d in desired.get("tmpfs") or {} if d not in desired["mounts"] and d not in image_volumes}
    opaque, prefix_ok = _env_refusals(env, mounts, set(spec["env_names"]), found, fresh)
    # TASK-2406: a declared deployment overlay is outside the repository, so
    # git cannot vouch for it. Only the in-project files are git-checked; the
    # overlay's effect is bound by the approval's rendered/desired hashes.
    overlay = set(overlay_paths((spec.get("compose_config") or {}))[0])
    outside = [f for f in source["compose_files"] if f not in overlay and not _within(f, project)]
    if outside:
        found.append(SourceStateError("source_compose_outside", outside,
                                      detail="not in the project and not the declared overlay"))
    compose_files = [posixpath.relpath(f, project) for f in source["compose_files"]
                     if f not in overlay and _within(f, project)]
    plan = {"paths": sorted(paths), "compose_files": compose_files,
            "bytecode_ok": env.get(PYCACHE_PREFIX) is not None and prefix_ok,
            "classification": {"source_mounts": sorted(sources),
                               "data_mounts": sorted(d for d in mounts if d in data),
                               "opaque_env": opaque}}
    raise_refusals(found)
    return plan


def _env_refusals(env: dict, mounts: dict, opaque_names: set, found: list,
                  fresh_tmpfs=frozenset()) -> tuple[list, bool]:
    """``(the opaque names present, sorted; whether the bytecode prefix is
    safe)``. Appends a refusal to ``found`` for each class of unclassified or
    unsafe name (see :data:`PRODUCT_ENV`). Names are reported, never values.
    ``fresh_tmpfs`` names the tmpfs destinations the recreated container gets
    new (see :func:`_in_fresh_tmpfs`)."""
    unsafe = sorted(name for name, value in env.items()
                    if not (ENV_NAME.fullmatch(name) or name in LOWERCASE_PRODUCT_ENV)
                    or not isinstance(value, str) or value.lstrip().startswith(_FUNCTION_VALUE))
    if unsafe:
        found.append(SourceStateError("source_env_unsafe", unsafe, detail="not a plain variable"))
    # Python reads bytecode at the prefix INSTEAD of __pycache__, so a prefix
    # on (or holding) a mount loads a forged .pyc even when no __pycache__
    # exists under source (TASK-1474 r1 B1): a set prefix must be safe. Unset,
    # Python uses __pycache__ next to the source, which the checker refuses.
    prefix = env.get(PYCACHE_PREFIX)
    prefix_ok = PYCACHE_PREFIX not in unsafe and (
        prefix is None or _outside(prefix, mounts) or _in_fresh_tmpfs(prefix, mounts, fresh_tmpfs))
    if not prefix_ok and PYCACHE_PREFIX not in unsafe:
        found.append(SourceStateError("source_bytecode_unsafe", [PYCACHE_PREFIX],
                                      detail="not an absolute path outside every mount or in a fresh tmpfs"))
    # A validator only ever sees a plain string value: unsafe names are refused
    # above. The bytecode prefix was judged just above (its table rule alone
    # would refuse a fresh tmpfs).
    bad = sorted(name for name, value in env.items()
                 if name in PRODUCT_ENV and name not in unsafe and name != PYCACHE_PREFIX
                 and not PRODUCT_ENV[name](value, mounts))
    if bad:
        found.append(SourceStateError("source_env_unsafe", bad, detail="value not allowed for this runtime variable"))
    unclassified = sorted(name for name in env if name not in PRODUCT_ENV and name not in opaque_names)
    if unclassified:
        found.append(SourceStateError("source_env_unclassified", unclassified,
                                      detail="list app-data names in the operation's env_names"))
    return sorted(name for name in env if name in opaque_names), prefix_ok


def _records(out: bytes) -> list[str]:
    try:
        text = out.decode("utf-8")
    except UnicodeDecodeError:
        raise SourceStateError("source_unverifiable", detail="git output is not UTF-8") from None
    return [r for r in text.split("\0") if r]


def _status_names(records: list[str]) -> list[str]:
    """Paths of ``status --porcelain=v2 -z`` records (types 1, 2, u)."""
    names, skip = [], False
    for record in records:
        if skip:  # a rename's original path
            skip = False
            continue
        kind, fields = record[:1], {"1": 8, "2": 9, "u": 10}.get(record[:1])
        parts = record.split(" ", fields) if fields else []
        names.append(parts[-1] if fields and len(parts) == fields + 1 else "<unparsed>")
        skip = kind == "2"
    return names


class SourceChecker:
    """Runs the git steps in one sealed session. ``api`` is the worker's
    stdlib DockerAPI shape; ``image`` the digest-pinned renderer image (it
    ships git and ``sleep``)."""

    def __init__(self, api, image: str, *, tag: str):
        self.sealed = SealedContainer(api, image, role=SOURCE_ROLE, tag=tag, labels={SOURCE_CHECK_LABEL: "1"})

    def _unverifiable(self, exc: SealedRunError) -> SourceStateError:
        detail = f"sealed git {exc.kind}"
        if exc.kind == "image_missing":
            detail = f"checker image {self.sealed.image} is not on this host; pull it, then retry"
        return SourceStateError("source_unverifiable", detail=detail)

    def check(self, project_dir: str, plan: dict) -> str:
        """The ``HEAD`` commit the source mounts are exactly; raises SourceStateError."""
        try:
            with self.sealed.session(env=list(_GIT_ENV), directory=project_dir) as run:
                return _Steps(run, project_dir, plan).verify()
        except SealedRunError as exc:
            raise self._unverifiable(exc) from None

    def check_revision(self, project_dir: str, plan: dict, revision: str, *, allow_dirty=False) -> dict:
        """Verify only runtime paths against a tested revision, not mutable HEAD.

        Non-runtime changes (for example tests) do not invalidate a restart.
        The existing reconcile check above deliberately remains repository-wide.
        """
        if not isinstance(revision, str) or not SHA.fullmatch(revision):
            raise SourceStateError("source_unverifiable", detail="expected revision must be a full SHA")
        try:
            with self.sealed.session(env=list(_GIT_ENV), directory=project_dir) as run:
                return _Steps(run, project_dir, plan, revision=revision, allow_dirty=allow_dirty).verify()
        except SealedRunError as exc:
            raise self._unverifiable(exc) from None


class _Steps:
    def __init__(self, run, project_dir: str, plan: dict, *, revision=None, allow_dirty=False):
        self.run, self.project, self.plan = run, project_dir, plan
        self.revision = revision
        self.allow_dirty = allow_dirty
        self.base = ["git", "-c", f"safe.directory={project_dir}", "-c", "core.fsmonitor=false",
                     "-c", "core.ignoreStat=false", "-c", "core.untrackedCache=false",
                     "-c", "core.checkStat=default", "-c", "core.trustctime=true",
                     "-c", "core.fileMode=true", "-c", "core.symlinks=true", "--no-optional-locks"]

    def git(self, *args, fresh=False) -> bytes:
        code, out, _err = self.run([*self.base, *args], [_FRESH_INDEX] if fresh else [])
        if code != 0:
            raise SourceStateError("source_unverifiable", detail=f"git {args[0]} exited {code}")
        return out

    def verify(self) -> str | dict:
        paths, compose = self.plan["paths"], self.plan["compose_files"]
        lines = self.git("rev-parse", "--show-toplevel", "HEAD^{commit}").decode("utf-8", "replace").split("\n")
        if len(lines) != 3 or lines[2] != "" or not SHA.fullmatch(lines[1]):
            raise SourceStateError("source_unverifiable", detail="rev-parse output")
        if lines[0] != self.project:
            raise SourceStateError("source_tree_unsupported", detail="project directory is not the repository root")
        observed_head = lines[1]
        head = self.revision or observed_head
        if self.revision and self.git("rev-parse", f"{head}^{{commit}}").decode().strip() != head:
            raise SourceStateError("source_unverifiable", detail="expected revision is not a commit")
        # A compose-only plan (TASK-1831: a tagged image has no source mounts)
        # names no paths; git reads an empty pathspec as the whole repository,
        # so the per-path steps scope to the Compose files instead.
        scoped = paths or compose
        found = []  # TASK-1639: every policy refusal, raised together below
        flagged = [r[2:] for r in _records(self.git("ls-files", "-z", "-v", "--", *scoped)) if not r.startswith("H ")]
        if flagged:
            found.append(SourceStateError("source_index_flags", flagged))
        self.git("read-tree", head, fresh=True)
        dirty = (_records(self.git("diff", "--no-ext-diff", "--no-textconv", "--name-only", "-z",
                                  head, "--", *scoped, fresh=True))
                 if self.revision else
                 _records(self.git("status", "--porcelain=v2", "-z", "--untracked-files=no", fresh=True)))
        if dirty and not self.allow_dirty:
            found.append(SourceStateError("source_dirty", dirty if self.revision else _status_names(dirty)))
        others = [] if not paths else _records(self.git(
            "ls-files", "-z", "--others",
            *([] if self.allow_dirty else ["--directory", "--no-empty-directory"]),
            "--", *paths, fresh=True))
        cache = [p for p in others if PYCACHE_DIR in p.split("/")]
        # --directory collapses a retired package to e.g. src/oldpkg/, hiding
        # whether it holds only ignored __pycache__ files or real stray source.
        collapsed = [p for p in others if p.endswith("/") and p not in cache]
        for i in range(0, len(collapsed), HASH_CHUNK):
            chunk = collapsed[i:i + HASH_CHUNK]
            expanded = _records(self.git("ls-files", "-z", "--others", "--", *chunk, fresh=True))
            for directory in chunk:
                members = [p for p in expanded if p.startswith(directory)]
                if members and all(PYCACHE_DIR in p.split("/") for p in members):
                    cache.append(directory)
        stray = [p for p in others if p not in cache]
        if stray and not self.allow_dirty:
            found.append(SourceStateError("source_untracked", stray))
        if cache and not self.plan["bytecode_ok"]:
            # Python would load a forged .pyc whose header matches its source.
            found.append(SourceStateError("source_bytecode_unsafe", cache, detail=f"{PYCACHE_PREFIX} not outside every mount"))
        blobs = self._tree(head, paths) if paths else {}
        tracked = self._tree(head, compose, recursive=False) if compose else {}
        bad_compose = [c for c in compose if c not in tracked or tracked[c][0] != "100644"]
        if bad_compose:
            found.append(SourceStateError("source_compose_untracked", bad_compose))
        empty = [p for p in paths if not any(_within(f, p) for f in blobs)]
        if empty:
            found.append(SourceStateError("source_mount_invalid", empty, detail="no tracked files"))
        odd = [f for f, (mode, _sha) in blobs.items() if mode not in _REGULAR]
        if odd:
            found.append(SourceStateError("source_unsupported_entry", odd))
        raise_refusals(found)
        expected = {**blobs, **tracked}
        if self.allow_dirty:
            return self._capture(head, observed_head, expected, stray, scoped)
        changed = []
        names = sorted(expected)
        for i in range(0, len(names), HASH_CHUNK):
            chunk = names[i:i + HASH_CHUNK]
            hashes = self.git("hash-object", "--no-filters", "--", *chunk).decode("ascii", "replace").split("\n")
            if len(hashes) != len(chunk) + 1 or hashes[-1] != "" or not all(SHA.fullmatch(h) for h in hashes[:-1]):
                raise SourceStateError("source_unverifiable", detail="hash-object output")
            changed += [name for name, digest in zip(chunk, hashes) if digest != expected[name][1]]
        if changed:
            raise SourceStateError("source_dirty", changed, detail="raw bytes differ from HEAD")
        if self.revision:
            identity = json.dumps(sorted(expected.items()), separators=(",", ":")).encode()
            return {"expected_runtime_sha": head, "observed_head": observed_head,
                    "runtime_tree_hash": hashlib.sha256(identity).hexdigest()}
        return head

    def _capture(self, head, observed_head, expected, stray, scoped):
        """Bind actual regular-file hashes/modes, never their contents.

        Only the dirty/untracked policy is waived. Index flags, mount structure,
        bytecode and unsupported entries still fail above or here.
        """
        deleted = set(_records(self.git(
            "diff", "--no-ext-diff", "--no-textconv", "--diff-filter=D",
            "--name-only", "-z", head, "--", *scoped, fresh=True)))
        names = sorted((set(expected) | set(stray)) - deleted)
        if len(set(expected) | set(stray)) > MAX_CAPTURE_FILES:
            raise SourceStateError("source_capture_limit", detail=f"more than {MAX_CAPTURE_FILES} files")
        manifest, size = {}, 0
        for i in range(0, len(names), HASH_CHUNK):
            chunk = names[i:i + HASH_CHUNK]
            code, out, _err = self.run(["stat", "-c", "%f %s", "--", *chunk], [])
            rows = out.decode("ascii", "replace").splitlines()
            if code or len(rows) != len(chunk):
                raise SourceStateError("source_unverifiable", detail="runtime file metadata unavailable")
            modes = []
            for path, row in zip(chunk, rows):
                try:
                    mode, length = row.split()
                    mode, length = int(mode, 16), int(length)
                except ValueError:
                    raise SourceStateError("source_unverifiable", detail="runtime file metadata invalid") from None
                if not stat.S_ISREG(mode) or length < 0:
                    raise SourceStateError("source_unsupported_entry", [path])
                modes.append("100755" if mode & stat.S_IXUSR else "100644")
                size += length
            if size > MAX_CAPTURE_BYTES:
                raise SourceStateError("source_capture_limit", detail=f"more than {MAX_CAPTURE_BYTES} runtime bytes")
            hashes = self.git("hash-object", "--no-filters", "--", *chunk).decode("ascii", "replace").splitlines()
            if len(hashes) != len(chunk) or not all(SHA.fullmatch(value) for value in hashes):
                raise SourceStateError("source_unverifiable", detail="runtime file hashes invalid")
            manifest.update({path: [mode, digest] for path, mode, digest in zip(chunk, modes, hashes)})
        changed = sorted(path for path in set(expected) | set(manifest)
                         if list(expected.get(path, ())) != manifest.get(path))
        identity = json.dumps(sorted(manifest.items()), separators=(",", ":")).encode()
        return {
            "expected_runtime_sha": head, "observed_head": observed_head,
            "runtime_tree_hash": hashlib.sha256(identity).hexdigest(),
            "runtime_manifest": manifest, "dirty_paths": changed,
        }

    def _tree(self, head: str, paths: list, *, recursive: bool = True) -> dict:
        """``{path: (mode, blob sha)}`` of HEAD under ``paths``."""
        args = ["ls-tree", "-z", "--full-tree", *(["-r"] if recursive else []), head, "--", *paths]
        entries = {}
        for record in _records(self.git(*args)):
            meta, tab, path = record.partition("\t")
            parts = meta.split(" ")
            if not tab or len(parts) != 3 or not SHA.fullmatch(parts[2]):
                raise SourceStateError("source_unverifiable", detail="ls-tree output")
            entries[path] = (parts[0], parts[2])
        return entries


def validate_compose_source_spec(spec: dict) -> None:
    """The published-source fields alone (TASK-1831): a kind with no source
    mounts still renders its Compose files from the checkout."""
    if not REPOSITORY.fullmatch(str(spec["source_repository"])):
        raise ValueError("source_repository must be owner/repo")
    if not valid_branch(spec["source_branch"]):
        raise ValueError("source_branch is not a plain branch name")


def compose_source_plan(source: dict) -> dict:
    """The :class:`SourceChecker` plan that binds only the Compose files."""
    project = source["project_dir"]
    return {"paths": [], "compose_files": [posixpath.relpath(f, project) for f in source["compose_files"]],
            "bytecode_ok": True}


def source_commit(spec: dict, head: str) -> dict:
    return {"repository": spec["source_repository"], "branch": spec["source_branch"], "head": head}


def valid_source_commit(spec: dict, value) -> bool:
    return (isinstance(value, dict) and set(value) == {"repository", "branch", "head"}
            and value["repository"] == spec["source_repository"] and value["branch"] == spec["source_branch"]
            and isinstance(value["head"], str) and bool(SHA.fullmatch(value["head"])))


def valid_classification(spec: dict, value) -> bool:
    """Shape of a binding's ``classification`` against its spec."""
    return (isinstance(value, dict) and set(value) == {"source_mounts", "data_mounts", "opaque_env"}
            and value["source_mounts"] == sorted(spec["source_mounts"])
            and isinstance(value["data_mounts"], list) and value["data_mounts"] == sorted(set(value["data_mounts"]))
            and set(value["data_mounts"]) <= set(resolved_data_mounts(spec))
            and isinstance(value["opaque_env"], list) and value["opaque_env"] == sorted(set(value["opaque_env"]))
            and set(value["opaque_env"]) <= set(spec["env_names"]))


__all__ = ["ENV_NAME", "PRODUCT_ENV", "PYCACHE_PREFIX", "RESERVED_ENV", "RESERVED_PREFIXES", "SOURCE_CHECK_LABEL",
           "SOURCE_FIELDS", "SourceChecker", "SourceStateError", "compose_source_plan", "reserved_env_name",
           "source_commit", "source_plan", "valid_classification", "valid_source_commit", "validate_compose_source_spec",
           "validate_source_spec"]
