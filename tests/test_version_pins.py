"""Versions written down in more than one place agree (TASK-4000).

A security upgrade that moves only ``uv.lock`` leaves the images that pin the
same package by hand on the old version.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


#: vLLM caps fastapi, so the lock's one version stays behind the bridge, which has no vLLM.
HELD_BACK_IN_THE_LOCK = {"fastapi"}


def _name(package: str) -> str:
    return re.sub(r"[-_.]+", "-", package).lower()


LOCKED: dict[str, set[str]] = {}
for _package in tomllib.loads((ROOT / "uv.lock").read_text())["package"]:
    if "version" in _package:
        LOCKED.setdefault(_name(_package["name"]), set()).add(_package["version"])


def test_the_embedding_image_installs_the_locked_versions():
    args = dict(re.findall(r"^ARG (\w+)_VERSION=(\S+)$", (ROOT / "Dockerfile.embed-cpu").read_text(), re.M))
    pins = {_name(arg): version for arg, version in args.items() if arg != "UV"}
    assert set(pins) == {"torch", "transformers", "sentence-transformers"}
    assert {name: {version} for name, version in pins.items()} == {name: LOCKED[name] for name in pins}


def test_the_bridge_image_installs_the_locked_versions():
    pins = re.findall(r"^([\w.-]+)==(\S+)$", (ROOT / "docker/agent-bridge-constraints.txt").read_text(), re.M)
    assert pins
    differ = {_name(name): (version, LOCKED[_name(name)]) for name, version in pins
              if _name(name) in LOCKED and version not in LOCKED[_name(name)]}
    assert set(differ) == HELD_BACK_IN_THE_LOCK, f"bridge pin, locked version: {differ}"


def test_every_build_uses_the_same_uv():
    found = {}
    for path in (*ROOT.glob("Dockerfile*"), *ROOT.glob("docker/Dockerfile*")):
        text = path.read_text()
        assert "astral.sh/uv/install.sh" not in text, f"{path.name} installs whatever uv is newest"
        if pins := re.findall(r"^ARG UV_VERSION=(\S+)$|astral-sh/uv:(\S+)", text, re.M):
            found[path.name] = {arg or tag for arg, tag in pins}
    workflow = (ROOT / ".github/workflows/tests.yml").read_text()
    found["tests.yml"] = set(re.findall(r"setup-uv@\S+\n\s+with:\n\s+version: (\S+)", workflow))
    assert len(found) >= 6 and len({frozenset(v) for v in found.values()}) == 1, found
