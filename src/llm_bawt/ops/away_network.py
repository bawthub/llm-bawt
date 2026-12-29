"""The Tailscale container ``bh away`` starts, as it really is (TASK-4777).

Settings › Phone app shows a bot-led setup of remote access. What it says comes
from here, not from what the bot reports: this reads the container and asks its
own ``tailscale`` for the sign-in, the address it offers and the approval. It
changes nothing; ``bh away`` (BawtHub's ``deploy/away.sh``) does that.
"""
from __future__ import annotations

import json
from typing import Any

#: Set by ``bh away`` to the Compose project of the install it belongs to.
LABEL = "com.bawthub.away-network"


def _system(info: dict[str, Any]) -> str:
    """The computer Docker runs on. Only on ``linux`` do containers reach the
    home network; on ``mac`` and ``windows`` Tailscale goes on the computer itself."""
    kernel = str(info.get("KernelVersion") or "").lower()
    if "microsoft" in kernel:
        return "windows"
    return "mac" if "linuxkit" in kernel or "Docker Desktop" in str(info.get("OperatingSystem")) else "linux"


def _tailscale(container, *args: str) -> dict[str, Any]:
    result = container.exec_run(["timeout", "5", "tailscale", *args], stdout=True, stderr=False)
    try:
        value = json.loads(result.output or b"")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _routes(value) -> list[str]:
    return [route for route in value or [] if isinstance(route, str)]


def read(client, project: str | None) -> dict[str, Any]:
    """``state``: ``absent``, ``stopped``, ``starting``, ``sign_in`` or ``running``.

    ``shared`` is what the container offers; ``approved`` is the part of it the
    person allowed. ``sign_in_url`` signs this computer in to whoever opens it,
    so BawtHub hands it only to an admin.
    """
    info = client.info()
    view: dict[str, Any] = {
        "system": _system(info), "computer": str(info.get("Name") or ""), "state": "absent", "sign_in_url": None,
        "device": None, "shared": [], "approved": [], "key_expires_at": None,
    }
    found = client.containers.list(all=True, filters={"label": f"{LABEL}={project}"}) if project else []
    if not found:
        return view
    if found[0].status != "running":
        return {**view, "state": "stopped"}
    status, prefs = _tailscale(found[0], "status", "--json"), _tailscale(found[0], "debug", "prefs")
    own = status.get("Self") or {}
    backend = status.get("BackendState")
    shared = _routes(prefs.get("AdvertiseRoutes"))
    # Tailscale routes an offered address to this device once it is approved.
    allowed = set(_routes(own.get("AllowedIPs")))
    return {
        **view,
        "state": "running" if backend == "Running" else "sign_in" if backend == "NeedsLogin" else "starting",
        "sign_in_url": status.get("AuthURL") or None,
        "device": own.get("HostName") if backend == "Running" else None,
        "shared": shared, "approved": [route for route in shared if route in allowed],
        "key_expires_at": own.get("KeyExpiry") or None,
    }


__all__ = ["LABEL", "read"]
