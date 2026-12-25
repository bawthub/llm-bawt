"""The Claude bridge's own objects, for tests that drive one part of the bridge."""

from claude_code_bridge.proxy_runs import ProxyRuns
from claude_code_bridge.tool_approvals import ToolApprovals


def ignore_event(*_args, **_kwargs) -> None:
    """Publish nowhere."""


def proxy_runs(base_url=None, *, publish_event=ignore_event, app_api_url="", sessions=None):
    proxy = ProxyRuns(app_api_url=app_api_url, publish_event=publish_event)
    proxy.base_url = base_url
    proxy.sessions.update(sessions or {})
    return proxy


def tool_approvals(*, publish_event=ignore_event, app_api_url="", cwd="/app"):
    return ToolApprovals(
        backend_name="claude-code", app_api_url=app_api_url, cwd=cwd, publish_event=publish_event)
