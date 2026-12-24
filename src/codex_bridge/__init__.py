"""Codex bridge — translates codex app-server events to the shared AgentEvent protocol.

Reads chat.send commands from the shared Redis ``agent:commands`` stream,
runs each on its own ``codex app-server`` process,
and publishes AgentEvent-compatible events back to Redis run streams.

The main app sees identical events regardless of which agent bridge handled
the request.
"""
