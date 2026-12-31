"""Build a bridge command from a bot config, with neutral per-turn values."""
from llm_bawt.agent_backends.bridge_command import bridge_command


def command_for(config: dict, **overrides) -> dict:
    turn = {
        "backend": "claude-code", "prompt": "hello", "session_key": "s", "request_id": "r",
        "attachments": None, "trigger_message_id": None,
        "room_freeze": None, "computer_access": None, "workspace_bot": None, "seed_framing": None, "remote_mcp": [], "private_session": None,
        "on_house_fallback": None, **overrides,
    }
    return bridge_command(config, **turn)
