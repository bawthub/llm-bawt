"""Per-process memory limit for the shell commands bots run (TASK-3901).

The limit is applied by the command's own shell, never by the bridge: an idle
Claude CLI process already counts about 6.5 GB of reserved data, so a limit
set here and inherited by everything would stop bots' sessions.
"""
from __future__ import annotations

import os
from pathlib import Path

LIMITS_FILE = Path(__file__).with_name("command_limits.sh")


def limit_command_memory() -> None:
    """Have every non-interactive bash started below this process read the limit."""
    os.environ.setdefault("BASH_ENV", str(LIMITS_FILE))
