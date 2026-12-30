"""Play the busy call through Narrator with a real model and print what is said beside what
the bot did. Run it on every change to Narrator, and read it (TASK-4864).

    python scripts/narrator_call.py [model@account]

Without a model it takes the one calls use. Runs where the app's settings and keys are.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from llm_bawt.narrator.replay import replay_call, transcript  # noqa: E402
from llm_bawt.prompts.text import usable_text  # noqa: E402
from llm_bawt.service.calls import narration  # noqa: E402
from llm_bawt.utils.config import Config  # noqa: E402
from tests.support import busy_call  # noqa: E402


def main() -> None:
    config = Config()
    ref = sys.argv[1] if len(sys.argv) > 1 else narration._haiku(config)
    prompt = usable_text(narration.PROMPT_KEY, None, {"bot_name": busy_call.narrator().bot})
    stream = narration.model_stream(narration._client(config, ref), prompt)
    turn = busy_call.turn()
    print(transcript(replay_call(busy_call.messages, turn, stream, busy_call.narrator), turn))


if __name__ == "__main__":
    main()
