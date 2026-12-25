"""A registry prompt whose default text comes from the test instead of a shipped file."""
from __future__ import annotations

from dataclasses import dataclass

from llm_bawt.prompts.definitions import PromptDefinition


@dataclass(frozen=True)
class FixturePrompt(PromptDefinition):
    #: The default text, or an exception reading it raises.
    body: str | Exception = ""

    def default_body(self) -> str:
        if isinstance(self.body, Exception):
            raise self.body
        return self.body
