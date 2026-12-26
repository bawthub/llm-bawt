"""The prompt for a profile summary."""

from ..prompts.text import prompt_text


def get_profile_consolidation_prompt(attributes: str) -> str:
    """Get the profile consolidation prompt with attributes filled in."""
    return prompt_text("profile.consolidation", variables={"attributes": attributes})
