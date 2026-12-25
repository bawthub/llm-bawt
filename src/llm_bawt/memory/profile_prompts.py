"""Prompts for the profile maintenance and profile summary jobs."""

from ..prompts.text import prompt_text


def get_profile_curation_prompt(live: str, candidates: str) -> str:
    """Get the profile curation prompt with live entries and candidates filled in."""
    return prompt_text("profile.curation", variables={"live": live, "candidates": candidates})


def get_profile_consolidation_prompt(attributes: str) -> str:
    """Get the profile consolidation prompt with attributes filled in."""
    return prompt_text("profile.consolidation", variables={"attributes": attributes})
