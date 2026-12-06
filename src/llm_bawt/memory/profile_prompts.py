"""Prompts for the profile maintenance and profile summary jobs."""

from ..prompt_registry import get_prompt_resolver


# Profile consolidation prompt for maintenance job
# Based on best practices from Mem0, LangGraph, and OpenAI:
# - Use natural language prose, not key-value pairs
# - Write concise summaries that can be injected directly into system prompts
# - Focus on information that helps personalize responses
PROFILE_CONSOLIDATION_PROMPT = '''You are consolidating user profile information for an AI assistant's context window.

## Current raw profile data:
{attributes}

## Task:
Write a concise "About the User" section that an AI assistant can use to personalize responses.

## Output Format:
Return a JSON object with these EXACT keys:
```json
{{
  "name": "The user's name if known, otherwise null",
  "identity": "Brief: location, occupation, key facts about who they are",
  "preferences": "How they like to communicate, what they value, dislikes",
  "interests": "Hobbies, topics they enjoy",
  "context": "Current projects, situation, time-sensitive info"
}}
```

## CRITICAL RULES:
1. **ALWAYS extract the user's name** into the "name" field if it appears ANYWHERE in the data
2. The "name" field should be JUST the name (e.g., "Alex"), not a sentence
3. Use the user's name or "he"/"she" based on available context — NEVER use "they/them" as a default
4. Be concise - 1-3 sentences per field max
5. Merge duplicates, resolve contradictions (prefer recent/specific info)
6. Omit fields with no data (use null or empty string)
7. Do NOT lose any names, locations, or key identifying info

## Example:
```json
{{
  "name": "Alex",
  "identity": "Software developer in Riverton. Lives with a dog.",
  "preferences": "Prefers concise answers and enjoys warm weather.",
  "interests": "Enjoys gardening and board games.",
  "context": "Currently planning a community garden."
}}
```'''


PROFILE_CURATION_PROMPT = '''You maintain the profile an AI assistant keeps about a user. The live profile is shown to the assistant every turn, so every entry must be a stable, true, useful fact about the user stated in their own conversations.

## Live profile entries:
{live}

## New candidate facts (extracted from conversations, not yet trusted):
{candidates}

## Task:
Decide what each candidate changes. Return ONLY a JSON object:
```json
{{"ops": [
  {{"op": "add", "candidate_id": 12, "category": "preference", "key": "short_snake_key", "value": "Concise fact.", "reason": "why"}},
  {{"op": "update", "id": 3, "candidate_ids": [13], "value": "Corrected or merged fact.", "reason": "why"}},
  {{"op": "retire", "id": 14, "reason": "why"}},
  {{"op": "retire", "id": 4, "candidate_ids": [15], "reason": "superseded because ..."}}
]}}
```

## Rules:
1. add promotes a candidate to the live profile. Use a category from: preference, fact, interest, context, communication.
2. update rewrites a live entry; cite the candidate(s) that justify it. Those candidates are merged and retired.
3. retire a candidate that is a duplicate, trivial, a one-off, about someone else, speculative, or not clearly stated by the user.
4. Retire a live entry only when a cited candidate shows it is false or outdated.
5. Never invent details. Do not add ages, counts, statistics or dates unless the candidate states them as a lasting fact.
6. Every op needs a reason. Use each id at most once. Every candidate should appear in exactly one op.'''


def get_profile_curation_prompt(live: str, candidates: str) -> str:
    """Get the profile curation prompt with live entries and candidates filled in."""
    return get_prompt_resolver().render(
        key="profile.curation",
        variables={"live": live, "candidates": candidates},
    )


def get_profile_consolidation_prompt(attributes: str) -> str:
    """Get the profile consolidation prompt with attributes filled in."""
    return get_prompt_resolver().render(
        key="profile.consolidation",
        variables={"attributes": attributes},
    )
