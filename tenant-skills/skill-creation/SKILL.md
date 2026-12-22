---
name: skill-creation
description: Create and edit skills for this installation's bots. Covers concise instructions, one authoritative policy source, validation and installing from a Git source.
---

# Creating and updating skills

Keep your own skills in a Git repository of yours, one directory per skill with a `SKILL.md` inside, and use the [git workflow](../git-commits/SKILL.md). Never edit the installed copies: the skills that come with BawtHub are replaced by its updates, and installed sources by theirs.

Keep each skill brief: when it applies, the few constraints that matter, and links to technical references. Trust the model to choose routine implementation details. Prefer replacing outdated guidance to appending another exception. Do not turn an incident into a universal prohibition.

Use valid YAML frontmatter with a matching kebab-case `name` and a specific description under 450 characters. Write BawtHub MCP tools as `<mcp>tool_name` ([meaning](../bawthub-mcp/SKILL.md#tool-names-mcp-is-your-harness-prefix)). Each policy has one authoritative home; other skills link to it. Every executable in a skill's `scripts/` answers `--help`. Never put passwords, tokens or keys in a skill.

To install or update, push the repository, then have the user add or update it in **Bots › Skills › Sources**. Confirm the skill is listed there before relying on it.

Factual corrections and consolidation are routine maintenance. Changes that add mandatory steps or broaden what bots may decide need the user's approval.
