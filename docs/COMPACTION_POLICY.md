# Explicit compaction summary policy

## Contract

The Claude bridge adds default guidance only to a bare `/compact`, including a
whitespace-only suffix. The target is **about 2,000 tokens**, not a hard output
cap. Preserve active goals, exact identifiers/paths, authorization constraints,
unfinished work, verification state/gaps, and durable receipt pointers. Nothing
chops or rewrites generated/persisted summaries.

Any non-whitespace instruction after `/compact` disables this default entirely.
The bridge forwards the complete original command unchanged, including multiline
and Unicode instructions and explicit requests for very long summaries. Ordinary
messages mentioning the command and similarly named commands are unchanged.
Existing provider/CLI physical limits remain in effect; no new environment,
system-prompt guidance, output-token cap, or threshold setting was added.

Registry seed/reset body (one line; editable in **Tools → Prompts** under
**Agent Compaction Summary Guidance**, key `agents.compaction_summary`):

> Write a concise continuity summary targeting about 2,000 tokens. Preserve active goals, exact identifiers and paths, authorization constraints, unfinished work and next steps, verification results and remaining gaps, and pointers to durable task receipts. Prefer current state over chronological retelling; omit repeated discussion and superseded details. Keep essential continuity even if it needs extra space.

`send_preflight.prepare_parsed_send` checks for a bare command after `/new` preprocessing,
fetches the current global prompt through the app registry, and then constructs
the SDK prompt. It never caches it across compactions; edits take effect in the
same resumed conversation without session restart. `ChatSendCommand.message`
remains the original input; attribution/history are not rewritten. The bridge
contains only the registry key, NOT a hardcoded fallback copy of this text.

## Entry points

- **Explicit chat command:** shared bridge preflight applies the policy.
- **MCP `agent_context_compact`:** existing tool emits an idle durable `/compact`
  with `message_kind=CONTEXT_MAINTENANCE` and `metadata.context_action=compact`.
  The HTTP delivery route now preserves that raw command instead of prefixing
  `Message from bot ...`, which previously turned it into ordinary prose. Author
  metadata remains on the durable delivery. This exception requires an idle
  Claude backend and an actual `/compact` command; normal callbacks keep their
  existing attribution wrapper. Tagged caller-directed commands also pass
  unchanged. The MCP tool itself exposes no custom-instructions parameter.
- **Automatic CLI compaction:** the bridge's
  startup bootstrap adds a CLI `PreCompact` **command hook** to its existing
  settings without replacing other hooks. It fetches the same global registry
  prompt on each trigger and prints it only for `trigger=auto|manual` with
  null/empty/whitespace `custom_instructions`; a non-whitespace caller instruction
  yields no stdout or registry lookup. Existing explicit-chat preflight populates
  bare `/compact` first, so the hook sees a nonempty suffix and cannot duplicate
  it. Prompt edits apply on the next auto compact even in resumed SDK sessions,
  without changing the cached system prompt, model or threshold. SDK Python
  callbacks can't replace the instructions, so this uses the hook's output.
- **A `/compact` sent while a turn is running:** it becomes its own turn, and the
  policy applies then. See [COMPACTION_MAINTENANCE.md](COMPACTION_MAINTENANCE.md).

## Editable registry lookup and outage behavior

Both paths GET `LLM_BAWT_API_URL/v1/prompts/agents.compaction_summary` on EACH
eligible compaction, using the app-owned DB-backed registry; the bridge does
not access the database directly or cache this body. Tools → Prompts already
lists `GET /v1/prompts?include_defaults=true`, edits via `PUT /v1/prompts/{key}`
and offers version history/reset. `updated_at` + a SHA-256 body fingerprint,
key and source are logged on selection (never the prompt body or conversation).
Source may be a saved DB override or a registry seed/reset default. A saved
edit needs no restart.

The registry GET uses a 1.5s socket timeout; explicit preflight has a 2s
wall-clock deadline and the CLI hook has its existing 10s command timeout.
If lookup fails, is oversized/invalid, or the app DB is unavailable, it logs
and adds **no** new guidance; the CLI still compacts under its own behavior.
For this key, the app returns 503 instead of pretending the seed is current
when its DB is unavailable. No stale/hardcoded bridge fallback can silently
override an edited prompt. Custom suffixes skip lookup before any network call.

Tests: `tests/test_compact_policy.py`, `test_compact_delivery.py`,
`test_compact_registry.py` and `test_compact_hook.py`. `tests/test_compact_sdk.py`
drives the installed CLI against a fake provider when `RUN_COMPACT_SDK_PROBE=1` and
`COMPACT_PROBE_CLI` are set.
