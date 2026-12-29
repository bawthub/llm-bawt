# BawtHub MCP tool contract

## Three levels of detail

1. **Catalog:** purpose, selection distinction, immediate side effects and
   call-critical constraints. Budget: at most 100 o200k_base description tokens
   per tool, including its skill pointer; `tests/test_mcp_catalog.py` holds the total.
2. **Typed input schema:** fields, requiredness, defaults, enum values, constraints.
   Never replace a typed input with an unstructured payload to make it shorter.
3. **On-demand skill:** `bawthub-mcp/SKILL.md` routes to four focused references.
   Workflows, examples, advanced combinations and recovery recipes live there.
   Skill pointers are relative to the installed skills root; harnesses without
   Skill invocation can read the files. Missing skills are reported, not worked
   around with direct API/DB calls.

Each tool remains usable for ordinary calls without reading the whole skill.
Destructive scope, full-replace semantics, approval boundaries, asynchronous
completion and surprising defaults belong in its immediate description.
No examples, deployment history, Args/Returns essays or repeated schema defaults
unless a default is an important hazard. Server implementation docstrings may
retain detailed developer documentation; they are not the model-facing catalog.

## Implementation pattern

- Tool modules still register typed callables on the shared registry.
- `CatalogFastMCP` extends the existing `ApprovalAwareFastMCP`, overriding only
  the public `list_tools` discovery seam. It does not override tool invocation,
  approval evaluation, trusted execution, ownership, return values or validation.
- Everything about one tool is declared at its registration, and there is no
  second list to keep in step:
  `@mcp.tool(name=, access=Access.…, description=, annotations=, published_fields=)`.
  - `description` is what bots read; the server appends the skill reference,
    chosen by name prefix (`REFERENCE_GROUPS` in `catalog.py`; a new tool family
    adds its prefix there).
  - `access` (`tool_access.py`) is required: a tool that doesn't say whose data
    it reaches can't register. See [MCP_BOT_ACCESS.md](MCP_BOT_ACCESS.md).
  - `annotations=ToolAnnotations(readOnlyHint=True)` marks a tool that only reads.
  - `published_fields` lists the fields to advertise when a tool has many rare
    ones. Hidden fields are still accepted.
- The copied input schema removes generated `title` annotations only at schema
  nodes. A property NAMED title, enum/default/const/examples data, descriptions,
  required fields, nullable types, constraints, `$defs` and `$ref` are preserved.
  Validation still uses FastMCP's original schema/callable.
- Every tool needs a readable chat card (TASK-3551): add a renderer in BawtHub
  `frontend/src/app/chat/toolResults/registry.tsx` (plus a golden case in
  `tests/test_tool_result_golden.py`), or a reasoned `genericFields` entry in
  `mcpCatalogCoverage.test.tsx`, and add the name to `mcpCatalogNames.json`.
- Output schemas, annotations, metadata, names and order are unchanged.

Names and input fields are compatibility contracts. Do not rename/remove a tool
or merge calls until callers, saved approvals, policy selectors, prompt-registry
instructions, skills, and provider adapters have an explicit migration path.
Preserving old dispatch aliases while changing discovery is a possible later
migration, not authorization to silently hide existing tools now.

Keep read-only and mutating operations separate when designing new families.
Do not hide a delete operation behind a generic read-like name. A bounded typed
action enum can cover related mutations, but never use an arbitrary API path,
SQL string or unvalidated JSON blob as a universal escape hatch.
`admin_change` takes a path only because it repeats a call BawtHub just refused:
it is confined to the routes in `service/bot_admin_access.RULES`, checks the body
there, and waits for the person's Approve. Don't use it as a pattern for new tools.

## Measurement and budgets

From the llm-bawt repository:

```sh
.venv/bin/python scripts/mcp_catalog_report.py --snapshot /tmp/mcp-local.json
.venv/bin/python scripts/mcp_catalog_report.py --url http://app:8001/mcp
.venv/bin/python scripts/mcp_catalog_report.py --baseline /tmp/mcp-before.json
.venv/bin/python -m pytest tests/test_mcp_catalog.py -q
```

The report counts compact UTF-8 JSON of namespaced name/description/input_schema
with o200k_base. This is a repeatable full-load footprint, NOT a provider usage
invoice. Results, skill contents, system instructions and provider framing are
excluded. A skill costs context only after loading it. A names-only discovery
index and a fully loaded tool catalog have different costs.

The current caps are the constants in `tests/test_mcp_catalog.py`. They leave some
headroom, so an ordinary new tool or field needs no change. Raising one is a deliberate
choice, explained in the commit; never delete a warning to fit.

## Ops results while a job holds the caller

The `ops_run` and `ops_job_status` results also carry `caller_instruction`:
`null`, or, while a quiescing job holds the calling bot's own scope,
`{action: "end_turn", held_bot, result_delivery, message}`. The caller's
running turn is in the hold roster, so polling in the same turn would keep the
job held until `quiesce_timeout`. `result_delivery` says truthfully how the
caller learns the outcome:

- `new_turn`: the terminal receipt arrives as a new turn. An approved job's
  continuation delivers it, and a direct job pushes it through its receipt
  callback (`docs/OPERATIONS_RUNNER.md` § Quiesce receipt callback).
- `none`: a direct job holds the caller, but the caller's turn
  had no session to bind a callback to. Nothing is pushed; the message tells it
  to call `ops_job_status` with the job id in a later turn.

`message` is prompt-registry text resolved for the caller's bot
(`ops.quiesce_end_turn.new_turn`, `ops.quiesce_end_turn.no_receipt`).

## Bounded task read results

Task read defaults are bounded summaries, not raw records or all step outputs.
`tasks_get` and `tasks_get_context` share the same explicit `path`, character
`offset`, `max_chars`, review `cursor` and selected-value `version` contract.
The default/max serialized payload budget is 8,000 ASCII-JSON characters (also
an upper bound on UTF-8 bytes); the minimum requested budget is 2,000. Budget the
whole envelope including JSON escaping, paths and continuation descriptors.
FastMCP's duplicated text/structured transport is covered separately below
24,000 bytes in regression fixtures. Oversized single-line description, step,
review and output fields are paged losslessly, not discarded at row boundaries.

`next={tool, arguments}` continues the selected value, with `next_offset` and a
revision guard. `/reviews` additionally carries `next_page` for the existing
backend review cursor: finish current chunks before advancing the backend page.
Current owner/blocker/next-action excerpts remain in summaries; omitted history
and incomplete fields are labeled and carry exact detail paths. `/task` can
reconstruct the original raw record, preserving unknown fields. Changing source
content refuses a continuation rather than silently joining different versions.
See [MCP_SERVER.md](MCP_SERVER.md#notes-on-task-tools) for the result shapes and
[TOOL_CALL_LOOKUP.md](TOOL_CALL_LOOKUP.md) for reading past tool calls.

## Provider loading caveat

`claude_code_bridge/proxy/translate.py::_tools_to_responses` forwards supplied
custom schemas to OpenAI Responses; it does not implement deferred tool loading.
`translate_cc.py` likewise converts supplied custom tools. Passthrough adapters
may support deferral (Anthropic) or inline schemas for unsupported backends.
The SDK may choose a subset before translation. Therefore inspecting catalog
size or a defer_loading flag alone cannot establish a turn's billed input.
Verify actual request-level metadata before claiming provider-side savings.

## Optional catalog entries

`inspect_bawthub_tasks` is registered only in the opt-in sign-in stack and has its own
budget and tests. Discovery alone grants nothing: each call checks again for a recent
owner-authorized turn and a current grant.

### Registered SSH hosts

`host_access_list` is discoverable by default. A trusted turn from this installation is required;
there are no scope arguments. The tool reads up to 25 entries from Settings →
Host access without probing a host or reading SSH configuration. An empty list
is distinct from an unavailable registry. Checks are historical, entirely
separate from authorization and live reachability. A recorded config install
cannot establish that an alias is usable in the calling runtime, so no alias
is advertised without that proof.

## Activation and review

The MCP server runs inside the app. Source tests and local registration do not
prove live activation. Activate only through an authorized app operation, then
re-run the live report. Skills must be available on the target harness before
calling the skill-linked catalog operational. A resumed SDK may retain previously
loaded tool schemas; verify fresh discovery rather than deleting user sessions.
