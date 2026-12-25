# Verified text recovery

## Why not just append the partial answer?

The 2026-10-13 controlled `gpt-6-astra` probe accepted native reasoning + partial
assistant text, but repeated the WHOLE answer. Concatenating it would duplicate
visible content. A successful HTTP request is not proof of safe continuation.

The implementation therefore requires **exact-prefix validation**, not a hopeful
"continue" prompt, fuzzy matching, or restarting the whole agent turn.

## Contract

- Default adapters still fail upward after visible output. Standard ChatGPT SSE
  explicitly opts in; Lite/WS stays unchanged pending separate verification.
- The translator checkpoints only text and native reasoning actually forwarded
  to the SDK, in order. It never substitutes the upstream completed message,
  which may contain text the user never saw.
- On transient network errors, upstream 5xx or progress stalls, build a fresh
  body from the ORIGINAL translated request + cumulative committed output + a
  transport instruction asking for exact visible-prefix replay then continuation.
  Original tools, settings, prompt-cache key, account and routing headers remain
  unchanged. Do not append prior synthetic recovery instructions recursively.
- Buffer all new events until the candidate's visible text matches the entire
  original prefix exactly. Strip only that identical prefix. Then release the
  candidate's native reasoning and new suffix through the normal translator.
- Prefix mismatch, refusal, early terminal/tool, or buffer overflow fails closed
  as `api_error`. No candidate tool_use can escape before validation.
- **Any tool_use already forwarded forbids retry**, including a tool emitted by
  a successful continuation that later stalls. Cancellation propagates, no retry.
- **Reasoning-only commitment continues (TASK-1095).** When committed native
  reasoning exists but no visible text or tool was forwarded, the checkpoint
  replays that reasoning in order with a developer note marking transport
  recovery before any visible output. No prefix is demanded, so the candidate's
  output (including its first tool call) is forwarded normally. Previously this
  failed up as `api_error` and killed sub-agents mid-thought on a single stall.
- Refusal, unhandled output items, missing checkpoint, permanent errors, auth
  failures and rate limits retain conservative barriers.
- Existing budgets apply: maximum 3 attempts for transient failures, 2 for
  supervised progress stalls. SDK message_start occurs once; block indexes remain
  monotonic. The failed upstream stream is closed before the next request.

## Bounds and caveats

Checkpoint and validation buffers are limited to 1,000,000 characters each;
validation also has a 2,048-event cap. Beyond those bounds recovery fails rather
than retaining unlimited output. This is request-local state, never a second
conversation store. No new config/environment knobs or schema migrations.

Recovery costs another inference request and prompt tokens for the checkpoint and
exact-prefix instruction. It can fail if the model does not reproduce that prefix
or the augmented request no longer fits the context. It does not guarantee that
all provider stalls become recoverable. Existing usage accounting reports the
terminal successful attempt; it is not a full bill for abandoned attempts.

The 90-second productive-idle deadline is unchanged. Stall logs now include the
last event type and bounded counts of nonproductive event types since the last
progress. They do not log payload text, encrypted reasoning or tokens. These
counts distinguish keepalive-only traffic from absence of any received events;
they cannot prove whether the upstream is secretly reasoning.

Tests: `tests/test_proxy_continuation.py`.
`scripts/benchmarks/task1064_continuation_probe.py` cuts a real provider stream
halfway to prove recovery; it costs a real request and touches no bot.
