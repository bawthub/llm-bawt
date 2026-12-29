"""Background (maintenance) call spend into the balance ledger (TASK-1733).

Chat turns are ledgered from their turn logs. Background clients (summaries,
profile maintenance, utility/recall completions) write no
turn log, so without this their spend never reached ``api_balance_ledger`` and a
prepaid balance estimate ignored nearly all xAI cost.

:func:`install_spend_recorder` is the one hook: the background client factory
installs a :class:`BackgroundSpendRecorder` as the client's ``usage_observer``,
and every client hands it each completed response. The recorder normalizes the
provider usage, prices the call (provider-reported cost when present, else the
endpoint's catalog pricing, else the provider's published list price, else
unpriced) and charges it through
``balance.charge_ledger_entry`` with ``source='maintenance'``. Media clients
(pictures, videos) charge through the same recorder: ``MediaClient.record_spend``.

An entry id is derived from the provider's response id, so a replayed response
never charges twice. ``_recount`` sums the whole ledger, so a recount neither
drops nor double-counts maintenance entries.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Callable

from sqlalchemy import text

from ...shared.openrouter_models import list_rates, warm_list_rates
from ...utils.commit_wake import notify_in_transaction
from . import utility_usage
from .balance import SOURCE_MAINTENANCE, _CENT_FRACTION, balance_adapter_for_path, charge_ledger_entry

logger = logging.getLogger(__name__)

#: xAI reports ``cost_in_usd_ticks``: 1 USD = 10^10 ticks.
XAI_TICKS_PER_USD = Decimal(10) ** 10
_PER_MILLION = Decimal(1_000_000)


def _as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            data = dump()
        except Exception:  # noqa: BLE001
            return {}
        return data if isinstance(data, dict) else {}
    return {}


def _int(value: Any) -> int:
    try:
        return max(int(value or 0), 0)
    except (TypeError, ValueError):
        return 0


def _decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return number if number.is_finite() and number >= 0 else None


def normalize_usage(response: Any) -> dict | None:
    """Provider-neutral usage of one completed response, or None if it has none.

    Reads the three protocol shapes the background clients speak: OpenAI chat
    completions, Responses and Anthropic Messages. ``input_tokens`` is the
    uncached input, so the four token counts never overlap.
    """
    raw = _as_dict(getattr(response, "usage", None) if not isinstance(response, dict) else response.get("usage"))
    if not raw:
        return None
    details_in = _as_dict(raw.get("prompt_tokens_details") or raw.get("input_tokens_details"))
    details_out = _as_dict(raw.get("completion_tokens_details") or raw.get("output_tokens_details"))
    if "prompt_tokens" in raw:  # chat completions: cached tokens are inside prompt_tokens
        cache_read = _int(details_in.get("cached_tokens"))
        input_tokens = max(_int(raw.get("prompt_tokens")) - cache_read, 0)
        output_tokens = _int(raw.get("completion_tokens"))
        cache_write = 0
    elif "cache_read_input_tokens" in raw or "cache_creation_input_tokens" in raw:  # Anthropic Messages
        cache_read = _int(raw.get("cache_read_input_tokens"))
        cache_write = _int(raw.get("cache_creation_input_tokens"))
        input_tokens = _int(raw.get("input_tokens"))
        output_tokens = _int(raw.get("output_tokens"))
    elif "input_tokens" in raw or "output_tokens" in raw:  # Responses: cached inside input_tokens
        cache_read = _int(details_in.get("cached_tokens"))
        input_tokens = max(_int(raw.get("input_tokens")) - cache_read, 0)
        output_tokens = _int(raw.get("output_tokens"))
        cache_write = 0
    else:
        input_tokens = None  # unrecognized shape: no token counts, so never catalog-priced
    usage: dict[str, Any] = {}
    if input_tokens is not None:
        usage.update({
            "input_tokens": input_tokens,
            "cache_read_tokens": cache_read,
            "cache_write_tokens": cache_write,
            "output_tokens": output_tokens,
            "reasoning_tokens": _int(details_out.get("reasoning_tokens")),
        })
        # Anthropic bills the part of the write kept for an hour at its own rate.
        hour_long = _int(_as_dict(raw.get("cache_creation")).get("ephemeral_1h_input_tokens"))
        if hour_long:
            usage["cache_write_1h_tokens"] = min(hour_long, cache_write)
        # OpenAI counts cache writes inside the input and bills them at their own rate.
        written = _int(details_in.get("cache_write_tokens"))
        if written:
            usage["cache_write_in_input_tokens"] = min(written, input_tokens)
        # Pictures: billed at their own rates, and still counted in the totals above.
        image_in, image_out = _int(details_in.get("image_tokens")), _int(details_out.get("image_tokens"))
        if image_in:
            usage["image_input_tokens"] = min(image_in, input_tokens)
        if image_out:
            usage["image_output_tokens"] = min(image_out, output_tokens)
    reported = None
    ticks = _decimal(raw.get("cost_in_usd_ticks"))
    if ticks is not None:
        reported = ticks / XAI_TICKS_PER_USD
    else:
        reported = _decimal(raw.get("cost"))  # OpenRouter: USD credits
    if reported is not None:
        usage["reported_cost_usd"] = str(reported.quantize(_CENT_FRACTION))
    return usage


def catalog_cost(usage: dict, pricing: Any) -> Decimal | None:
    """Cost from the endpoint's catalog rates (USD per 1M tokens), or None.

    Every token class the call used must have a rate; a partial rate card is
    not a price. Reasoning tokens are billed inside ``output_tokens``. Picture
    tokens use ``image_input``/``image_output`` when the card has them, else
    they stay at the plain input/output rate. ``tiers`` holds the rates of a
    call whose whole prompt is longer than ``above`` tokens.
    """
    if not isinstance(pricing, dict) or "input_tokens" not in usage:
        return None  # no recognized token counts: unpriced, never $0
    prompt = sum(usage.get(key) or 0 for key in ("input_tokens", "cache_read_tokens", "cache_write_tokens"))
    for tier in sorted(pricing.get("tiers") or (), key=lambda t: t["above"]):
        if prompt > tier["above"]:
            pricing = {**pricing, **tier}
    tokens_by_rate = {"input": usage.get("input_tokens") or 0, "output": usage.get("output_tokens") or 0,
                      "cache_read": usage.get("cache_read_tokens") or 0,
                      "cache_write_1h": usage.get("cache_write_1h_tokens") or 0}
    tokens_by_rate["cache_write"] = (usage.get("cache_write_tokens") or 0) - tokens_by_rate["cache_write_1h"]
    for side in ("input", "output"):
        if f"image_{side}" in pricing:
            image_tokens = usage.get(f"image_{side}_tokens") or 0
            tokens_by_rate[side] -= image_tokens
            tokens_by_rate[f"image_{side}"] = image_tokens
    total = Decimal(0)
    for rate_key, tokens in tokens_by_rate.items():
        if not tokens:
            continue
        rate = _decimal(pricing.get(rate_key))
        if rate is None:
            return None
        total += Decimal(tokens) * rate / _PER_MILLION
    written, write_rate = usage.get("cache_write_in_input_tokens") or 0, _decimal(pricing.get("cache_write"))
    if written and write_rate is not None:  # already charged as input: add only the difference
        total += Decimal(written) * (write_rate - _decimal(pricing["input"])) / _PER_MILLION
    return total.quantize(_CENT_FRACTION)


def rates_for(model_def: dict) -> dict | None:
    """The endpoint's own catalog rates, else the provider's published list price (TASK-4295)."""
    return model_def.get("pricing") or list_rates(
        model_def.get("access_vendor"), model_def.get("auth_mechanism"), model_def.get("upstream_model_id"))


def call_cost(usage: dict, pricing: Any) -> tuple[Decimal | None, str | None]:
    """``(cost, cost_source)``: provider-reported first, then catalog, else unpriced."""
    reported = _decimal(usage.get("reported_cost_usd"))
    if reported is not None:
        return reported.quantize(_CENT_FRACTION), "provider_reported"
    priced = catalog_cost(usage, pricing)
    return (priced, "catalog_pricing") if priced is not None else (None, None)


def _entry_id(path: str, response: Any) -> str:
    response_id = response.get("id") if isinstance(response, dict) else getattr(response, "id", None)
    if isinstance(response_id, str) and response_id:
        digest = hashlib.sha256(f"{path}\0{response_id}".encode()).hexdigest()[:40]
        return f"bg:{digest}"
    return f"bg:{uuid.uuid4().hex}"  # no provider id: a unique call, charged once


def recent_background_spend(conn: Any) -> dict[str, datetime]:
    """Each access path's newest background charge in the last ten minutes.

    The app's state watcher compares this on every commit wake and pushes the
    balance of a path that moved, whichever process made the call.
    """
    from . import _ACCESS_PATH_ADAPTERS

    rows = conn.execute(text("""
        SELECT access_path_key, max(turn_created_at) FROM api_balance_ledger
        WHERE provider = ANY(:providers) AND turn_created_at > now() - interval '10 minutes'
          AND source = :source
        GROUP BY access_path_key
    """), {"providers": sorted({a.provider for a in _ACCESS_PATH_ADAPTERS.values()}), "source": SOURCE_MAINTENANCE})
    return {path: at for path, at in rows}


class BackgroundSpendRecorder:
    """``usage_observer`` for one background endpoint's client."""

    def __init__(self, model_def: dict, *, engine_getter: Callable[[], Any] = utility_usage.default_engine) -> None:
        self.path = str(model_def.get("access_path") or "")
        self.model = model_def.get("model_key") or model_def.get("model_id")
        self.model_def = model_def
        if not model_def.get("pricing"):
            warm_list_rates(model_def.get("access_vendor"), model_def.get("auth_mechanism"))
        #: Runs on the owner's own hardware: a call costs $0, not an unknown amount.
        self.free = (model_def.get("type") in ("gguf", "vllm") or model_def.get("access_vendor") == "local"
                     or model_def.get("auth_mechanism") == "none")
        self._engine_getter = engine_getter

    def __call__(self, response: Any) -> None:
        # No usage means billed but unmeasured: an unpriced call, never $0.
        usage = normalize_usage(response) or {}
        cost, cost_source = call_cost(usage, rates_for(self.model_def))
        if not self.free:
            utility_usage.note_cost(cost)  # the per-job figure (TASK-3841)
        adapter = balance_adapter_for_path(self.path)
        if adapter is None:
            return  # no provider balance to move
        entry = {**usage, "model": self.model, "cost_source": cost_source}
        if bot_id := utility_usage.calling_bot():
            entry["bot_id"] = bot_id  # so a private bot's charge is never shown as nobody's (TASK-4556)
        if job := utility_usage.calling_job():
            entry["job"] = job
        engine = self._engine_getter()
        if engine is None or engine.dialect.name != "postgresql":
            return
        with engine.begin() as conn:
            charge_ledger_entry(
                conn, entry_id=_entry_id(self.path, response), adapter=adapter, path=self.path,
                created_at=datetime.now(timezone.utc), cost=cost, source=SOURCE_MAINTENANCE,
                usage_json=json.dumps(entry, default=str),
            )
            # No turn event carries this charge: the wake makes the app push the
            # new balance to open windows (TASK-3179).
            notify_in_transaction(conn)
        if cost is None:
            logger.warning("Unpriced background call on %s (%s): no reported cost or catalog pricing",
                           self.path, self.model)


def install_spend_recorder(client: Any, model_def: dict) -> Any:
    """Attach the spend recorder to a freshly built background client."""
    client.usage_observer = BackgroundSpendRecorder(model_def)
    return client
