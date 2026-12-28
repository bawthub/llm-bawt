"""Provider usage by exact model access path, never model-name heuristics.

GET /v1/usage             all registered reports
GET /v1/usage?provider=…  one explicit report
GET /v1/usage?access_path=…  report for a frozen turn's route
GET /v1/usage/spending    what this install spent over a period
GET /v1/usage/charges    background and deleted-chat charges, by key and bot
GET /v1/usage?bot_id=…  report for the bot's bound catalog endpoint
PUT/DELETE /v1/usage/{provider}/balance  set/clear a user-entered API balance

Unknown/unbound paths report unavailable; they never borrow a different
account's quota. A usage snapshot is cached by report provider, not bot; a
path/bot query echoes the resolved ``access_path_key``.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException, Query
from pydantic import AwareDatetime, BaseModel

from ..dependencies import get_service
from ..usage import (AllUsage, ProviderUsage, clear_balance, get_adapter, get_all, get_usage,
                     has_provider, list_providers, normalize_access_path, providers_with_keys, set_balance,
                     set_expiries, usage_adapter_for_access_path)
from ..usage.balance import BALANCE_PROVIDER, BalanceChanged
from ..usage.canonical import STATUS_NOT_IMPLEMENTED
from ..usage.credits import Credit
from ..usage.routing import bot_access_path

router = APIRouter()
# NUMERIC(18, 8) holds under 10**10; a larger "balance" is a typo, not credit.
MAX_BALANCE_USD = Decimal(10) ** 9
MAX_CREDITS = 20
MAX_CHARGES_DAYS = 92
MAX_EXPIRY = 4102444800  # the year 2100


def _provider_for_bot(service, bot_id: str) -> str | None:
    """Resolve the one usage report for the bot's bound endpoint."""
    adapter = usage_adapter_for_access_path(bot_access_path(service.config, bot_id))
    return adapter.provider if adapter else None


def _unavailable(path: str | None) -> ProviderUsage:
    return ProviderUsage(
        provider="unavailable",
        display_name="Usage unavailable",
        available=False,
        status=STATUS_NOT_IMPLEMENTED,
        error=f"No usage report for access path {path or 'unknown'!r}.",
    )


@router.get("/v1/usage/utility", tags=["Usage"])
def get_utility_usage(
    days: int = Query(1, ge=1, le=90, description="UTC days back, today included."),
) -> dict[str, Any]:
    """Utility-model calls per UTC day and caller: calls, tokens, cost, unpriced, estimated, failed (TASK-1538)."""
    from ..usage.utility_usage import rollup

    engine = get_service()._turn_log_store.engine
    if engine is None or engine.dialect.name != "postgresql":
        raise HTTPException(status_code=503, detail="Utility usage needs the PostgreSQL store")
    with engine.connect() as conn:
        return {"days": days, "rows": rollup(conn, days=days)}


@router.get("/v1/usage/spending", tags=["Usage"])
async def get_spending(
    days: int = Query(1, ge=1, le=90, description="The user's own days back, today included."),
    since: str | None = Query(None, description="Start, local date or date-time. Replaces days."),
    until: str | None = Query(None, description="End, local date or date-time. Default now."),
    user_id: str | None = Query(None, description="Whose time zone to use."),
) -> dict[str, Any]:
    """Dollars this install spent over a period: chat and background, by model and job (TASK-4436)."""
    from ...user_time_zone import spoken_time, user_time_zone
    from ..usage import list_providers, spending

    service = get_service()
    engine = service._turn_log_store.engine
    if engine is None or engine.dialect.name != "postgresql":
        raise HTTPException(status_code=503, detail="Spending needs the PostgreSQL store")

    def read() -> tuple[dict[str, Any], list[str]]:
        zone = user_time_zone(service.config, user_id) or "UTC"
        try:
            start, end = spending.period(days=days, since=since, until=until, zone=ZoneInfo(zone))
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        unknown = spending.unmetered_unknown_refs(service.config.ensure_model_catalog())
        paths = spending.ledgered_paths()
        with engine.connect() as conn:
            found = spending.spending(conn, start=start, end=end, unknown_refs=unknown, paths=paths)
        connected = {*found["by_provider"], *providers_with_keys()}
        paid = [p for p in list_providers() if p in connected and get_adapter(p).balance_mode]
        return {"from": spoken_time(start, zone), "to": spoken_time(end, zone), **found}, paid

    report, paid = await asyncio.to_thread(read)
    return {**report, "balances": await spending.balances(paid), "notes": list(spending.NOTES)}


@router.get("/v1/usage/charges", tags=["Usage"])
def get_charges(start: AwareDatetime, end: AwareDatetime) -> dict[str, Any]:
    """Who pays for each access path, and background and deleted-chat charges, for the Usage page (TASK-4556)."""
    from ...bot_tags import BehaviorTag, BotTags
    from ..usage.charges import charges

    if not timedelta(0) < end - start <= timedelta(days=MAX_CHARGES_DAYS):
        raise HTTPException(status_code=400, detail=f"The period must be positive and at most {MAX_CHARGES_DAYS} days")
    tags = BotTags().snapshot()
    if not tags.available:
        raise HTTPException(status_code=503, detail="Bot visibility unavailable")
    engine = get_service()._turn_log_store.engine
    if engine is None or engine.dialect.name != "postgresql":
        raise HTTPException(status_code=503, detail="Charges need the PostgreSQL store")
    bots = [bot for bot in tags.known_bots if not tags.has(bot, BehaviorTag.PRIVATE)]
    with engine.connect() as conn:
        return charges(conn, start=start, end=end, bots=bots)


def tool_waste_report(conn, days: int) -> dict[str, Any]:
    """Protected bots are resolved first and excluded; an install may protect none."""
    from llm_bawt.memory.guidance_run import resolve_protected

    from ..usage import tool_waste

    protected = resolve_protected(conn)
    return {"days": days, **tool_waste.report(conn, days=days, protected=protected)}


@router.get("/v1/usage/tool-waste", tags=["Usage"])
def get_tool_waste(
    days: int = Query(7, ge=1, le=30, description="Days back from now."),
) -> dict[str, Any]:
    """Per-bot tool-result totals and top 20 tool x bot exposure rows (TASK-1614). Aggregates only."""
    engine = get_service()._turn_log_store.engine
    if engine is None or engine.dialect.name != "postgresql":
        raise HTTPException(status_code=503, detail="Tool waste needs the PostgreSQL store")
    with engine.connect() as conn:
        return tool_waste_report(conn, days)


@router.get("/v1/usage", tags=["Usage"])
async def get_usage_endpoint(
    provider: str | None = Query(None, description="Canonical usage provider id."),
    bot_id: str | None = Query(None, description="Resolve from this bot's bound endpoint."),
    access_path: str | None = Query(None, description="Access path frozen on a turn."),
    force: bool = Query(False, description="Bypass the per-provider cache."),
) -> ProviderUsage | AllUsage:
    if provider is not None and (bot_id or access_path):
        raise HTTPException(status_code=400, detail="Select one of provider, bot_id or access_path")
    if bot_id and access_path:
        raise HTTPException(status_code=400, detail="Select either bot_id or access_path")

    path = access_path
    if provider is None and bot_id:
        path = bot_access_path(get_service().config, bot_id)
    if provider is None and (bot_id or access_path):
        adapter = usage_adapter_for_access_path(path)
        if adapter is None:
            return _unavailable(path)
        snap = await _provider_report(adapter.provider, force=force)
        # The report is cached per provider; the resolved route is per request.
        return snap.model_copy(update={"access_path_key": normalize_access_path(path)})

    if provider is not None:
        return await _provider_report(provider, force=force)

    return await get_all(force=force, catalog=get_service().config.ensure_model_catalog())


async def _provider_report(provider: str, *, force: bool = False) -> ProviderUsage:
    if not has_provider(provider):
        raise HTTPException(status_code=404, detail=f"Unknown provider '{provider}'. Registered: {list_providers()}")
    snap = await get_usage(provider, force=force)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Unknown provider '{provider}'.")
    return snap


class BalanceRequest(BaseModel):
    """One amount, or the dated credits it is made of."""

    amount_usd: Any = None
    credits: Any = None  # [{amount_usd, expires_at}]; leave every amount out to change only the dates
    # The ``version`` of the balance this edit started from. Refused if it
    # changed since. New dates alone always need it.
    expected: Any = None


def balance_amount(raw: Any) -> Decimal:
    """A USD amount as typed, or a 400 that says what to enter."""
    try:
        amount = Decimal(str(raw))
    except (InvalidOperation, TypeError, ValueError):
        amount = Decimal("NaN")
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)) or not amount.is_finite() \
            or amount < 0 or amount >= MAX_BALANCE_USD:
        raise HTTPException(status_code=400, detail="API balance must be a non-negative USD amount")
    return amount


def balance_credits(raw: Any) -> tuple[list[Decimal] | None, list[int | None]]:
    """(amounts, or None when only the dates were sent; when each credit ends)."""
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_CREDITS or not all(isinstance(c, dict) for c in raw):
        raise HTTPException(status_code=400, detail=f"Send 1 to {MAX_CREDITS} credits")
    ends = [c.get("expires_at") for c in raw]
    if any(e is not None and (type(e) is not int or not 0 < e < MAX_EXPIRY) for e in ends):
        raise HTTPException(status_code=400, detail="A credit's expiry must be a time in unix seconds")
    typed = [c.get("amount_usd") for c in raw]
    if all(amount is None for amount in typed):
        return None, ends
    return [balance_amount(amount) for amount in typed], ends


def balance_total(amounts: list[Decimal]) -> Decimal:
    total = sum(amounts, Decimal(0))
    if total >= MAX_BALANCE_USD:
        raise HTTPException(status_code=400, detail="API balance must be a non-negative USD amount")
    return total


async def _save_credits(provider: str, request: BalanceRequest) -> None:
    """Store credits: as of now, or only their dates when no amount was sent."""
    amounts, ends = balance_credits(request.credits)
    expected = request.expected
    if not isinstance(expected, str) and (expected is not None or amounts is None):
        raise HTTPException(status_code=400, detail="Send the balance this edit started from")
    try:
        if amounts is None:
            await asyncio.to_thread(set_expiries, provider, ends, expected)
        else:
            await asyncio.to_thread(set_balance, provider, balance_total(amounts),
                                    [Credit(a, e) for a, e in zip(amounts, ends, strict=True)], expected)
    except BalanceChanged:
        raise HTTPException(status_code=409, detail="This balance was changed somewhere else. "
                            "Close this and open it again to see the new one.") from None


def _anchored_provider(provider: str) -> None:
    adapter = get_adapter(provider)
    if adapter is None:
        raise HTTPException(status_code=404, detail=f"Unknown provider '{provider}'.")
    if not adapter.capabilities()["manual_balance_supported"]:  # the flag reports advertise
        detail = ("This provider reports its own balance" if adapter.balance_mode == BALANCE_PROVIDER
                  else "This provider has no prepaid API balance")
        raise HTTPException(status_code=409, detail=detail)


@router.put("/v1/usage/{provider}/balance", tags=["Usage"])
async def set_balance_endpoint(provider: str, request: BalanceRequest) -> ProviderUsage:
    """Set "$X left as of now" (server clock); later turns on this provider count down."""
    await asyncio.to_thread(_anchored_provider, provider)
    if request.credits is not None:
        await _save_credits(provider, request)
    else:
        await asyncio.to_thread(set_balance, provider, balance_amount(request.amount_usd))
    return await _published_report(provider)


@router.delete("/v1/usage/{provider}/balance", tags=["Usage"])
async def clear_balance_endpoint(provider: str) -> ProviderUsage:
    await asyncio.to_thread(_anchored_provider, provider)
    await asyncio.to_thread(clear_balance, provider)
    return await _published_report(provider)


async def _published_report(provider: str) -> ProviderUsage:
    """The post-write report, also pushed to every open window (TASK-3179)."""
    from ..usage.usage_push import publish_report

    report = await _provider_report(provider)
    await publish_report(report)
    return report
