"""What a call answered by a live speech model costs (TASK-4246); see ``calls/live_voice.py``."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import text

from ...utils.commit_wake import notify_in_transaction
from .balance import _CENT_FRACTION, SOURCE_MAINTENANCE, balance_adapter_for_path, charge_ledger_entry

#: US dollars per active minute. A model missing here is charged as unpriced.
USD_PER_MINUTE = {"gpt-live-1.2": Decimal("0.05")}
ACCESS_PATH = "openai-api"


def call_cost(model: str, seconds: float) -> Decimal | None:
    rate = USD_PER_MINUTE.get(model)
    return None if rate is None else (rate * Decimal(str(seconds)) / 60).quantize(_CENT_FRACTION)


def charge_call(engine, *, call_id: str, bot_id: str, model: str, seconds: float, started_at: float) -> Decimal | None:
    """Charge a call's running total; each report replaces the last, so repeats are safe."""
    cost = call_cost(model, seconds)
    adapter = balance_adapter_for_path(ACCESS_PATH)
    if adapter is None or engine is None or engine.dialect.name != "postgresql":
        return cost
    with engine.begin() as conn:
        # Reports of one call can overlap; the total only ever grows.
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": f"live_voice:{call_id}"})
        charged = conn.execute(text("SELECT cost_usd FROM api_balance_ledger WHERE turn_id = :t"),
                               {"t": f"live:{call_id}"}).scalar()
        if cost is not None and charged is not None and charged >= cost:
            return charged
        charge_ledger_entry(
            conn, entry_id=f"live:{call_id}", adapter=adapter, path=ACCESS_PATH,
            created_at=datetime.fromtimestamp(started_at, timezone.utc), cost=cost,
            # The app pushes a balance moved by a charge outside a turn only for this source.
            source=SOURCE_MAINTENANCE,
            usage_json=json.dumps({"model": model, "bot_id": bot_id, "kind": "live_voice", "cost_source": "list_price"}),
        )
        notify_in_transaction(conn)
    return cost
