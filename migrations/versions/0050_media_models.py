"""The picture and video models in the library, and the default for each kind (TASK-4127).

They were a list in the code. The rows below are what that list held, so an
existing install keeps every model it had and a new one starts with the same
set. They are written once, when the table is made: a model the user removes
stays removed.

No row is marked default here. Until the user picks one, the default is the
first model whose provider has a key (``media/models.py``).

Revision ID: 0050_media_models
Revises: 0049_bot_timeouts
Create Date: 2026-12-25
"""

from __future__ import annotations

import json

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_relations

revision = "0050_media_models"
down_revision = "0049_bot_timeouts"
branch_labels = None
depends_on = None

RELATIONS = {
    "media_models": """
        CREATE TABLE media_models (
            id BIGSERIAL PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN ('image', 'video')),
            provider TEXT NOT NULL,
            model_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            added_at TIMESTAMPTZ,
            is_default BOOLEAN NOT NULL DEFAULT false,
            image_input BOOLEAN,
            price_usd NUMERIC(12, 6),
            token_rates JSONB,
            shutdown_date DATE,
            gone_at TIMESTAMPTZ,
            checked_at TIMESTAMPTZ,
            tested_at TIMESTAMPTZ,
            test_seconds REAL,
            UNIQUE (kind, provider, model_id),
            CONSTRAINT media_models_default_is_added CHECK (NOT is_default OR added_at IS NOT NULL)
        )
    """,
    "media_models_one_default":
        "CREATE UNIQUE INDEX media_models_one_default ON media_models (kind) WHERE is_default",
}

# OpenAI's published standard rates, USD per 1M tokens (2026-12-25). It returns
# token counts, never a dollar cost, and its model list carries no price.
GPT_IMAGE_RATES = {"input": 5, "image_input": 8, "image_output": 30}

#: kind, provider, model, name, takes a reference picture, token rates; first with a key is the default.
MODELS = (
    ("image", "grok", "grok-imagine-image-2.0", "Grok Imagine Image 2.0", True, None),
    ("image", "openai", "gpt-image-2", "GPT Image 2", True, GPT_IMAGE_RATES),
    ("image", "grok", "grok-imagine-image", "Grok Imagine Image", True, None),
    ("image", "openai", "gpt-image-2.6-sunburst", "GPT Image 2.6 Sunburst", True, GPT_IMAGE_RATES),
    ("image", "openai", "gpt-image-2.6-flare", "GPT Image 2.6 Flare", True, GPT_IMAGE_RATES),
    ("video", "grok", "grok-imagine-video", "Grok Imagine Video", True, None),
    ("video", "local-video", "wan2.2-ti2v-5b", "Wan 2.2", True, None),
)


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0050_media_models inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    if "media_models" not in ensure_relations(conn, RELATIONS):
        return
    for kind, provider, model_id, name, image_input, rates in MODELS:
        conn.execute(text("""
            INSERT INTO media_models
                (kind, provider, model_id, display_name, added_at, tested_at, image_input, token_rates)
            VALUES (:kind, :provider, :model_id, :name, now(), now(), :image_input, CAST(:rates AS JSONB))
        """), {"kind": kind, "provider": provider, "model_id": model_id, "name": name,
               "image_input": image_input, "rates": json.dumps(rates) if rates else None})


def downgrade() -> None:
    op.drop_table("media_models")
