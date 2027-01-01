"""The ops tables, built from the row models, for tests that don't run the migrations."""

from __future__ import annotations

from sqlmodel import SQLModel

from llm_bawt import system_events
from llm_bawt.ops.bell import OpsBellOutbox
from llm_bawt.ops.catalog_proposals import OpsCatalogProposal
from llm_bawt.ops.helper_pcs import OpsHelperPc
from llm_bawt.ops.host_access import OpsHostAccess
from llm_bawt.ops.models import OpsJob, OpsOperation, OpsOperationRevision

MODELS = (OpsOperation, OpsJob, OpsOperationRevision, OpsBellOutbox,
          OpsHostAccess, OpsHelperPc, OpsCatalogProposal)


def create_ops_tables(engine):
    """Create them on ``engine`` and return it."""
    for model in MODELS:
        model.metadata.create_all(engine, tables=[model.__table__])
    system_events._metadata.create_all(engine)  # the store records an event with each change
    return engine
