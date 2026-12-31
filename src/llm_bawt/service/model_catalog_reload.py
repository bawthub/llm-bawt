"""Reload the model catalog from the DB into the running service."""

from __future__ import annotations

from typing import Any

from ..memory.model_catalog_migration import ensure_model_catalog
from ..model_catalog import ModelCatalogStore
from ..utils.health_changes import publish
from .dependencies import get_model_catalog_engine, get_service


class ModelCatalogUnavailable(RuntimeError):
    """The model catalog database can't be reached."""


def reload_model_catalog() -> dict[str, Any]:
    """Reload the catalog and refresh the service's model list and cached instances."""
    service = get_service()
    config = service.config
    engine = get_model_catalog_engine(config)
    if engine is None:
        raise ModelCatalogUnavailable("Model catalog database unavailable")
    # Runs after every catalog save: so it must not take exclusive
    # locks on live tables: those could deadlock with running turns (TASK-3767).
    ensure_model_catalog(engine)
    normalized_catalog = ModelCatalogStore(engine).load()
    config.install_model_catalog(normalized_catalog)

    service._load_available_models()
    cleared = service.invalidate_model_catalog()
    publish("model catalog")  # BawtHub reads again which companies' AI is in use.

    return {
        "ok": True,
        "models": list(service._available_models),
        "default_model": service._default_model,
        "catalog_endpoints_loaded": len(normalized_catalog),
        "cleared_instances": cleared,
    }
