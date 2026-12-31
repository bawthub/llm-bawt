"""The preset bots Setup offers, and the user's selection."""

from __future__ import annotations

from fastapi import HTTPException
from sqlalchemy import text

from ..bot_create_transaction import BotCreateTransaction
from ..seeding import FIRST_BOT_AGENT_BACKEND, bot_presets as presets
from .backend_harness import harness_for_agent_backend
from .dependencies import get_bot_profile_store, get_runtime_settings_store
from ..providers.registry import access_path_connections, route_eligibility
from .setup_connection import chosen_endpoint_id
from .setup_coordinator import read_coordinators
from ..utils.bot_partition import BotSlugRefused


def _settings(config):
    store = get_runtime_settings_store(config)
    if store.engine is None:
        raise RuntimeError("Runtime settings DB unavailable")
    return store


def usable_endpoints(config) -> list[presets.EndpointChoice]:
    """Catalog endpoints an agent can run on, by the bot-save gate's own route rule."""
    catalog = config.ensure_model_catalog()
    if catalog is None:
        return []
    endpoints = [ep for ep in catalog.endpoints()
                 if harness_for_agent_backend(FIRST_BOT_AGENT_BACKEND, ep.access_path)]
    connections = access_path_connections(config, {ep.access_path.key for ep in endpoints})
    jobs_only = jobs_only_refs(config)
    chosen = chosen_endpoint_id(config)
    usable = []
    for ep in endpoints:
        verdict = route_eligibility(ep.access_path.key, ep.access_path.auth_mechanism,
                                    connections.get(ep.access_path.key))
        if not verdict["eligible"]:
            continue
        usable.append(presets.EndpointChoice(
            ep.id, ep.ref, ep.access_path.vendor.lower(),
            subscription=ep.access_path.auth_mechanism == "oauth",
            jobs_only=ep.ref in jobs_only, chosen=ep.id == chosen))
    return usable


def jobs_only_refs(config) -> set[str]:
    """The models background work registered for itself (TASK-3524)."""
    from .maintenance_default import AUTO_REGISTERED_KEY, auto_registered

    try:
        return auto_registered(_settings(config).get_value("global", "*", AUTO_REGISTERED_KEY))
    except Exception:  # noqa: BLE001 — unknown: nothing is excluded
        return set()


def _known_tags(store) -> set[str] | None:
    try:
        with store.engine.connect() as conn:
            return set(conn.execute(text("SELECT slug FROM bot_tag_catalog")).scalars())
    except Exception:  # noqa: BLE001 — unknown catalog: keep every tag, the writer validates
        return None


def _name_refusals(store, slugs: list[str]) -> dict[str, str]:
    """The IDs a create would refuse, each with why (TASK-5054): a deleted bot's data still holds its ID."""
    refused = {}
    if slugs:
        with store.engine.connect() as conn:
            for slug in slugs:
                try:
                    BotCreateTransaction.refuse_unusable_name(conn, slug)
                except BotSlugRefused as exc:
                    refused[slug] = str(exc)
                except HTTPException as exc:
                    refused[slug] = str(exc.detail)
    return refused


def load_state(config, selection: list[str] | None = None,
               endpoints: dict[str, int] | None = None, *, allow_retired: bool = False,
               identities: dict | None = None) -> dict:
    """Catalog, selection and dry-run plan. Shared by the routes and ``preset_cli``."""
    settings = _settings(config)
    packs = presets.all_packs(settings.get_value("global", "*", presets.PACKS_KEY))
    known = presets.with_identities(presets.presets_by_ref(packs), identities)
    stored = settings.get_value("global", "*", presets.SELECTION_KEY)
    retired: list[str] = []
    if selection is not None:
        if allow_retired:
            selection, retired = presets.partition_selection(selection, known)
        else:
            selection = presets.normalize_selection(selection, known)
    elif isinstance(stored, list):
        # A saved ref to a removed preset is reported, never dropped silently.
        try:
            selection, retired = presets.partition_selection(stored, known)
        except presets.PresetError:
            selection = [ref for ref in stored if isinstance(ref, str) and ref in known]
    else:
        selection = presets.recommended_refs(packs)
    profiles = get_bot_profile_store(config)
    existing = {p.slug for p in profiles.list_all()}
    tags = _known_tags(profiles)
    team = read_coordinators(config)
    coordinators = {ref for ref, preset in known.items() if _roles_held(preset, tags) & team.roles}
    required = team.required and bool(coordinators)
    if required:
        selection = presets.with_coordinator(selection, known, coordinators, existing)
    rows = presets.plan(selection, known, usable_endpoints(config), existing, tags, endpoints)
    refused = _name_refusals(profiles, [row["slug"] for row in rows if row["action"] == "create"])
    for row in rows:
        if row["slug"] in refused:
            row.update(action="blocked", code="name_taken", reason=refused[row["slug"]])
        if required and row["ref"] in coordinators and row["action"] == "skip":
            # That bot isn't a coordinator, or none would be required.
            row.update(action="blocked", code="name_taken", reason=(
                f"A bot named '{row['slug']}' already exists and isn't a coordinator. "
                "Give this one another name."))
    for ref in retired:
        slug = ref.split("/", 1)[1]
        rows.append({"ref": ref, "slug": slug, "name": slug, "action": "blocked",
                     "reason": f"'{slug}' is no longer offered. Change your selection to continue."})
    offered = [p.public() for p in packs if p.presets]
    for pack in offered:
        for preset in pack["presets"]:
            preset["coordinates"] = preset["ref"] in coordinators
    return {"packs": offered, "selection": selection, "coordinator_required": required,
            "stored": isinstance(stored, list), "plan": rows,
            "_known": known, "_tags": tags, "_coordinators": coordinators,
            "_coordinator_bots": team.bots}


def _roles_held(preset: presets.BotPreset, tags: set[str] | None) -> set[str]:
    """The preset's tags its bot will really get: an imported pack's unknown tags are dropped."""
    return {t for t in preset.tags if preset.role_dependencies is not None or tags is None or t in tags}


def save_selection(config, selection: list[str]) -> dict:
    state = load_state(config, selection)
    _settings(config).set_value("global", "*", presets.SELECTION_KEY, state["selection"])
    state["stored"] = True
    return state
