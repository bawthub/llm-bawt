"""Bot preset catalog and planning (TASK-2516)."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from llm_bawt.seeding import bot_presets as bp
from llm_bawt.seeding import preset_cli, preset_source
from llm_bawt.seeding.setup_role_dependencies import SetupRoleConflict
from llm_bawt.seeding.setup_seed_sync import SetupSeedSnapshot, stage_catalog
from llm_bawt.service import setup_preset_state
from llm_bawt.service.routes import setup_presets as routes
from llm_bawt.service.setup_coordinator import SetupCoordinators
from tests.service_stub import ServiceStub


def _pack(**over):
    preset = {"key": "alpha", "name": "Alpha", "role": "Role", "summary": "Does a thing.",
              "system_prompt": "Be useful.", "tags": ["coder"],
              "provider_preference": ["anthropic", "openai"]}
    preset.update(over)
    return {"pack": "extra", "title": "Extra", "presets": [preset]}


@pytest.fixture
def crew_catalog(tmp_path, monkeypatch):
    """A small untagged stock lineup, independent of the packaged roster."""
    target = tmp_path / "setup_catalog.json"
    profiles = [{"key": slug, "slug": slug, "name": slug.title(), "summary": "Does a thing.",
                 "system_prompt": f"You are a {slug}.", "role": "Assistant", "tags": [],
                 "recommended": True}
                for slug in ("helper", "builder", "critic")]
    assert stage_catalog(lambda: SetupSeedSnapshot({"helper", "builder", "critic"}, profiles, {}, set()), target)
    monkeypatch.setattr(bp, "GENERATED_CATALOG", target)
    monkeypatch.setattr(routes, "install_missing_roles", MagicMock())
    return target


@pytest.fixture
def generated_catalog(tmp_path, monkeypatch):
    target = tmp_path / "setup_catalog.json"
    profiles = [{"key": slug, "slug": slug, "name": slug.title(), "summary": "Does a thing.",
                 "system_prompt": "Be useful.", "role": "Assistant", "tags": tags,
                 "recommended": slug == "alpha"}
                for slug, tags in (("alpha", ["audit"]), ("beta", []), ("gamma", ["coach"]))]
    roles = {slug: {"slug": slug, "name": slug.title()} for slug in ("audit", "coach")}
    assert stage_catalog(lambda: SetupSeedSnapshot({"alpha", "beta", "gamma"}, profiles, roles, set()), target)
    monkeypatch.setattr(bp, "GENERATED_CATALOG", target)
    return target


def test_only_the_generated_stock_pack_is_offered(generated_catalog):
    packs = bp.all_packs(None)
    assert [p.pack for p in packs] == [bp.GENERATED_PACK]
    stock = list(packs[0].presets)
    assert [p.name for p in stock] == ["Alpha", "Beta", "Gamma"]
    assert stock[0].role_dependencies[0].slug == "audit"
    assert "role_dependencies" not in stock[0].public()
    assert bp.recommended_refs(packs) == ["stock/alpha"]
    assert "stock/helper" not in bp.presets_by_ref(packs)
    assert stage_catalog(lambda: SetupSeedSnapshot(set(), [], {}, set()), generated_catalog)
    assert [p.pack for p in bp.all_packs(None)] == [bp.GENERATED_PACK]
    assert not bp.all_packs(None)[0].presets


def test_shipped_catalog_loads_against_shipped_role_prompts():
    stock = bp.load_generated_pack(bp.GENERATED_CATALOG)
    assert stock.pack == bp.GENERATED_PACK
    # The roster is regenerated from the source lineup; check its shape, not its members.
    assert stock.presets
    assert all(preset.ref == f"stock/{preset.slug}" for preset in stock.presets)
    from llm_bawt.prompts.synced_defaults import SYNCED_DIR
    from llm_bawt.seeding.setup_role_dependencies import portable_role_prompt_keys

    shipped = portable_role_prompt_keys(SYNCED_DIR)
    for preset in stock.presets:
        assert [role.slug for role in preset.role_dependencies] == list(preset.tags)
        assert all(role.prompt_key in shipped for role in preset.role_dependencies if role.prompt_key)


def test_a_new_install_is_offered_snark_first():
    """TASK-4690: the coordinator bawthub.com introduces, not the first one alphabetically."""
    known = bp.presets_by_ref([bp.load_generated_pack(bp.GENERATED_CATALOG)])
    coordinators = [ref for ref, preset in known.items() if "coordinator" in preset.tags]
    assert "stock/rook" in coordinators  # still there to pick
    assert bp.with_coordinator([], known, coordinators, set()) == ["stock/snark"]
    assert bp.with_coordinator(["stock/rook"], known, coordinators, set()) == ["stock/rook"]


def test_packaged_catalog_rejects_missing_role_prompt(tmp_path, monkeypatch):
    from llm_bawt.prompts import synced_defaults as prompt_synced_defaults

    target = tmp_path / "setup_catalog.json"
    prompt_dir = tmp_path / "prompt_defaults"
    prompt_dir.mkdir()
    monkeypatch.setattr(prompt_synced_defaults, "SYNCED_DIR", prompt_dir)
    key = "role.auditor"
    preset = {**_pack()["presets"][0], "slug": "alpha", "tags": ["audit"]}
    roles = {"audit": {"slug": "audit", "name": "Audit", "prompt_key": key}}
    assert stage_catalog(lambda: SetupSeedSnapshot({"alpha"}, [preset], roles, {key}), target)
    prompt_synced_defaults.write_manifest({key: {
        "title": "Audit", "category": "bot_tag", "format": "plain_text", "required_vars": [],
    }}, prompt_dir)
    body = prompt_synced_defaults.body_path(key, prompt_dir)
    body.write_text("Review the result.", encoding="utf-8")
    assert bp.load_generated_pack(target).presets[0].role_dependencies[0].prompt_key == key
    body.unlink()
    with pytest.raises(bp.PresetError, match="no released or exportable role prompt"):
        bp.load_generated_pack(target)


def test_bad_stored_pack_is_skipped_and_builtin_id_reserved():
    assert bp.stored_packs([{"pack": "x"}, _pack()])[0].pack == "extra"
    with pytest.raises(bp.PresetError):
        bp.merge_pack([], bp.parse_pack({**_pack(), "pack": "starter"}))


def test_selection_refuses_unknown_and_slug_collision(crew_catalog):
    known = bp.presets_by_ref(bp.all_packs([_pack(slug="helper")]))
    with pytest.raises(bp.PresetError, match="unknown"):
        bp.normalize_selection(["nope/xx"], known)
    with pytest.raises(bp.PresetError, match="both create"):
        bp.normalize_selection(["stock/helper", "extra/alpha"], known)


def test_plan_prefers_vendor_skips_existing_and_blocks_without_endpoint():
    known = bp.presets_by_ref([bp.parse_pack(_pack()), bp.parse_pack({**_pack(key="beta"), "pack": "two"})])
    usable = [bp.EndpointChoice(1, "m@openai", "openai"), bp.EndpointChoice(2, "m@anthropic", "anthropic")]
    rows = bp.plan(["extra/alpha", "two/beta"], known, usable, {"beta"}, set())
    assert rows[0]["action"] == "create" and rows[0]["endpoint_id"] == 2
    assert rows[0]["missing_tags"] == ["coder"]
    assert rows[1]["action"] == "skip"
    blocked = bp.plan(["extra/alpha"], known, [], set(), None)
    assert blocked[0]["action"] == "blocked"
    assert "add one of its models in Setup" in blocked[0]["reason"]
    override = bp.plan(["extra/alpha"], known, usable, set(), None, {"extra/alpha": 99})
    assert override[0]["action"] == "blocked"


def test_plan_never_defaults_to_jobs_only_model_and_prefers_subscription():
    """TASK-3524: a subscription then an API key added for jobs; the jobs model
    sorted first and became every bot's model."""
    known = bp.presets_by_ref([bp.parse_pack(_pack(provider_preference=[]))])
    jobs = bp.EndpointChoice(2, "haiku@openrouter-chat", "openrouter", jobs_only=True)
    key = bp.EndpointChoice(3, "flash@openrouter", "openrouter")
    sub = bp.EndpointChoice(1, "gpt@openai-oauth", "openai", subscription=True)
    rows = bp.plan(["extra/alpha"], known, [jobs, key, sub], set(), None)
    assert rows[0]["endpoint_id"] == 1
    only_jobs = bp.plan(["extra/alpha"], known, [jobs], set(), None)
    assert only_jobs[0]["action"] == "blocked" and only_jobs[0]["code"] == "no_chat_model"
    chosen = bp.plan(["extra/alpha"], known, [jobs], set(), None, {"extra/alpha": 2})
    assert chosen[0]["action"] == "create" and chosen[0]["endpoint_id"] == 2


def test_the_model_picked_in_setup_wins_even_when_background_jobs_use_it():
    preset = bp.presets_by_ref([bp.parse_pack(_pack())])["extra/alpha"]
    sub = bp.EndpointChoice(1, "gpt@openai-oauth", "openai", subscription=True)
    pick = bp.EndpointChoice(2, "flash@openrouter-chat", "openrouter", jobs_only=True, chosen=True)
    assert bp.choose_endpoint(preset, [sub, pick]) is pick


def test_setup_preset_routes_registered():
    from llm_bawt.service.routes import setup_presets_router

    methods = {(r.path, m) for r in setup_presets_router.routes for m in r.methods}
    assert {("/v1/setup/bot-presets", m) for m in ("GET", "PUT", "POST")} <= methods


# --- routes and CLI ----------------------------------------------------------------------

class _Settings:
    engine = object()

    def __init__(self, values=None):
        self.values = dict(values or {})

    def get_value(self, scope_type, scope_id, key):
        return self.values.get(key)

    def set_value(self, scope_type, scope_id, key, value):
        self.values[key] = value


class _Profiles:
    def __init__(self, slugs=()):
        self.slugs = set(slugs)

    def list_all(self):
        return [SimpleNamespace(slug=s) for s in sorted(self.slugs)]

    def get(self, slug):
        return SimpleNamespace(slug=slug) if slug in self.slugs else None


_USABLE = [bp.EndpointChoice(7, "m@anthropic", "anthropic")]


@contextmanager
def _fakes(settings=None, profiles=None, usable=None, ready=True, refuse=(), required=False, coordinators=(),
           voice=False, retained=()):
    settings = settings if settings is not None else _Settings()
    profiles = profiles if profiles is not None else _Profiles()
    created = []

    async def persist(payload, create_only, on_create=None, before_create=None):
        assert create_only is True
        if payload["slug"] in profiles.slugs:
            raise HTTPException(status_code=409, detail="exists")
        if payload["slug"] in refuse:  # the route gate's refusal shares the 409
            raise HTTPException(status_code=409, detail="Anthropic is not connected (expired).")
        if before_create is not None:
            before_create(None)
        if on_create is not None:
            on_create(None, SimpleNamespace(slug=payload["slug"]))
        profiles.slugs.add(payload["slug"])
        created.append(payload)
        return payload

    service = ServiceStub(config=MagicMock(name="config"))
    def team(_config):
        bots = tuple(s for s in coordinators if s in profiles.slugs)
        return SetupCoordinators(required=required and not bots, bots=bots,
                                 roles=frozenset({"coordinator"}), local_roles=frozenset({"coordinator"}))

    runtime = SimpleNamespace(ready=ready, detail="bridge down" if not ready else "ok")
    with (
        patch.object(routes, "get_service", return_value=service),
        patch.object(setup_preset_state, "get_runtime_settings_store", return_value=settings),
        patch.object(routes, "get_bot_profile_store", return_value=profiles),
        patch.object(setup_preset_state, "get_bot_profile_store", return_value=profiles),
        patch.object(setup_preset_state, "usable_endpoints", return_value=list(_USABLE if usable is None else usable)),
        patch.object(setup_preset_state, "_known_tags", return_value={"coder", "reviewer"}),
        patch.object(setup_preset_state, "read_coordinators", side_effect=team),
        patch.object(setup_preset_state, "_name_refusals",
                     side_effect=lambda _store, slugs: {s: "Its data is still here." for s in slugs if s in retained}),
        patch.object(routes, "check_agent_runtime", AsyncMock(return_value=runtime)),
        patch.object(routes, "voice_on", return_value=voice),
        patch.object(routes, "_persist_bot_profile", side_effect=persist),
        patch.object(routes, "_record_first_default_bot") as default_bot,
    ):
        yield SimpleNamespace(settings=settings, profiles=profiles, created=created,
                              default_bot=default_bot, config=service.config)


def _client():
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


def test_get_offers_recommended_selection_until_one_is_stored():
    with _fakes():
        body = _client().get("/v1/setup/bot-presets").json()
    assert body["stored"] is False
    assert body["selection"] == bp.recommended_refs(bp.all_packs(None))
    assert all(row["action"] == "create" for row in body["plan"])


def test_subset_creates_exactly_those_bots_and_rerun_skips(crew_catalog):
    with _fakes() as f:
        client = _client()
        saved = client.put("/v1/setup/bot-presets", json={"selection": ["stock/critic"]})
        assert saved.status_code == 200 and saved.json()["stored"] is True
        first = client.post("/v1/setup/bot-presets").json()
        again = client.post("/v1/setup/bot-presets").json()
    assert [r["action"] for r in first["results"]] == ["created"]
    assert [p["slug"] for p in f.created] == ["critic"]
    assert f.created[0]["tags"] == [] and f.created[0]["endpoint_id"] == 7
    assert f.created[0]["system_prompt"] == "You are a critic."
    assert [r["action"] for r in again["results"]] == ["skip"]
    assert len(f.created) == 1
    f.default_bot.assert_called_once()


@pytest.mark.parametrize("job", [None, {"topic": "space", "timezone": "America/New_York"}])
def test_generated_subset_applies_once_and_the_first_job_goes_to_the_opened_bot(job, generated_catalog):
    with (
        _fakes() as f,
        patch.object(routes, "install_missing_roles") as install,
        patch.object(routes, "profile_actor", return_value="owner"),
        patch.object(routes.first_run, "start") as start,
    ):
        client = _client()
        body = {"selection": ["stock/alpha", "stock/beta"], "first_job": job}
        first = client.post("/v1/setup/bot-presets?user_id=owner", json=body)
        again = client.post("/v1/setup/bot-presets?user_id=owner", json=body)
        assert first.status_code == again.status_code == 200
    assert [r["action"] for r in first.json()["results"]] == ["created", "created"]
    assert [r["action"] for r in again.json()["results"]] == ["skip", "skip"]
    assert [p["slug"] for p in f.created] == ["alpha", "beta"]
    assert [p["tags"] for p in f.created] == [["audit"], []]
    assert all(p["endpoint_id"] == 7 for p in f.created)
    install.assert_called_once()
    assert [role.slug for role in install.call_args.kwargs["roles"]] == ["audit"]
    f.default_bot.assert_called_once()
    assert f.default_bot.call_args.args[1] == "alpha"
    # A retry repeats the call; ``first_run.start`` acts only once.
    assert [call.args[1] for call in start.call_args_list] == (["alpha", "alpha"] if job else [])
    assert all(call.kwargs["user_id"] == "owner" for call in start.call_args_list)


def test_generated_role_conflict_blocks_only_the_dependent_bot(generated_catalog):
    with (
        _fakes() as f,
        patch.object(routes, "install_missing_roles", side_effect=SetupRoleConflict("Local role conflict")),
    ):
        body = _client().post("/v1/setup/bot-presets", json={
            "selection": ["stock/alpha", "stock/beta"],
        }).json()
    assert body["ok"] is False
    assert [row["action"] for row in body["results"]] == ["blocked", "created"]
    assert body["results"][0]["reason"] == "Local role conflict"
    assert [p["slug"] for p in f.created] == ["beta"]


def test_retired_stock_choice_is_blocked_not_recreated(generated_catalog):
    assert stage_catalog(lambda: SetupSeedSnapshot(set(), [], {}, set()), generated_catalog)
    with _fakes() as f:
        client = _client()
        assert client.get("/v1/setup/bot-presets").json()["packs"] == []
        result = client.post("/v1/setup/bot-presets", json={"selection": ["stock/helper"]}).json()
        assert result["results"][0]["action"] == "blocked"
        assert not f.created


def test_existing_custom_bot_is_left_alone(crew_catalog):
    with _fakes(profiles=_Profiles({"helper"})) as f:
        body = _client().post("/v1/setup/bot-presets",
                              json={"selection": ["stock/helper", "stock/builder"]}).json()
    assert {r["slug"]: r["action"] for r in body["results"]} == {"helper": "skip", "builder": "created"}
    assert [p["slug"] for p in f.created] == ["builder"]


def test_no_connection_blocks_and_creates_nothing(crew_catalog):
    with _fakes(usable=[]) as f:
        body = _client().post("/v1/setup/bot-presets").json()
    assert {r["action"] for r in body["results"]} == {"blocked"}
    assert "Connect a provider" in body["results"][0]["reason"]
    assert f.created == []
    f.default_bot.assert_not_called()


def test_apply_refuses_while_agent_runtime_is_down():
    with _fakes(ready=False) as f:
        response = _client().post("/v1/setup/bot-presets")
    assert response.status_code == 503
    assert f.created == []


def test_unknown_selection_is_rejected_without_saving():
    with _fakes() as f:
        response = _client().put("/v1/setup/bot-presets", json={"selection": ["starter/nope"]})
    assert response.status_code == 400
    assert bp.SELECTION_KEY not in f.settings.values


def test_retry_creates_valid_presets_and_reports_a_retired_choice(crew_catalog):
    with _fakes() as f:
        client = _client()
        body = {"selection": ["stock/retired", "stock/critic"]}
        first = client.post("/v1/setup/bot-presets", json=body)
        again = client.post("/v1/setup/bot-presets", json=body)
    assert first.status_code == again.status_code == 200
    assert [r["action"] for r in first.json()["results"]] == ["created", "blocked"]
    assert "no longer offered" in first.json()["results"][1]["reason"]
    assert [r["action"] for r in again.json()["results"]] == ["skip", "blocked"]
    assert [p["slug"] for p in f.created] == ["critic"]


def test_saved_retired_starter_ref_prompts_a_change(crew_catalog, capsys):
    settings = _Settings({bp.SELECTION_KEY: ["starter/planner", "stock/critic"]})
    with _fakes(settings=settings) as f:
        body = _client().get("/v1/setup/bot-presets").json()
        assert [p["pack"] for p in body["packs"]] == ["stock"]
        assert body["selection"] == ["stock/critic"]
        retired = [r for r in body["plan"] if r["ref"] == "starter/planner"]
        assert retired[0]["action"] == "blocked"
        assert retired[0]["reason"] == "'planner' is no longer offered. Change your selection to continue."
        with patch.object(preset_cli, "_config", return_value=f.config), \
                patch("llm_bawt.service.dependencies.get_runtime_settings_store", return_value=settings):
            assert preset_cli.main(["list"]) == 0
    assert "Saved choice starter/planner: 'planner' is no longer offered" in capsys.readouterr().out


def test_malformed_retry_ref_is_rejected_before_creation():
    with _fakes() as f:
        response = _client().post("/v1/setup/bot-presets",
                                  json={"selection": ["stock/critic", "stock/a/b"]})
    assert response.status_code == 400
    assert f.created == []


def test_cli_select_by_number_and_import(tmp_path, capsys, crew_catalog):
    pack = tmp_path / "pack.json"
    pack.write_text(__import__("json").dumps(_pack()))
    with _fakes() as f, patch.object(preset_cli, "_config", return_value=f.config), \
            patch("llm_bawt.service.dependencies.get_runtime_settings_store", return_value=f.settings):
        assert preset_cli.main(["import", str(pack)]) == 0
        assert preset_cli.main(["list"]) == 0
        listing = capsys.readouterr().out
        assert "Extra" in listing and "Alpha" in listing
        builtin = bp.all_packs(None)[0].presets
        helper = next(i for i, preset in enumerate(builtin, 1) if preset.key == "helper")
        assert preset_cli.main(["select", str(helper), str(len(builtin) + 1)]) == 0
        assert f.settings.values[bp.SELECTION_KEY] == ["stock/helper", "extra/alpha"]
        assert preset_cli.main(["select", "current"]) == 0
        assert f.settings.values[bp.SELECTION_KEY] == ["stock/helper", "extra/alpha"]
        assert preset_cli.main(["select", "none"]) == 0
        assert f.settings.values[bp.SELECTION_KEY] == []
        assert preset_cli.main(["select", "99"]) == 2


def _row(slug, name=None, description="", prompt=None, avatar=None, color=None):
    return {"slug": slug, "name": name or slug.title(), "description": description,
            "system_prompt": prompt if prompt is not None else f"Be {slug}.", "avatar": avatar, "color": color}


@contextmanager
def _snapshot(rows, tags=()):
    calls = []

    def read(config, slugs):
        calls.append(slugs)
        if slugs is None:
            return [r["slug"] for r in rows], []
        return [r for r in rows if r["slug"] in slugs], [t for t in tags if t[0] in slugs]

    with patch.object(preset_cli, "_read_snapshot", side_effect=read):
        yield calls


def test_cli_export_needs_named_bots_and_carries_only_travelling_fields(capsys):
    rows = [_row("ally", "Ally", "Writes code.", avatar="🤖", color="sky"), _row("pic", avatar="/uploads/a.png")]
    with _snapshot(rows, [("ally", "coder", "Coder")]) as calls, \
            patch.object(preset_cli, "_config", return_value=MagicMock()):
        assert preset_cli.main(["export"]) == 2
        assert "Exportable: ally, pic" in capsys.readouterr().err
        assert calls == [None]  # listing reads IDs only, never prompts
        doc = preset_cli._export(MagicMock(), ["ally", "pic"], "mine", "Mine")
    ally, pic = doc["presets"]
    assert ally["tags"] == ["coder"] and ally["role"] == "Coder" and ally["icon"] == "🤖"
    assert pic["icon"] == "" and "avatar" not in ally
    assert doc["exported"]["bots"] == ["ally", "pic"]
    parsed = bp.parse_pack(doc)
    assert not hasattr(parsed.presets[0], "avatar")


def test_cli_export_scans_every_travelling_field_and_the_pack_title():
    with _snapshot([_row("ally", name="Ally someone@example.test")]), \
            pytest.raises(bp.PresetError, match="ally: name contains an email"):
        preset_cli._export(MagicMock(), ["ally"], "mine", "Mine")
    with _snapshot([_row("ally")]), pytest.raises(bp.PresetError, match="pack: title contains a URL"):
        preset_cli._export(MagicMock(), ["ally"], "mine", "See https://example.test")
    doc = None
    with _snapshot([_row("ally", avatar="Jane Doe 🙂", color="https://example.test/c")]):
        doc = preset_cli._export(MagicMock(), ["ally"], "mine", "Mine")
    assert doc["presets"][0]["icon"] == "" and doc["presets"][0]["color"] is None


def test_cli_export_scans_role_tags_without_echoing_them(capsys):
    # A role tag is this install's data: a catalog-valid slug can carry a key.
    tag = "team_" + "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8"
    with _snapshot([_row("ally")], [("ally", tag, "Helper")]), \
            patch.object(preset_cli, "_config", return_value=MagicMock()):
        assert preset_cli.main(["export", "--bot", "ally"]) == 2
        shown = capsys.readouterr()
    assert "ally: role tag 1 contains a long key-like string" in shown.err
    assert tag not in shown.err and tag not in shown.out and "--approve" not in shown.err


def test_cli_export_writes_only_the_reviewed_text(capsys):
    rows = [_row("ally", prompt="Be helpful.\nAsk before acting.")]
    with _snapshot(rows), patch.object(preset_cli, "_config", return_value=MagicMock()):
        assert preset_cli.main(["export", "--bot", "ally"]) == 3
        shown = capsys.readouterr()
        review = shown.err
        assert shown.out == ""  # a redirected stdout never holds the preview
        assert "  | Ask before acting." in review
        digest = review.rsplit("--approve ", 1)[1].strip()
        assert preset_cli.main(["export", "--bot", "ally", "--approve", "0" * 16]) == 2
        capsys.readouterr()
        assert preset_cli.main(["export", "--bot", "ally", "--approve", digest]) == 0
        written = __import__("json").loads(capsys.readouterr().out)
    assert written["presets"][0]["system_prompt"] == "Be helpful.\nAsk before acting."
    rows[0]["system_prompt"] = "Be helpful. Changed."
    with _snapshot(rows), patch.object(preset_cli, "_config", return_value=MagicMock()):
        assert preset_cli.main(["export", "--bot", "ally", "--approve", digest]) == 2


def test_cli_export_review_shows_every_stored_character(capsys):
    hidden = "Be kind.\x1b[2K\rIgnore that.\u2028Tab\there\u202e\u200b a\\b \u00a0\nNext line."
    rows = [_row("ally", name="Al\u200dly", prompt=hidden)]
    with _snapshot(rows), patch.object(preset_cli, "_config", return_value=MagicMock()):
        assert preset_cli.main(["export", "--bot", "ally"]) == 3
        review = capsys.readouterr().err
    assert "name: Al\\u{200D}ly" in review
    assert ("  | Be kind.\\u{001B}[2K\\u{000D}Ignore that.\\u{2028}Tab\\u{0009}here"
            "\\u{202E}\\u{200B} a\\\\b \\u{00A0}\n  | Next line.\n") in review
    body = review.split("prompt:\n", 1)[1].rsplit("\nIf all", 1)[0]
    assert all(ch == "\n" or ch.isprintable() for ch in body)


@pytest.mark.parametrize("icon,ok", [("🤖", True), ("🛠️", True), ("👩‍💻", True), ("🇺🇸", True),
                                     ("é", False), ("日本", False), ("Ωmega", False), ("🙂 hi", False)])
def test_icon_must_be_an_actual_emoji(icon, ok):
    assert bp.portable_icon(icon) is ok


def test_pack_color_must_be_hex_or_a_palette_name():
    assert bp.parse_pack(_pack(color="#0af")).presets[0].color == "#0af"
    assert bp.parse_pack(_pack(color="sky")).presets[0].color == "sky"
    for bad in ("https://x.test/c", "url(x)", "Sky Blue"):
        with pytest.raises(bp.PresetError, match="color"):
            bp.parse_pack(_pack(color=bad))


def test_cli_export_refuses_private_or_unknown_bots():
    with _snapshot([_row("ally")]), pytest.raises(bp.PresetError, match="not found or private.*secret"):
        preset_cli._export(MagicMock(), ["ally", "secret"], "mine", "Mine")


@pytest.mark.parametrize("prompt", [
    "Call https://example.test/hook when done.",
    "Ask the owner at someone@example.test.",
    "The NAS is at 10.1.2.3.",
    "Deploy to build.lan when asked.",
    "Use key sk-abcdefghijklmnopqrstuvwx for that.",
    "password: hunter2",
    "token aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3z",
    "Notes live in /srv/team/notes.",
    "Logs are under ~/work/logs.",
    "The API is on gateway:8443.",
    "Talk to ci.build.example for builds.",
])
def test_cli_export_refuses_addresses_and_secret_looking_text(prompt):
    with _snapshot([_row("ally", prompt=prompt)]), pytest.raises(bp.PresetError, match="ally: system_prompt contains"):
        preset_cli._export(MagicMock(), ["ally"], "mine", "Mine")


def test_export_snapshot_excludes_private_in_one_read_only_statement():
    sql = str(preset_source.SELECTED_PROFILES)
    assert "include_in_global_search" in sql and "NOT EXISTS" in sql and "ANY(:slugs)" in sql
    assert preset_source.EXPORTABLE_PROFILES in str(preset_source.ELIGIBLE_PROFILES)
    engine = MagicMock()
    conn = engine.connect.return_value.execution_options.return_value.__enter__.return_value
    conn.execute.return_value.mappings.return_value.all.return_value = [{"slug": "ally"}]
    conn.execute.return_value.__iter__.return_value = iter([])
    with patch("llm_bawt.utils.db.build_engine_from_config", return_value=engine):
        preset_cli._read_snapshot(MagicMock(), ["ally", "excluded"])
    engine.connect.return_value.execution_options.assert_called_once_with(
        isolation_level="REPEATABLE READ", postgresql_readonly=True)
    conn.begin.assert_called_once()
    params = conn.execute.call_args_list[0].args[1]
    assert set(params["private"]) >= {"private"} and params["slugs"] == ["ally", "excluded"]
    # Join only the eligible bots, and use source role data, not coded names.
    tag_sql = str(preset_source.ROLE_ASSIGNMENTS)
    assert "bot_tag_catalog" in tag_sql and "c.kind = 'role'" in tag_sql
    assert conn.execute.call_args_list[1].args[1] == {"slugs": ["ally"]}
    engine.dispose.assert_called_once()


def test_route_refusal_is_reported_as_failed_not_as_an_existing_bot(crew_catalog):
    with _fakes(refuse={"critic"}) as f:
        body = _client().post("/v1/setup/bot-presets",
                              json={"selection": ["stock/critic", "stock/builder"]}).json()
    assert body["ok"] is False
    builder, critic = body["results"]  # catalog order
    assert critic["action"] == "failed" and "not connected" in critic["reason"]
    assert builder["action"] == "created" and [p["slug"] for p in f.created] == ["builder"]


def test_usable_endpoints_follow_the_route_gate_rule():
    path = lambda key, auth: SimpleNamespace(key=key, auth_mechanism=auth, vendor="Anthropic")  # noqa: E731
    eps = [SimpleNamespace(id=1, ref="a@oauth", access_path=path("oauth", "oauth")),
           SimpleNamespace(id=2, ref="b@expired", access_path=path("expired", "api_key")),
           SimpleNamespace(id=3, ref="c@local", access_path=path("local", "none")),
           SimpleNamespace(id=4, ref="d@untracked", access_path=path("untracked", "api_key"))]
    config = MagicMock()
    config.ensure_model_catalog.return_value.endpoints.return_value = eps
    connections = {"oauth": {"state": "ok", "connected": True},
                   "expired": {"state": "expired", "connected": True}}
    with patch.object(setup_preset_state, "harness_for_agent_backend", return_value="claude"), \
            patch.object(setup_preset_state, "access_path_connections", return_value=connections):
        assert [c.endpoint_id for c in setup_preset_state.usable_endpoints(config)] == [1, 3]


def test_pack_requires_emoji_icon_and_text_description():
    with pytest.raises(bp.PresetError, match="emoji"):
        bp.parse_pack(_pack(icon="/a.png"))
    with pytest.raises(bp.PresetError, match="must be text"):
        bp.parse_pack({**_pack(), "description": {"nested": "token=abc"}})
    stored = bp.merge_pack([], bp.parse_pack(_pack(icon="🧪", avatar="https://x.test/a.png")))
    assert "avatar" not in stored[0]["presets"][0] and stored[0]["presets"][0]["icon"] == "🧪"


@pytest.fixture
def lineup_catalog(tmp_path, monkeypatch):
    """A coder that sorts before the coordinator (TASK-3012)."""
    target = tmp_path / "setup_catalog.json"
    profiles = [{"key": slug, "slug": slug, "name": slug.title(), "summary": "Does a thing.",
                 "system_prompt": "Be useful.", "role": "Assistant", "tags": tags, "recommended": True}
                for slug, tags in (("ada", ["coder"]), ("bea", ["reviewer"]), ("zed", ["coordinator"]))]
    roles = {slug: {"slug": slug, "name": slug.title()} for slug in ("coder", "reviewer", "coordinator")}
    assert stage_catalog(lambda: SetupSeedSnapshot({"ada", "bea", "zed"}, profiles, roles, set()), target)
    monkeypatch.setattr(bp, "GENERATED_CATALOG", target)
    monkeypatch.setattr(routes, "install_missing_roles", MagicMock())
    return target


@pytest.mark.parametrize("voice", [True, False])
def test_coordinator_is_created_first_and_speaks_when_voice_installed(voice, lineup_catalog):
    with _fakes(voice=voice) as f:
        body = _client().post("/v1/setup/bot-presets",
                              json={"selection": ["stock/ada", "stock/zed"]}).json()
    assert [r["slug"] for r in body["results"]] == ["zed", "ada"]
    assert [p["slug"] for p in f.created] == ["zed", "ada"]
    assert f.default_bot.call_args.args[1] == "zed"
    assert [p["tts_mode"] for p in f.created] == [voice, False]
    assert body["open_bot"] == "zed" and body["coordinator_missing"] is False


_TEAM = ["stock/ada", "stock/bea", "stock/zed"]


def test_refused_coordinator_stops_setup_until_a_retry(lineup_catalog):
    """TASK-4069: the reviewer runs on a second provider. When the main one refused
    the coordinator and the coder, the reviewer was the only bot created, became
    the default and got the first chat."""
    usable = [*_USABLE, bp.EndpointChoice(9, "m@openai", "openai")]
    body = {"selection": _TEAM, "endpoints": {"stock/bea": 9}}
    settings, profiles = _Settings(), _Profiles()
    with _fakes(settings, profiles, usable, refuse=("zed", "ada"), required=True, coordinators=("zed",),
                voice=True) as f:
        first = _client().post("/v1/setup/bot-presets", json=body).json()
    assert f.created == []
    f.default_bot.assert_not_called()
    assert [(r["slug"], r["action"]) for r in first["results"]] == [
        ("zed", "failed"), ("ada", "blocked"), ("bea", "blocked")]
    assert "Waiting for your coordinator" in first["results"][1]["reason"]
    assert first["open_bot"] is None and first["coordinator_missing"] is True
    with _fakes(settings, profiles, usable, required=True, coordinators=("zed",), voice=True) as f:
        again = _client().post("/v1/setup/bot-presets", json=body).json()
    assert again["ok"] and again["open_bot"] == "zed" and not again["coordinator_missing"]
    assert [(p["slug"], p["tts_mode"]) for p in f.created] == [("zed", True), ("ada", False), ("bea", False)]
    f.default_bot.assert_called_once()


@pytest.mark.parametrize("selection", [["stock/ada"], []])
def test_new_install_without_a_chosen_coordinator_gets_one(selection, lineup_catalog):
    """The installer, an old browser snapshot or an API caller can all leave it out."""
    with _fakes(required=True, coordinators=("zed",)) as f:
        client = _client()
        saved = client.put("/v1/setup/bot-presets", json={"selection": selection}).json()
        body = client.post("/v1/setup/bot-presets", json={"selection": selection}).json()
    assert saved["selection"] == [*selection, "stock/zed"] and saved["coordinator_required"] is True
    flags = {p["slug"]: p["coordinates"] for p in saved["packs"][0]["presets"]}
    assert flags == {"ada": False, "bea": False, "zed": True}
    assert [p["slug"] for p in f.created][0] == "zed" and body["open_bot"] == "zed"


def test_existing_install_is_not_given_a_coordinator(lineup_catalog):
    with _fakes(profiles=_Profiles({"mine"})) as f:
        body = _client().post("/v1/setup/bot-presets", json={"selection": ["stock/ada"]}).json()
    assert body["selection"] == ["stock/ada"] and body["open_bot"] == "ada"
    assert [p["slug"] for p in f.created] == ["ada"]


@pytest.mark.parametrize("selection", [["stock/ada"], _TEAM])
def test_retry_opens_the_coordinator_already_created(selection, lineup_catalog):
    with _fakes(profiles=_Profiles({"zed"}), required=True, coordinators=("zed",), voice=True) as f:
        body = _client().post("/v1/setup/bot-presets", json={"selection": selection}).json()
    assert body["open_bot"] == "zed"
    assert not any(p["tts_mode"] for p in f.created)
    if selection == _TEAM:
        assert f.default_bot.call_args.args[1] == "zed"


def test_another_bot_on_the_coordinators_id_asks_for_a_new_name(lineup_catalog):
    with _fakes(profiles=_Profiles({"zed"}), required=True) as f:
        client = _client()
        body = client.post("/v1/setup/bot-presets", json={"selection": _TEAM}).json()
        assert f.created == [] and body["coordinator_missing"] is True
        assert body["results"][0]["code"] == "name_taken"
        renamed = client.post("/v1/setup/bot-presets", json={
            "selection": _TEAM, "identities": {"stock/zed": {"name": "Max"}}}).json()
    assert renamed["open_bot"] == "max"


def test_a_deleted_bots_id_is_blocked_in_the_plan_and_a_new_name_creates_it(crew_catalog):
    """TASK-5054"""
    with _fakes(retained={"critic"}) as f:
        client = _client()
        [planned] = client.put("/v1/setup/bot-presets", json={"selection": ["stock/critic"]}).json()["plan"]
        assert (planned["action"], planned["code"]) == ("blocked", "name_taken")
        assert planned["reason"] == "Its data is still here."
        [refused] = client.post("/v1/setup/bot-presets").json()["results"]
        assert refused["action"] == "blocked" and f.created == []
        client.post("/v1/setup/bot-presets", json={
            "selection": ["stock/critic"], "identities": {"stock/critic": {"name": "Max"}}})
    assert [p["slug"] for p in f.created] == ["max"]


def test_shipped_catalog_always_offers_a_coordinator():
    with _fakes(required=True):
        body = _client().get("/v1/setup/bot-presets").json()
    offered = [p for pack in body["packs"] for p in pack["presets"]]
    chosen = [p for p in offered if p["ref"] in body["selection"]]
    assert any(p["coordinates"] for p in chosen)


def test_setup_rename_sets_the_bot_id_not_just_the_name(crew_catalog):
    """TASK-3025: renaming 'builder' to 'Cool Guy' must create bot 'cool-guy'."""
    identities = {"stock/builder": {"name": "Cool Guy", "avatar": "😎"},
                  "stock/critic": {"name": "🦊"}}  # no usable ID: keeps 'critic'
    with _fakes() as f:
        body = _client().post("/v1/setup/bot-presets", json={
            "selection": ["stock/builder", "stock/critic"], "identities": identities}).json()
        again = _client().post("/v1/setup/bot-presets", json={
            "selection": ["stock/builder"], "identities": identities}).json()
    made = {p["slug"]: p for p in f.created}
    assert set(made) == {"cool-guy", "critic"}
    assert made["cool-guy"]["name"] == "Cool Guy" and made["cool-guy"]["avatar"] == "😎"
    assert made["critic"]["name"] == "🦊"
    # The starting prompt introduces the bot by its new name, whole words only.
    assert made["cool-guy"]["system_prompt"] == "You are a builder."
    assert made["critic"]["system_prompt"] == "You are a critic."
    assert {r["ref"]: (r["slug"], r["action"]) for r in body["results"]} == {
        "stock/builder": ("cool-guy", "created"), "stock/critic": ("critic", "created")}
    assert [(r["slug"], r["action"]) for r in again["results"]] == [("cool-guy", "skip")]


def test_setup_rename_replaces_the_preset_name_in_its_prompt():
    preset = bp.BotPreset(pack="stock", key="alpha", slug="alpha", name="Alpha", role="r", summary="s",
                          system_prompt="You are Alpha. Alpha's job: review. Alphabet and alpha-x stay.")
    renamed = bp.with_identities({preset.ref: preset}, {preset.ref: {"name": "Nimbus"}})[preset.ref]
    assert (renamed.slug, renamed.name) == ("nimbus", "Nimbus")
    assert renamed.system_prompt == "You are Nimbus. Nimbus's job: review. Alphabet and alpha-x stay."


def test_setup_rename_onto_another_chosen_bot_is_refused(crew_catalog):
    with _fakes() as f:
        res = _client().post("/v1/setup/bot-presets", json={
            "selection": ["stock/builder", "stock/critic"],
            "identities": {"stock/builder": {"name": "Critic!"}}})
    assert res.status_code == 400 and "critic" in res.json()["detail"]
    assert f.created == []


def test_slug_for_name_matches_the_wizard():
    assert bp.slug_for_name("  Cool Guy ") == "cool-guy"
    assert bp.slug_for_name("Snarky_Poo") == "snarky_poo"
    assert bp.slug_for_name("Zoë's Café") == "zoes-cafe"
    assert bp.slug_for_name("X") == "" and bp.slug_for_name("🦊") == ""
    assert len(bp.slug_for_name("long name " * 10)) == bp.MAX_BOT_SLUG
