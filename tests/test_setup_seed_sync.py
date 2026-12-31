"""Generated stock catalog stages deterministically and fails closed (TASK-2516)."""
import json
from dataclasses import replace

import pytest

from llm_bawt.seeding import setup_seed_sync
from llm_bawt.seeding.bot_presets import GENERATED_CATALOG, PresetError
from llm_bawt.seeding.setup_live_source import LiveSetupSource
from llm_bawt.seeding.setup_seed_sync import (
    SetupSeedSnapshot, live_setup_snapshot, personality_problem, render_catalog, stage_catalog,
)


def bot(slug, *roles, **extra):
    return {"key": slug, "slug": slug, "name": slug.title(), "role": "Assistant",
            "summary": "Describes useful work.", "system_prompt": "Be useful.",
            "tags": list(roles), **extra}


def role(slug, **extra):
    return {"slug": slug, "name": slug.title(), "description": "Reviews work.", **extra}


def test_sync_uses_full_source_snapshot_and_tracks_add_edit_remove(tmp_path):
    target = tmp_path / "generated.json"
    roles = {"audit": role("audit", prompt_key="role.audit", capabilities=["example_grant"]),
             "coach": role("coach")}
    before = SetupSeedSnapshot({"first", "second"},
                               [bot("second", "coach"), bot("first", "audit", endpoint_id=88)],
                               roles, {"role.audit"})
    assert stage_catalog(lambda: before, target)
    original = target.read_bytes()
    assert not stage_catalog(lambda: replace(before, bots=list(reversed(before.bots))), target)
    assert target.read_bytes() == original
    initial = json.loads(original)
    assert [entry["slug"] for entry in initial["presets"]] == ["first", "second"]
    assert [(entry["slug"], entry["prompt_key"]) for entry in initial["roles"]] == [
        ("audit", "role.audit"), ("coach", None),
    ]
    assert b"example_grant" not in original and b"endpoint_id" not in original

    edited = SetupSeedSnapshot({"first", "third"},
                               [bot("third", "triage"), bot("first", "audit", name="Edited")],
                               {**roles, "audit": role("audit", prompt_key="role.audit2"),
                                "triage": role("triage")}, {"role.audit2"})
    assert stage_catalog(lambda: edited, target)
    updated = json.loads(target.read_bytes())
    assert [(entry["slug"], entry["name"]) for entry in updated["presets"]] == [
        ("first", "Edited"), ("third", "Third"),
    ]
    assert [(entry["slug"], entry["prompt_key"]) for entry in updated["roles"]] == [
        ("audit", "role.audit2"), ("triage", None),
    ]


def test_role_assignment_order_and_duplicates_do_not_change_catalog(tmp_path):
    target = tmp_path / "generated.json"
    roles = {"audit": role("audit"), "triage": role("triage")}
    snapshot = SetupSeedSnapshot({"first"}, [bot("first", "triage", "audit", "audit")], roles, set())
    assert stage_catalog(lambda: snapshot, target)
    assert not stage_catalog(lambda: replace(snapshot, bots=[bot("first", "audit", "triage")]), target)
    assert json.loads(target.read_bytes())["presets"][0]["tags"] == ["audit", "triage"]


@pytest.mark.parametrize("failure", ["source", "partial", "blocked_prompt", "private_text"])
def test_failed_or_held_catalog_keeps_last_good_bytes(tmp_path, failure):
    target = tmp_path / "generated.json"
    existing = SetupSeedSnapshot({"first"}, [bot("first", "audit")],
                                 {"audit": role("audit", prompt_key="role.audit")}, {"role.audit"})
    assert stage_catalog(lambda: existing, target)
    prior = target.read_bytes()

    def read():
        if failure == "source":
            raise ConnectionError("source unavailable")
        if failure == "partial":
            return replace(existing, eligible_slugs={"first", "missing"})
        if failure == "blocked_prompt":
            return replace(existing, portable_prompt_keys=set())
        return replace(existing, bots=[bot("first", "audit", summary="Don't share user@example.test")])

    with pytest.raises((ConnectionError, PresetError)) as exc:
        stage_catalog(read, target)
    assert "user@example.test" not in str(exc.value)
    assert target.read_bytes() == prior
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("field", ["bot", "role"])
def test_install_terms_hold_candidate_without_echoing_term(tmp_path, field):
    target = tmp_path / "generated.json"
    first = SetupSeedSnapshot({"first"}, [bot("first", "audit")], {"audit": role("audit")}, set())
    assert stage_catalog(lambda: first, target)
    prior = target.read_bytes()
    private = "ExampleInternalProject"
    held = (replace(first, bots=[bot("first", "audit", summary=f"Reviews {private}.")]) if field == "bot"
            else replace(first, roles={"audit": role("audit", description=f"Reviews {private}.")}))
    with pytest.raises(PresetError, match="contains an installation-specific term") as exc:
        stage_catalog(lambda: held, target, install_terms=[private])
    assert private not in str(exc.value)
    assert target.read_bytes() == prior


def test_complete_empty_roster_can_remove_last_bot_and_its_roles(tmp_path):
    target = tmp_path / "generated.json"
    assert stage_catalog(lambda: SetupSeedSnapshot({"first"}, [bot("first")], {}, set()), target)
    assert stage_catalog(lambda: SetupSeedSnapshot(set(), [], {}, set()), target)
    doc = json.loads(target.read_bytes())
    assert doc["presets"] == doc["roles"] == []


def test_held_bot_is_reported_by_kind_and_left_out_when_collected(tmp_path):
    target = tmp_path / "generated.json"
    snapshot = SetupSeedSnapshot({"first", "second", "third"},
                                 [bot("first"), bot("second", system_prompt="See https://example.test/x"),
                                  bot("third", system_prompt="")], {}, set())
    held = {}
    assert stage_catalog(lambda: snapshot, target, held=held)
    assert [p["slug"] for p in json.loads(target.read_bytes())["presets"]] == ["first"]
    assert held == {"second": ["system_prompt contains a URL"],
                    "third": ["fields do not fit the preset schema (empty prompt, length or format)"]}
    assert "example.test" not in json.dumps(held)
    # A reader that drops a bot entirely is still a roster mismatch, not a hold.
    with pytest.raises(PresetError, match="does not match the complete eligible set"):
        stage_catalog(lambda: replace(snapshot, eligible_slugs={"first", "second", "third", "gone"}),
                      target, held={})


def test_live_projection_keeps_real_identity_and_portable_assets():
    source = LiveSetupSource(
        [{"slug": "pilot", "name": "Pilot", "description": "Covers for the other coordinator.",
          "system_prompt": "  Steer the work.  ",
          "avatar": "🦊", "color": "#123abc", "roles": ["steer"]},
         {"slug": "plain", "name": None, "description": "House jargon.", "system_prompt": "Be plain.",
          "avatar": "uploads/face.png", "color": "rgb(1,2,3)", "roles": ["wordy"]}],
        {"steer": {"slug": "steer", "name": "Steerer", "description": "Keeps work moving.", "color": None,
                   "prompt_key": "role.steer"},
         "wordy": {"slug": "wordy", "name": "Wordy", "description": "x" * 450, "color": None,
                   "prompt_key": None}})
    snap = live_setup_snapshot(source, {"role.steer"})
    pilot, plain = snap.bots
    assert (pilot["name"], pilot["role"], pilot["summary"], pilot["system_prompt"], pilot["icon"],
            pilot["color"], pilot["tags"]) == ("Pilot", "Steerer", "Keeps work moving.", "Steer the work.",
                                               "🦊", "#123abc", ["steer"])
    assert (plain["name"], plain["role"], plain["icon"], plain["color"]) == ("plain", "Wordy", "", None)
    assert len(plain["summary"]) == 400 and plain["summary"].endswith("…")
    assert snap.eligible_slugs == {"pilot", "plain"}
    assert snap.roles["steer"]["prompt_key"] == "role.steer"


def test_several_roles_present_the_one_fewest_bots_hold():
    def profile(slug, *roles):
        return {"slug": slug, "name": slug.title(), "description": None, "system_prompt": "Be useful.",
                "avatar": None, "color": None, "roles": list(roles)}

    def definition(slug, description):
        return {"slug": slug, "name": slug.title(), "description": description, "color": None, "prompt_key": None}

    source = LiveSetupSource(
        [profile("head", "coordinator", "lead", "reviewer"), profile("aide", "coordinator"),
         profile("check", "reviewer"), profile("both", "coordinator", "reviewer")],
        {"coordinator": definition("coordinator", "Keeps work moving."),
         "lead": definition("lead", "Sets direction."),
         "reviewer": definition("reviewer", "Reviews work.")})
    bots = {b["slug"]: b for b in live_setup_snapshot(source, set()).bots}
    assert (bots["head"]["role"], bots["head"]["summary"]) == ("Lead", "Sets direction.")
    assert bots["head"]["tags"] == ["coordinator", "lead", "reviewer"]
    # Equally common roles fall back to alphabetical order.
    assert bots["both"]["role"] == "Coordinator"


def _one_bot(prompt, *roles):
    definitions = {role: {"slug": role, "name": role.title(), "description": "Does the work.",
                          "color": None, "prompt_key": None} for role in roles}
    return LiveSetupSource([{"slug": "solo", "name": "Solo", "description": "The odd one out. No tools.",
                             "system_prompt": prompt, "avatar": None, "color": None,
                             "roles": list(roles)}], definitions)


_OTHERS = "You are Solo. Send that to one of your siblings."
_HISTORY = "You are Solo, the OG here. Graduated from chatbot to agent, building the site since the beginning."


@pytest.mark.parametrize("roles", [(), ("coder",), ("coordinator",), ("lead",)])
@pytest.mark.parametrize("prompt", [_OTHERS, _HISTORY])
def test_a_personality_that_only_fits_here_ships_its_roles_starter_one(prompt, roles):
    source = _one_bot(prompt, *roles)
    (preset,) = live_setup_snapshot(source, set()).bots
    assert preset["system_prompt"].startswith("You are Solo, ")
    assert "{" not in preset["system_prompt"] and not personality_problem(preset["system_prompt"])


@pytest.mark.parametrize(("prompt", "problem"), [
    ("Ask the primary coordinator.", "describes other bots"), (_HISTORY, "tells the bot's own history")])
def test_without_a_starter_personality_the_bot_is_held(prompt, problem):
    held = {}
    render_catalog(live_setup_snapshot(_one_bot(prompt, "audit"), set()), held=held)
    assert problem in held["solo"][0]


@pytest.mark.parametrize("text", [
    "You were the first agent on this site.", "You have been here longer than anyone.",
    "You've been running this place since day one.", "You used to be a chatbot.", "You are the original assistant.",
    "You were called Solo until March 3, 2025, so older messages use that name.", "Your old name was Solo.",
    "You started as a test bot, named yourself and stayed."])
def test_a_personality_that_tells_its_own_history_is_recognised(text):
    assert personality_problem(text) == "tells the bot's own history"


@pytest.mark.parametrize("text", [
    "Get the plan right from the start.", "Read what changed since the start of the task.",
    "Your session restarts often, so write down what you found.", "Fix the original bug first.",
    "Finish the task you have been working on.", "Hand it to the first bot that is free.",
    "If you were called by another bot, answer it before you finish."])
def test_ordinary_instructions_are_not_history(text):
    assert personality_problem(text) is None


def test_a_bot_without_a_role_does_not_ship_this_installations_description():
    (preset,) = live_setup_snapshot(_one_bot("Be useful."), set()).bots
    assert preset["system_prompt"] == "Be useful."
    assert "tools" not in preset["summary"].lower() and "odd one out" not in preset["summary"]


def test_regenerating_the_catalog_keeps_who_setup_suggests_first(tmp_path, monkeypatch):
    shipped = tmp_path / "shipped.json"
    shipped.write_text(json.dumps({"presets": [{"slug": "solo", "recommended": True}, {"slug": "gone", "recommended": True}]}))
    monkeypatch.setattr(setup_seed_sync, "GENERATED_CATALOG", shipped)
    catalog = json.loads(render_catalog(live_setup_snapshot(_one_bot("Be useful."), set())))
    assert [(p["slug"], p["recommended"]) for p in catalog["presets"]] == [("solo", True)]
    shipped.write_text(json.dumps({"presets": [{"slug": "solo"}]}))
    (preset,) = live_setup_snapshot(_one_bot("Be useful."), set()).bots
    assert "recommended" not in preset


def test_no_shipped_starter_only_fits_here():
    presets = json.loads(GENERATED_CATALOG.read_text())["presets"]
    assert [p["slug"] for p in presets if personality_problem(p["system_prompt"])] == []
    assert not personality_problem("Use the backup coordinator, if there is one.")
