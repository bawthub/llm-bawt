"""TASK-2725 step 5: recalling companion moments into a turn."""

from datetime import date, datetime, timedelta
from types import SimpleNamespace

from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_manifest import PROMPT_MANIFEST
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.memory import companion_recall as cr

NOW = datetime(2026, 12, 2, 18)


def _m(id, what, **kw):
    base = {"id": id, "what": what, "kind": "joy", "when_happened": None, "told_at": NOW - timedelta(days=30),
            "significance": 7, "arousal": 0.5, "sensitivity": "normal", "follow_up_after": None,
            "last_mentioned_at": None, "status": "active"}
    return {**base, **kw}


DOG = _m("dog", "Their dog Biscuit had surgery and pulled through.")
DAD = _m("dad", "They told me their father died in March after a long illness.", kind="loss",
         sensitivity="tender", significance=9, when_happened=date(2026, 3, 14))


def test_user_message_triggers_and_unrelated_moments_stay_out():
    assert [o.moment["id"] for o in cr.select([DOG, DAD], "Biscuit is limping again", NOW)] == ["dog"]
    assert cr.select([DOG, DAD], "what's a good pasta recipe?", NOW) == []


def test_at_most_two_and_muted_never():
    many = [_m(f"b{i}", f"Biscuit thing {i}") for i in range(4)] + [
        _m("muted", "Biscuit muted", status="muted")]
    offers = cr.select(many, "Biscuit", NOW)
    assert len(offers) == 2 and "muted" not in {o.moment["id"] for o in offers}


def test_tender_cooldown_unless_user_brings_it_up():
    recent = {**DAD, "last_mentioned_at": NOW - timedelta(days=3)}
    # A passing word match doesn't reopen a tender memory inside the cooldown...
    assert 0 < cr.relevance("my father in law visits soon", DAD["what"]) < cr.BROUGHT_UP
    assert cr.select([recent], "my father in law visits soon", NOW) == []
    assert cr.select([recent], "long day", NOW) == []
    # ...but the user talking about it does.
    offers = cr.select([recent], "I keep thinking about my father, the illness, how he died", NOW)
    assert [o.moment["id"] for o in offers] == ["dad"] and offers[0].tender
    # After the cooldown a relevant mention offers it again.
    old = {**DAD, "last_mentioned_at": NOW - timedelta(days=cr.TENDER_COOLDOWN_DAYS + 1)}
    assert cr.select([old], "thinking about my father", NOW)


def test_conditions_offer_without_a_match():
    interview = _m("job", "Job interview at a startup on Friday.", kind="open_thread",
                   follow_up_after=date(2026, 11, 28))
    offers = cr.select([interview, DOG], "hey", NOW)
    assert [(o.moment["id"], o.reasons) for o in offers] == [("job", ["follow_up"])]
    asked = {**interview, "last_mentioned_at": datetime(2026, 11, 29)}
    assert cr.select([asked], "hey", NOW) == []
    year_ago = {**DAD, "when_happened": date(2025, 12, 3)}
    assert [o.reasons for o in cr.select([year_ago], "hey", NOW)] == [["anniversary"]]
    assert cr.select([{**year_ago, "last_mentioned_at": NOW}], "hey", NOW) == []
    assert not cr.is_anniversary({**year_ago, "significance": 5}, NOW.date())


def test_render_marks_tender_and_reasons():
    body = cr.render(cr.select([DAD], "thinking about my father and his illness", NOW))
    assert body.startswith("## Things you remember with them")
    assert "[14 Mar 2026] They told me their father died" in body and "tender, let them lead" in body
    assert cr.render([]) == ""


class _Bot(PromptSectionsMixin):
    def __init__(self, companion):
        self.bot = SimpleNamespace(requires_memory=True)
        self.bot_id = "dash"
        self.user_id = "sam"
        self.config = SimpleNamespace()
        self._db_available = True
        self._settings = {"companion_memory": companion}

    def _resolve_setting(self, key, default=None):
        return self._settings.get(key, default)


def test_section_uses_the_user_message_and_only_for_companions(monkeypatch):
    spec = next(s for s in PROMPT_MANIFEST if s.name == "companion_moments")
    assert spec.applies_to == ("chat",)
    seen = []
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _c: "engine")
    monkeypatch.setattr(cr, "recall", lambda engine, bot, user, message, now: seen.append((user, message)) or
                        [cr.Offer(DOG, 1.0, ["relevant"])])
    builder = PromptBuilder()
    bot = _Bot(True)
    bot._sec_companion_moments(builder, "Biscuit update")
    # Moments ride the per-turn context block on the user message, not the system prompt.
    assert dict(builder._sections) == {}
    assert seen == [("sam", "Biscuit update")] and "Biscuit" in bot._turn_context_block()
    assert bot._companion_offers[0].moment["id"] == "dog"
    off = _Bot(False)
    off._sec_companion_moments(PromptBuilder(), "Biscuit")
    assert seen == [("sam", "Biscuit update")] and off._companion_offers == []


def test_only_a_sent_turn_marks_its_moments_as_offered(monkeypatch):
    marked = []
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _c: "engine")
    monkeypatch.setattr(cr, "recall", lambda *_args: [cr.Offer(DOG, 1.0, ["follow_up"])])
    monkeypatch.setattr(cr, "mark_offered", lambda _engine, bot, ids, _now: marked.append((bot, ids)))
    bot = _Bot(True)
    bot._sec_companion_moments(PromptBuilder(), "Biscuit")  # all the config inspector runs
    assert marked == []
    bot._mark_companion_offers()
    assert marked == [("dash", ["dog"])]
