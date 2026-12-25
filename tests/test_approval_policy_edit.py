"""A rule's optional texts can be emptied, and a partial edit leaves the rest alone."""

from sqlalchemy.pool import StaticPool
from sqlmodel import create_engine

from llm_bawt.service.routes.approval_policies import PolicyUpsert

from tests.approval_tables import approval_store


def test_null_clears_optional_text_and_other_fields_stay():
    store = approval_store(create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}))
    row = store.create(PolicyUpsert(
        tool_name="Bash", matcher_type="regex", pattern="rm", category="files", approval_prompt="Sure?", enabled=False,
    ).writable())

    kept = store.update(row.id, PolicyUpsert(order=5, pattern=None).writable())
    assert (kept.category, kept.approval_prompt, kept.pattern, kept.enabled) == ("files", "Sure?", "rm", False)

    cleared = store.update(row.id, PolicyUpsert.model_validate({"category": None, "approval_prompt": None}).writable())
    assert (cleared.category, cleared.approval_prompt, cleared.order_index) == (None, None, 5)
