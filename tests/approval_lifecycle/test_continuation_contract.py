"""Exact authorization requires complete continuation inputs, not UI previews."""
import json
from types import SimpleNamespace

import pytest

from llm_bawt.service.approval_continuations import build_continuation_prompt, build_respond_prompt


def test_approved_subject_is_not_truncated():
    command = "printf " + "x" * 1000
    assert command in build_continuation_prompt(True, command, "Bash")


def test_approved_continuation_carries_all_original_arguments():
    arguments = {"command": "printf " + "x" * 1000, "timeout": 100, "cwd": "/repo"}
    prompt = build_continuation_prompt(
        True, "short policy field", "Bash", tool_arguments_json=json.dumps(arguments),
    )
    assert json.dumps(arguments, ensure_ascii=False, sort_keys=True) in prompt


def test_all_continuation_guidance_resolves_from_registry_at_call_time(monkeypatch):
    from llm_bawt.prompts.definitions import DEFAULT_PROMPT_DEFINITIONS

    keys = {"approvals.approved_guidance", "approvals.denied_guidance",
            "approvals.responded_guidance", "approvals.no_response_guidance",
            "approvals.mcp_result_guidance", "approvals.continuation_reset_guidance"}
    assert keys <= DEFAULT_PROMPT_DEFINITIONS.keys()
    for key in keys:
        assert DEFAULT_PROMPT_DEFINITIONS[key].default_body()

    class Resolver:
        def resolve(self, key, *, scope_type, scope_id):
            assert scope_type == "bot" and scope_id == "test-bot"
            message = "{message}" if key == "approvals.responded_guidance" else ""
            return SimpleNamespace(body=f"registry:{key}:{{shown}}:{message}\n{{tool_name}}")

    monkeypatch.setattr("llm_bawt.prompts.registry.get_prompt_resolver", lambda: Resolver())
    assert build_continuation_prompt(True, "call", "Bash", bot_id="test-bot").startswith("registry:approvals.approved_guidance:call:\n")
    assert build_continuation_prompt(False, "call", "Bash", bot_id="test-bot").startswith("registry:approvals.denied_guidance:call:\n")
    assert build_respond_prompt("ok", "call", "Bash", bot_id="test-bot").startswith("registry:approvals.responded_guidance:call:ok\n")
    assert build_respond_prompt("", "call", "Bash", bot_id="test-bot").startswith("registry:approvals.no_response_guidance:call:\n")


def _saved_guidance(monkeypatch, body):
    resolver = SimpleNamespace(resolve=lambda key, **scope: SimpleNamespace(body=body))
    monkeypatch.setattr("llm_bawt.prompts.registry.get_prompt_resolver", lambda: resolver)


@pytest.mark.parametrize("approved", [True, False])
def test_edited_approval_guidance_cannot_drop_original_arguments(monkeypatch, approved):
    _saved_guidance(monkeypatch, "Instruction without the original call")
    prompt = build_continuation_prompt(approved, "short", "Bash", tool_arguments_json='{"command": "full"}')
    assert ('{"command": "full"}' if approved else "short") in prompt and "Instruction without" not in prompt


@pytest.mark.parametrize("body", ["edited {shown}", "edited {message}"])
def test_edited_response_guidance_cannot_drop_original_request_or_reply(monkeypatch, body):
    _saved_guidance(monkeypatch, body)
    prompt = build_respond_prompt("the reply", "the request", "Bash")
    assert "the reply" in prompt and "the request" in prompt and "edited" not in prompt


@pytest.mark.parametrize(
    ("kind", "build"),
    [
        ("approved", lambda: build_continuation_prompt(True, "call", "Bash")),
        ("denied", lambda: build_continuation_prompt(False, "call", "Bash")),
        ("responded", lambda: build_respond_prompt("reply", "call", "Bash")),
        ("reviewed", lambda: build_respond_prompt("", "call", "Bash")),
    ],
)
def test_harness_continuation_has_structural_metadata_without_changing_legacy_opening(kind, build):
    content = build()
    assert content.startswith("[The user ")
    marker, metadata = content.rsplit("\n", 2)[1:]
    assert marker == "[LLM_BAWT_HARNESS_CONTINUATION_V1]"
    assert json.loads(metadata) == {"kind": kind, "tool_name": "Bash"}


@pytest.mark.parametrize("required,action", [(True, "require_approval"), (None, "require_approval"), (False, "allow")])
def test_preview_explains_catalog_owned_ops_approval(monkeypatch, required, action):

    from llm_bawt.ops.approval_prompt import DEFAULT_PROMPT
    from llm_bawt.service.routes import approval_policies, ops

    operation = SimpleNamespace(
        enabled=True, soft_deleted_at=None, approval_required=required,
        risk_level="medium", args_schema_json="{}", approval_prompt_prefix=None,
    )
    looked_up = []

    def lookup(slug):
        looked_up.append(slug)
        return operation

    monkeypatch.setattr(ops, "_service", lambda: SimpleNamespace(
        store=SimpleNamespace(get_operation_by_slug=lookup)))
    monkeypatch.setattr(approval_policies, "_store", lambda: pytest.fail("ops preview read legacy policies"))
    result = approval_policies.preview_policy(approval_policies.PolicyPreview(
        backend="mcp", tool_name="ops_run",
        tool_input={"operation": "fixture.restart"}, policies=[]))
    assert looked_up == ["fixture.restart"]
    assert result["action"] == action
    assert result["policy_id"] is None
    assert result["prompt"] == DEFAULT_PROMPT
    assert result["reason"] == "Operation catalog approval setting; target-specific safety guards still apply"


def test_ops_preview_rejects_missing_operation_before_catalog_lookup(monkeypatch):
    from fastapi import HTTPException

    from llm_bawt.service.routes import approval_policies, ops

    monkeypatch.setattr(ops, "_service", lambda: pytest.fail("invalid preview read catalog"))
    with pytest.raises(HTTPException) as error:
        approval_policies.preview_policy(approval_policies.PolicyPreview(
            backend="mcp", tool_name="ops_run", tool_input={}, policies=[]))
    assert error.value.status_code == 422
    assert error.value.detail == "Invalid ops_run arguments"
