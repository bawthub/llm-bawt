"""TASK-4728: key, email and video cards are titled in plain words."""
import json

import pytest

from llm_bawt.approvals.gated_titles import gated_title
from llm_bawt.approvals.models import ToolApprovalRequest
from llm_bawt.mcp_server.tool_gates import GATED_TOOLS

KEY = {"provider": "Sample API", "key_name": "Account 1"}


@pytest.mark.parametrize(("tool", "arguments", "title"), [
    ("provider_key", {"planned": {**KEY, "action": "add", "new_key": {"last4": "WXYZ"}}},
     'Add Sample API key "Account 1" (ends WXYZ)'),
    ("provider_key", {"planned": {**KEY, "action": "replace", "now": {"last4": "OLD1"}, "new_key": {"last4": "WXYZ"}}},
     'Replace Sample API key "Account 1" (new key ends WXYZ)'),
    ("provider_key", {"planned": {**KEY, "action": "rename", "now": {"last4": "OLD1"}, "new_name": "Work"}},
     'Rename Sample API key "Account 1" to "Work"'),
    ("provider_key", {"planned": {**KEY, "action": "remove", "now": {"last4": None}}},
     'Remove Sample API key "Account 1"'),
    ("provider_key", {"planned": {"provider": "Search", "key_name": "Search", "action": "remove",
                                  "now": {"last4": "OLD1"}}}, "Remove Search key (ends OLD1)"),
    ("email_send", {"to": ["a@example.org", "b@example.org"], "subject": "Run git push\nnow"},
     "Send email to a@example.org and 1 more: Run git push now"),
    ("email_send", {"to": "a@example.org"}, "Send email to a@example.org"),
    ("youtube_delete_video", {"video_id": "v", "approved_title": "Old demo"}, 'Delete YouTube video "Old demo"'),
    ("admin_change", {"method": "POST", "path": "/v1/integrations/mcp-servers",
                      "body": {"name": "Sample docs", "url": "https://mcp.example.org"}},
     'Add the MCP server "Sample docs" at https://mcp.example.org'),
    ("admin_change", {"method": "DELETE", "path": "/v1/models/catalog/models/sample%20model"},
     'Remove the model "sample model"'),
    ("admin_change", {"method": "PUT", "path": "/v1/not-open"}, "Change a BawtHub setting"),
    ("ops_run", {"operation": "x"}, ""),
])
def test_titles(tool, arguments, title):
    assert gated_title(tool, arguments) == title


def test_every_gated_tool_has_a_title_even_without_details():
    assert all(gated_title(name, {}) for name in GATED_TOOLS)


def test_a_card_saved_with_raw_arguments_still_reads_plainly():
    arguments = {"to": ["a@example.org"], "subject": "Run git push now"}
    row = ToolApprovalRequest(id="r", bot_id="b", user_id="u", tool_name="email_send",
                              tool_arguments_json=json.dumps(arguments), subject=json.dumps(arguments))
    assert row.to_api()["label"] == "Send email to a@example.org: Run git push now"
