"""The MCP transport accepts its own public OAuth resource host."""

from llm_bawt.mcp_server.registry import transport_allowlist


def test_defaults_to_localhost():
    hosts, origins = transport_allowlist({})
    assert hosts == ["127.0.0.1:*", "localhost:*"]
    assert origins == ["http://127.0.0.1:*", "http://localhost:*"]


def test_public_resource_host_and_origin_are_allowed():
    hosts, origins = transport_allowlist({
        "LLM_BAWT_MCP_ALLOWED_HOSTS": "lan.example.test:*",
        "LLM_BAWT_MCP_OAUTH_RESOURCE": "https://mcp.example.test/mcp",
    })
    assert hosts == ["lan.example.test:*", "mcp.example.test"]
    assert origins == ["http://lan.example.test:*", "https://mcp.example.test"]


def test_resource_with_port_and_no_duplicates():
    hosts, origins = transport_allowlist({
        "LLM_BAWT_MCP_ALLOWED_HOSTS": "mcp.example.test:8443",
        "LLM_BAWT_MCP_OAUTH_RESOURCE": "https://mcp.example.test:8443/mcp",
    })
    assert hosts == ["mcp.example.test:8443"]
    assert origins == ["http://mcp.example.test:8443", "https://mcp.example.test:8443"]


def test_explicitly_empty_allowlist_adds_no_loopback_defaults():
    hosts, origins = transport_allowlist({
        "LLM_BAWT_MCP_ALLOWED_HOSTS": "",
        "LLM_BAWT_MCP_OAUTH_RESOURCE": "https://mcp.example.test/mcp",
    })
    assert hosts == ["mcp.example.test"]
    assert origins == ["https://mcp.example.test"]


def test_invalid_resource_is_ignored():
    hosts, _ = transport_allowlist({"LLM_BAWT_MCP_OAUTH_RESOURCE": "not a url"})
    assert hosts == ["127.0.0.1:*", "localhost:*"]
