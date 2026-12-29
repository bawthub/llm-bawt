"""Tool approvals: the operator's rules, each request, and its result.

``models`` and ``validation`` describe a rule and a request, ``policy_store``
and ``request_store`` save them, and the ``mcp_store`` and ``ops_*`` modules
settle requests that run a tool or an ops job. Import from the module that
defines a name; this package re-exports nothing.
"""
