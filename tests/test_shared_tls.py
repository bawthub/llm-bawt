"""TASK-3998: building a client never reloads the certificate bundle."""
import re
import ssl
from pathlib import Path

from agent_bridge.shared_tls import shared_tls

SRC = Path(__file__).resolve().parents[1] / "src"
# The command-line client: one short process, no event loop to hold up.
EXEMPT = {"llm_bawt/service/client.py", "agent_bridge/shared_tls.py"}


def test_the_context_is_loaded_once_and_verifies_certificates():
    context = shared_tls()
    assert context is shared_tls()
    assert context.verify_mode is ssl.CERT_REQUIRED and context.check_hostname


def test_every_async_client_uses_the_shared_context():
    missing = [
        f"{path.relative_to(SRC)}:{text.count(chr(10), 0, call.start()) + 1}"
        for path in SRC.rglob("*.py") if str(path.relative_to(SRC)) not in EXEMPT
        for text in [path.read_text()]
        for call in re.finditer(r"httpx\.AsyncClient\((?!\s*verify=shared_tls\(\))", text)
    ]
    assert missing == []
