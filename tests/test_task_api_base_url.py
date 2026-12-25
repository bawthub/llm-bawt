"""TASK-1180, TASK-4000: every BawtHub and app address comes from one module."""

import re
from pathlib import Path

import pytest

from llm_bawt import service_urls

LEGACY_ALIAS = re.compile(r"(echo|bawthub)\.(lan\.)?(ferreri\.us|zenoran\.com)", re.I)
ADDRESSES = [
    (service_urls.web_url, service_urls.WEB_URL_ENV, "http://frontend-prod:3000"),
    (service_urls.internal_url, service_urls.INTERNAL_URL_ENV, "http://frontend-prod:3002"),
    (service_urls.app_url, service_urls.APP_URL_ENV, "http://localhost:8642"),
]


@pytest.mark.parametrize("address, name, default", ADDRESSES)
def test_an_address_is_the_environment_then_dotenv_then_the_service_name(monkeypatch, address, name, default):
    monkeypatch.setattr(service_urls, "_dotenv", dict)
    monkeypatch.delenv(name, raising=False)
    assert address() == default
    monkeypatch.setattr(service_urls, "_dotenv", lambda: {name: "http://dotenv.internal:9000/"})
    assert address() == "http://dotenv.internal:9000"
    monkeypatch.setenv(name, "http://example.internal:9000/")
    assert address() == "http://example.internal:9000"


def test_no_other_module_names_an_address_itself():
    """A second default moves only some callers when an install renames the server."""
    source = Path(service_urls.__file__).parent
    found = [
        f"{path.relative_to(source)}: {line.strip()}"
        for path in source.rglob("*.py") if path.name != "service_urls.py"
        for line in path.read_text().splitlines()
        if "http://frontend-prod" in line or (LEGACY_ALIAS.search(line) and "http" in line)
    ]
    assert not found
