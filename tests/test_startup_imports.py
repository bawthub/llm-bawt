"""TASK-3879, TASK-3995: after startup the app imports nothing of its own."""

import inspect
import subprocess
import sys

import pytest

from llm_bawt.service import api

PROBE = """
import sys
from llm_bawt.service.startup_imports import load_app_modules
load_app_modules()
before = set(sys.modules)
import pkgutil, llm_bawt
own = {m.name for m in pkgutil.walk_packages(llm_bawt.__path__, "llm_bawt.")}
print(sorted(m for m in own - before if not m.endswith("__main__")))
from llm_bawt.service.core import ServiceLLMBawt
from openai import OpenAI
client = OpenAI(api_key="x", base_url="http://127.0.0.1:9/v1")
client.chat.completions, client.responses
print(sorted(m for m in set(sys.modules) - before if m.startswith(("openai", "llm_bawt"))))
"""


# Importing the whole service takes about 1.5 s, so the unit budget would only
# measure how busy the machine is. The local integration phase has no budget.
@pytest.mark.integration
@pytest.mark.offline_integration
def test_every_module_is_loaded_before_the_first_chat():
    out = subprocess.run(
        [sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=120, check=True
    )
    assert out.stdout.strip().splitlines()[-2:] == ["[]", "[]"]


def test_startup_loads_them_before_the_app_is_ready():
    source = inspect.getsource(api.lifespan)
    assert 0 < source.index("load_app_modules)") < source.index("yield")
