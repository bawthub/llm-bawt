"""TASK-3879, TASK-3995: after startup the app imports nothing of its own."""

import subprocess
import sys

import pytest

PROBE = """
import sys
from llm_bawt.service.startup_imports import load_app_modules
load_app_modules()
before = set(sys.modules)
import pathlib, llm_bawt
# From the files: walking the packages skips a folder without an __init__.py, as the loader does.
root = pathlib.Path(llm_bawt.__file__).parent
own = {".".join(("llm_bawt", *f.relative_to(root).with_suffix("").parts)).removesuffix(".__init__")
       for f in root.rglob("*.py")}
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
