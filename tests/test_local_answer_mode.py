import pytest

from agent_bridge.workspace_input import names_workspace_input


@pytest.mark.parametrize("text", [
    "Read README.md and tell me what it says.",
    "Open README", "Inspect .gitignore", "Read ./report", "Read ~/notes",
    "What is in /workspace/project/report?", "Summarize `archive/meeting notes`",
    "Use docs/getting-started.md to explain it.",
    "Read docs/notes and summarize it.", "Open the file report.custom",
    "Actually, Read README.md instead.", "Read setup.cfg and summarize it.",
    "Open the workspace file `project/local settings.cfg`.",
])
def test_real_file_operand(text):
    assert names_workspace_input(text)


@pytest.mark.parametrize("text", [
    "How much free disk space does my computer have left?",
    "How do I list files newest first?", "What's a for loop?",
    "What can you help me with?", "What's new in version 2.4?",
    "Could you explain what https://example.test/settings/phone-app is for?",
    "Good morning, how's it going?", "How do I set up my phone?",
    "How do I use `os.listdir` in Python?", "What does pathlib.Path do?",
    "What is HTTP/2?", "What is `HTTP/2`?", "What does 3/4 mean?",
])
def test_no_file_operand(text):
    assert not names_workspace_input(text)
