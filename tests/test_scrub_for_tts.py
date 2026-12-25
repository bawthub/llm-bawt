"""Tests for scrub_for_tts — the single source of truth for TTS-safe text.

Every bot's chat stream is scrubbed at complete block boundaries before speech,
regardless of voice-optimized prompt style. Markdown can't be scrubbed per token;
these tests lock the "no markdown survives" audio contract.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from llm_bawt.utils.speech_text import StreamingTTSScrubber, scrub_for_tts, should_scrub_for_tts


def test_tts_scrubbing_is_independent_of_prompt_style_and_voice_selection():
    # Chat voice is selected in the client, including a global fallback or
    # per-user override that the chat request never carries to llm-bawt.
    for optimized in (False, True):
        for voice in (None, "test-voice"):
            bot = SimpleNamespace(voice_optimized=optimized, default_voice=voice)
            assert should_scrub_for_tts(bot)
    assert should_scrub_for_tts(None)


def _assert_no_markdown(out: str) -> None:
    assert "##" not in out, out
    assert "**" not in out, out
    assert "~~" not in out, out
    assert "`" not in out, out
    assert "|" not in out, out
    assert "](" not in out, out
    assert not re.search(r"(?m)^\s*[-*+]\s", out), out       # no unordered bullets
    assert not re.search(r"(?m)^\s*\d+[.)]\s", out), out     # no ordered markers
    assert not re.search(r"(?m)^\s{0,3}#", out), out         # no ATX headers
    assert not re.search(r"(?m)^\s{0,3}>", out), out         # no blockquote markers


def test_headers_stripped():
    assert scrub_for_tts("# Title\n## Sub") == "Title\nSub"


def test_bold_italic_strike():
    out = scrub_for_tts("This is **bold**, __under__ and ~~gone~~ text")
    assert out == "This is bold, under and gone text"


def test_links_keep_text_drop_url():
    out = scrub_for_tts("See the [docs](https://example.com/x) now")
    assert out == "See the docs now"


def test_images_keep_alt():
    out = scrub_for_tts("Look ![a cat](http://img/c.png) here")
    assert out == "Look a cat here"


def test_inline_code_keeps_token():
    out = scrub_for_tts("Run `make deploy` please")
    assert out == "Run make deploy please"


def test_inline_command_is_read_as_text():
    # TASK-3700: only fenced blocks are skipped; inline code keeps its words.
    assert scrub_for_tts("Run `pnpm install --frozen-lockfile` now") == (
        "Run pnpm install --frozen-lockfile now"
    )


def test_fenced_code_block_is_not_spoken():
    src = "Before\n```python\nx = 1\n```\nAfter"
    out = scrub_for_tts(src)
    assert "x = 1" not in out
    assert "python" not in out
    assert out.split() == ["Before", "After"]


def test_html_card_demo_is_not_spoken():
    # TASK-3557: an inline html-card demo's source was read aloud.
    src = (
        "Both samples use our standard glass.\n\n"
        '```html-card title="Bot reply samples" styles="app"\n'
        '<div class="card" style="color:red"><script>go()</script></div>\n'
        "```\n\nTell me which one you like."
    )
    out = scrub_for_tts(src)
    assert "div" not in out and "script" not in out and "Bot reply" not in out
    assert "Both samples use our standard glass." in out
    assert "Tell me which one you like." in out


def test_unclosed_fence_drops_to_end():
    assert scrub_for_tts("Here:\n~~~\nraw <b>stuff</b>").strip() == "Here:"


def test_a_longer_fence_can_show_a_shorter_one():
    assert scrub_for_tts("Before\n````md\n```\nx = 1\n```\n````\nAfter").split() == ["Before", "After"]


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_streamed_code_with_a_blank_line_is_never_spoken(fence):
    scrubber = StreamingTTSScrubber()
    text = f"Look:\n\n{fence}py\nx = 1\n\ny = 2\n{fence}\n\nDone."
    spoken = "".join(scrubber.feed(char) for char in text) + scrubber.end_block() + scrubber.flush()
    assert spoken.split() == ["Look:", "Done."]


def test_unordered_and_ordered_lists():
    src = "- one\n- two\n\n1. first\n2. second"
    out = scrub_for_tts(src)
    assert out == "one.\ntwo.\n\nfirst.\nsecond."


def test_list_items_are_spoken_as_separate_sentences():
    # TASK-3833: engines split on whitespace, so items need their own stop.
    src = 'Voices:\n- **Al**\n- Is it Vex?\n- Two parts:\n  - `one`  \n  - "two."\nPlain line\nend'
    assert scrub_for_tts(src) == (
        "Voices:\nAl.\nIs it Vex?\nTwo parts:\none.\n\"two.\"\nPlain line\nend"
    )
    assert scrub_for_tts("- Al *nods*\n- Vex").split("\n") == ["Al ", "Vex."]


def test_blockquote_and_hr():
    src = "> a warning\n\n---\n\ndone"
    out = scrub_for_tts(src)
    _assert_no_markdown(out)
    assert "a warning" in out and "done" in out


def test_table_flattened():
    src = "| A | B |\n|---|---|\n| 1 | 2 |"
    out = scrub_for_tts(src)
    assert "|" not in out
    assert "---" not in out
    assert "A" in out and "B" in out and "1" in out and "2" in out


def test_emotes_still_removed():
    # Established voice_optimized behavior: *action* emotes are deleted.
    assert scrub_for_tts("Sure *nods* thing") == "Sure thing"
    assert scrub_for_tts("::waves:: hello") == "hello"


def test_kitchen_sink_no_markdown_survives():
    src = (
        "## Summary\n\n"
        "Found **three** issues in `config.py`:\n\n"
        "- Check the [guide](https://x.io/g)\n"
        "- Run `make test`\n\n"
        "1. back up\n2. migrate\n\n"
        "```bash\necho hi\n```\n\n"
        "> note this\n\n"
        "| K | V |\n|---|---|\n| a | b |\n\n"
        "---\n\nAll ~~not~~ set *smiles*."
    )
    _assert_no_markdown(scrub_for_tts(src))


def test_empty_and_plain_passthrough():
    assert scrub_for_tts("") == ""
    assert scrub_for_tts("Just a normal sentence.") == "Just a normal sentence."


def test_streaming_scrubber_flushes_final_paragraph():
    scrubber = StreamingTTSScrubber()

    assert scrubber.feed("First paragraph.\n") == ""
    assert scrubber.feed("\nFinal sentence.") == "First paragraph.\n"
    assert scrubber.flush() == "Final sentence."


def test_streaming_scrubber_single_paragraph_is_terminal_tail():
    scrubber = StreamingTTSScrubber()

    assert scrubber.feed("A complete response. Last sentence.") == ""
    assert scrubber.flush() == "A complete response. Last sentence."


def test_terminal_speech_is_exact_stream_including_unicode_and_block_separators():
    scrubber = StreamingTTSScrubber()
    events = []
    for chunk in (
        "## Hello 😀\n\n",
        "```python\nvalue = 1\n```\n\n",
        "See [docs](https://example.com).\n\n",
        "Final **sentence**.",
    ):
        offset = scrubber.offset
        delta = scrubber.feed(chunk)
        if delta:
            events.append((offset, delta))
    offset = scrubber.offset
    events.append((offset, scrubber.flush()))
    assert events == [
        (0, "Hello 😀\n"),
        (8, "See docs.\n"),
        (18, "Final sentence."),
    ]
    assert scrubber.text == "".join(delta for _, delta in events)
    assert scrubber.offset == len(scrubber.text)
    assert scrubber.flush() == ""
    assert scrubber.text == "Hello 😀\nSee docs.\nFinal sentence."
