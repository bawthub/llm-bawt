"""Standard log line (TASK-2225)."""

from __future__ import annotations

import io
import logging
import re
import time

import pytest

from agent_bridge import logfmt
from agent_bridge.secret_scrub import scrub_log


@pytest.fixture
def capture():
    root = logging.getLogger()
    saved = (root.handlers[:], root.level)
    buf = io.StringIO()
    logfmt.configure_logging("app", stream=buf)
    yield buf
    root.handlers[:] = saved[0]
    root.setLevel(saved[1])


def lines(buf: io.StringIO) -> list[str]:
    return [line for line in buf.getvalue().splitlines() if line]


TS = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z"


def test_line_layout_utc_ms_level_component(capture):
    logging.getLogger("claude_code_bridge.proxy.routes").info("proxy_stream_complete status=%s", 200)
    logging.getLogger("llm_bawt.service.x").warning("slow_upstream ms=9000")
    out = lines(capture)
    assert re.fullmatch(TS + r" INFO proxy proxy_stream_complete status=200", out[0])
    assert re.fullmatch(TS + r" WARN app slow_upstream ms=9000", out[1])


def test_correlation_fields_fixed_order_and_never_capped(capture):
    long_req = "req_delivery_" + "a" * 300
    with logfmt.log_context(task="TASK-1", bot="al", req=long_req):
        logging.getLogger("llm_bawt.x").info("turn_start blob=%s", "b" * 500)
    (line,) = lines(capture)
    assert line.endswith(f"req={long_req} bot=al task=TASK-1")
    assert "blob=" + "b" * 200 + "… blob_len=500" in line


def test_existing_inline_correlation_not_duplicated(capture):
    with logfmt.log_context(req="r1"):
        logging.getLogger("llm_bawt.x").info("turn_end req=r1 ms=5")
    (line,) = lines(capture)
    assert line.count("req=r1") == 1


def test_no_ansi_markup_or_newlines(capture):
    logging.getLogger("llm_bawt.x").info("[request_id]\\[abc][/request_id] \x1b[32mok\x1b[0m\nnext")
    (line,) = lines(capture)
    assert "\x1b" not in line and "[/" not in line
    assert line.endswith("[abc] ok\\nnext")


def test_traceback_only_for_error(capture):
    log = logging.getLogger("llm_bawt.x")
    try:
        raise ValueError("boom")
    except ValueError:
        log.warning("retrying", exc_info=True)
        log.error("failed", exc_info=True)
    out = capture.getvalue().splitlines()
    assert out[0].endswith('retrying exc="ValueError: boom"')
    assert out[1].endswith("ERROR app failed")
    assert out[2].startswith("Traceback")


def test_redaction(capture):
    logging.getLogger("llm_bawt.x").info("call Authorization: Bearer abcdefghijklmnop token=supersecret123")
    (line,) = lines(capture)
    assert "abcdefghijklmnop" not in line and "supersecret123" not in line


@pytest.mark.parametrize("text", [
    "redis://:SYNTHETIC1234@redis:6379/0", "postgresql://u:SYNTHETIC1234@db/x",
    "DB_PASSWORD=SYNTHETIC1234", "PRIVATE_KEY=SYNTHETIC1234", "X-LLM-Bawt-Key=SYNTHETIC1234",
    '{"client_secret": "SYNTHETIC1234"}', "Authorization: Basic SYNTHETIC1234",
    "gho_SYNTHETIC1234", "xoxb-SYNTHETIC1234", "curl -u me:SYNTHETIC1234 host",
    "-----BEGIN PRIVATE KEY-----\nSYNTHETIC1234\n-----END PRIVATE KEY-----",
])
def test_redaction_covers_common_secret_shapes(capture, text):
    logging.getLogger("llm_bawt.x").info("seen %s", text)
    assert "SYNTHETIC1234" not in capture.getvalue()


def test_redaction_keeps_diagnostics_readable(capture):
    text = ("prompt_tokens=81234567 token_source=broker-cache session_key=nova:main:thread "
            "credential: refresh failed token: missing entirely")
    logging.getLogger("llm_bawt.x").info(text)
    assert text in capture.getvalue()


def test_redaction_is_fast_on_long_lines():
    from agent_bridge.secret_scrub import scrub_log

    started = time.perf_counter()
    for text in ("a" * 200_000, "token" * 40_000, "a.b-" * 50_000, "x=" * 100_000):
        scrub_log(text)
    # timing-ok: hang detector; a linear scrub takes ms, the quadratic backtracking it guards against takes minutes
    assert time.perf_counter() - started < 5


def test_access_filter_drops_polling_and_keeps_errors(capture):
    access = logging.getLogger("uvicorn.access")
    msg = '%s - "%s %s HTTP/%s" %d'
    access.info(msg, "1.2.3.4:5", "GET", "/v1/providers/claude/token", "1.1", 200)
    access.info(msg, "1.2.3.4:5", "GET", "/v1/health/checks?x=1", "1.1", 200)
    access.info(msg, "1.2.3.4:5", "POST", "/v1/chat/completions?k=secret", "1.1", 200)
    access.info(msg, "1.2.3.4:5", "GET", "/v1/campus", "1.1", 503)
    out = lines(capture)
    assert len(out) == 2
    assert out[0].endswith("INFO http http_access method=POST path=/v1/chat/completions status=200")
    assert out[1].endswith("WARN http http_access method=GET path=/v1/campus status=503")


def test_access_filter_drops_routine_reads_but_keeps_real_failures(capture):
    """TASK-3498: question hydration and cached credential reads (whose 404
    means "not configured") stay out of the log; other failures stay in."""
    access = logging.getLogger("uvicorn.access")
    msg = '%s - "%s %s HTTP/%s" %d'
    access.info(msg, "1.2.3.4:5", "GET", "/v1/chat/pending-questions?bot_id=a", "1.1", 200)
    access.info(msg, "1.2.3.4:5", "GET", "/v1/internal/connections/provider/x", "1.1", 200)
    access.info(msg, "1.2.3.4:5", "GET", "/v1/internal/connections/integration/y", "1.1", 404)
    access.info(msg, "1.2.3.4:5", "GET", "/v1/internal/connections/integration/y", "1.1", 409)
    access.info(msg, "1.2.3.4:5", "GET", "/v1/chat/pending-questions", "1.1", 404)
    out = lines(capture)
    assert len(out) == 2
    assert out[0].endswith("path=/v1/internal/connections/integration/y status=409")
    assert out[1].endswith("path=/v1/chat/pending-questions status=404")


def test_debug_stays_out_of_stdout_but_reaches_debug_file(tmp_path):
    root = logging.getLogger()
    saved = (root.handlers[:], root.level)
    buf = io.StringIO()
    path = tmp_path / "d.log"
    try:
        logfmt.configure_logging("app", stream=buf, debug_file=str(path))
        logging.getLogger("llm_bawt.x").debug("token_fetch state=ok")
        for h in root.handlers:
            h.flush()
        assert buf.getvalue() == ""
        assert "DEBUG app token_fetch state=ok" in path.read_text()
    finally:
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])


def test_slow_debug_file_never_blocks_the_caller(tmp_path):
    """TASK-2794: a stalled disk write must not freeze the event loop."""
    import threading

    root = logging.getLogger()
    saved = (root.handlers[:], root.level)
    path = tmp_path / "d.log"
    stalled = threading.Event()
    release = threading.Event()
    try:
        logfmt.configure_logging("app", stream=io.StringIO(), debug_file=str(path))
        bg = next(h for h in root.handlers if isinstance(h, logfmt.BackgroundFileHandler))
        real_emit = bg.target.emit

        def stalled_emit(record):
            stalled.set()
            release.wait(5)
            real_emit(record)

        bg.target.emit = stalled_emit
        with logfmt.log_context(bot="fixture-bot"):
            for i in range(50):
                logging.getLogger("llm_bawt.x").debug("slow_disk n=%d token=sk-abcdefghijklmnopqrstuvwx", i)
        # Every call returned while the writer sits inside a stalled write.
        assert stalled.wait(5)
        assert "slow_disk" not in path.read_text()
        release.set()
        bg.flush()
        text = path.read_text()
        assert text.count("DEBUG app slow_disk") == 50
        # Formatting happened on the caller: context and redaction survive.
        assert "bot=fixture-bot" in text
        assert "sk-abcdefghijklmnopqrstuvwx" not in text
    finally:
        release.set()
        for h in root.handlers:
            if isinstance(h, logfmt.BackgroundFileHandler):
                h.stop()
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])


def test_full_queue_drops_instead_of_blocking(tmp_path):
    import threading

    release = threading.Event()
    target = logging.FileHandler(tmp_path / "d.log")
    real_emit = target.emit
    target.emit = lambda record: (release.wait(5), real_emit(record))
    bg = logfmt.BackgroundFileHandler(target, maxsize=2)
    try:
        for i in range(10):
            bg.handle(logging.LogRecord("x", logging.INFO, __file__, 1, "m%d", (i,), None))
        assert bg.dropped >= 7
    finally:
        release.set()
        bg.stop()


def test_aws_sdk_debug_never_reaches_the_debug_file(tmp_path):
    """TASK-2386: botocore DEBUG prints signed request headers."""
    root = logging.getLogger()
    saved = (root.handlers[:], root.level)
    path = tmp_path / "d.log"
    try:
        logfmt.configure_logging("mcp", stream=io.StringIO(), debug_file=str(path))
        for name in ("botocore", "botocore.endpoint", "boto3", "s3transfer"):
            logging.getLogger(name).debug("sdk-debug-line")
        for h in root.handlers:
            h.flush()
        assert "sdk-debug-line" not in path.read_text()
    finally:
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])


def test_json_mode(monkeypatch, capture):
    import json

    root = logging.getLogger()
    buf = io.StringIO()
    monkeypatch.setenv("LOG_FORMAT", "json")
    logfmt.configure_logging("app", stream=buf)
    with logfmt.log_context(req="r9"):
        logging.getLogger("llm_bawt.x").info("turn_end")
    rec = json.loads(buf.getvalue())
    assert rec["level"] == "INFO" and rec["msg"] == "turn_end" and rec["req"] == "r9"
    root.handlers.clear()


def test_json_summary_values_are_not_cut(capture):
    summary = '{"a":' + '"' + "x" * 300 + '","observer_errors":0,"last_productive_ms":12}'
    logging.getLogger("claude_code_bridge.proxy").info("responses_progress req=r1 summary=%s", summary)
    (line,) = lines(capture)
    assert line.endswith("summary=" + summary)


def test_whole_message_cap_keeps_inline_correlation(capture):
    logging.getLogger("llm_bawt.x").error("event %s req=keep-this-request session=al:operator", "y" * 4100)
    (line,) = lines(capture)
    assert "req=keep-this-request" in line and "session=al:operator" in line
    assert "len=" in line


def test_capped_quoted_value_stays_well_formed(capture):
    logging.getLogger("llm_bawt.x").info("event detail=%s", logfmt.quote("x " * 160))
    (line,) = lines(capture)
    value = re.search(r'detail=("(?:[^"\\]|\\.)*") detail_len=320', line)
    assert value and value.group(1).endswith('…"')


def test_redaction_covers_quoted_values_and_exceptions(capture):
    log = logging.getLogger("llm_bawt.x")
    log.info('call api_key="SYNTHETIC_KEY_12345"')
    try:
        raise ValueError("Bearer SYNTHETIC_TOKEN_12345")
    except ValueError:
        log.warning("upstream", exc_info=True)
        log.error("upstream", exc_info=True)
    text = capture.getvalue()
    assert "SYNTHETIC_KEY_12345" not in text and "SYNTHETIC_TOKEN_12345" not in text
    assert "Traceback" in text


def test_uvicorn_config_keeps_error_access_records_without_debug(capture, monkeypatch):
    """uvicorn.Config with the service's non-TTY level must not mute 5xx."""
    import uvicorn

    uvicorn.Config(app=lambda *a: None, log_config=None, log_level="info")
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "1.2.3.4:5", "GET", "/v1/campus", "1.1", 503)
    assert lines(capture)[-1].endswith("WARN http http_access method=GET path=/v1/campus status=503")


@pytest.mark.parametrize("json_mode", [False, True])
def test_redaction_of_quoted_secret_in_exception_summary(monkeypatch, json_mode):
    root = logging.getLogger()
    saved = (root.handlers[:], root.level)
    buf = io.StringIO()
    if json_mode:
        monkeypatch.setenv("LOG_FORMAT", "json")
    try:
        logfmt.configure_logging("app", stream=buf)
        try:
            raise ValueError('api_key="SYNTHETIC_KEY_12345"')
        except ValueError:
            logging.getLogger("llm_bawt.x").warning("upstream", exc_info=True)
            logging.getLogger("llm_bawt.x").error("upstream", exc_info=True)
        assert "SYNTHETIC_KEY_12345" not in buf.getvalue()
    finally:
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])


# --- TASK-4120: the secret patterns never read more than a bounded text ------

SECRET = "sk-" + "Zq9" * 40


@pytest.mark.parametrize("json_mode", [False, True])
def test_multi_megabyte_message_is_bounded_before_scrubbing(monkeypatch, json_mode):
    if json_mode:
        monkeypatch.setenv("LOG_FORMAT", "json")
    read = []
    monkeypatch.setattr(logfmt, "scrub_log", lambda v: read.append(len(v)) or scrub_log(v))
    root = logging.getLogger()
    saved, buf = (root.handlers[:], root.level), io.StringIO()
    try:
        logfmt.configure_logging("app", stream=buf)
        text = "big_payload session=s-1 " + "x" * 5_000_000
        with logfmt.log_context(task="T-9"):
            logging.getLogger("llm_bawt.x").info("%s", text)
        try:
            raise ValueError("y" * 5_000_000)
        except ValueError:
            logging.getLogger("llm_bawt.x").warning("warned", exc_info=True)
            logging.getLogger("llm_bawt.x").exception("failed")
    finally:
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])
    out = buf.getvalue()
    assert max(read) <= logfmt.TRACEBACK_WINDOW
    assert len(out) < 2 * logfmt.TRACEBACK_WINDOW
    assert "big_payload" in out and f"raw_len={len(text)}" in out
    assert "s-1" in out and "T-9" in out
    assert "ValueError: yyy" in out


@pytest.mark.parametrize("secret", [SECRET, f"password={SECRET[3:]}", f"Bearer {SECRET[3:]}", f'token="{SECRET[3:]}"'])
@pytest.mark.parametrize("window", [logfmt.SCRUB_WINDOW, logfmt.TRACEBACK_WINDOW])
def test_secret_across_a_cut_is_never_shown(secret, window):
    size = window * 2
    for cut in (window, window - logfmt.SCRUB_MARGIN):
        for offset in (0, 1, 5, 12, 40, len(secret) - 1, len(secret), len(secret) + 1):
            start = cut - offset
            pad = ("ab " * size)[:start - 1] + " "
            raw = (pad + secret + " " + "cd " * size)[:size]
            out = logfmt.bound_text(raw, window)
            assert "Zq9" not in out, (cut, offset)
            assert f"raw_len={size}" in out


def test_text_within_the_window_is_untouched():
    text = "x" * logfmt.SCRUB_WINDOW
    assert logfmt.bound_text(text) is text


def test_bounded_text_is_not_bounded_again():
    raw = "session=abc " + "x" * 100_000
    once = logfmt.bound_text(raw)
    assert logfmt.bound_text(once) is once and once.endswith(f"raw_len={len(raw)}")


def test_inside_of_a_quoted_secret_after_the_cut_is_not_taken_for_an_id():
    # Distances around 4,096, so a scan of the last 4,096 characters would
    # start inside "prefix", past the opening quote, for some of them.
    secret = 'password="prefix req=Zq9Zq9 suffix"'
    for after in range(4_000, 4_200, 4):
        raw = "x" * logfmt.SCRUB_WINDOW + " " + secret + " " + "y" * after
        assert "Zq9" not in logfmt.scrub_log(logfmt.bound_text(raw)), after
