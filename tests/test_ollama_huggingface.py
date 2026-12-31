"""TASK-5064: Hugging Face models listed, explained and handed to Ollama."""

from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.service.model_discovery import picker_rows
from llm_bawt.service.ollama import bot_fit, hf_import, huggingface, library
from llm_bawt.service.ollama import pulls as ollama_pulls
from llm_bawt.service.ollama.pull import OllamaPullError, OllamaPullFailed, hf_target, model_name, plain_error, readable_name

GB = 1_000_000_000
CHAT = {"pipeline_tag": "text-generation", "tags": ["gguf", "conversational"], "sha": "abc",
        "gguf": {"total": 7 * GB, "context_length": 131072}}


@pytest.fixture(autouse=True)
def _fresh():
    library._cache.clear()
    yield
    library._cache.clear()


def _file(path: str, size: float) -> dict:
    return {"rfilename": path, "size": int(size), "lfs": {"sha256": hashlib.sha256(path.encode()).hexdigest()}}


def _repo(*files: dict, **changes) -> dict:
    return {**CHAT, "siblings": [{"rfilename": "README.md", "size": 10}, *files], **changes}


def _call(action, value, answer):
    handler = answer if callable(answer) else lambda _request: httpx.Response(200, json=answer)
    return asyncio.run(action(value, transport=httpx.MockTransport(handler)))


@pytest.mark.parametrize("raw,expected", [
    ("https://huggingface.co/Maker", ("Maker", None, None)),
    ("hf.co/Maker/Tiny-7B-GGUF", ("Maker", "Tiny-7B-GGUF", None)),
    ("https://huggingface.co/Maker/Tiny-7B-GGUF/tree/main?x=1", ("Maker", "Tiny-7B-GGUF", None)),
    ("https://huggingface.co/Maker/Tiny-7B-GGUF/blob/main/sub/a.gguf", ("Maker", "Tiny-7B-GGUF", "sub/a.gguf")),
    ("ollama run hf.co/Maker/Tiny-7B-GGUF:Q4_K_M", ("Maker", "Tiny-7B-GGUF", "Q4_K_M")),
    ("qwen4:35b", None), ("maker/tiny", None),
])
def test_links(raw, expected):
    found = hf_target(raw)
    assert (found and found[:3]) == expected
    assert not found or found.revision is None


def test_a_link_to_other_than_the_current_files_is_refused():
    repo = _repo(_file("a.gguf", 4 * GB))
    for path in ("blob/0ld/a.gguf", "resolve/0ld/a.gguf", "tree/0ld"):
        link = f"https://huggingface.co/Maker/Tiny/{path}"
        with pytest.raises(library.LibraryNotFound, match="only the current one.*paste https://huggingface.co/Maker/Tiny$"):
            _call(huggingface.versions, link, repo)
        with pytest.raises(OllamaPullError, match="only the current one"):
            model_name(link)
    # "abc" is the commit the current files are at.
    assert _call(huggingface.versions, "https://huggingface.co/Maker/Tiny/blob/abc/a.gguf", repo)["tag"] == "a.gguf"


def test_links_to_other_things_are_refused():
    for raw in ("https://huggingface.co/datasets/a/b", "https://huggingface.co/"):
        with pytest.raises(OllamaPullError):
            model_name(raw)
    with pytest.raises(OllamaPullError):
        model_name("https://huggingface.co/Maker")
    assert model_name("https://huggingface.co/Maker/Tiny-GGUF/blob/main/Tiny-Q4.gguf") == "huggingface.co/Maker/Tiny-GGUF:Tiny-Q4.gguf"


@pytest.mark.parametrize("model,name", [
    ("hf.co/Maker/Tiny-7B-GGUF:Tiny-7B-Q4_K_M.gguf", "Tiny 7B Q4_K_M"),
    ("hf.co/Maker/Tiny-7B-GGUF:Tiny-7B-Q4_K_M.gguf-64k", "Tiny 7B Q4_K_M 64k"),
    ("hf.co/Maker/Tiny-7B-GGUF:Q8_0", "Tiny 7B Q8_0"),
    ("hf.co/Maker/Tiny-7B-GGUF:latest", "Tiny 7B"),
    ("qwen4:35b", "qwen4:35b"),
])
def test_readable_names(model, name):
    assert readable_name(model) == name


def test_the_picker_shows_the_readable_name_and_owner():
    row = picker_rows("ollama", [{"id": "hf.co/Maker/Tiny-7B-GGUF:Q8_0", "description": "7B"}])[0]
    assert (row["name"], row["description"]) == ("Tiny 7B Q8_0", "7B · Maker on Hugging Face")


def test_search_keeps_only_models_that_can_chat():
    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        row = {"id": "Maker/Tiny", "gated": False, **CHAT, "siblings": [{"rfilename": "a.gguf"}, {"rfilename": "mmproj-a.gguf"}]}
        return httpx.Response(200, json=[
            row,
            {**row, "id": "Maker/Paint", "pipeline_tag": "text-to-image"},
            {**row, "id": "Maker/Embed", "tags": ["gguf"]},
            {**row, "id": "Maker/Draft", "siblings": [{"rfilename": "a-DFlash.Q8_0.gguf"}]},
            {**row, "id": "Maker/Half", "siblings": [{"rfilename": "a-00001-of-00002.gguf"}]},
            {**row, "id": f"Maker/{'x' * 81}"},
            {**row, "id": "Maker/Closed", "gated": "auto"},
            {**row, "id": "Maker/Split", "siblings": [{"rfilename": f"a-0000{part}-of-00002.gguf"} for part in (1, 2)]},
        ])

    models = _call(huggingface.search, "tiny", handler)
    assert [model["name"] for model in models] == ["Maker/Tiny", "Maker/Closed", "Maker/Split"]
    assert models[0]["badges"] == ["7B parameters", "pictures"]
    assert "needs a Hugging Face login" in models[1]["badges"]
    _call(huggingface.search, "https://huggingface.co/Maker", handler)
    assert seen[0]["search"] == "tiny" and "author" not in seen[0]
    assert seen[1]["author"] == "Maker"


def test_versions_are_whole_models_only():
    found = _call(huggingface.versions, "https://huggingface.co/Maker/Tiny-7B-GGUF", _repo(
        _file("Tiny-7B-Q8_0.gguf", 7 * GB), _file("Tiny-7B-Q4_K_M.gguf", 4 * GB),
        _file("Tiny-7B-LoRA.gguf", 0.05 * GB), _file("dspark-Tiny-7B.gguf", 5 * GB),
        _file("mmproj-Tiny-7B-F16.gguf", 0.9 * GB), _file("mmproj-Tiny-7B-F32.gguf", 1.7 * GB),
        _file("big/Tiny-7B-F16-00001-of-00002.gguf", 8 * GB), _file("big/Tiny-7B-F16-00002-of-00002.gguf", 6 * GB),
        _file("Tiny-7B-BF16-00001-of-00002.gguf", 8 * GB),  # its second part is missing
    ))
    assert found["name"] == "huggingface.co/Maker/Tiny-7B-GGUF"
    assert [(row["tags"], row["label"], row["size"]) for row in found["versions"]] == [
        (["Tiny-7B-Q4_K_M.gguf"], "Q4_K_M", "4.9GB"), (["Tiny-7B-Q8_0.gguf"], "Q8_0", "7.9GB"),
        (["big-F16"], "big/F16", "15GB"),
    ]
    assert found["versions"][0]["context_length"] == 131072 and found["versions"][0]["input"] == "Text, Image"
    assert "notice" not in found


def test_each_version_gets_its_own_picture_part_and_a_short_label():
    rows = huggingface.group("Tiny-GGUF", _repo(
        _file("Q4_0/Tiny-Q4_0.gguf", 4 * GB), _file("Tiny-Q8_0.gguf", 7 * GB), _file("Tiny-f16.gguf", 14 * GB),
        _file("mmproj-Tiny-Q8_0.gguf", GB), _file("mmproj-Tiny-f16.gguf", 2 * GB)))
    assert [(row.label, row.projector.name) for row in rows] == [
        ("Q4_0", "mmproj-Tiny-Q8_0.gguf"), ("Q8_0", "mmproj-Tiny-Q8_0.gguf"), ("f16", "mmproj-Tiny-f16.gguf")]


def test_long_names_get_a_tag_ollama_accepts():
    base = "x" * 90
    rows = huggingface.group("Tiny-GGUF", _repo(_file(f"{base}-a.gguf", 4 * GB), _file(f"{base}-b.gguf", 5 * GB)))
    assert len({row.tag for row in rows}) == 2 and all(len(row.tag) <= 72 for row in rows)


def test_a_link_to_one_part_asks_for_its_version():
    found = _call(huggingface.versions, "hf.co/Maker/Tiny-7B-GGUF/blob/main/Tiny-7B-F16-00002-of-00002.gguf", _repo(
        _file("Tiny-7B-F16-00001-of-00002.gguf", 8 * GB), _file("Tiny-7B-F16-00002-of-00002.gguf", 6 * GB)))
    assert found["tag"] == "F16"


@pytest.mark.parametrize("repo,reason", [
    (_repo(_file("a.gguf", 4 * GB), pipeline_tag="text-to-image"), "makes pictures"),
    (_repo(_file("a.gguf", 4 * GB), pipeline_tag="automatic-speech-recognition"), "turns speech into text"),
    (_repo(_file("a.gguf", 4 * GB), tags=["gguf"]), "isn't made for chatting"),
    (_repo(), "no GGUF files"),
    (_repo(_file("a-LoRA.gguf", 0.05 * GB)), "only has add-ons"),
])
def test_a_model_that_cant_work_says_why(repo, reason):
    with pytest.raises(library.LibraryNotFound, match=reason):
        _call(huggingface.versions, "hf.co/Maker/Tiny", repo)


def test_a_model_behind_a_login_says_so_with_the_link():
    found = _call(huggingface.versions, "hf.co/Maker/Tiny", _repo(_file("a.gguf", 4 * GB), gated="auto"))
    assert "log in to Hugging Face" in found["notice"]["text"]
    assert found["notice"]["url"] == "https://huggingface.co/Maker/Tiny"
    for message in ("Access to model Maker/Tiny is restricted. Please log in.", "401: Invalid username or password."):
        assert "Accept its terms at https://huggingface.co/Maker/Tiny" in plain_error(message, "hf.co/Maker/Tiny:a.gguf")


def test_hugging_face_down_missing_or_limiting():
    def down(_request):
        raise httpx.ConnectError("no")

    with pytest.raises(library.LibraryUnavailable, match="Couldn't reach"):
        _call(huggingface.search, "tiny", down)
    with pytest.raises(library.LibraryUnavailable, match="limiting"):
        _call(huggingface.search, "tiny", lambda _r: httpx.Response(429))
    with pytest.raises(library.LibraryNotFound, match="no public model"):
        _call(huggingface.versions, "hf.co/Maker/Nope", lambda _r: httpx.Response(401, json={}))


def test_the_largest_version_that_fits_the_card_is_suggested():
    rows = [{"tags": [str(size)], "size_bytes": size * GB} for size in (8, 18, 30)]
    facts = {"graphics_usable": True, "graphics_memory_gb": 24}
    here = "http://host.docker.internal:11434"
    assert [(row["fits"], row.get("suggested")) for row in bot_fit.mark_fits(rows, here, facts)] == [
        (True, None), (True, True), (False, None)]
    # Another computer's card isn't known, so nothing is claimed.
    assert bot_fit.mark_fits(rows, "http://192.0.2.5:11434", facts) == rows
    assert bot_fit.mark_fits(rows, here, {}) == rows


def test_ollama_downloads_whole_files_itself():
    assert not huggingface.needs_import("hf.co/Maker/Tiny:Tiny-Q4.gguf")
    assert not huggingface.needs_import("qwen4:35b")
    assert huggingface.needs_import("hf.co/Maker/Tiny:F16")

    def handler(request):
        assert str(request.url) == "https://huggingface.co/v2/Maker/Tiny/manifests/Tiny-Q4.gguf"
        return httpx.Response(200, json={"config": {"digest": "c", "size": 1}, "layers": [{"digest": "a", "size": 9}]})

    assert _call(library.download_size, "hf.co/Maker/Tiny:Tiny-Q4.gguf", handler) == 10


class Servers:
    """Hugging Face with a two-part model, and an Ollama that stores what it is sent."""

    def __init__(self) -> None:
        self.parts = {f"Tiny-F16-0000{n}-of-00002.gguf": bytes([n]) * 50_000 for n in (1, 2)}
        self.stored: dict[str, bytes] = {}
        self.created: dict | None = None
        self.version = "0.40.0"
        self.cut_after: int | None = None
        self.ranges: list[str] = []

    @property
    def repo(self) -> dict:
        return _repo(*({"rfilename": name, "size": len(data), "lfs": {"sha256": hashlib.sha256(data).hexdigest()}}
                       for name, data in self.parts.items()), gguf={"total": 100_000})

    def transport(self) -> httpx.MockTransport:
        async def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.startswith("/api/models/"):
                return httpx.Response(200, json=self.repo)
            if "/resolve/" in path:
                assert "/resolve/abc/" in path and "authorization" not in request.headers
                self.ranges.append(request.headers["range"])
                start = int(request.headers["range"].removeprefix("bytes=").rstrip("-"))
                data = self.parts[path.rsplit("/", 1)[-1]][start:]
                cut, self.cut_after = self.cut_after, None
                if cut:
                    async def broken():
                        yield data[:cut]
                        raise httpx.ReadError("gone")
                    return httpx.Response(206, content=broken())
                return httpx.Response(206, content=data)
            if path.startswith("/v2/"):
                return httpx.Response(200, json={"config": {"digest": "c", "size": 1}, "layers": []})
            if path == "/api/pull":
                return httpx.Response(200, content=b'{"error":"http: no Location header in response"}\n')
            if path == "/api/version":
                return httpx.Response(200, json={"version": self.version})
            if path.startswith("/api/blobs/sha256:"):
                digest = path.rsplit(":", 1)[-1]
                if request.method == "HEAD":
                    return httpx.Response(200 if digest in self.stored else 404)
                body = await request.aread()
                assert request.headers["authorization"] == "Bearer k"
                assert int(request.headers["content-length"]) == len(body)
                assert hashlib.sha256(body).hexdigest() == digest
                self.stored[digest] = body
                return httpx.Response(201)
            assert path == "/api/create"
            self.created = json.loads(request.content)
            return httpx.Response(200, content=b'{"status":"parsing GGUF"}\n{"status":"success"}\n')

        return httpx.MockTransport(handler)

    def send(self) -> list[dict]:
        async def run():
            transport = self.transport()
            plan = await huggingface.plan("hf.co/Maker/Tiny-GGUF:F16", transport=transport)
            return [line async for line in hf_import.import_lines(
                "http://ollama.test", {"Authorization": "Bearer k"}, "hf.co/Maker/Tiny-GGUF:F16", plan, transport=transport)]
        return asyncio.run(run())


def test_a_split_model_is_streamed_to_ollama_and_built(monkeypatch):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(hf_import.asyncio, "sleep", lambda _seconds: real_sleep(0))
    servers = Servers()
    servers.cut_after = 20_000
    lines = servers.send()
    assert len(servers.stored) == 2
    assert servers.ranges == ["bytes=0-", "bytes=20000-", "bytes=0-"]  # continued, not started over
    assert servers.created["model"] == "hf.co/Maker/Tiny-GGUF:F16"
    assert set(servers.created["files"]) == set(servers.parts)
    assert all(line["completed"] <= line["total"] for line in lines)
    servers.ranges.clear()
    servers.send()
    assert servers.ranges == []  # Ollama already has both parts


def test_an_old_ollama_is_told_before_anything_downloads():
    servers = Servers()
    servers.version = "0.34.9"
    with pytest.raises(OllamaPullFailed, match="needs a newer Ollama"):
        servers.send()
    assert not servers.ranges


def _download(monkeypatch, servers: Servers, model: str, *, times: int = 1) -> list[dict]:
    """The download's record after each press of Download."""
    monkeypatch.setattr(ollama_pulls, "access_server", lambda *_: ("http://ollama.test", {"Authorization": "Bearer k"}))

    async def run():
        store = SimpleNamespace(set_value=lambda *_: None)
        manager = ollama_pulls.OllamaPulls(SimpleNamespace(config=None, _redis_subscriber=None),
                                           store=store, transport=servers.transport())
        states = []
        for _ in range(times):
            await manager.start("ollama", model, 8192)
            await asyncio.gather(*manager._tasks.values())
            states.append(dict(manager.snapshot()["pulls"][0]))
        return states

    return asyncio.run(run())


def test_a_model_ollama_cant_pull_by_name_is_imported(monkeypatch):
    servers = Servers()
    servers.parts = {"Tiny-Q4.gguf": b"x" * 100_000}
    [state] = _download(monkeypatch, servers, "hf.co/Maker/Tiny-GGUF:Tiny-Q4.gguf")
    assert (state["state"], state["completed"]) == ("done", 100_000)
    assert servers.created["model"] == "hf.co/Maker/Tiny-GGUF:Tiny-Q4.gguf"


@pytest.mark.parametrize("model", ["hf.co/Maker/Tiny-GGUF:F16", "hf.co/Maker/Tiny-GGUF:Tiny-F16.gguf"])
def test_cancel_while_progress_is_going_out_stops_the_upload_first(monkeypatch, model):
    """The second name goes through Ollama's own download before the import."""
    monkeypatch.setattr(ollama_pulls, "access_server", lambda *_: ("http://ollama.test", {}))
    monkeypatch.setattr(hf_import, "_REPORT_SECONDS", 0.01)
    servers = Servers()
    if model.endswith(".gguf"):
        servers.parts = {"Tiny-F16.gguf": b"x" * 100_000}

    async def run():
        uploading, publishing, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()
        answers = servers.transport().handler

        async def handler(request):
            if request.method == "POST" and "/api/blobs/" in request.url.path:
                uploading.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            return await answers(request)

        async def publish(event):
            if uploading.is_set() and event["pulls"]:
                publishing.set()
                await asyncio.Event().wait()

        manager = ollama_pulls.OllamaPulls(
            SimpleNamespace(config=None, _redis_subscriber=SimpleNamespace(publish_global_config_event=publish)),
            store=SimpleNamespace(set_value=lambda *_: None), transport=httpx.MockTransport(handler))
        started = await manager.start("ollama", model)
        await asyncio.wait_for(publishing.wait(), 5)
        assert not stopped.is_set()
        await manager.remove(started["pulls"][0]["id"])
        assert stopped.is_set()

    asyncio.run(run())


def test_a_full_disk_stops_first_and_try_again_goes_on(monkeypatch):
    monkeypatch.setattr(ollama_pulls, "disk_here", lambda _root: True)
    monkeypatch.setattr(hf_import.shutil, "disk_usage", lambda _path: SimpleNamespace(free=60_000))
    first, second = _download(monkeypatch, Servers(), "hf.co/Maker/Tiny-GGUF:F16", times=2)
    assert first["state"] == "failed" and "press Try again" in first["error"]
    assert (second["state"], second["name"], second["completed"]) == ("done", "Tiny F16", 100_000)
