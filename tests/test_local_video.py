from __future__ import annotations

import asyncio
import base64

import httpx
import pytest
from fastapi import HTTPException

from llm_bawt.media.clients.local_video import LocalVideoClient
from llm_bawt.media.clients.registry import media_provider_registry
from llm_bawt.media.generation_service import MediaGenerationService
from local_model_bridge.video_models import VideoModelManager
from local_model_bridge import video_server
from local_model_bridge.video_server import VideoJobs, VideoRequest
from local_model_bridge.video_worker import dimensions, load_source_image


@pytest.fixture(autouse=True)
def isolated_memory_admission(monkeypatch):
    # These are queue/process tests. Real measurement/profile gates have their
    # own tests in test_video_calibration; never query a live GPU here.
    from llm_bawt.media.gpu_handoff_store import GpuHandoffStore
    monkeypatch.setattr(GpuHandoffStore, "validate_video_profile", lambda *args: None)
    monkeypatch.setattr(video_server.GpuTelemetry, "observe", lambda self: {})
    async def parked(ledger):
        return None
    monkeypatch.setattr(video_server, "verify_voice_park", parked)


def test_provider_is_visible_without_changing_default() -> None:
    capability = media_provider_registry.capabilities("local-video")
    assert capability.media_types == ("video",)
    assert capability.default_models["video"] == "wan2.2-ti2v-5b"
    assert MediaGenerationService().resolve_request(
        provider="local-video", media_type="video", model=None,
        aspect_ratio=None, resolution=None,
    ) == ("local-video", "wan2.2-ti2v-5b", "16:9", "480p")
    assert media_provider_registry.canonical_provider(None) == "grok"


def test_a_copy_cached_from_main_counts_as_the_pinned_revision(tmp_path) -> None:
    from local_model_bridge.video_models import REQUIRED_FILES
    from local_model_bridge.video_worker import MODEL_REVISION

    manager = VideoModelManager(tmp_path)
    for name in REQUIRED_FILES:
        path = manager.repo_dir / "snapshots" / MODEL_REVISION / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    assert manager.installed()
    (manager.repo_dir / "snapshots" / MODEL_REVISION).rename(manager.repo_dir / "snapshots" / ("0" * 40))
    assert not manager.installed()


def test_video_dimensions_and_image_input_are_bounded() -> None:
    assert dimensions("720p", "16:9") == (1280, 704)
    with pytest.raises(ValueError, match="Unsupported"):
        dimensions("4k", "16:9")
    with pytest.raises(ValueError, match="embedded image"):
        load_source_image("https://example.com/private", 832, 480)
    with pytest.raises(Exception):
        load_source_image("data:image/png;base64," + base64.b64encode(b"not an image").decode(), 832, 480)


def test_source_image_is_cropped_to_render_size_not_stretched() -> None:
    import io

    from PIL import Image

    # Portrait source, red top half / blue bottom half, rendered 16:9. A
    # center crop keeps the middle band at the exact render size.
    source = Image.new("RGB", (400, 800), "red")
    source.paste(Image.new("RGB", (400, 400), "blue"), (0, 400))
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    image = load_source_image(data_url, 832, 480)
    assert image.size == (832, 480)
    assert image.getpixel((416, 5)) == (255, 0, 0)
    assert image.getpixel((416, 474)) == (0, 0, 255)
    portrait = load_source_image(data_url, 480, 832)
    assert portrait.size == (480, 832)


def test_video_jobs_reject_invalid_size_without_starting_process(tmp_path) -> None:
    jobs = VideoJobs(tmp_path)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(jobs.submit(VideoRequest(prompt="bird", resolution="4k")))
    assert exc.value.status_code == 400
    assert not list(tmp_path.iterdir())


def test_an_unreadable_image_is_refused_at_submit(tmp_path) -> None:
    broken = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nnot really").decode()
    jobs = VideoJobs(tmp_path)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(jobs.submit(VideoRequest(prompt="bird", source_image=broken)))
    assert exc.value.status_code == 400 and "can't be read" in exc.value.detail
    assert jobs.jobs == {}


def test_direct_video_request_requires_durable_owner(monkeypatch, tmp_path) -> None:
    class DeniedLedger:
        def __init__(self, engine):
            pass

        def claim_video(self, job_id):
            from llm_bawt.media.gpu_handoff_store import HandoffConflict
            raise HandoffConflict("GPU does not belong to video")

    monkeypatch.setattr(video_server.models, "installed", lambda: True)
    monkeypatch.setattr(video_server.models, "status", lambda: {"worker_ready": True})
    monkeypatch.setattr(video_server, "GpuHandoffStore", DeniedLedger)
    monkeypatch.setattr(video_server, "get_shared_engine", lambda config: object())
    jobs = VideoJobs(tmp_path)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(jobs.submit(VideoRequest(prompt="bird")))
    assert exc.value.status_code == 409
    assert not jobs.worker.running
    assert not list(tmp_path.iterdir())


def test_uncertain_spawn_keeps_video_claim_and_requires_recovery(monkeypatch, tmp_path) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from llm_bawt.media.gpu_handoff_store import GpuHandoffStore

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ledger = GpuHandoffStore(engine)
    token, offered = ledger.offer(user="operator", target="video", actions=("verify",), expected_generation=0)
    transition = ledger.confirm(user="operator", token=token, expected_generation=offered.generation)
    ledger.begin_action(generation=transition.generation, action="verify")
    ledger.finish_action(generation=transition.generation, action="verify")
    ledger.complete(generation=transition.generation, target="video")

    async def uncertain_spawn(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(video_server.models, "installed", lambda: True)
    monkeypatch.setattr(video_server.models, "status", lambda: {"worker_ready": True})
    monkeypatch.setattr(video_server, "get_shared_engine", lambda config: engine)
    monkeypatch.setattr(video_server.asyncio, "create_subprocess_exec", uncertain_spawn)
    async def exercise():
        jobs = VideoJobs(tmp_path)
        await jobs.submit(VideoRequest(prompt="bird"))
        with pytest.raises(asyncio.CancelledError):
            await jobs._drain_task
        assert jobs.status(next(iter(jobs.jobs)))["status"] == "failed"

    asyncio.run(exercise())
    assert ledger.status().phase == "recovery_required"
    with pytest.raises(Exception, match="does not belong"):
        ledger.claim_video("next-render")
    engine.dispose()


def test_queued_video_jobs_share_worker_and_release_claims(monkeypatch, tmp_path) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from llm_bawt.media.gpu_handoff_store import GpuHandoffStore

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ledger = GpuHandoffStore(engine)
    token, offered = ledger.offer(user="operator", target="video", actions=("verify",), expected_generation=0)
    transition = ledger.confirm(user="operator", token=token, expected_generation=offered.generation)
    ledger.begin_action(generation=transition.generation, action="verify")
    ledger.finish_action(generation=transition.generation, action="verify")
    ledger.complete(generation=transition.generation, target="video")
    monkeypatch.setattr(video_server.models, "installed", lambda: True)
    monkeypatch.setattr(video_server.models, "status", lambda: {"worker_ready": True})
    monkeypatch.setattr(video_server, "get_shared_engine", lambda config: engine)
    started = asyncio.Event()
    proceed = asyncio.Event()
    calls = []

    class Worker:
        uncertain = False
        resident = True
        running = True

        async def render(self, job, output):
            calls.append(output.name)
            if len(calls) == 1:
                started.set()
                await proceed.wait()
            output.write_bytes(b"video")
            return {"width": 832}

    async def exercise():
        jobs = VideoJobs(tmp_path)
        jobs.worker = Worker()
        first = await jobs.submit(VideoRequest(prompt="first"))
        await started.wait()
        second = await jobs.submit(VideoRequest(prompt="second"))
        assert ledger.active_video_jobs() == 2
        assert jobs.status(second["id"])["status"] == "pending"
        token, proposed = ledger.offer(user="operator", target="voice", actions=("reset_video_worker",),
                                       expected_generation=ledger.status().generation)
        assert ledger.confirm(user="operator", token=token, expected_generation=proposed.generation).phase == "draining"
        # App restart loses the executor, not the worker's accepted queue.
        assert ledger.mark_interrupted().phase == "recovery_required"
        with pytest.raises(HTTPException) as exc:
            await jobs.submit(VideoRequest(prompt="late"))
        assert exc.value.status_code == 409 and ledger.active_video_jobs() == 2
        proceed.set()
        await jobs._drain_task
        assert jobs.status(first["id"])["status"] == "completed"
        assert jobs.status(second["id"])["status"] == "completed"
        assert len(calls) == 2
        assert ledger.active_video_jobs() == 0

    asyncio.run(exercise())
    engine.dispose()


def test_video_queue_limit_rejects_without_claim(monkeypatch, tmp_path) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from llm_bawt.media.gpu_handoff_store import GpuHandoffStore

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ledger = GpuHandoffStore(engine)
    token, offered = ledger.offer(user="operator", target="video", actions=("verify",), expected_generation=0)
    transition = ledger.confirm(user="operator", token=token, expected_generation=offered.generation)
    ledger.begin_action(generation=transition.generation, action="verify")
    ledger.finish_action(generation=transition.generation, action="verify")
    ledger.complete(generation=transition.generation, target="video")
    monkeypatch.setattr(video_server.models, "installed", lambda: True)
    monkeypatch.setattr(video_server.models, "status", lambda: {"worker_ready": True})
    monkeypatch.setattr(video_server, "get_shared_engine", lambda config: engine)
    monkeypatch.setattr(video_server, "MAX_PENDING_VIDEO_JOBS", 1)
    proceed = asyncio.Event()
    started = asyncio.Event()

    class Worker:
        uncertain = False
        resident = False
        running = False

        async def render(self, job, output):
            started.set()
            await proceed.wait()
            output.write_bytes(b"video")
            return {"width": 832}

    async def exercise():
        jobs = VideoJobs(tmp_path)
        jobs.worker = Worker()
        await jobs.submit(VideoRequest(prompt="first"))
        await started.wait()
        await jobs.submit(VideoRequest(prompt="second"))
        assert ledger.active_video_jobs() == 2
        with pytest.raises(HTTPException) as exc:
            await jobs.submit(VideoRequest(prompt="third"))
        assert exc.value.status_code == 429
        assert ledger.active_video_jobs() == 2
        proceed.set()
        await jobs._drain_task

    asyncio.run(exercise())
    assert ledger.active_video_jobs() == 0
    engine.dispose()


def test_worker_failure_blocks_entire_queue_and_retains_claims(monkeypatch, tmp_path) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from llm_bawt.media.gpu_handoff_store import GpuHandoffStore

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ledger = GpuHandoffStore(engine)
    token, offered = ledger.offer(user="operator", target="video", actions=("verify",), expected_generation=0)
    transition = ledger.confirm(user="operator", token=token, expected_generation=offered.generation)
    ledger.begin_action(generation=transition.generation, action="verify")
    ledger.finish_action(generation=transition.generation, action="verify")
    ledger.complete(generation=transition.generation, target="video")
    monkeypatch.setattr(video_server.models, "installed", lambda: True)
    monkeypatch.setattr(video_server.models, "status", lambda: {"worker_ready": True})
    monkeypatch.setattr(video_server, "get_shared_engine", lambda config: engine)
    started = asyncio.Event()
    proceed = asyncio.Event()
    calls = []

    class Worker:
        uncertain = False
        resident = False
        running = False

        async def render(self, job, output):
            calls.append(output.name)
            started.set()
            await proceed.wait()
            raise RuntimeError("worker failed")

    async def exercise():
        jobs = VideoJobs(tmp_path)
        jobs.worker = Worker()
        first = await jobs.submit(VideoRequest(prompt="first"))
        await started.wait()
        second = await jobs.submit(VideoRequest(prompt="second"))
        proceed.set()
        await jobs._drain_task
        assert jobs.status(first["id"])["status"] == "failed"
        assert jobs.status(second["id"])["status"] == "failed"
        assert len(calls) == 1
        assert ledger.active_video_jobs() == 2
        assert ledger.status().phase == "recovery_required"
        with pytest.raises(HTTPException, match="reconciliation"):
            await jobs.submit(VideoRequest(prompt="third"))

    asyncio.run(exercise())
    engine.dispose()


def test_model_delete_rejects_durable_video_claim(monkeypatch, tmp_path) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from llm_bawt.media.gpu_handoff_store import GpuHandoffStore

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ledger = GpuHandoffStore(engine)
    token, offered = ledger.offer(user="operator", target="video", actions=("verify",), expected_generation=0)
    transition = ledger.confirm(user="operator", token=token, expected_generation=offered.generation)
    ledger.begin_action(generation=transition.generation, action="verify")
    ledger.finish_action(generation=transition.generation, action="verify")
    ledger.complete(generation=transition.generation, target="video")
    ledger.claim_video("pending-job")
    monkeypatch.setattr(video_server, "get_shared_engine", lambda config: engine)
    monkeypatch.setattr(video_server, "jobs", VideoJobs(tmp_path))

    async def refuse(*, active=False):
        assert active is True
        raise HTTPException(status_code=409, detail="Video generation is active")

    monkeypatch.setattr(video_server.models, "remove", refuse)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(video_server.remove_model())
    assert exc.value.status_code == 409
    assert ledger.active_video_jobs() == 1
    engine.dispose()


def test_model_inventory_and_scoped_cleanup(tmp_path) -> None:
    manager = VideoModelManager(tmp_path)
    other = tmp_path / "models--other--keep"
    other.mkdir()
    (other / "weights.bin").write_bytes(b"keep")
    blobs = manager.repo_dir / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "partial.incomplete").write_bytes(b"partial")
    status = manager.status()
    assert status["size_bytes"] == 7
    assert not status["installed"]
    assert status["cache_path"] == str(manager.repo_dir)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(manager.remove(active=True))
    assert exc.value.status_code == 409
    assert manager.repo_dir.exists()
    asyncio.run(manager.remove())
    assert not manager.repo_dir.exists()
    assert (other / "weights.bin").read_bytes() == b"keep"


def test_model_cleanup_rejects_symlink(tmp_path) -> None:
    manager = VideoModelManager(tmp_path)
    outside = tmp_path.parent / "outside"
    outside.mkdir(exist_ok=True)
    manager.repo_dir.symlink_to(outside, target_is_directory=True)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(manager.remove())
    assert exc.value.status_code == 400
    assert outside.exists()
    manager.repo_dir.unlink()


def test_local_video_client_submit_poll_and_download() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"id": "job1", "status": "processing", "progress": 10})
        if request.method == "DELETE":
            return httpx.Response(200, json={"deleted": True})
        if request.url.path.endswith("/content"):
            return httpx.Response(200, content=b"mp4")
        return httpx.Response(200, json={"id": "job1", "status": "completed", "progress": 100, "width": 832, "height": 480})

    async def exercise() -> None:
        client = LocalVideoClient(base_url="http://local-model-bridge:8685")
        await client.close()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=client.base_url)
        try:
            generated = await client.generate("running dog", "video", "wan2.2-ti2v-5b")
            assert generated.provider_job_id == "job1"
            status = await client.poll_status("job1")
            assert status.width == 832
            assert await client.download(status.media_url or "") == b"mp4"
            await client.remove_job("job1")
            with pytest.raises(ValueError, match="Unexpected"):
                await client.download("https://example.com/steal")
        finally:
            await client.close()

    asyncio.run(exercise())
    assert [r.url.path for r in requests] == ["/videos", "/videos/job1", "/videos/job1/content", "/videos/job1"]


def test_local_video_client_preserves_bridge_rejection_reason() -> None:
    from llm_bawt.media.gpu_handoff_store import HandoffConflict

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"detail": "Current GPU memory does not satisfy the measured profile and margin"})

    async def exercise() -> None:
        client = LocalVideoClient(base_url="http://local-model-bridge:8685")
        await client.close()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=client.base_url)
        try:
            with pytest.raises(HandoffConflict, match="Current GPU memory does not satisfy"):
                await client.generate("running dog", "video", "wan2.2-ti2v-5b")
        finally:
            await client.close()

    asyncio.run(exercise())


def test_offload_mode_prefetches_groups_only_when_they_fit() -> None:
    from local_model_bridge.video_worker import GROUP_OFFLOAD_MIN_FREE_MIB, offload_mode

    assert offload_mode(15_000) == "group"          # Moshi stopped: full card
    assert offload_mode(GROUP_OFFLOAD_MIN_FREE_MIB) == "group"
    assert offload_mode(3_800) == "sequential"      # Moshi resident: layer streaming


def test_worker_reports_denoising_progress_and_offload_mode(tmp_path) -> None:
    from local_model_bridge.video_worker import NUM_INFERENCE_STEPS, WanPipelineRunner

    seen = []

    class Pipeline:
        offload_mode = "group"

        def __call__(self, **kwargs):
            for step in range(kwargs["num_inference_steps"]):
                kwargs["callback_on_step_end"](self, step, None, {})
                seen.append((tmp_path / "out.progress").read_text())
            return type("Out", (), {"frames": [[object()] * kwargs["num_frames"]]})()

    runner = WanPipelineRunner(loader=lambda image_mode: Pipeline(), exporter=lambda frames, path, fps: None)
    result = runner.render({"prompt": "p", "resolution": "480p", "aspect_ratio": "16:9", "duration": 5},
                           tmp_path / "out.mp4")
    assert result["offload_mode"] == "group"
    assert len(seen) == NUM_INFERENCE_STEPS and f'"step": {NUM_INFERENCE_STEPS}' in seen[-1]

    jobs = VideoJobs(tmp_path)
    jobs.jobs["out"] = {"status": "processing", "progress": 10}
    assert jobs.status("out")["progress"] == 95


def _video_owned_ledger(engine):
    from llm_bawt.media.gpu_handoff_store import GpuHandoffStore

    ledger = GpuHandoffStore(engine)
    token, offered = ledger.offer(user="operator", target="video", actions=("verify",), expected_generation=0)
    transition = ledger.confirm(user="operator", token=token, expected_generation=offered.generation)
    ledger.begin_action(generation=transition.generation, action="verify")
    ledger.finish_action(generation=transition.generation, action="verify")
    ledger.complete(generation=transition.generation, target="video")
    return ledger


def test_worker_failure_reports_real_reason_and_reset_recovers(monkeypatch, tmp_path) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from local_model_bridge.video_residency import WorkerOutcomeUnknown

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ledger = _video_owned_ledger(engine)
    monkeypatch.setattr(video_server.models, "installed", lambda: True)
    monkeypatch.setattr(video_server.models, "status", lambda: {"worker_ready": True})
    monkeypatch.setattr(video_server, "get_shared_engine", lambda config: engine)
    resets = []

    class Worker:
        uncertain = False
        resident = False
        running = False

        async def render(self, job, output):
            raise WorkerOutcomeUnknown("Wan render failed: OutOfMemoryError: CUDA out of memory")

        async def reset(self):
            resets.append(True)

    async def exercise():
        jobs = VideoJobs(tmp_path)
        jobs.worker = Worker()
        job = await jobs.submit(VideoRequest(prompt="first"))
        await jobs._drain_task
        assert "CUDA out of memory" in jobs.status(job["id"])["error"]
        assert ledger.active_video_jobs() == 1 and jobs._blocked
        result = await jobs.reset()
        assert result == {"reset": True, "unresolved_claims": 1, "released_claims": 0}
        assert resets and not jobs._blocked and ledger.active_video_jobs() == 1
        assert ledger.status().phase == "recovery_required"

    asyncio.run(exercise())
    engine.dispose()


def test_reset_refuses_while_rendering(tmp_path) -> None:
    jobs = VideoJobs(tmp_path)
    jobs._active_job = "busy"
    with pytest.raises(HTTPException, match="still running"):
        asyncio.run(jobs.reset())


def test_rejected_calibration_evidence_still_delivers_video(monkeypatch, tmp_path) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from llm_bawt.media.gpu_handoff_store import GpuHandoffStore, HandoffConflict

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ledger = _video_owned_ledger(engine)
    monkeypatch.setattr(video_server.models, "installed", lambda: True)
    monkeypatch.setattr(video_server.models, "status", lambda: {"worker_ready": True})
    monkeypatch.setattr(video_server, "get_shared_engine", lambda config: engine)

    def reject(self, job_id, measurement):
        raise HandoffConflict("Calibration memory evidence is inconsistent")

    monkeypatch.setattr(GpuHandoffStore, "finish_calibration", reject)
    monkeypatch.setattr(GpuHandoffStore, "claim_calibration",
                        lambda self, job_id, **kw: self.claim_video(job_id))

    class Worker:
        uncertain = False
        resident = True
        running = True

        async def render(self, job, output):
            output.write_bytes(b"mp4")
            return {"width": 832, "height": 480, "gpu_measurement": {}}

    async def exercise():
        jobs = VideoJobs(tmp_path)
        jobs.worker = Worker()
        job = await jobs.submit(VideoRequest(prompt="calibrate", calibration_generation=ledger.status().generation))
        await jobs._drain_task
        status = jobs.status(job["id"])
        assert status["status"] == "completed"
        assert "not recorded" in status["warning"]
        assert not jobs._blocked and ledger.active_video_jobs() == 0
        state = ledger.status()
        assert state.phase == "recovery_required" and "inconsistent" in state.last_error

    asyncio.run(exercise())
    engine.dispose()


def test_negative_prompt_extends_wan_default_and_flows_to_the_bridge() -> None:
    from local_model_bridge.video_worker import NEGATIVE_PROMPT, negative_prompt_for

    # User text is appended to the official default, never replaces it.
    assert negative_prompt_for(None) == NEGATIVE_PROMPT
    assert negative_prompt_for("   ") == NEGATIVE_PROMPT
    assert negative_prompt_for(" text, logos ") == f"{NEGATIVE_PROMPT}，text, logos"
    # The job file is the request dump, so the field reaches the worker.
    assert VideoRequest(prompt="dog", negative_prompt="cats").model_dump()["negative_prompt"] == "cats"
    assert media_provider_registry.capabilities("local-video").negative_prompt is True
    assert media_provider_registry.capabilities("grok").negative_prompt is False

    bodies: list[bytes] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        return httpx.Response(200, json={"id": "job1", "status": "processing", "progress": 0})

    async def exercise() -> None:
        client = LocalVideoClient(base_url="http://local-model-bridge:8685")
        await client.close()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=client.base_url)
        try:
            await client.generate("dog", "video", "wan2.2-ti2v-5b", negative_prompt="cats")
            await client.generate("dog", "video", "wan2.2-ti2v-5b")
        finally:
            await client.close()

    asyncio.run(exercise())
    assert b'"negative_prompt":"cats"' in bodies[0].replace(b" ", b"")
    assert b"negative_prompt" not in bodies[1]
