"""Media client for Wan jobs running in the existing local-model GPU bridge."""

from __future__ import annotations

import asyncio
import os
from urllib.parse import urlsplit

import httpx
from agent_bridge.shared_tls import shared_tls

from ..gpu_handoff_store import HandoffConflict
from .base import GenerationResult, ListedModel, MediaClient

#: The one model the GPU service can run; its routes carry the name.
MODEL = "wan2.2-ti2v-5b"


class LocalVideoClient(MediaClient):
    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or os.getenv("LOCAL_MODEL_VIDEO_URL", "http://local-model-bridge:8685")).rstrip("/")
        self._client = httpx.AsyncClient(verify=shared_tls(), base_url=self.base_url, timeout=httpx.Timeout(60, connect=10))

    async def generate(
        self, prompt: str, media_type: str, model: str, *, source_image: str | None = None,
        aspect_ratio: str = "16:9", duration: float = 5, resolution: str = "480p", num_outputs: int = 1,
        calibration_generation: int | None = None, negative_prompt: str | None = None,
    ) -> GenerationResult:
        if media_type != "video" or model != MODEL:
            raise ValueError(f"Local video supports only {MODEL}")
        response = await self._client.post("/videos", json={
            "prompt": prompt, "source_image": source_image, "aspect_ratio": aspect_ratio,
            "duration": duration, "resolution": resolution,
            **({"negative_prompt": negative_prompt} if negative_prompt else {}),
            **({"calibration_generation": calibration_generation} if calibration_generation is not None else {}),
        })
        if response.status_code in (400, 409):
            detail = response.json().get("detail") or "Local video generation was rejected"
            raise HandoffConflict(detail) if response.status_code == 409 else ValueError(detail)
        response.raise_for_status()
        data = response.json()
        return GenerationResult(provider_job_id=data["id"], status=data["status"], progress=data["progress"])

    async def list_models(self, media_type: str) -> list[ListedModel]:
        return [ListedModel(model_id=MODEL, display_name="Wan 2.2", image_input=True)]

    async def poll_status(self, provider_job_id: str) -> GenerationResult:
        response = await self._client.get(f"/videos/{provider_job_id}")
        if response.status_code == 404:  # jobs live in the service's memory
            return GenerationResult(provider_job_id=provider_job_id, status="failed",
                                    error="The local video service restarted before this finished")
        response.raise_for_status()
        data = response.json()
        return GenerationResult(
            provider_job_id=provider_job_id, status=data["status"], progress=data["progress"],
            error=data.get("error"),
            media_url=f"{self.base_url}/videos/{provider_job_id}/content" if data["status"] == "completed" else None,
            width=data.get("width"), height=data.get("height"), actual_duration=data.get("actual_duration"),
        )

    async def download(self, media_url: str) -> bytes:
        # Never fetch arbitrary URLs: completed output must be the bridge job we polled.
        prefix = f"{self.base_url}/videos/"
        job_id = media_url.removeprefix(prefix).removesuffix("/content")
        if not media_url.startswith(prefix) or not media_url.endswith("/content") or not job_id.isascii() or not job_id.isalnum():
            raise ValueError("Unexpected local video URL")
        response = await self._client.get(media_url.removeprefix(self.base_url))
        response.raise_for_status()
        data = response.content
        # Keep the temporary file until the app persists it successfully.
        # The app's poller can retry a failed storage write without losing output.
        return data

    async def reachable(self, timeout: float = 1.5) -> bool:
        """Whether the GPU service accepts connections; installs without one never do."""
        url = urlsplit(self.base_url)
        port = url.port or (443 if url.scheme == "https" else 80)
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection(url.hostname, port), timeout)
        except (OSError, TimeoutError):
            return False
        writer.close()
        return True

    async def model_status(self) -> dict:
        response = await self._client.get(f"/models/{MODEL}")
        response.raise_for_status()
        return response.json()

    async def gpu_telemetry(self) -> dict:
        response = await self._client.get("/gpu/telemetry")
        response.raise_for_status()
        return response.json()

    async def install_model(self) -> dict:
        response = await self._client.post(f"/models/{MODEL}/install")
        response.raise_for_status()
        return response.json()

    async def remove_model(self) -> dict:
        response = await self._client.delete(f"/models/{MODEL}")
        response.raise_for_status()
        return response.json()

    async def reset_worker(self) -> dict:
        # Terminating the child can take up to ~40s; keep the budget explicit.
        response = await self._client.post("/worker/reset", timeout=60)
        if response.status_code == 409:
            raise HandoffConflict(response.json().get("detail") or "Video worker is busy")
        response.raise_for_status()
        return response.json()

    async def unload_chat_model(self) -> None:
        response = await self._client.post("/chat-model/unload")
        if response.status_code == 409:
            raise HandoffConflict(response.json().get("detail") or "The local chat model is busy")
        response.raise_for_status()

    async def remove_job(self, provider_job_id: str) -> None:
        response = await self._client.delete(f"/videos/{provider_job_id}")
        response.raise_for_status()

    async def close(self) -> None:
        await self._client.aclose()
