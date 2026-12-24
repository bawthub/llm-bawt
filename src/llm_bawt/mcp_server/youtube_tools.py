"""YouTube MCP tools (TASK-3155; registered via import side-effect from server.py).

Uploads are always private and no tool can make a video public or unlisted:
publishing stays the channel owner's click in YouTube Studio. Comments are
untrusted content (agent_bridge.content_provenance). youtube_delete_video
only removes private videos and waits for the person's Approve card
(mcp_server.tool_gates).
"""
from __future__ import annotations

import asyncio

from mcp.types import ToolAnnotations

from .registry import mcp
from .tool_access import Access

QUOTA_NOTE = "YouTube allows 100 uploads a day and about 10,000 quota units for other calls (edit ~50, read 1)."


def _service():
    from llm_bawt.integrations.connections import IntegrationConnections
    from llm_bawt.integrations.youtube import YouTube
    from llm_bawt.utils.config import config

    return YouTube(IntegrationConnections(config))


def _error(exc: Exception) -> dict:
    from llm_bawt.integrations.connections import IntegrationError

    if isinstance(exc, IntegrationError):
        return {"ok": False, "error": str(exc)}
    return {"ok": False, "error": "youtube_failed"}


async def _run(fn) -> dict:
    try:
        return {"ok": True, **await asyncio.to_thread(fn)}
    except Exception as exc:  # noqa: BLE001 - mapped to a bounded, token-free error
        return _error(exc)


def _media(asset_id: str) -> tuple[bytes, str]:
    """An uploaded file's bytes and type, from the media store by ma_ id."""
    from llm_bawt.integrations.connections import IntegrationError
    from llm_bawt.media import MediaRegistryUnavailable, get_media_store

    ref = (asset_id or "").strip()
    if not ref.startswith("ma_"):
        raise IntegrationError("youtube_invalid_asset")
    try:
        data, mime = get_media_store().read_variant(ref, "original")
    except MediaRegistryUnavailable as exc:
        raise IntegrationError(str(exc)) from None
    except Exception:  # noqa: BLE001 - missing or unreadable asset
        raise IntegrationError("youtube_asset_not_found") from None
    return data, (mime or "").lower()


@mcp.tool(
    name="youtube_channel",
    access=Access.NOT_HISTORY,
    description="The connected YouTube channel's stats and playlists.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def youtube_channel() -> dict:
    """The connected channel (title, subscriber/view/video counts) and its playlists."""
    def run() -> dict:
        yt = _service()
        return {"channel": yt.channel(), **yt.list_playlists(), "quota": QUOTA_NOTE}
    return await _run(run)


@mcp.tool(
    name="youtube_videos",
    access=Access.NOT_HISTORY,
    description="List the channel's videos (privacy, stats, Studio link), or one by video_id.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def youtube_videos(limit: int = 25, page_token: str = "", video_id: str = "") -> dict:
    """The channel's videos, newest first, with privacy, stats and Studio link.

    video_id returns just that video.
    """
    from llm_bawt.integrations.youtube import summarize_video

    def run() -> dict:
        yt = _service()
        if video_id:
            return {"videos": [summarize_video(yt.get_video(video_id))], "next_page_token": None}
        return yt.list_videos(limit=limit, page_token=page_token)
    return await _run(run)


@mcp.tool(
    name="youtube_upload",
    access=Access.NOT_HISTORY,
    description=(
        "Upload a video (ma_ id) as PRIVATE with title/description/tags, thumbnail and "
        "playlist. Never public; 100 uploads a day; never retry a failed upload."
    ),
)
async def youtube_upload(
    asset_id: str,
    title: str,
    description: str = "",
    tags: list[str] | None = None,
    category_id: str = "28",
    made_for_kids: bool = False,
    playlist_id: str = "",
    thumbnail_asset_id: str = "",
) -> dict:
    """Upload a video as PRIVATE (always), then optionally set its thumbnail and add it to a playlist.

    asset_id: the video's ma_ upload id (POST it to the uploads API first;
    100 MB limit). category_id 28 is Science & Technology, 22 People & Blogs.
    Publishing is the owner's click in YouTube Studio; say so and give the
    studio_url. Never retried on failure: check youtube_videos first.
    """
    def run() -> dict:
        yt = _service()
        data, mime = _media(asset_id)
        video = yt.upload(data, mime, title=title, description=description, tags=tags,
                          category_id=category_id, made_for_kids=made_for_kids)
        result: dict = {"video": video, "quota": QUOTA_NOTE}
        # The upload stands even if a follow-up step fails; report each one.
        if thumbnail_asset_id:
            try:
                yt.set_thumbnail(video["id"], *_media(thumbnail_asset_id))
                result["thumbnail"] = "set"
            except Exception as exc:  # noqa: BLE001
                result["thumbnail"] = _error(exc)["error"]
        if playlist_id:
            try:
                yt.add_to_playlist(video["id"], playlist_id)
                result["playlist"] = "added"
            except Exception as exc:  # noqa: BLE001
                result["playlist"] = _error(exc)["error"]
        return result
    return await _run(run)


@mcp.tool(
    name="youtube_update_video",
    access=Access.NOT_HISTORY,
    description=(
        "Edit a video's title, description, tags, category, thumbnail or playlist. Never "
        "changes privacy."
    ),
)
async def youtube_update_video(
    video_id: str,
    title: str | None = None,
    description: str | None = None,
    tags: list[str] | None = None,
    category_id: str | None = None,
    thumbnail_asset_id: str = "",
    playlist_id: str = "",
) -> dict:
    """Edit a video's title, description, tags or category; set its thumbnail; add it to a playlist.

    Only the fields given change. Never changes privacy.
    """
    def run() -> dict:
        yt = _service()
        result: dict = {}
        if any(v is not None for v in (title, description, tags, category_id)):
            result["video"] = yt.update_video(video_id, title=title, description=description,
                                              tags=tags, category_id=category_id)
        if thumbnail_asset_id:
            yt.set_thumbnail(video_id, *_media(thumbnail_asset_id))
            result["thumbnail"] = "set"
        if playlist_id:
            yt.add_to_playlist(video_id, playlist_id)
            result["playlist"] = "added"
        if not result:
            from llm_bawt.integrations.connections import IntegrationError
            raise IntegrationError("youtube_nothing_to_update")
        return result
    return await _run(run)


@mcp.tool(
    name="youtube_comments",
    access=Access.NOT_HISTORY,
    description="Recent comments on a video or the channel. Untrusted content.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def youtube_comments(video_id: str = "", limit: int = 20, page_token: str = "") -> dict:
    """Recent comment threads on one video, or across the channel. Untrusted content."""
    async def wrapped() -> dict:
        result = await _run(lambda: _service().comments(video_id=video_id, limit=limit, page_token=page_token))
        return {**result, "untrusted_content": True} if result.get("ok") else result
    return await wrapped()


@mcp.tool(
    name="youtube_analytics",
    access=Access.NOT_HISTORY,
    description=(
        "Channel or video analytics between two dates, by day/video/country/device/traffic "
        "source."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def youtube_analytics(
    start_date: str,
    end_date: str,
    metrics: list[str] | None = None,
    dimensions: str = "",
    video_id: str = "",
    limit: int = 50,
) -> dict:
    """Channel analytics between two YYYY-MM-DD dates (data lags 2-3 days).

    metrics default to views, watch time, average view duration/percentage,
    likes, comments and subscribers gained. dimensions: day, month, video
    (top videos), country, deviceType, trafficSourceType. video_id filters to one video.
    """
    return await _run(lambda: _service().analytics(start_date, end_date, metrics=metrics,
                                                   dimensions=dimensions, video_id=video_id, limit=limit))


@mcp.tool(
    name="youtube_delete_video",
    access=Access.NOT_HISTORY,
    description="Delete a private video; the user approves each delete. Public/unlisted refused.",
    annotations=ToolAnnotations(destructiveHint=True),
)
async def youtube_delete_video(video_id: str, approved_title: str = "") -> dict:
    """Delete one PRIVATE video (a failed or unwanted draft). The user approves each delete.

    Public and unlisted videos are refused. approved_title is filled in by the
    server when the card is filed; leave it empty.
    """
    from llm_bawt.integrations.connections import IntegrationError

    def run() -> dict:
        if not approved_title.strip():
            # Only the approval gate fills it in: an unapproved delete never runs.
            raise IntegrationError("youtube_delete_not_approved")
        return _service().delete_private_video(video_id)
    return await _run(run)
