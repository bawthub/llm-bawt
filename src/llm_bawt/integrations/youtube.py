"""YouTube channel management for bots (TASK-3155).

One connected channel per installation, over the browser-OAuth connection in
``connections`` (the app refreshes its token). Bots upload videos as private
drafts, edit their metadata and thumbnail, manage playlists, and read
comments and analytics.

Nothing here can make a video public or unlisted: uploads are always
``private`` and updates never send the ``status`` part. Publishing stays the
channel owner's click in YouTube Studio. Deleting is limited to private
videos and waits for the person's approval (``mcp_server.tool_gates``).

Upstream bodies are never surfaced; failures map to bounded
``IntegrationError`` codes. Comment text is untrusted content.
"""
from __future__ import annotations

import io
import logging
import re
from datetime import date

import httpx

from llm_bawt.integrations.connections import IntegrationConnections, IntegrationError, keep_failure_code

INTEGRATION_ID = "youtube"
_UPLOAD_SESSION = re.compile(r"(upload_id=)[^&\s\"']+")


class _RedactUploadSession(logging.Filter):
    """httpx logs request URLs at INFO; a resumable upload URL carries its session id."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.args and isinstance(record.args, tuple):
            record.args = tuple(_UPLOAD_SESSION.sub(r"\1[redacted]", str(a)) if "upload_id=" in str(a) else a
                                for a in record.args)
        return True


if not any(isinstance(f, _RedactUploadSession) for f in logging.getLogger("httpx").filters):
    logging.getLogger("httpx").addFilter(_RedactUploadSession())
API = "https://www.googleapis.com/youtube/v3"
UPLOAD_API = "https://www.googleapis.com/upload/youtube/v3"
ANALYTICS_API = "https://youtubeanalytics.googleapis.com/v2/reports"
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{6,20}")
PLAYLIST_ID = re.compile(r"[A-Za-z0-9_-]{10,64}")
VIDEO_MIMES = {"video/mp4", "video/quicktime", "video/webm", "video/x-matroska", "video/x-msvideo", "video/mpeg"}
MAX_TITLE, MAX_DESCRIPTION, MAX_TAG_CHARS = 100, 5000, 500
MAX_THUMBNAIL_BYTES = 2 * 1024 * 1024
UPLOAD_TIMEOUT_S = 600
ANALYTICS_METRICS = frozenset({
    "views", "estimatedMinutesWatched", "averageViewDuration", "averageViewPercentage",
    "likes", "dislikes", "comments", "shares", "subscribersGained", "subscribersLost",
    "impressions", "impressionsClickThroughRate", "cardClicks", "annotationClickThroughRate",
})
ANALYTICS_DIMENSIONS = frozenset({"day", "month", "video", "country", "deviceType", "trafficSourceType",
                                  "insightTrafficSourceType", "subscribedStatus"})
DEFAULT_METRICS = ("views", "estimatedMinutesWatched", "averageViewDuration", "averageViewPercentage",
                   "likes", "comments", "subscribersGained")


def _video_id(value: str) -> str:
    if not isinstance(value, str) or not VIDEO_ID.fullmatch(value.strip()):
        raise IntegrationError("youtube_invalid_video_id")
    return value.strip()


def _playlist_id(value: str) -> str:
    if not isinstance(value, str) or not PLAYLIST_ID.fullmatch(value.strip()):
        raise IntegrationError("youtube_invalid_playlist_id")
    return value.strip()


def _date(value: str) -> str:
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except (ValueError, AttributeError):
        raise IntegrationError("youtube_invalid_date") from None


def snippet_fields(title: str | None, description: str | None, tags: list[str] | None,
                   category_id: str | None) -> dict:
    """Validated snippet fields; YouTube rejects < and > in titles and descriptions."""
    out: dict = {}
    if title is not None:
        title = title.strip()
        if not title or len(title) > MAX_TITLE or "<" in title or ">" in title:
            raise IntegrationError("youtube_invalid_title")
        out["title"] = title
    if description is not None:
        if len(description) > MAX_DESCRIPTION or "<" in description or ">" in description:
            raise IntegrationError("youtube_invalid_description")
        out["description"] = description
    if tags is not None:
        clean = [t.strip() for t in tags if isinstance(t, str) and t.strip()]
        if sum(len(t) + 1 for t in clean) > MAX_TAG_CHARS or any("<" in t or ">" in t for t in clean):
            raise IntegrationError("youtube_invalid_tags")
        out["tags"] = clean
    if category_id is not None:
        if not str(category_id).isdigit():
            raise IntegrationError("youtube_invalid_category")
        out["categoryId"] = str(category_id)
    return out


def summarize_video(item: dict) -> dict:
    snippet = item.get("snippet") if isinstance(item.get("snippet"), dict) else {}
    status = item.get("status") if isinstance(item.get("status"), dict) else {}
    stats = item.get("statistics") if isinstance(item.get("statistics"), dict) else {}
    details = item.get("contentDetails") if isinstance(item.get("contentDetails"), dict) else {}
    thumbs = snippet.get("thumbnails") if isinstance(snippet.get("thumbnails"), dict) else {}
    thumb = next((thumbs[k].get("url") for k in ("medium", "high", "default")
                  if isinstance(thumbs.get(k), dict) and thumbs[k].get("url")), None)
    video_id = item.get("id") if isinstance(item.get("id"), str) else ""
    return {
        "id": video_id, "title": snippet.get("title", ""), "description": snippet.get("description", ""),
        "tags": snippet.get("tags", []), "category_id": snippet.get("categoryId"),
        "published_at": snippet.get("publishedAt"), "privacy": status.get("privacyStatus"),
        "upload_status": status.get("uploadStatus"), "duration": details.get("duration"),
        "views": stats.get("viewCount"), "likes": stats.get("likeCount"), "comments": stats.get("commentCount"),
        "thumbnail_url": thumb, "studio_url": f"https://studio.youtube.com/video/{video_id}/edit" if video_id else None,
    }


def thumbnail_bytes(data: bytes, mime: str) -> tuple[bytes, str]:
    """YouTube takes JPEG or PNG up to 2 MB; the media store keeps images as WebP."""
    if mime in ("image/jpeg", "image/png") and len(data) <= MAX_THUMBNAIL_BYTES:
        return data, mime
    try:
        from PIL import Image
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:  # noqa: BLE001 - any decode failure is the same bounded code
        raise IntegrationError("youtube_invalid_thumbnail") from exc
    image = image.convert("RGB")
    if max(image.size) > 1920:
        image.thumbnail((1920, 1920))
    for quality in (92, 85, 75, 60):
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=quality, optimize=True)
        if out.tell() <= MAX_THUMBNAIL_BYTES:
            return out.getvalue(), "image/jpeg"
    raise IntegrationError("youtube_thumbnail_too_large")


class YouTube:
    """The connected channel. Every call gets a fresh token from the connection."""

    def __init__(self, connections: IntegrationConnections, client_factory=httpx.Client):
        self.connections = connections
        self.client_factory = client_factory

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.connections.access_token(INTEGRATION_ID)}"}

    @staticmethod
    def _check(response: httpx.Response) -> httpx.Response:
        if response.status_code >= 400:
            raise IntegrationError(keep_failure_code(response, "youtube"))
        return response

    def _request(self, method: str, url: str, *, timeout: float = 30, **kwargs) -> httpx.Response:
        try:
            with self.client_factory(timeout=timeout, follow_redirects=False) as http:
                return self._check(http.request(method, url, headers={**self._headers(), **kwargs.pop("headers", {})}, **kwargs))
        except httpx.HTTPError as exc:
            raise IntegrationError("youtube_unavailable") from exc

    def _json(self, method: str, url: str, **kwargs) -> dict:
        try:
            body = self._request(method, url, **kwargs).json()
        except ValueError:
            raise IntegrationError("youtube_invalid_response") from None
        if not isinstance(body, dict):
            raise IntegrationError("youtube_invalid_response")
        return body

    # ── reads ───────────────────────────────────────────────────────────

    def channel(self) -> dict:
        body = self._json("GET", f"{API}/channels", params={"part": "id,snippet,statistics,contentDetails", "mine": "true"})
        items = body.get("items") or []
        if not items:
            raise IntegrationError("youtube_no_channel")
        item = items[0]
        snippet, stats = item.get("snippet", {}), item.get("statistics", {})
        uploads = item.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
        return {"id": item.get("id"), "title": snippet.get("title"), "custom_url": snippet.get("customUrl"),
                "subscribers": stats.get("subscriberCount"), "views": stats.get("viewCount"),
                "videos": stats.get("videoCount"), "uploads_playlist": uploads}

    def get_video(self, video_id: str) -> dict:
        body = self._json("GET", f"{API}/videos", params={
            "part": "snippet,status,statistics,contentDetails", "id": _video_id(video_id)})
        items = body.get("items") or []
        if not items:
            raise IntegrationError("youtube_video_not_found")
        return items[0]

    def list_videos(self, limit: int = 25, page_token: str = "") -> dict:
        limit = max(1, min(int(limit), 50))
        uploads = self.channel()["uploads_playlist"]
        if not uploads:
            return {"videos": [], "next_page_token": None}
        params = {"part": "contentDetails", "playlistId": uploads, "maxResults": limit}
        if page_token:
            params["pageToken"] = page_token
        page = self._json("GET", f"{API}/playlistItems", params=params)
        ids = [i.get("contentDetails", {}).get("videoId") for i in page.get("items") or []]
        ids = [i for i in ids if isinstance(i, str)]
        videos = []
        if ids:
            body = self._json("GET", f"{API}/videos", params={
                "part": "snippet,status,statistics,contentDetails", "id": ",".join(ids)})
            videos = [summarize_video(i) for i in body.get("items") or [] if isinstance(i, dict)]
        return {"videos": videos, "next_page_token": page.get("nextPageToken")}

    def list_playlists(self, limit: int = 50) -> dict:
        body = self._json("GET", f"{API}/playlists", params={
            "part": "snippet,status,contentDetails", "mine": "true", "maxResults": max(1, min(int(limit), 50))})
        return {"playlists": [{
            "id": p.get("id"), "title": p.get("snippet", {}).get("title"),
            "privacy": p.get("status", {}).get("privacyStatus"),
            "item_count": p.get("contentDetails", {}).get("itemCount"),
        } for p in body.get("items") or [] if isinstance(p, dict)]}

    def comments(self, video_id: str = "", limit: int = 20, page_token: str = "") -> dict:
        params: dict = {"part": "snippet", "maxResults": max(1, min(int(limit), 100)),
                        "order": "time", "textFormat": "plainText"}
        if video_id:
            params["videoId"] = _video_id(video_id)
        else:
            params["allThreadsRelatedToChannelId"] = self.channel()["id"]
        if page_token:
            params["pageToken"] = page_token
        body = self._json("GET", f"{API}/commentThreads", params=params)
        threads = []
        for thread in body.get("items") or []:
            top = thread.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
            threads.append({
                "id": thread.get("id"), "video_id": thread.get("snippet", {}).get("videoId"),
                "author": top.get("authorDisplayName"), "text": top.get("textDisplay", ""),
                "likes": top.get("likeCount"), "published_at": top.get("publishedAt"),
                "replies": thread.get("snippet", {}).get("totalReplyCount"),
            })
        return {"comments": threads, "next_page_token": body.get("nextPageToken")}

    def analytics(self, start_date: str, end_date: str, metrics: list[str] | None = None,
                  dimensions: str = "", video_id: str = "", limit: int = 50) -> dict:
        chosen = list(metrics or DEFAULT_METRICS)
        if not chosen or any(m not in ANALYTICS_METRICS for m in chosen):
            raise IntegrationError("youtube_invalid_metric")
        params: dict = {"ids": "channel==MINE", "startDate": _date(start_date), "endDate": _date(end_date),
                        "metrics": ",".join(chosen)}
        if dimensions:
            if any(d not in ANALYTICS_DIMENSIONS for d in dimensions.split(",")):
                raise IntegrationError("youtube_invalid_dimension")
            params["dimensions"] = dimensions
            if dimensions == "video":
                params["sort"] = f"-{chosen[0]}"
                params["maxResults"] = max(1, min(int(limit), 200))
            elif "day" in dimensions or "month" in dimensions:
                params["sort"] = "day" if "day" in dimensions else "month"
        if video_id:
            params["filters"] = f"video=={_video_id(video_id)}"
        body = self._json("GET", ANALYTICS_API, params=params)
        columns = [h.get("name") for h in body.get("columnHeaders") or [] if isinstance(h, dict)]
        return {"columns": columns, "rows": body.get("rows") or [],
                "start_date": params["startDate"], "end_date": params["endDate"]}

    # ── writes ──────────────────────────────────────────────────────────

    def upload(self, data: bytes, mime: str, *, title: str, description: str = "",
               tags: list[str] | None = None, category_id: str = "22", made_for_kids: bool = False) -> dict:
        """Resumable upload, always private. Returns the new video's summary.

        An upload without privacyStatus defaults to PUBLIC, and unverified API
        projects are no longer forced private, so this explicit value is the
        only thing keeping uploads private. There is deliberately no parameter.
        """
        if mime not in VIDEO_MIMES:
            raise IntegrationError("youtube_not_a_video")
        snippet = snippet_fields(title, description, tags or [], category_id)
        metadata = {"snippet": snippet, "status": {
            "privacyStatus": "private", "selfDeclaredMadeForKids": bool(made_for_kids)}}
        try:
            with self.client_factory(timeout=UPLOAD_TIMEOUT_S, follow_redirects=False) as http:
                headers = self._headers()
                start = self._check(http.post(
                    f"{UPLOAD_API}/videos", params={"uploadType": "resumable", "part": "snippet,status"},
                    json=metadata, headers={**headers, "X-Upload-Content-Type": mime,
                                            "X-Upload-Content-Length": str(len(data))}))
                location = start.headers.get("location", "")
                if not location.startswith(f"{UPLOAD_API}/videos"):
                    raise IntegrationError("youtube_invalid_response")
                done = self._check(http.put(location, content=data, headers={**headers, "Content-Type": mime}))
                video = done.json()
        except httpx.HTTPError as exc:
            raise IntegrationError("youtube_upload_failed") from exc
        except ValueError:
            raise IntegrationError("youtube_invalid_response") from None
        if not isinstance(video, dict) or not video.get("id"):
            raise IntegrationError("youtube_invalid_response")
        return summarize_video(video)

    def update_video(self, video_id: str, *, title: str | None = None, description: str | None = None,
                     tags: list[str] | None = None, category_id: str | None = None) -> dict:
        """Change snippet fields only; the rest of the snippet is kept as is."""
        changes = snippet_fields(title, description, tags, category_id)
        if not changes:
            raise IntegrationError("youtube_nothing_to_update")
        current = self.get_video(video_id)
        old = current.get("snippet", {})
        snippet = {k: old[k] for k in ("title", "description", "tags", "categoryId", "defaultLanguage")
                   if k in old}
        snippet.update(changes)
        body = self._json("PUT", f"{API}/videos", params={"part": "snippet"},
                          json={"id": current["id"], "snippet": snippet})
        return summarize_video({**current, **body, "status": current.get("status"),
                                "statistics": current.get("statistics")})

    def set_thumbnail(self, video_id: str, data: bytes, mime: str) -> dict:
        image, image_mime = thumbnail_bytes(data, mime)
        body = self._json("POST", f"{UPLOAD_API}/thumbnails/set", params={"videoId": _video_id(video_id)},
                          content=image, headers={"Content-Type": image_mime}, timeout=60)
        return {"video_id": video_id, "thumbnails": list((body.get("items") or [{}])[0].keys())}

    def add_to_playlist(self, video_id: str, playlist_id: str) -> dict:
        body = self._json("POST", f"{API}/playlistItems", params={"part": "snippet"}, json={"snippet": {
            "playlistId": _playlist_id(playlist_id),
            "resourceId": {"kind": "youtube#video", "videoId": _video_id(video_id)}}})
        return {"playlist_item_id": body.get("id"), "playlist_id": playlist_id, "video_id": video_id}

    def delete_private_video(self, video_id: str) -> dict:
        """Delete one private video. Public and unlisted videos are refused."""
        video = self.get_video(video_id)
        if video.get("status", {}).get("privacyStatus") != "private":
            raise IntegrationError("youtube_delete_not_private")
        etag = video.get("etag")
        if not isinstance(etag, str) or not etag:
            raise IntegrationError("youtube_invalid_response")
        # Bind the delete to the version just checked: if it was published in
        # Studio since, the ETag no longer matches and YouTube refuses (412).
        try:
            self._request("DELETE", f"{API}/videos", params={"id": video["id"]}, headers={"If-Match": etag})
        except IntegrationError:
            if self.get_video(video_id).get("status", {}).get("privacyStatus") != "private":
                raise IntegrationError("youtube_delete_not_private") from None
            raise
        return {"deleted": video["id"], "title": video.get("snippet", {}).get("title", "")}
