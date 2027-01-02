"""Bounded, read-only X API access. No scraping, retries, or provider fallback."""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from .web_fetch.public_page import PublicPage

API_BASE = "https://api.x.com/2"
_POST_URL = re.compile(r"https?://(?:(?:www|m|mobile)\.)?(?:x|twitter)\.com/(?:i/web|\w+)/status(?:es)?/(\d{1,19})(?=[/?#]|$)",
                       re.IGNORECASE)


class XApiError(Exception):
    """Safe to expose to tools/UI; never includes tokens or upstream bodies."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def request_x(token: str, path: str, params: dict[str, Any] | None = None) -> dict:
    try:
        response = httpx.get(
            f"{API_BASE}/{path}",
            headers={"Authorization": f"Bearer {token}"},
            params=params,
            timeout=20.0,
            follow_redirects=False,
        )
    except httpx.HTTPError:
        raise XApiError("unreachable", "X API is unreachable or timed out; try again later.") from None
    if response.status_code == 401:
        raise XApiError("unauthorized", "X rejected the bearer token. Reconnect X in provider accounts.")
    if response.status_code == 402:
        raise XApiError("credits_required", "X API credits are exhausted or billing is not enabled. Check console.x.com.")
    if response.status_code == 403:
        raise XApiError("forbidden", "X denied this endpoint. Check app permissions, API access, and billing in console.x.com.")
    if response.status_code == 429:
        raise XApiError("rate_limited", "X API rate limit reached. Wait before trying again.")
    if response.status_code == 400:
        raise XApiError("invalid_query", "X rejected the query. Check X search syntax.")
    if not 200 <= response.status_code < 300:
        raise XApiError("upstream_error", f"X API returned HTTP {response.status_code}.")
    try:
        data = response.json()
    except ValueError:
        raise XApiError("invalid_response", "X API returned an invalid response.") from None
    if not isinstance(data, dict):
        raise XApiError("invalid_response", "X API returned an invalid response.")
    return data


SORT_ORDERS = ("recency", "relevancy")
GRANULARITIES = ("hour", "day")


def _token(config) -> str:
    """The connected key, for every paid X read; refuses while X is turned off."""
    from ..providers.api_key import resolve_api_key
    from ..search.settings import search_settings

    if not search_settings(config).on("x"):
        raise XApiError("turned_off", "X is turned off in the web search settings.")
    token = resolve_api_key(config, "x")
    if not token:
        raise XApiError("not_connected", "Connect X (Twitter) in BawtHub provider accounts using an app-only bearer token.")
    return token


def _prepare(config, query: str, since: datetime | None) -> tuple[str, dict[str, Any]]:
    """Shared validation for every paid X search; rejects before resolving or spending."""
    query = (query or "").strip()
    if not query or len(query) > 512:
        raise XApiError("invalid_request", "X search query must contain 1–512 characters.")
    token = _token(config)
    params: dict[str, Any] = {"query": query}
    if since:
        params["start_time"] = since.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    return token, params


def _choice(value: str, name: str, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise XApiError("invalid_request", f"{name} must be one of: {', '.join(allowed)}.")
    return value


def recent_search(
    config,
    query: str,
    *,
    max_results: int = 10,
    since: datetime | None = None,
    sort_order: str = "recency",
    include_authors: bool = False,
) -> list[dict[str, Any]]:
    """One paid page of posts; credential resolved fresh for disconnect/rotation.

    Engagement metrics are post fields (no extra resource). Author expansion is
    opt-in because X bills returned user objects separately. So it does media,
    at the price of a post each: a search only counts them (``media``), which is
    free, and ``read_post`` gets their addresses.
    """
    if isinstance(max_results, bool) or not isinstance(max_results, int) or not 10 <= max_results <= 100:
        raise XApiError("invalid_request", "max_results must be an integer from 10 to 100 (X's minimum page size is 10).")
    _choice(sort_order, "sort_order", SORT_ORDERS)
    token, params = _prepare(config, query, since)
    params.update({
        "max_results": max_results,
        "sort_order": sort_order,
        "tweet.fields": "created_at,author_id,public_metrics,attachments",
    })
    if include_authors:
        params["expansions"] = "author_id"
        params["user.fields"] = "username,name,verified,public_metrics"
    data = request_x(token, "tweets/search/recent", params)
    posts = data.get("data", [])
    meta = data.get("meta")
    if not isinstance(posts, list) or not isinstance(meta, dict) or "result_count" not in meta:
        raise XApiError("invalid_response", "X search returned an incomplete response.")
    users = {}
    if include_authors:
        for user in (data.get("includes") or {}).get("users") or []:
            if isinstance(user, dict) and user.get("id"):
                users[str(user["id"])] = {
                    "username": user.get("username"),
                    "name": user.get("name"),
                    "verified": user.get("verified"),
                    "followers": (user.get("public_metrics") or {}).get("followers_count"),
                }
    results = []
    for post in posts:
        if not isinstance(post, dict) or not str(post.get("id", "")).isdigit() or not isinstance(post.get("text"), str):
            raise XApiError("invalid_response", "X search returned an invalid post.")
        metrics = post.get("public_metrics") or {}
        item = {
            "id": post["id"],
            "text": post["text"],
            "url": f"https://x.com/i/status/{post['id']}",
            "created_at": post.get("created_at"),
            "author_id": post.get("author_id"),
            "likes": metrics.get("like_count"),
            "reposts": metrics.get("retweet_count"),
            "replies": metrics.get("reply_count"),
            "quotes": metrics.get("quote_count"),
            "media": len((post.get("attachments") or {}).get("media_keys") or []),
        }
        author = users.get(str(post.get("author_id")))
        if author:
            item["author"] = author
            if author.get("username"):
                item["url"] = f"https://x.com/{author['username']}/status/{post['id']}"
        results.append(item)
    return results


def post_id(url: str) -> str | None:
    """The post an x.com or twitter.com address shows, or None for any other address."""
    found = _POST_URL.match((url or "").strip())
    return found[1] if found else None


def read_post(config, post: str) -> PublicPage:
    """One post of any age as a page: all its text, its counts, and its pictures' addresses.

    Its author and each picture are billed besides the post, about two cents together.
    """
    from ..search.settings import note_outcome
    from .web_fetch.public_page import PublicPage

    token = _token(config)
    try:
        data = request_x(token, f"tweets/{post}", {
            "tweet.fields": "created_at,public_metrics,note_tweet,entities,referenced_tweets",
            "expansions": "author_id,attachments.media_keys",
            "user.fields": "username,name",
            "media.fields": "type,url,preview_image_url,alt_text",
        })
    except XApiError as error:
        note_outcome(config, "x", str(error), rejected=error.code == "unauthorized")
        raise
    note_outcome(config, "x", None)
    said = data.get("data")
    if not isinstance(said, dict) or not isinstance(said.get("text"), str):
        # X answers 200 and says in ``errors`` why there is no post.
        problems = " ".join(str(error.get("type")) for error in data.get("errors") or [] if isinstance(error, dict))
        if "not-authorized" in problems:
            raise XApiError("private", "That X post is private: only followers its author approved can see it.")
        if "not-found" in problems:
            raise XApiError("not_found", "X has no post at that address. It was probably deleted, or the link is wrong.")
        raise XApiError("invalid_response", "X didn't return that post and didn't say why.")
    included = data.get("includes") or {}
    author = next(iter(included.get("users") or []), {})
    handle = author.get("username")
    counts = said.get("public_metrics") or {}
    shown = [f"{counts[name]:,} {label}" for name, label in
             (("like_count", "likes"), ("retweet_count", "reposts"), ("reply_count", "replies"),
              ("quote_count", "quotes"), ("impression_count", "views")) if counts.get(name)]
    parts = [_full_text(said), *([", ".join(shown)] if shown else []),
             *(f"{_RELATION[other['type']]}: https://x.com/i/status/{other['id']}"
               for other in said.get("referenced_tweets") or [] if other.get("type") in _RELATION)]
    if media := _media_lines(included.get("media") or []):
        parts.append("\n".join([*media, "To see one, web_browse open its address, then look; scroll shows the rest."]))
    return PublicPage(f"https://x.com/{handle or 'i'}/status/{post}", "\n\n".join(parts),
                      f"{' '.join(str(author.get('name')).split())} (@{handle}) on X" if handle else "Post on X",
                      said.get("created_at") or "")


_RELATION = {"quoted": "Quotes this post", "replied_to": "Replies to this post", "retweeted": "Reposts this post"}


def _full_text(post: dict[str, Any]) -> str:
    """All of a long post, with each t.co link as the address it stands for and none for its own media."""
    whole = post.get("note_tweet") or post
    text = whole.get("text") or post["text"]
    links = [link for part in (whole, post) for link in (part.get("entities") or {}).get("urls") or []]
    for link in links:
        if link.get("url"):
            text = text.replace(link["url"], "" if link.get("media_key") else link.get("expanded_url") or link["url"])
    return html.unescape(text).strip()


def _media_lines(media: list[dict[str, Any]]) -> list[str]:
    lines = []
    for item in media:
        picture = item.get("type") == "photo"
        if address := item.get("url") if picture else item.get("preview_image_url"):
            described = " ".join((item.get("alt_text") or "").split())
            lines.append(f"{'Picture' if picture else 'Still from its video'}: {address}"
                         + (f" (described as: {described})" if described else ""))
    return lines


def recent_counts(
    config,
    query: str,
    *,
    granularity: str = "hour",
    since: datetime | None = None,
) -> dict:
    """Post volume per bucket (last 7 days) without returning posts: find spikes, then search them."""
    _choice(granularity, "granularity", GRANULARITIES)
    token, params = _prepare(config, query, since)
    params["granularity"] = granularity
    data = request_x(token, "tweets/counts/recent", params)
    buckets = data.get("data", [])
    meta = data.get("meta")
    if not isinstance(buckets, list) or not isinstance(meta, dict):
        raise XApiError("invalid_response", "X counts returned an incomplete response.")
    rows = []
    for bucket in buckets:
        if not isinstance(bucket, dict) or not isinstance(bucket.get("tweet_count"), int):
            raise XApiError("invalid_response", "X counts returned an invalid bucket.")
        rows.append({"start": bucket.get("start"), "end": bucket.get("end"), "count": bucket["tweet_count"]})
    peaks = sorted(rows, key=lambda r: r["count"], reverse=True)[:3]
    return {
        "granularity": granularity,
        "total": meta.get("total_tweet_count", sum(r["count"] for r in rows)),
        "peaks": peaks,
        "buckets": rows,
    }
