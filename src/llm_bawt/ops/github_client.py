"""The ops service's one GitHub REST client.

The release verifier and the release executor read through it. Every failure is a :class:`GitHubWorkflowError`.
"""
from __future__ import annotations

import base64
import io
import json
import re
import zipfile
from collections.abc import Callable
from typing import Any

import httpx

_SHA = re.compile(r"[0-9a-f]{40}")
_REDIRECTS = {301, 302, 303, 307, 308}


class GitHubWorkflowError(RuntimeError):
    """A classified GitHub transport or contract failure."""

    def __init__(self, code: str, message: str, *, retryable: bool = False):
        self.code = code
        self.retryable = retryable
        super().__init__(message)


class GitHubClient:
    """Bounded requests with one credential. An empty token reads anonymously.

    ``observe_as`` names the stored credential whose health the responses
    report; leave it unset for a token that isn't the stored one.
    """

    API = "https://api.github.com"
    USER_AGENT = "llm-bawt-ops"
    MAX_JSON_BYTES = 1024 * 1024
    MAX_ARTIFACT_BYTES = 2 * 1024 * 1024

    def __init__(self, token_loader: Callable[[], str], *, observe_as: str | None = None,
                 client: httpx.Client | None = None):
        self._token_loader = token_loader
        self._observe_as = observe_as
        self._client = client or httpx.Client(timeout=20.0, follow_redirects=False)

    def token(self) -> str:
        return self._token_loader()

    def request(
        self,
        method: str,
        path_or_url: str,
        *,
        json_body: dict[str, Any] | None = None,
        auth: bool = True,
    ) -> httpx.Response:
        url = path_or_url if path_or_url.startswith("http") else self.API + path_or_url
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": self.USER_AGENT,
        }
        token = self.token() if auth else ""
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            response = self._client.request(method, url, headers=headers, json=json_body)
        except httpx.HTTPError as exc:
            raise GitHubWorkflowError(
                "github_unreachable",
                f"GitHub request failed: {type(exc).__name__}",
                retryable=True,
            ) from exc
        if token and self._observe_as:
            from ..service.providers.api_key_health import observe_github_response

            observe_github_response(self._observe_as, token, response.status_code,
                                    response.headers, response.content)
        if response.status_code == 429 or response.status_code >= 500:
            raise GitHubWorkflowError(
                "github_transient",
                f"GitHub returned HTTP {response.status_code}",
                retryable=True,
            )
        if response.status_code in (401, 403):
            raise GitHubWorkflowError(
                "github_forbidden",
                f"GitHub rejected the release credential (HTTP {response.status_code})"
                if token else f"GitHub refused an anonymous request (HTTP {response.status_code})",
            )
        return response

    @staticmethod
    def expect(response: httpx.Response, statuses: set[int], label: str) -> httpx.Response:
        if response.status_code not in statuses:
            raise GitHubWorkflowError(
                "github_contract",
                f"{label} returned HTTP {response.status_code}",
            )
        return response

    def get_json(self, path: str, *, missing_ok: bool = False) -> dict[str, Any] | None:
        """The JSON object at ``path``; ``None`` for a 404 when ``missing_ok``."""
        response = self.request("GET", path)
        if missing_ok and response.status_code == 404:
            return None
        self.expect(response, {200}, f"GitHub GET {path.split('?')[0]}")
        if len(response.content) > self.MAX_JSON_BYTES:
            raise GitHubWorkflowError("response_too_large", "GitHub JSON response exceeded limit")
        try:
            value = response.json()
        except ValueError as exc:
            raise GitHubWorkflowError("github_contract", "GitHub returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise GitHubWorkflowError("github_contract", "GitHub JSON response is not an object")
        return value

    @staticmethod
    def _object(value: dict[str, Any]) -> dict[str, Any]:
        obj = value.get("object")
        return obj if isinstance(obj, dict) else {}

    def tag_commit(self, repository: str, tag: str) -> str:
        """The commit ``tag`` names, peeling an annotated tag."""
        obj = self._object(self.get_json(f"/repos/{repository}/git/ref/tags/{tag}"))
        if obj.get("type") == "tag":
            obj = self._object(self.get_json(f"/repos/{repository}/git/tags/{obj.get('sha')}"))
        sha = obj.get("sha")
        if obj.get("type") != "commit" or not isinstance(sha, str) or not _SHA.fullmatch(sha):
            raise GitHubWorkflowError("github_contract", f"tag {tag} does not resolve to a commit")
        return sha

    def resolve_branch_head(self, repository: str, branch: str) -> str:
        """The commit of exactly ``refs/heads/<branch>``."""
        ref = self.get_json(f"/repos/{repository}/git/ref/heads/{branch}")
        obj = self._object(ref)
        sha = obj.get("sha")
        if (ref.get("ref") != f"refs/heads/{branch}" or obj.get("type") != "commit"
                or not isinstance(sha, str) or not _SHA.fullmatch(sha)):
            raise GitHubWorkflowError("github_contract", f"branch {branch} has no valid commit SHA")
        return sha

    def file_bytes(self, repository: str, path: str, sha: str) -> bytes:
        """The file at ``path`` in commit ``sha``."""
        value = self.get_json(f"/repos/{repository}/contents/{path}?ref={sha}")
        if value.get("type") != "file" or value.get("encoding") != "base64":
            raise GitHubWorkflowError("github_contract", f"{path} is not a readable file")
        return base64.b64decode(value.get("content") or "")

    def artifact_json(self, repository: str, run_id: str, name: str, filename: str) -> dict[str, Any]:
        """``filename`` from the run's one unexpired artifact called ``name``."""
        listing = self.get_json(f"/repos/{repository}/actions/runs/{run_id}/artifacts?name={name}")
        artifacts = [
            row
            for row in listing.get("artifacts", [])
            if row.get("name") == name and not row.get("expired")
        ]
        if not artifacts:
            # Distinct from ambiguity: the attempt produced no receipt (receipt
            # job never ran/uploaded), which a same-run rerun can repair.
            raise GitHubWorkflowError("receipt_missing", f"workflow run has no unexpired {name} artifact")
        if len(artifacts) != 1:
            raise GitHubWorkflowError(
                "receipt_ambiguous",
                f"workflow run must carry exactly one unexpired {name} artifact",
            )
        response = self.request("GET", artifacts[0]["archive_download_url"])
        if response.status_code in _REDIRECTS:
            location = response.headers.get("location")
            if not location:
                raise GitHubWorkflowError("github_contract", "artifact redirect has no location")
            # Signed blob URL: never forward the GitHub token to blob storage.
            response = self.request("GET", location, auth=False)
        self.expect(response, {200}, "GitHub receipt artifact download")
        if len(response.content) > self.MAX_ARTIFACT_BYTES:
            raise GitHubWorkflowError("response_too_large", "release receipt artifact exceeded limit")
        try:
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                value = json.loads(archive.read(filename))
        except (zipfile.BadZipFile, KeyError, ValueError) as exc:
            raise GitHubWorkflowError(
                "receipt_invalid",
                f"release receipt artifact has no valid {filename}",
            ) from exc
        if not isinstance(value, dict):
            raise GitHubWorkflowError("receipt_invalid", "release receipt is not an object")
        return value


__all__ = ["GitHubClient", "GitHubWorkflowError"]
