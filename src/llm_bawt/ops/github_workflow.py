"""Typed GitHub Actions gateway for durable BawtHub release orchestration."""
from __future__ import annotations

import io
import json
import re
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import httpx

from ..service.providers.github_deploy import GitHubReleaseDispatchAdapter
from ..utils.config import Config

_SHA = re.compile(r"^[0-9a-f]{40}$")
_SEMVER_TAG = re.compile(r"^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


def _created_at(run: dict[str, Any]) -> datetime | None:
    try:
        return datetime.fromisoformat(str(run.get("created_at")).replace("Z", "+00:00"))
    except ValueError:
        return None


class GitHubWorkflowError(RuntimeError):
    """A classified GitHub transport or contract failure."""

    def __init__(self, code: str, message: str, *, retryable: bool = False):
        self.code = code
        self.retryable = retryable
        super().__init__(message)


class GitHubWorkflowGateway(ABC):
    """Narrow remote-release API. No generic repository mutation methods."""

    @abstractmethod
    def resolve_branch_head(self, repository: str, branch: str) -> str: ...

    @abstractmethod
    def latest_semver_tag(self, repository: str) -> dict[str, str] | None: ...

    @abstractmethod
    def compare(self, repository: str, base: str, head: str) -> dict[str, Any]: ...

    # TASK-3392: optional reads for the pre-dispatch tenant-pin check; a
    # gateway without them simply skips it (the workflow still gates).
    def read_file(self, repository: str, path: str, ref: str) -> str | None:
        return None

    def changed_files(self, repository: str, base: str, head: str) -> list[str] | None:
        return None

    @abstractmethod
    def dispatch_workflow(
        self,
        repository: str,
        workflow_path: str,
        branch: str,
        inputs: dict[str, str],
    ) -> None: ...

    @abstractmethod
    def find_correlated_runs(
        self,
        repository: str,
        workflow_path: str,
        branch: str,
        release_request_id: str,
        *,
        created_after: datetime | None = None,
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    def get_run(self, repository: str, run_id: str) -> dict[str, Any]: ...

    @abstractmethod
    def rerun_all_jobs(self, repository: str, run_id: str) -> None: ...

    @abstractmethod
    def download_release_receipt(
        self,
        repository: str,
        run_id: str,
        run_attempt: int,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def list_run_jobs(self, repository: str, run_id: str, run_attempt: int) -> list[dict[str, Any]]: ...


class HttpGitHubWorkflowGateway(GitHubWorkflowGateway):
    """GitHub REST implementation using one Actions read/write credential."""

    API = "https://api.github.com"
    MAX_JSON_BYTES = 1024 * 1024
    MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
    CORRELATION_PAGE_SIZE = 100
    CORRELATION_FALLBACK_PAGE_SIZE = 10

    def __init__(
        self,
        token: str | None = None,
        *,
        token_loader: Callable[[], str] | None = None,
        client: httpx.Client | None = None,
    ):
        self._fixed_token = token
        self._token_loader = token_loader or _stored_dispatch_token
        self._client = client or httpx.Client(timeout=20.0, follow_redirects=False)

    def _token(self) -> str:
        token = self._fixed_token if self._fixed_token is not None else self._token_loader()
        if not token:
            raise GitHubWorkflowError(
                "credential_unavailable",
                "GitHub release dispatch credential is not connected",
            )
        return token

    def _request(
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
            "User-Agent": "llm-bawt-release-coordinator",
        }
        token = self._token() if auth else ""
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
        if token and self._fixed_token is None and self._token_loader is _stored_dispatch_token:
            from ..service.providers.api_key_health import observe_github_response

            observe_github_response("github-release-dispatch", token, response.status_code,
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
                f"GitHub rejected the release credential (HTTP {response.status_code})",
            )
        return response

    @staticmethod
    def _expect(response: httpx.Response, statuses: set[int], label: str) -> httpx.Response:
        if response.status_code not in statuses:
            raise GitHubWorkflowError(
                "github_contract",
                f"{label} returned HTTP {response.status_code}",
            )
        return response

    def _json(self, path: str) -> dict[str, Any]:
        response = self._expect(self._request("GET", path), {200}, f"GitHub GET {path.split('?')[0]}")
        if len(response.content) > self.MAX_JSON_BYTES:
            raise GitHubWorkflowError("response_too_large", "GitHub JSON response exceeded limit")
        try:
            value = response.json()
        except ValueError as exc:
            raise GitHubWorkflowError("github_contract", "GitHub returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise GitHubWorkflowError("github_contract", "GitHub JSON response is not an object")
        return value

    def _tag_commit(self, repository: str, tag: str) -> str:
        ref = self._json(f"/repos/{repository}/git/ref/tags/{tag}").get("object") or {}
        if ref.get("type") == "tag":
            ref = self._json(f"/repos/{repository}/git/tags/{ref.get('sha')}").get("object") or {}
        sha = ref.get("sha")
        if ref.get("type") != "commit" or not isinstance(sha, str) or not _SHA.fullmatch(sha):
            raise GitHubWorkflowError("github_contract", f"tag {tag} does not resolve to a commit")
        return sha

    def resolve_branch_head(self, repository: str, branch: str) -> str:
        obj = self._json(f"/repos/{repository}/git/ref/heads/{branch}").get("object") or {}
        sha = obj.get("sha")
        if obj.get("type") != "commit" or not isinstance(sha, str) or not _SHA.fullmatch(sha):
            raise GitHubWorkflowError("github_contract", f"branch {branch} has no valid commit SHA")
        return sha

    def latest_semver_tag(self, repository: str) -> dict[str, str] | None:
        response = self._expect(
            self._request("GET", f"/repos/{repository}/tags?per_page=100"),
            {200},
            "GitHub tags list",
        )
        try:
            rows = response.json()
        except ValueError as exc:
            raise GitHubWorkflowError("github_contract", "GitHub returned invalid tags JSON") from exc
        candidates: list[tuple[tuple[int, int, int], str]] = []
        for row in rows if isinstance(rows, list) else []:
            name = row.get("name") if isinstance(row, dict) else None
            match = _SEMVER_TAG.fullmatch(name or "")
            if match:
                candidates.append((tuple(int(part) for part in match.groups()), name))
        if not candidates:
            return None
        _version, name = max(candidates)
        return {"tag": name, "sha": self._tag_commit(repository, name)}

    def read_file(self, repository: str, path: str, ref: str) -> str | None:
        response = self._request("GET", f"/repos/{repository}/contents/{path}?ref={ref}")
        if response.status_code == 404:
            return None
        self._expect(response, {200}, "GitHub contents read")
        if len(response.content) > self.MAX_JSON_BYTES:
            return None
        try:
            from .tenant_pins import decode_contents

            return decode_contents(response.json())
        except (ValueError, AttributeError):
            return None

    def changed_files(self, repository: str, base: str, head: str) -> list[str] | None:
        response = self._request("GET", f"/repos/{repository}/compare/{base}...{head}?per_page=1")
        if response.status_code == 404:
            return None
        self._expect(response, {200}, "GitHub compare")
        try:
            files = response.json().get("files")
        except (ValueError, AttributeError):
            return None
        # GitHub caps the file list at 300: a full page may be truncated.
        if not isinstance(files, list) or len(files) >= 300:
            return None
        # A rename counts on both sides: moving a file out of the inputs changes them too.
        return [name for f in files if isinstance(f, dict)
                for name in (f.get("filename"), f.get("previous_filename")) if isinstance(name, str)]

    def compare(self, repository: str, base: str, head: str) -> dict[str, Any]:
        value = self._json(f"/repos/{repository}/compare/{base}...{head}")
        return {
            "status": value.get("status"),
            "ahead_by": int(value.get("ahead_by") or 0),
            "behind_by": int(value.get("behind_by") or 0),
            "total_commits": int(value.get("total_commits") or 0),
        }

    def dispatch_workflow(
        self,
        repository: str,
        workflow_path: str,
        branch: str,
        inputs: dict[str, str],
    ) -> None:
        response = self._request(
            "POST",
            f"/repos/{repository}/actions/workflows/{workflow_path}/dispatches",
            json_body={"ref": branch, "inputs": inputs},
        )
        self._expect(response, {204}, "GitHub workflow dispatch")

    def find_correlated_runs(
        self,
        repository: str,
        workflow_path: str,
        branch: str,
        release_request_id: str,
        *,
        created_after: datetime | None = None,
    ) -> list[dict[str, Any]]:
        expected_title = f"Release frontend {release_request_id}"
        after = created_after
        if after is not None and after.tzinfo is None:
            after = after.replace(tzinfo=timezone.utc)
        # TASK-2667: an unfiltered 100-run listing exceeded MAX_JSON_BYTES and
        # left a dispatched release uncorrelated. Ask GitHub for the dispatch
        # window only, in ONE response (a multi-page read is not a snapshot:
        # rows shifting between pages can hide a run), and refuse rather than
        # guess when the window holds more runs than that response carries.
        path = (f"/repos/{repository}/actions/workflows/{workflow_path}/runs"
                f"?event=workflow_dispatch&branch={branch}&per_page={self.CORRELATION_PAGE_SIZE}")
        if after is not None:
            floor = after.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            path += f"&created=%3E%3D{floor}"
        total, items = self._run_page(path)
        if total > len(items):
            raise GitHubWorkflowError(
                "correlation_truncated",
                f"{total} workflow runs in the dispatch window exceed one {len(items)}-run response; "
                "refusing to guess",
            )
        matches = self._matching_runs(items, expected_title, repository, branch, after)
        if matches or after is None:
            return matches
        # TASK-2715: GitHub serves the created= filter from an index that can lag
        # the run list by more than the correlation window, so a run the plain
        # newest-first listing already shows is missing from the filtered one.
        # Check one small unfiltered page (bounded size, unlike TASK-2667's
        # 100-run listing). Unless that page reaches back past the dispatch, a
        # second matching run could sit beyond it, so refuse rather than guess.
        path = (f"/repos/{repository}/actions/workflows/{workflow_path}/runs"
                f"?event=workflow_dispatch&branch={branch}"
                f"&per_page={self.CORRELATION_FALLBACK_PAGE_SIZE}")
        total, items = self._run_page(path)
        if total > len(items) and not any(
            (created := _created_at(run)) is not None and created < after for run in items
        ):
            raise GitHubWorkflowError(
                "correlation_truncated",
                f"the newest {len(items)} workflow runs are all inside the dispatch window; "
                "refusing to guess",
            )
        return self._matching_runs(items, expected_title, repository, branch, after)

    def _run_page(self, path: str) -> tuple[int, list[dict[str, Any]]]:
        data = self._json(path)
        total = data.get("total_count")
        items = data.get("workflow_runs")
        if type(total) is not int or total < 0 or not isinstance(items, list):
            raise GitHubWorkflowError("github_contract", "GitHub run list lacks total_count/workflow_runs")
        # Non-object entries still count toward the page (for the truncation
        # check) but can never match: an empty dict has no title.
        return total, [run if isinstance(run, dict) else {} for run in items]

    @staticmethod
    def _matching_runs(
        runs: list[dict[str, Any]],
        expected_title: str,
        repository: str,
        branch: str,
        after: datetime | None,
    ) -> list[dict[str, Any]]:
        matches = []
        for run in runs:
            if run.get("display_title") != expected_title:
                continue
            if run.get("event") != "workflow_dispatch" or run.get("head_branch") != branch:
                continue
            if (run.get("repository") or {}).get("full_name") != repository:
                continue
            if after is not None:
                created = _created_at(run)
                if created is None or created < after:
                    continue
            matches.append(run)
        return matches

    def get_run(self, repository: str, run_id: str) -> dict[str, Any]:
        return self._json(f"/repos/{repository}/actions/runs/{run_id}")

    def rerun_all_jobs(self, repository: str, run_id: str) -> None:
        # A partial multiarch build must rebuild BOTH children for one attempt.
        # GitHub's failed-jobs rerun leaves the successful child's baked attempt
        # and artifact untouched, producing a mixed-provenance index.
        response = self._request("POST", f"/repos/{repository}/actions/runs/{run_id}/rerun")
        self._expect(response, {201}, "GitHub rerun all jobs")

    def list_run_jobs(self, repository: str, run_id: str, run_attempt: int) -> list[dict[str, Any]]:
        """Jobs (with steps) of one attempt; read-only, used to classify a failure."""
        jobs: list[dict[str, Any]] = []
        for page in range(1, 6):
            value = self._json(f"/repos/{repository}/actions/runs/{run_id}/attempts/{run_attempt}"
                               f"/jobs?per_page=100&page={page}")
            rows = value.get("jobs")
            if not isinstance(rows, list):
                raise GitHubWorkflowError("github_contract", "GitHub jobs listing has no jobs array")
            jobs.extend(row for row in rows if isinstance(row, dict))
            if len(rows) < 100 or len(jobs) >= int(value.get("total_count") or 0):
                break
        return jobs

    def download_release_receipt(
        self,
        repository: str,
        run_id: str,
        run_attempt: int,
    ) -> dict[str, Any]:
        name = f"release-receipt-{run_attempt}"
        listing = self._json(f"/repos/{repository}/actions/runs/{run_id}/artifacts?name={name}")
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
        response = self._request("GET", artifacts[0]["archive_download_url"])
        if response.status_code in {301, 302, 303, 307, 308}:
            location = response.headers.get("location")
            if not location:
                raise GitHubWorkflowError("github_contract", "artifact redirect has no location")
            response = self._request("GET", location, auth=False)
        self._expect(response, {200}, "GitHub receipt artifact download")
        if len(response.content) > self.MAX_ARTIFACT_BYTES:
            raise GitHubWorkflowError("response_too_large", "release receipt artifact exceeded limit")
        try:
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                raw = archive.read("release.json")
            value = json.loads(raw)
        except (zipfile.BadZipFile, KeyError, ValueError) as exc:
            raise GitHubWorkflowError(
                "receipt_invalid",
                "release receipt artifact has no valid release.json",
            ) from exc
        if not isinstance(value, dict):
            raise GitHubWorkflowError("receipt_invalid", "release receipt is not an object")
        return value


def _stored_dispatch_token() -> str:
    from . import secret_exports

    try:
        if secret_exports.read_dir() is not None:  # the reconciler: the app's export (TASK-2386)
            return secret_exports.read(secret_exports.GITHUB_RELEASE_DISPATCH) or ""
        return GitHubReleaseDispatchAdapter(Config()).api_key() or ""
    except Exception as exc:  # noqa: BLE001 - credential-store errors are surfaced safely
        raise GitHubWorkflowError(
            "credential_unavailable",
            f"GitHub release dispatch credential unavailable: {type(exc).__name__}",
        ) from exc


__all__ = [
    "GitHubWorkflowGateway",
    "HttpGitHubWorkflowGateway",
    "GitHubWorkflowError",
]
