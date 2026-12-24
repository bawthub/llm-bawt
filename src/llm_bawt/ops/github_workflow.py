"""Typed GitHub Actions gateway for durable BawtHub release orchestration."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import httpx

from ..service.providers.github_deploy import GitHubReleaseDispatchAdapter
from ..utils.config import Config
from .github_client import GitHubClient, GitHubWorkflowError

_SEMVER_TAG = re.compile(r"^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


def _created_at(run: dict[str, Any]) -> datetime | None:
    try:
        return datetime.fromisoformat(str(run.get("created_at")).replace("Z", "+00:00"))
    except ValueError:
        return None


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


class HttpGitHubWorkflowGateway(GitHubClient, GitHubWorkflowGateway):
    """GitHub REST implementation using one Actions read/write credential."""

    USER_AGENT = "llm-bawt-release-coordinator"
    CORRELATION_PAGE_SIZE = 100
    CORRELATION_FALLBACK_PAGE_SIZE = 10

    def __init__(
        self,
        token: str | None = None,
        *,
        token_loader: Callable[[], str] | None = None,
        client: httpx.Client | None = None,
    ):
        stored = token is None and token_loader is None
        super().__init__(
            (lambda: token) if token is not None else (token_loader or _stored_dispatch_token),
            observe_as="github-release-dispatch" if stored else None,
            client=client,
        )

    def token(self) -> str:
        token = super().token()
        if not token:
            raise GitHubWorkflowError(
                "credential_unavailable",
                "GitHub release dispatch credential is not connected",
            )
        return token

    def latest_semver_tag(self, repository: str) -> dict[str, str] | None:
        response = self.expect(
            self.request("GET", f"/repos/{repository}/tags?per_page=100"),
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
        return {"tag": name, "sha": self.tag_commit(repository, name)}

    def read_file(self, repository: str, path: str, ref: str) -> str | None:
        response = self.request("GET", f"/repos/{repository}/contents/{path}?ref={ref}")
        if response.status_code == 404:
            return None
        self.expect(response, {200}, "GitHub contents read")
        if len(response.content) > self.MAX_JSON_BYTES:
            return None
        try:
            from .tenant_pins import decode_contents

            return decode_contents(response.json())
        except (ValueError, AttributeError):
            return None

    def changed_files(self, repository: str, base: str, head: str) -> list[str] | None:
        response = self.request("GET", f"/repos/{repository}/compare/{base}...{head}?per_page=1")
        if response.status_code == 404:
            return None
        self.expect(response, {200}, "GitHub compare")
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
        value = self.get_json(f"/repos/{repository}/compare/{base}...{head}")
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
        response = self.request(
            "POST",
            f"/repos/{repository}/actions/workflows/{workflow_path}/dispatches",
            json_body={"ref": branch, "inputs": inputs},
        )
        self.expect(response, {204}, "GitHub workflow dispatch")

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
        data = self.get_json(path)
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
        return self.get_json(f"/repos/{repository}/actions/runs/{run_id}")

    def rerun_all_jobs(self, repository: str, run_id: str) -> None:
        # A partial multiarch build must rebuild BOTH children for one attempt.
        # GitHub's failed-jobs rerun leaves the successful child's baked attempt
        # and artifact untouched, producing a mixed-provenance index.
        response = self.request("POST", f"/repos/{repository}/actions/runs/{run_id}/rerun")
        self.expect(response, {201}, "GitHub rerun all jobs")

    def list_run_jobs(self, repository: str, run_id: str, run_attempt: int) -> list[dict[str, Any]]:
        """Jobs (with steps) of one attempt; read-only, used to classify a failure."""
        jobs: list[dict[str, Any]] = []
        for page in range(1, 6):
            value = self.get_json(f"/repos/{repository}/actions/runs/{run_id}/attempts/{run_attempt}"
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
        return self.artifact_json(repository, run_id, f"release-receipt-{run_attempt}", "release.json")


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
