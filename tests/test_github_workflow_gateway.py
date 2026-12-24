"""TASK-1030: the release coordinator's GitHub gateway against a fake transport."""
from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone

import httpx
import pytest

from llm_bawt.ops.github_workflow import GitHubWorkflowError, HttpGitHubWorkflowGateway

REPO = "bawthub/bawthub"
WF = "release-frontend.yml"
REQ = "release-" + "a" * 32
SHA = "1" * 40


def _zip(payload) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("release.json", payload if isinstance(payload, str) else json.dumps(payload))
    return buf.getvalue()


class Fake:
    def __init__(self, routes):
        self.routes = routes
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        key = (request.method, str(request.url))
        handler = self.routes.get(key)
        if handler is None:
            return httpx.Response(404, json={"message": "not found"})
        return handler(request) if callable(handler) else handler


def _gateway(routes):
    fake = Fake(routes)
    client = httpx.Client(transport=httpx.MockTransport(fake), follow_redirects=False)
    return HttpGitHubWorkflowGateway("tok", client=client), fake


API = "https://api.github.com"


def _run(title=f"Release frontend {REQ}", **over):
    run = {
        "id": 99,
        "display_title": title,
        "event": "workflow_dispatch",
        "head_branch": "main",
        "repository": {"full_name": REPO},
        "created_at": "2026-10-07T12:00:05Z",
    }
    run.update(over)
    return run


AFTER = datetime(2026, 10, 7, 12, 0, tzinfo=timezone.utc)


def _list_url():
    return (f"{API}/repos/{REPO}/actions/workflows/{WF}/runs?event=workflow_dispatch&branch=main"
            f"&per_page=100&created=%3E%3D2026-10-07T12:00:00Z")


def _page(runs, total):
    return httpx.Response(200, json={"total_count": total, "workflow_runs": runs})


def test_correlation_matches_exact_title_branch_repo_and_window():
    runs = [
        _run(),
        _run(title=f"Release frontend {REQ}-suffix", id=1),
        _run(head_branch="feature", id=2),
        _run(event="push", id=3),
        _run(repository={"full_name": "evil/bawthub"}, id=4),
        _run(created_at="2026-10-07T11:00:00Z", id=5),
    ]
    gateway, fake = _gateway({("GET", _list_url()): _page(runs, len(runs))})
    found = gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER)
    assert [run["id"] for run in found] == [99]
    assert fake.seen[0].headers["Authorization"] == "Bearer tok"
    assert len(fake.seen) == 1


def _bulky(i, **over):
    # Roughly the size of a real GitHub run object (~12 KB).
    return _run(title=f"Release frontend release-{i:032x}", id=1000 + i, pad="x" * 12000, **over)


def test_correlation_asks_github_for_the_dispatch_window_only():
    """TASK-2667: an unfiltered 100-run list of full objects exceeded MAX_JSON_BYTES.
    The created>= filter keeps the response to the few runs since dispatch."""
    history = [_bulky(i) for i in range(99)] + [_run()]
    assert len(json.dumps({"workflow_runs": history})) > HttpGitHubWorkflowGateway.MAX_JSON_BYTES
    window = [_run(), _bulky(1)]  # what GitHub returns for the filtered query
    gateway, fake = _gateway({("GET", _list_url()): _page(window, 2)})
    found = gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER)
    assert [run["id"] for run in found] == [99]
    assert "created=%3E%3D2026-10-07T12:00:00Z" in str(fake.seen[0].url)


def test_correlation_window_boundary_is_inclusive_and_floors_to_the_second():
    after = datetime(2026, 10, 7, 12, 0, 0, 750000, tzinfo=timezone.utc)
    gateway, _ = _gateway({("GET", _list_url()): _page([_run(created_at="2026-10-07T12:00:01Z")], 1)})
    found = gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=after)
    assert [run["id"] for run in found] == [99]


def test_correlation_returns_every_match_for_the_coordinator_to_reject():
    gateway, _ = _gateway({("GET", _list_url()): _page([_run(id=99), _bulky(0), _run(id=100)], 3)})
    found = gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER)
    assert sorted(run["id"] for run in found) == [99, 100]


def test_correlation_fails_closed_when_the_window_does_not_fit_one_response():
    runs = [_run(id=i, title=f"Release frontend release-{i:032x}") for i in range(100)]
    gateway, fake = _gateway({("GET", _list_url()): _page(runs, 101)})
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER)
    assert exc.value.code == "correlation_truncated"
    assert len(fake.seen) == 1  # never pages


def test_correlation_fails_closed_on_a_short_listing_or_missing_total():
    gateway, _ = _gateway({("GET", _list_url()): _page([_run()], 2)})
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER)
    assert exc.value.code == "correlation_truncated"
    gateway, _ = _gateway({("GET", _list_url()): httpx.Response(200, json={"workflow_runs": [_run()]})})
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER)
    assert exc.value.code == "github_contract"


def test_correlation_response_over_the_json_bound_still_refuses():
    huge = [_run(pad="x" * (HttpGitHubWorkflowGateway.MAX_JSON_BYTES + 1))]
    gateway, _ = _gateway({("GET", _list_url()): _page(huge, 1)})
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER)
    assert exc.value.code == "response_too_large"


def _recent_url():
    return f"{API}/repos/{REPO}/actions/workflows/{WF}/runs?event=workflow_dispatch&branch=main&per_page=10"


def test_correlation_falls_back_to_the_newest_runs_while_the_created_filter_lags():
    """TASK-2715: GitHub's created= index lagged the run list past the 5-minute
    window, returning 0 runs while the plain newest-first list showed the run."""
    recent = [_bulky(1), _run(), _bulky(2, created_at="2026-10-07T11:59:00Z")]
    gateway, fake = _gateway({
        ("GET", _list_url()): _page([], 0),
        ("GET", _recent_url()): _page(recent, 40),
    })
    found = gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER)
    assert [run["id"] for run in found] == [99]
    assert len(fake.seen) == 2
    # Bounded: a full fallback page of real-size runs stays far under the JSON limit.
    page = [_bulky(i) for i in range(HttpGitHubWorkflowGateway.CORRELATION_FALLBACK_PAGE_SIZE)]
    assert len(json.dumps({"workflow_runs": page})) < HttpGitHubWorkflowGateway.MAX_JSON_BYTES // 4


def test_correlation_fallback_still_applies_the_window_and_finds_nothing_when_absent():
    old = _run(created_at="2026-10-07T11:00:00Z")
    gateway, _ = _gateway({
        ("GET", _list_url()): _page([], 0),
        ("GET", _recent_url()): _page([old], 5),
    })
    assert gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER) == []


def test_correlation_fallback_refuses_when_its_page_does_not_reach_the_dispatch():
    full = [_run(id=i, title=f"Release frontend release-{i:032x}") for i in range(10)]
    full[3] = _run()
    gateway, _ = _gateway({
        ("GET", _list_url()): _page([], 0),
        ("GET", _recent_url()): _page(full, 30),
    })
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER)
    assert exc.value.code == "correlation_truncated"


def test_correlation_skips_the_fallback_when_the_filtered_list_matches():
    gateway, fake = _gateway({("GET", _list_url()): _page([_run()], 1)})
    gateway.find_correlated_runs(REPO, WF, "main", REQ, created_after=AFTER)
    assert len(fake.seen) == 1


def test_dispatch_requires_204_and_full_rerun_requires_201():
    dispatch = f"{API}/repos/{REPO}/actions/workflows/{WF}/dispatches"
    rerun = f"{API}/repos/{REPO}/actions/runs/99/rerun"
    gateway, fake = _gateway({("POST", dispatch): httpx.Response(204), ("POST", rerun): httpx.Response(201)})
    gateway.dispatch_workflow(REPO, WF, "main", {"release_request_id": REQ})
    assert json.loads(fake.seen[0].content) == {"ref": "main", "inputs": {"release_request_id": REQ}}
    gateway.rerun_all_jobs(REPO, "99")
    assert str(fake.seen[-1].url) == rerun
    gateway, _ = _gateway({("POST", dispatch): httpx.Response(200)})
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.dispatch_workflow(REPO, WF, "main", {})
    assert exc.value.code == "github_contract" and not exc.value.retryable


@pytest.mark.parametrize(
    "status, code, retryable",
    [(429, "github_transient", True), (502, "github_transient", True),
     (401, "github_forbidden", False), (403, "github_forbidden", False)],
)
def test_http_failures_are_classified(status, code, retryable):
    gateway, _ = _gateway({("GET", f"{API}/repos/{REPO}/actions/runs/99"): httpx.Response(status)})
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.get_run(REPO, "99")
    assert (exc.value.code, exc.value.retryable) == (code, retryable)


def test_network_failure_is_retryable_unreachable():
    def boom(request):
        raise httpx.ConnectError("down", request=request)

    gateway, _ = _gateway({("GET", f"{API}/repos/{REPO}/actions/runs/99"): boom})
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.get_run(REPO, "99")
    assert exc.value.code == "github_unreachable" and exc.value.retryable


def test_missing_credential_fails_closed_before_any_request():
    fake = Fake({})
    client = httpx.Client(transport=httpx.MockTransport(fake))
    gateway = HttpGitHubWorkflowGateway(token_loader=lambda: "", client=client)
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.get_run(REPO, "99")
    assert exc.value.code == "credential_unavailable" and fake.seen == []


def test_receipt_download_is_attempt_specific_and_never_forwards_token():
    listing = f"{API}/repos/{REPO}/actions/runs/99/artifacts?name=release-receipt-2"
    archive = f"{API}/repos/{REPO}/actions/artifacts/7/zip"
    blob = "https://blob.example/signed?sig=x"
    receipt = {"status": "complete", "workflow_run_attempt": "2"}
    gateway, fake = _gateway({
        ("GET", listing): httpx.Response(200, json={"artifacts": [
            {"name": "release-receipt-2", "expired": False, "archive_download_url": archive},
            {"name": "release-receipt-1", "expired": False, "archive_download_url": "x"},
            {"name": "release-receipt-2", "expired": True, "archive_download_url": "y"},
        ]}),
        ("GET", archive): httpx.Response(302, headers={"location": blob}),
        ("GET", blob): httpx.Response(200, content=_zip(receipt)),
    })
    assert gateway.download_release_receipt(REPO, "99", 2) == receipt
    blob_request = fake.seen[-1]
    assert str(blob_request.url) == blob and "Authorization" not in blob_request.headers


@pytest.mark.parametrize("artifacts, code", [
    ([], "receipt_missing"),
    ([{"name": "release-receipt-1", "expired": True}], "receipt_missing"),
    ([{"name": "release-receipt-1", "expired": False}] * 2, "receipt_ambiguous"),
])
def test_receipt_requires_exactly_one_matching_artifact(artifacts, code):
    listing = f"{API}/repos/{REPO}/actions/runs/99/artifacts?name=release-receipt-1"
    gateway, _ = _gateway({("GET", listing): httpx.Response(200, json={"artifacts": artifacts})})
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.download_release_receipt(REPO, "99", 1)
    assert exc.value.code == code


def test_receipt_rejects_invalid_archive():
    listing = f"{API}/repos/{REPO}/actions/runs/99/artifacts?name=release-receipt-1"
    archive = f"{API}/repos/{REPO}/actions/artifacts/7/zip"
    gateway, _ = _gateway({
        ("GET", listing): httpx.Response(200, json={"artifacts": [
            {"name": "release-receipt-1", "expired": False, "archive_download_url": archive}]}),
        ("GET", archive): httpx.Response(200, content=_zip("[1, 2]")),
    })
    with pytest.raises(GitHubWorkflowError) as exc:
        gateway.download_release_receipt(REPO, "99", 1)
    assert exc.value.code == "receipt_invalid"


def test_latest_semver_tag_ignores_non_release_tags_and_peels_annotated():
    tags = [{"name": n} for n in ("v0.1.9", "v0.1.44", "v0.1.44-rc1", "v01.2.3", "permission-probe-1", "v0.0.99")]
    tag_obj = "a" * 40
    gateway, _ = _gateway({
        ("GET", f"{API}/repos/bawthub/llm-bawt/tags?per_page=100"): httpx.Response(200, json=tags),
        ("GET", f"{API}/repos/bawthub/llm-bawt/git/ref/tags/v0.1.44"): httpx.Response(
            200, json={"object": {"type": "tag", "sha": tag_obj}}),
        ("GET", f"{API}/repos/bawthub/llm-bawt/git/tags/{tag_obj}"): httpx.Response(
            200, json={"object": {"type": "commit", "sha": SHA}}),
    })
    assert gateway.latest_semver_tag("bawthub/llm-bawt") == {"tag": "v0.1.44", "sha": SHA}


def test_branch_head_and_compare():
    gateway, _ = _gateway({
        ("GET", f"{API}/repos/{REPO}/git/ref/heads/main"): httpx.Response(
            200, json={"ref": "refs/heads/main", "object": {"type": "commit", "sha": SHA}}),
        ("GET", f"{API}/repos/{REPO}/compare/v0.1.62...{SHA}"): httpx.Response(
            200, json={"status": "ahead", "ahead_by": 3, "behind_by": 0, "total_commits": 3}),
    })
    assert gateway.resolve_branch_head(REPO, "main") == SHA
    assert gateway.compare(REPO, "v0.1.62", SHA)["ahead_by"] == 3


def test_changed_files_counts_both_sides_of_a_rename():
    url = f"{API}/repos/{REPO}/compare/aaa...bbb?per_page=1"
    files = [{"filename": "elsewhere/handler.py", "previous_filename": "bawthub/handler.py"},
             {"filename": "README.md"}]
    gw, _ = _gateway({("GET", url): httpx.Response(200, json={"files": files})})
    assert gw.changed_files(REPO, "aaa", "bbb") == ["elsewhere/handler.py", "bawthub/handler.py", "README.md"]
