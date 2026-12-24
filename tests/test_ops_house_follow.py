"""TASK-3216: a bridge image swap moves every running house onto the same image."""
from __future__ import annotations

import copy
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from llm_bawt.ops.app_config_reconcile import approval_text, house_containers, validate_app_spec
from tests.test_ops_app_config_reconcile import (  # noqa: F401 - ``source`` is an autouse fixture
    APP_ID, APP_NAME, SPEC, reconciler, source,
)
from tests.test_ops_bridge_image_swap import BridgeDocker, preflight  # noqa: F401 - fixture
from tests.test_ops_gpu_image_swap import NEW_ID, swap_snapshot

FOLLOW_SPEC = {**SPEC, "image_swap": "deploy", "houses_follow": True}
HOUSES = ("llm-bawt-house-h1", "llm-bawt-house-h2")


class HouseDocker(BridgeDocker):
    """The bridge plus two running houses on the bridge's current image."""

    def __init__(self, *, fail_house=None, house_tests=True, **kwargs):
        super().__init__(**kwargs)
        if house_tests:  # the bridge image built with /opt/house-tests
            self.images[NEW_ID]["Config"]["Labels"]["llm-bawt.house-tests"] = "1"
        self.fail_house = fail_house
        self.house_ids = {}
        base = self.by_name(APP_NAME)
        for index, name in enumerate(HOUSES):
            house = copy.deepcopy(base)
            house["Id"] = f"{index + 1}" * 64
            house["Name"] = f"/{name}"
            house["Config"]["Labels"]["com.docker.compose.service"] = name.rpartition("llm-bawt-")[2]
            self.containers[house["Id"]] = house
            self.house_ids[name] = house["Id"]
        # An ops job container of the same project is never a house.
        job = copy.deepcopy(self.containers["1" * 64])
        job["Id"], job["Name"] = "9" * 64, "/llm-bawt-house-h9"
        job["Config"]["Labels"].update({"com.docker.compose.service": "house-h9", "llm-bawt.ops.job": "x"})
        self.containers[job["Id"]] = job

    def request(self, method, path, *, body=None, headers=None, raw=False):
        url = urlsplit(path)
        if url.path == "/containers/json":
            filters = json.loads(parse_qs(url.query)["filters"][0])
            if self._houses_query(filters):
                self.calls.append((method, path))
                return [{"Id": c["Id"], "Names": [c["Name"]], "Labels": c["Config"]["Labels"]}
                        for c in self.containers.values()
                        if (c.get("State") or {}).get("Running") and not c.get("_render")
                        and (c["Config"].get("Labels") or {}).get("com.docker.compose.project") == "llm-bawt"]
        if method == "POST" and path.endswith("/start") and self.fail_house:
            # The clone is renamed to the house's name before it starts; only
            # the original house container may start under that name.
            target = self.containers.get(path.split("/")[2]) or {}
            if target.get("Name") == f"/{self.fail_house}" and target.get("Id") != self.house_ids[self.fail_house]:
                raise RuntimeError("Docker HTTP 500: cannot start")
        return super().request(method, path, body=body, headers=headers, raw=raw)

    def _houses_query(self, filters):
        return (filters.get("label") == ["com.docker.compose.project=llm-bawt"]
                and filters.get("status") == ["running"])


def _images(api):
    return {name: api.by_name(name)["Image"] for name in (APP_NAME, *HOUSES)}


def test_flag_is_only_valid_true_on_an_image_swap():
    assert validate_app_spec(dict(FOLLOW_SPEC))["houses_follow"] is True
    for bad in ({**SPEC, "houses_follow": True}, {**FOLLOW_SPEC, "houses_follow": 1},
                {**FOLLOW_SPEC, "gpu": True}):
        with pytest.raises(ValueError):
            validate_app_spec(bad)


def test_house_listing_skips_ops_job_containers_and_non_houses():
    api = HouseDocker()
    assert house_containers(api, "llm-bawt") == list(HOUSES)


def test_deploy_moves_every_house_onto_the_bridge_image(tmp_path, preflight):
    api = HouseDocker()
    result = json.loads(reconciler(api, tmp_path, swap_snapshot(api, FOLLOW_SPEC)).run())
    assert result["phase"] == "done"
    assert _images(api) == {APP_NAME: NEW_ID, HOUSES[0]: NEW_ID, HOUSES[1]: NEW_ID}, result.get("warnings")
    for name in HOUSES:
        assert result["houses"][name] == {"moved": True, "previous_image_id": APP_ID, "image_id": NEW_ID,
                                          "warnings": []}
        house = api.by_name(name)
        assert house["Config"]["Labels"]["com.docker.compose.service"] == name.rpartition("llm-bawt-")[2]
    assert api.by_name("llm-bawt-house-h9")["Image"] == APP_ID  # an ops job container is untouched


def test_a_failed_house_keeps_its_old_container_and_never_reverts_the_bridge(tmp_path, preflight):
    api = HouseDocker(fail_house=HOUSES[0])
    result = json.loads(reconciler(api, tmp_path, swap_snapshot(api, FOLLOW_SPEC)).run())
    assert result["phase"] == "done"
    assert _images(api) == {APP_NAME: NEW_ID, HOUSES[0]: APP_ID, HOUSES[1]: NEW_ID}
    assert result["houses"][HOUSES[0]]["moved"] is False and result["houses"][HOUSES[0]]["restored"] is True
    assert any(w.startswith(f"house {HOUSES[0]} not moved") for w in result["warnings"])


def test_houses_stop_after_the_one_that_ran_out_of_time(tmp_path, preflight):
    """The job's deadline signal fires once, so no further house may start."""
    api = HouseDocker()
    request = api.request

    def out_of_time(method, path, **kwargs):
        target = api.containers.get(path.split("/")[2]) or {}
        if path.endswith("/start") and target.get("Name") == f"/{HOUSES[0]}" and not api.deadline_passed:
            api.deadline_passed = True
            raise TimeoutError("operation execution deadline exceeded")
        return request(method, path, **kwargs)

    api.deadline_passed = False
    api.request = out_of_time
    result = json.loads(reconciler(api, tmp_path, swap_snapshot(api, FOLLOW_SPEC)).run())
    assert _images(api) == {APP_NAME: NEW_ID, HOUSES[0]: APP_ID, HOUSES[1]: APP_ID}
    assert result["houses"][HOUSES[0]]["restored"] is True
    assert result["houses"][HOUSES[1]] == {"moved": False, "skipped": "deadline"}
    assert any(HOUSES[1] in w and "ran out of time" in w for w in result["warnings"])


def test_houses_stay_on_an_image_without_the_house_test_environment(tmp_path, preflight):
    """E.g. the first rollback to a bridge image from before houses shared it."""
    api = HouseDocker(house_tests=False)
    result = json.loads(reconciler(api, tmp_path, swap_snapshot(api, FOLLOW_SPEC)).run())
    assert result["phase"] == "done"
    assert _images(api) == {APP_NAME: NEW_ID, HOUSES[0]: APP_ID, HOUSES[1]: APP_ID}
    assert any("llm-bawt.house-tests" in w for w in result["warnings"])


def test_without_the_flag_houses_stay(tmp_path, preflight):
    api = HouseDocker()
    result = json.loads(reconciler(api, tmp_path, swap_snapshot(api, {**SPEC, "image_swap": "deploy"})).run())
    assert "houses" not in result
    assert _images(api) == {APP_NAME: NEW_ID, HOUSES[0]: APP_ID, HOUSES[1]: APP_ID}


def test_approval_card_says_houses_follow(tmp_path):
    api = HouseDocker()
    snap = swap_snapshot(api, FOLLOW_SPEC)
    text = approval_text(FOLLOW_SPEC, snap["config"], None, operation={"version": 1},
                         newly_trusted=snap["newly_trusted"], image_swap=snap["image_swap"])
    assert "every running house" in text
