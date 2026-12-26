"""Seeded agent-path guardrails; never mistake documentation for a command."""
import re

import pytest

from llm_bawt.approvals.defaults import _STABLE_SHELL_DEFAULT_POLICIES


@pytest.mark.parametrize("command", [
    "make rebuild-prod",
    "cd /home/operator/dev/bawthub && make rebuild-prod",
    "cd /home/operator/dev/bawthub && docker compose up -d --build frontend-prod",
    "make snapshot-rebuild",
    "make -o version-release snapshot-rebuild",
    "ssh operator@172.18.0.1 'cd /home/operator/dev/bawthub && make rebuild-prod'",
    "docker stop bawthub-frontend-prod-1",
    "ssh operator@172.18.0.1 'docker restart bawthub-frontend-prod-1'",
    "docker compose up -d --build frontend-prod",
    "git pull && make rebuild-prod",
    "cd /srv/app; make rebuild-prod",
    "make -C /srv/app rebuild-prod",
    "make -j4 --directory=/srv/app lint rebuild-prod",
    "docker ps && docker restart bawthub-frontend-prod-1",
    "docker rm -f bawthub-frontend-prod-1 && echo done",
    "docker compose --profile prod -f a.yml -f b.yml up -d frontend-prod",
    "docker compose -p app --env-file .env restart frontend-prod",
    "sudo docker stop other bawthub-frontend-prod-1",
    "bash -c 'git pull; make rebuild-prod'",
    "docker --context default -D container stop -t 5 bawthub-frontend-prod-1",
    "docker compose --file=a.yml --ansi never build --no-cache frontend-prod",
    # TASK-4167: forms an earlier rewrite let through.
    "cd /srv/app 2>/dev/null && make rebuild-prod",
    "cd /srv/app \\\n && make rebuild-prod",
    "cd $(git rev-parse --show-toplevel) && make rebuild-prod",
    "make rebuild-prod>/tmp/log",
    "\\make rebuild-prod",
    "\\docker restart bawthub-frontend-prod-1",
    "make 2>&1 rebuild-prod",
    "make \\\n  'rebuild-prod'",
    "make VERSION=$(cat v) rebuild-prod",
    "git pull 2>&1 | tail -1 && make rebuild-prod",
    "git pull >/dev/null; make rebuild-prod",
    "(cd /srv/app && make rebuild-prod)",
    "(git pull) && make rebuild-prod",
    "out=$(make rebuild-prod)",
    "if make rebuild-prod; then echo ok; fi",
    "# note\nmake rebuild-prod",
    "# don't; stop\nmake rebuild-prod",
    "docker restart 'bawthub-frontend-prod-1'",
    'docker compose up -d "frontend-prod"',
    "docker-compose up -d frontend-prod",
    "docker-compose -f a.yml restart frontend-prod",
    "docker compose --profile prod up -d",
    "docker compose --profile=prod -f a.yml up -d --build 2>&1 | tail",
    'ssh operator@host "cd /srv/app 2>/dev/null && make rebuild-prod"',
    "ssh operator@host 'cd \"/srv/a b\" && (make rebuild-prod)'",
    'bash -c "docker restart \\"bawthub-frontend-prod-1\\""',
])
def test_seeded_agent_release_mutations_are_denied(command):
    rules = _STABLE_SHELL_DEFAULT_POLICIES
    assert any(re.search(rule["pattern"], command) for rule in rules), command
    assert all(rule["action"] == "deny" for rule in rules)


@pytest.mark.parametrize("command", [
    'rg -n "make rebuild-prod" references/prod-release.md',
    'python3 -c "print(\'docker stop bawthub-frontend-prod-1\')"',
    'docker inspect bawthub-frontend-prod-1',
    'docker stop local-test-container',
    'make mode-status',
    '\\make mode-status',
    'echo \\make rebuild-prod',
    'make rebuild-production-notes',
    'echo "git pull && make rebuild-prod"',
    'grep -n "docker compose up frontend-prod" notes.md',
    'docker compose up -d frontend && echo frontend-prod',
    'docker compose logs frontend-prod',
    'docker inspect stop frontend-prod',
    'docker -D inspect stop frontend-prod',
    'docker compose -f a.yml logs up frontend-prod',
    'docker exec web kill bawthub-frontend-prod-1',
    'echo ok # ; make rebuild-prod',
    'echo a \\; make rebuild-prod',
    'git commit -m "fix (make rebuild-prod) && docker restart bawthub-frontend-prod-1"',
    "ssh operator@host 'grep \"x; make rebuild-prod\" notes.md'",
    'make lint > rebuild-prod',
    'docker logs bawthub-frontend-prod-1 2>&1 | tail',
    'docker compose --profile prod up -d redis',
    'docker compose --profile prod logs -f',
    'docker compose --profile dev up -d',
])
def test_seeded_guards_do_not_match_read_only_commands(command):
    rules = _STABLE_SHELL_DEFAULT_POLICIES
    assert not any(re.search(rule["pattern"], command) for rule in rules), command


def test_seeded_patterns_fit_the_store_and_fail_fast():
    import time

    for rule in _STABLE_SHELL_DEFAULT_POLICIES:
        assert len(rule["pattern"]) <= 8192
        for near_miss in ("make " + "-j4 A=1 word " * 400, "docker compose " + "-f a.yml " * 400 + "up " + "x " * 400,
                          "docker compose " + "-f " * 800, "docker " + "-f a " * 400 + "compose " + "-p b " * 400,
                          "docker rm " + "name " * 800, "git status && " * 300 + "make",
                          "make " + "2>&1 " * 1500, "( " * 3000, "'" * 1501, "\\\n" * 2000, "# " * 2000,
                          "make " + "$(a) " * 1000, "find . -exec " * 300, "bash -c 'x " * 200,
                          "docker compose " + "--profile prod " * 600 + "up " + "-d " * 500 + "x"):
            started = time.perf_counter()
            assert re.search(rule["pattern"], near_miss) is None
            # timing-ok: hang detector; a near miss fails in ms, the exponential backtracking it guards against never ends
            assert time.perf_counter() - started < 1
