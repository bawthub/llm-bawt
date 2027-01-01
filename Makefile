# ─────────────────────────────────────────────────────────────────
# llm-bawt Makefile — cross-platform (Linux / macOS / Windows)
# ─────────────────────────────────────────────────────────────────
#
# Workflow:
#   make up / docker-dev Start the service stack in Docker
#   make dev             Sync local .venv for source development
#   make test / lint     Run tests and linting (uv-based)
#
# ─────────────────────────────────────────────────────────────────

.DEFAULT_GOAL := help

# ── OS detection ────────────────────────────────────────────────
ifeq ($(OS),Windows_NT)
    DETECTED_OS  := Windows
    SHELL        := cmd.exe
    PYTHON       := python
    RM_RF        := rmdir /s /q
    MKDIR        := mkdir
    NULL         := NUL
    SEP          := \\
    # Windows: no color by default
    BLUE         :=
    GREEN        :=
    YELLOW       :=
    RED          :=
    NC           :=
    AND          := &
    CHECK_CMD     = where $(1) >$(NULL) 2>&1
    FIND_PID      = $(error PID-based service management not supported on Windows — use Docker)
else
    DETECTED_OS  := $(shell uname -s)
    PYTHON       := python3
    RM_RF        := rm -rf
    MKDIR         = mkdir -p
    NULL         := /dev/null
    SEP          := /
    BLUE         := \033[0;34m
    GREEN        := \033[0;32m
    YELLOW       := \033[1;33m
    RED          := \033[0;31m
    NC           := \033[0m
    AND          := &&
    CHECK_CMD     = command -v $(1) >$(NULL) 2>&1
    FIND_PID      = cat $(1) 2>$(NULL)
endif

# ── Configurable variables ──────────────────────────────────────
CUDA_ARCHS     ?= 75;80;86;89;90;120  # used by dev-llama
WITH_CUDA      ?= true                # used by dev-llama

# Docker
COMPOSE_BASE   := docker-compose.yml
COMPOSE_DEV    := docker-compose.dev.yml
# The deployed compose file set has ONE source of truth: COMPOSE_FILE (shell or
# .env). It carries overlays such as docker-compose.ops.yml. Explicit -f flags
# override it and silently drop them; with --remove-orphans that deleted
# ops-reconciler and unmounted the ops receipt volume (TASK-1145). Name the
# base+dev files explicitly only when COMPOSE_FILE is defined nowhere.
# scripts/compose-secrets adds the root-only bootstrap secrets when their
# volume exists (TASK-2386) and is plain `docker compose` otherwise.
ifeq ($(origin COMPOSE_FILE)$(filter COMPOSE_FILE=%,$(file <.env)),undefined)
DEV_COMPOSE    := scripts/compose-secrets -- -f $(COMPOSE_BASE) -f $(COMPOSE_DEV)
else
DEV_COMPOSE    := scripts/compose-secrets --
endif

# Local servers
MCP_HOST    ?= 0.0.0.0
MCP_PORT    ?= 8001
SERVICE_HOST   ?= 0.0.0.0
SERVICE_PORT   ?= 8642
MCP_URL     := http://127.0.0.1:$(MCP_PORT)
RUN_DIR        := .run
LOG_DIR        := .logs
MCP_PID     := $(RUN_DIR)/mcp-server.pid
SERVICE_PID    := $(RUN_DIR)/llm-service.pid

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# HELP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

.PHONY: help
help: ## Show this help
	@echo ""
	@echo "llm-bawt — available targets"
	@echo "════════════════════════════════════════════════════"
ifeq ($(DETECTED_OS),Windows)
	@findstr /R /C:"^[a-zA-Z_-]*:.*##" $(MAKEFILE_LIST)
else
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*##"}; {printf "  $(BLUE)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""
endif

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# INSTALLATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

.PHONY: check-python check-uv

check-python: ## Verify Python 3.12+
	@$(PYTHON) -c "import sys; exit(0 if sys.version_info >= (3,12) else 1)" \
		|| (echo "$(RED)Python 3.12+ required$(NC)" && exit 1)
	@echo "$(GREEN)✓ Python OK$(NC)"

check-uv: ## Verify uv is installed
	@$(call CHECK_CMD,uv) || (echo "$(RED)uv not found — install: https://docs.astral.sh/uv/$(NC)" && exit 1)
	@echo "$(GREEN)✓ uv OK$(NC)"


# The terminal client is the BawtHub CLI: `bh chat`, `bh jobs`, `bh status`.

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DEVELOPMENT (uv-based local .venv)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

.PHONY: dev dev-llama

dev: check-uv ## [uv] Sync .venv with all extras (dev, mcp, service, search, memory, hf)
	@echo "$(BLUE)Syncing .venv with all extras...$(NC)"
	uv sync --frozen --inexact --extra dev --extra mcp --extra service --extra search --extra memory --extra huggingface
	@echo "$(GREEN)✓ .venv synced$(NC)"
	@echo "  To check a local server: ./server.sh status (or make docker-status for Compose)"

dev-llama: check-uv ## [uv] Add llama-cpp-python to .venv (CUDA-aware)
ifeq ($(WITH_CUDA),true)
	@echo "$(BLUE)Installing llama-cpp-python with CUDA into .venv...$(NC)"
	CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCHS)" \
		uv pip install llama-cpp-python --reinstall
else
	@echo "$(BLUE)Installing llama-cpp-python (CPU) into .venv...$(NC)"
	uv pip install llama-cpp-python
endif
	@echo "$(GREEN)✓ llama-cpp-python installed$(NC)"

dev-vllm: check-uv ## [uv] Add vLLM to .venv (requires NVIDIA GPU + CUDA)
	@echo "$(BLUE)Installing vLLM into .venv...$(NC)"
	uv pip install vllm
	@echo "$(GREEN)✓ vLLM installed$(NC)"
	@echo "$(YELLOW)Note: vLLM requires NVIDIA GPU + CUDA to run$(NC)"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DOCKER (works identically on Linux / macOS / Windows)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

.PHONY: run up docker-dev down restart restart-app ops-images rebuild logs docker-status docker-shell docker-exec secret-guard

secret-guard: ## Refuse secret values in .env/compose files (names only; TASK-2386)
	@python3 -I src/llm_bawt/secret_guard.py .

run: ## Stop app + bridges, rebuild dev, tail logs
	$(DEV_COMPOSE) down --remove-orphans --timeout 5 app claude-code-bridge
	$(DEV_COMPOSE) up -d app claude-code-bridge
	$(DEV_COMPOSE) logs -f --tail=50 app claude-code-bridge

up: ## Docker compose up (production)
	@echo "Starting containers (production mode)..."
	scripts/compose-secrets -- up -d
	@echo "$(GREEN)✓ Services started on ports $(MCP_PORT) (MCP) and $(SERVICE_PORT) (LLM)$(NC)"

docker-dev: ## Docker compose up (dev mode — mounts ./src)
	@echo "Starting containers (dev mode)..."
	$(DEV_COMPOSE) up -d
	@echo "$(GREEN)✓ Dev mode started — src/ mounted live$(NC)"

down: ## Docker compose down
	scripts/compose-secrets -- down
	@echo "$(GREEN)✓ Containers stopped$(NC)"

restart: ## Restart containers
	scripts/compose-secrets -- restart
	@echo "$(GREEN)✓ Containers restarted$(NC)"

ops-images: ## Build ops reconciler + worker + test runner from one landed SHA (SHA=..., WRITE_ENV=.env to pin)
	@test -n "$(SHA)" || { echo "usage: make ops-images SHA=<landed sha> [WRITE_ENV=.env]"; exit 2; }
	scripts/build-ops-images $(SHA) $(if $(WRITE_ENV),--write-env $(WRITE_ENV))

restart-app: ## Restart ONLY the app (leaves bridges/agents alive)
	$(DEV_COMPOSE) restart app
	@echo "$(GREEN)✓ app restarted (bridges untouched)$(NC)"

rebuild: ## Rebuild and restart containers
	scripts/compose-secrets -- down
	scripts/compose-secrets -- up -d --build
	@echo "$(GREEN)✓ Containers rebuilt and started$(NC)"

# TASK-2765: compose refuses to render without the secrets, so even read-only
# commands go through compose-secrets.
logs: ## Follow container logs
	scripts/compose-secrets -- logs -f --tail=50

docker-status: ## Show container status
	scripts/compose-secrets -- ps

docker-shell: ## Open bash shell in app container
	scripts/compose-secrets -- exec app bash

docker-exec: ## Run command in container (make docker-exec CMD="curl -s localhost:8642/health")
	scripts/compose-secrets -- exec app $(CMD)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LOCAL SERVERS (uv-based — Linux / macOS only)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

.PHONY: server-start server-stop server-restart server-status

ifeq ($(DETECTED_OS),Windows)

server-start server-stop server-restart server-status:
	@echo "$(RED)Local server management requires Linux/macOS. Use Docker targets instead (make up / make down).$(NC)"

else

$(RUN_DIR) $(LOG_DIR):
	@$(MKDIR) $@

server-start: check-uv | $(RUN_DIR) $(LOG_DIR) ## Start MCP + LLM services (background)
	@# --- Memory/MCP server ---
	@if [ -f "$(MCP_PID)" ] && kill -0 $$(cat "$(MCP_PID)") 2>$(NULL); then \
		echo "MCP server already running (pid $$(cat $(MCP_PID)))"; \
	else \
		echo "$(BLUE)[mcp] Starting on $(MCP_HOST):$(MCP_PORT)...$(NC)"; \
		LLM_BAWT_MCP_SERVER_VERBOSE= \
		nohup uv run --extra mcp llm-mcp-server --transport http \
			--host $(MCP_HOST) --port $(MCP_PORT) \
			> $(LOG_DIR)/mcp-server.log 2>&1 & \
		echo $$! > $(MCP_PID); \
	fi
	@# --- Wait for MCP to be ready ---
	@echo "$(BLUE)[llm] Waiting for MCP server...$(NC)"
	@for i in $$(seq 1 20); do \
		if $(PYTHON) -c "import socket; s=socket.socket(); s.settimeout(0.5); exit(0 if s.connect_ex(('127.0.0.1',$(MCP_PORT)))==0 else 1)" 2>$(NULL); then \
			echo "$(GREEN)[llm] MCP server ready$(NC)"; \
			break; \
		fi; \
		sleep 0.5; \
	done
	@# --- LLM service ---
	@if [ -f "$(SERVICE_PID)" ] && kill -0 $$(cat "$(SERVICE_PID)") 2>$(NULL); then \
		echo "llm-service already running (pid $$(cat $(SERVICE_PID)))"; \
	else \
		echo "$(BLUE)[llm] Starting on $(SERVICE_HOST):$(SERVICE_PORT)...$(NC)"; \
		LLM_BAWT_MCP_SERVER_URL="$(MCP_URL)" \
		nohup uv run --extra service --extra search --extra memory llm-service \
			--host $(SERVICE_HOST) --port $(SERVICE_PORT) \
			> $(LOG_DIR)/llm-service.log 2>&1 & \
		echo $$! > $(SERVICE_PID); \
		echo "$(GREEN)✓ Services started$(NC)"; \
	fi
	@$(MAKE) --no-print-directory server-status

server-stop: ## Stop MCP + LLM services
	@if [ -f "$(SERVICE_PID)" ] && kill -0 $$(cat "$(SERVICE_PID)") 2>$(NULL); then \
		echo "Stopping llm-service (pid $$(cat $(SERVICE_PID)))..."; \
		kill $$(cat "$(SERVICE_PID)") 2>$(NULL) || true; \
		sleep 1; \
		kill -0 $$(cat "$(SERVICE_PID)") 2>$(NULL) && kill -9 $$(cat "$(SERVICE_PID)") 2>$(NULL) || true; \
	else \
		echo "llm-service not running"; \
	fi
	@rm -f "$(SERVICE_PID)"
	@if [ -f "$(MCP_PID)" ] && kill -0 $$(cat "$(MCP_PID)") 2>$(NULL); then \
		echo "Stopping MCP server (pid $$(cat $(MCP_PID)))..."; \
		kill $$(cat "$(MCP_PID)") 2>$(NULL) || true; \
		sleep 1; \
		kill -0 $$(cat "$(MCP_PID)") 2>$(NULL) && kill -9 $$(cat "$(MCP_PID)") 2>$(NULL) || true; \
	else \
		echo "MCP server not running"; \
	fi
	@rm -f "$(MCP_PID)"
	@echo "$(GREEN)✓ Services stopped$(NC)"

server-restart: server-stop server-start ## Restart local services

server-status: ## Show local service status
	@if [ -f "$(MCP_PID)" ] && kill -0 $$(cat "$(MCP_PID)") 2>$(NULL); then \
		echo "MCP server: $(GREEN)running$(NC) (pid $$(cat $(MCP_PID))) on port $(MCP_PORT)"; \
	else \
		echo "MCP server: $(RED)stopped$(NC)"; \
	fi
	@if [ -f "$(SERVICE_PID)" ] && kill -0 $$(cat "$(SERVICE_PID)") 2>$(NULL); then \
		echo "llm-service:   $(GREEN)running$(NC) (pid $$(cat $(SERVICE_PID))) on port $(SERVICE_PORT)"; \
	else \
		echo "llm-service:   $(RED)stopped$(NC)"; \
	fi
	@echo "Logs: $(LOG_DIR)/"

endif  # not Windows

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DEV TOOLS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

.PHONY: lint format test test-cov test-integration test-pg-acceptance test-all test-offline contract-guard test-offline-integration test-sdk-probe test-profile test-target test-rules test-snapshot test-stress test-timing-report test-sweep gate gate-receipt test-service test-paid

# Every scenario enters the same locked runner; CI calls these targets too.
# Dev tools share that locked, isolated env: the shared .venv has no dev extra
# (no ruff) and must not be re-synced from a target (TASK-1666).
DEV_ENV := uv run --isolated --frozen --extra dev --extra service --extra mcp --extra search --extra memory
TEST_RUNNER := python3 -m scripts.heavy_guard runner -- $(DEV_ENV) python -m scripts.test_suite

lint: ## Lint with ruff
	$(DEV_ENV) ruff check src/

format: ## Format with ruff
	$(DEV_ENV) ruff format src/

test: ## Fast hermetic unit suite; enforce setup+call+teardown <1s
	$(TEST_RUNNER) unit

test-cov: ## Hermetic coverage (unit marker filter)
	$(TEST_RUNNER) coverage

test-integration: ## Private PG and local HTTP integration, never an operational service
	$(TEST_RUNNER) integration

test-pg-acceptance: ## Private networkless PostgreSQL; one container per run/worker
	$(TEST_RUNNER) pg

test-offline-integration: ## Real local sockets/threads, no DB or service
	$(TEST_RUNNER) offline-integration

test-sdk-probe: ## Opt-in installed SDK CLI vs fake localhost providers; optional NODES=tests/...
	$(TEST_RUNNER) sdk-probe $(NODES)

contract-guard: ## General-use ratchet; private policy is external to tracked source
	python3 scripts/general_use_contract.py

test-offline: ## Unit + private PG + local integration, without the host-private contract guard or host_only tests
	LLM_BAWT_TEST_CONTAINER_RUN=1 $(TEST_RUNNER) offline

test-all: contract-guard ## Exhaustive fail-closed offline gate: contract + unit + private PG + local integration
	$(TEST_RUNNER) offline

test-profile: ## Report all unit durations including setup/call/teardown
	$(TEST_RUNNER) profile

test-target: ## Safe explicit nodes, e.g. make test-target NODES=tests/test_ops_health.py
	$(TEST_RUNNER) target $(NODES)

# Runs with every focused suite: a gap here fails the agent-bridge image build.
IMAGE_COMMANDS_TEST := tests/test_agent_commands.py::test_every_command_named_to_bots_is_in_the_image
test-focused: ## Explicit nodes in a disposable test container (the llm-bawt.test-run focused suite)
	LLM_BAWT_TEST_CONTAINER_RUN=1 $(TEST_RUNNER) target $(NODES) $(IMAGE_COMMANDS_TEST)

# Lint runs even when a test fails, and last, so its errors are in the job's output tail.
test-rules: ## Lint, and tests that read the whole repo, which any change can break (the focused suite's "rules" job)
	@tests=0; LLM_BAWT_TEST_CONTAINER_RUN=1 $(TEST_RUNNER) rules || tests=$$?; \
	$(MAKE) --no-print-directory lint && exit $$tests

# Gate exactly BASE + patches in a throwaway worktree outside ~/dev (TASK-1137).
# PATCHES="/abs/one.patch ..." applies patch files in order.
SNAPSHOT_SUITE := $(if $(SUITE),$(SUITE),$(if $(NODES),target,offline))
test-snapshot: ## Gate BASE + patches in a throwaway worktree: make test-snapshot BASE=<sha> [PATCHES="/abs/x.patch"]
	python3 scripts/test_snapshot.py --base '$(if $(BASE),$(BASE),HEAD)' --suite '$(SNAPSHOT_SUITE)' \
		--author '$(AUTHOR)' $(if $(LOCK_WAIT),--lock-wait '$(LOCK_WAIT)') \
		$(foreach p,$(PATCHES),--patch '$(p)') \
		$(foreach n,$(NODES),--node '$(n)')

# Optional diagnostic, not a SHIP gate (TASK-1457): 2 pinned CPUs, CI's workers.
test-stress: ## Diagnostic: changed tests REPEAT (10) times as CI runs them: make test-stress [STRESS_BASE=origin/master] [FILES=...]
	$(TEST_RUNNER) stress $(if $(STRESS_BASE),--stress-base '$(STRESS_BASE)') \
		$(if $(REPEAT),--repeat '$(REPEAT)') $(FILES)

test-timing-report: ## Report-only (TASK-1457): unit tests that depend on timing, on a virtual clock; never a gate
	$(TEST_RUNNER) timing-report

test-sweep: ## One round of every offline test as CI runs it (2 pinned CPUs)
	$(TEST_RUNNER) stress --all --repeat 1

gate: ## SHIP gate: lint, then test-all, at exactly a commit, in a throwaway worktree: make gate REV=<sha> AUTHOR=<bot>
	python3 scripts/test_snapshot.py --base '$(if $(REV),$(REV),HEAD)' --suite gate --author '$(AUTHOR)' \
		$(if $(LOCK_WAIT),--lock-wait '$(LOCK_WAIT)') $(foreach p,$(PATCHES),--patch '$(p)')

gate-receipt: ## Newest gate receipt for a commit (exit 0 only if PASSED): make gate-receipt REV=<sha>
	python3 scripts/test_snapshot.py --receipt-for '$(if $(REV),$(REV),HEAD)'

test-service: ## Refuse unverified live service until an isolated target is wired
	$(TEST_RUNNER) service

test-paid: ## Refuse paid calls until isolated target/credentials are wired
	$(TEST_RUNNER) paid

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SCHEMA MIGRATIONS (Alembic, TASK-631) — read migrations/README.md first
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

.PHONY: migrate migrate-current migrate-schema-snapshot

migrate-current: ## Show the database's Alembic revision (read-only)
	alembic current

migrate: ## Apply pending Alembic revisions, exactly as the app does at startup
	python -c "from llm_bawt.utils.alembic_state import upgrade_by_hand; upgrade_by_hand()"
	alembic current

migrate-schema-snapshot: ## Regenerate migrations/baseline_schema.sql (PGHOST/PGUSER/PGDATABASE + PGPASSFILE)
	scripts/alembic_schema_snapshot.sh migrations/baseline_schema.sql

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CLEAN
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

.PHONY: clean clean-all

clean: ## Remove build artifacts and caches
	$(RM_RF) dist build *.egg-info .pytest_cache .ruff_cache
ifeq ($(DETECTED_OS),Windows)
	-for /d /r . %%d in (__pycache__) do @if exist "%%d" rmdir /s /q "%%d"
else
	find . -type d -name __pycache__ -exec rm -rf {} + 2>$(NULL) || true
endif
	@echo "$(GREEN)✓ Cleaned$(NC)"

clean-all: clean ## Remove .venv, logs, and run dirs too
	$(RM_RF) .venv $(LOG_DIR) $(RUN_DIR)
	@echo "$(GREEN)✓ Deep cleaned$(NC)"
