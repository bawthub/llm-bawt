#!/usr/bin/env bash
set -euo pipefail

COMPOSE_BASE="docker-compose.yml"
COMPOSE_DEV="docker-compose.dev.yml"

# Dev compose. COMPOSE_FILE (shell or .env) is the single source of truth for
# the deployed file set, including overlays like docker-compose.ops.yml; -f
# flags would override it and drop them (TASK-1145). Name base+dev only when
# COMPOSE_FILE is defined nowhere.
dev_compose() {
  if [[ -n "${COMPOSE_FILE:-}" ]] || grep -qE '^COMPOSE_FILE=' .env 2>/dev/null; then
    scripts/compose-secrets -- "$@"
  else
    scripts/compose-secrets -- -f "$COMPOSE_BASE" -f "$COMPOSE_DEV" "$@"
  fi
}

usage() {
  cat <<EOF
Docker management script for llm-bawt

USAGE:
    ./run.sh [COMMAND] [OPTIONS]

COMMANDS:
    up              Start containers (production mode)
    dev             Start containers in dev mode (live source mounting)
    down            Stop and remove containers
    restart         Restart containers
    rebuild         Rebuild and restart containers
    logs            Follow container logs
    status          Show container status
    exec            Execute command in container
    shell           Open bash shell in container

OPTIONS:
    -f, --force     Force rebuild (ignores cache)
    -d, --detach    Run in background (default for up/dev)

EXAMPLES:
    # Start production mode
    ./run.sh up

    # Start dev mode with live code mounting
    ./run.sh dev

    # Rebuild and restart
    ./run.sh rebuild

    # View logs
    ./run.sh logs

    # Stop everything
    ./run.sh down

    # Open shell in container
    ./run.sh shell

    # Run a command in container
    ./run.sh exec curl -s localhost:8642/health

DEVELOPMENT:
    Dev mode mounts ./src for live code changes.
    After changing code: ./run.sh restart
    No rebuild needed - just restart!

PRODUCTION:
    Production mode has source baked into image.
    After changing code: ./run.sh rebuild
EOF
}

case "${1:-help}" in
  up)
    echo "Starting containers (production mode)..."
    scripts/compose-secrets -- up -d
    echo "✓ Services started on ports 8001 (MCP) and 8642 (LLM)"
    echo "Run './run.sh logs' to view output"
    ;;

  dev)
    echo "Starting containers (dev mode with live mounting)..."
    dev_compose up -d
    echo "✓ Dev mode started - source code mounted from ./src"
    echo "✓ After code changes: ./run.sh restart"
    echo "Run './run.sh logs' to view output"
    ;;

  down)
    echo "Stopping containers..."
    scripts/compose-secrets -- down
    echo "✓ Containers stopped and removed"
    ;;

  restart)
    echo "Restarting containers..."
    if scripts/compose-secrets -- ps | grep -q llm-bawt-app; then
      # Check if dev mode (has source mount)
      if docker inspect llm-bawt-app 2>/dev/null | grep -q "/app/src"; then
        dev_compose restart
        echo "✓ Dev containers restarted"
      else
        scripts/compose-secrets -- restart
        echo "✓ Production containers restarted"
      fi
    else
      echo "No containers running. Use './run.sh up' or './run.sh dev'"
      exit 1
    fi
    ;;

  rebuild)
    echo "Rebuilding and restarting containers..."
    scripts/compose-secrets -- down
    scripts/compose-secrets -- up -d --build
    echo "✓ Containers rebuilt and started"
    echo "Run './run.sh logs' to view output"
    ;;

  logs)
    echo "Following container logs (Ctrl+C to exit)..."
    scripts/compose-secrets -- logs -f --tail=50
    ;;

  status|ps)
    echo "Container status:"
    scripts/compose-secrets -- ps
    echo ""
    echo "To check service health: ./run.sh exec curl -s localhost:8642/health"
    ;;

  exec)
    shift
    if [[ $# -eq 0 ]]; then
      echo "Usage: ./run.sh exec <command>"
      echo "Example: ./run.sh exec curl -s localhost:8642/health"
      exit 1
    fi
    scripts/compose-secrets -- exec app "$@"
    ;;

  shell|bash)
    echo "Opening shell in container..."
    scripts/compose-secrets -- exec app bash
    ;;

  help|-h|--help)
    usage
    ;;

  *)
    echo "Unknown command: $1"
    echo ""
    usage
    exit 1
    ;;
esac
