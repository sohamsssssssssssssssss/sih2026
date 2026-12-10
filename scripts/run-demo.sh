#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
# Default: serve the existing production build (build once with `make build-frontend`).
# --rebuild: build first. --dev: next dev with hot reload.
rebuild=0
case "$*" in
  "") frontend_command=start ;;
  --rebuild) frontend_command=start; rebuild=1 ;;
  --dev) frontend_command=dev ;;
  *) echo 'Usage: bash scripts/run-demo.sh [--rebuild | --dev]' >&2; exit 2 ;;
esac

if [[ ! -x .venv/bin/python || ! -f frontend/node_modules/next/dist/bin/next ]]; then
  echo 'Install the backend and frontend dependencies first. See README → Run the demo locally.' >&2
  exit 1
fi

require_free_ports() {
  if lsof -nP -iTCP:3000 -iTCP:8000 -sTCP:LISTEN; then
    echo 'Ports 3000 and 8000 must be free. Stop the existing servers before launching the demo.' >&2
    exit 1
  fi
}

require_free_ports
unset SATQUERY_ALLOW_MPS
export NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
export SATQUERY_VQA_MLX=${SATQUERY_VQA_MLX:-1}
export NEXT_TELEMETRY_DISABLED=1
export PYTHONDONTWRITEBYTECODE=1
if [[ "$(uname -s)" == Darwin ]]; then
  export SATQUERY_MAC_GROUNDING=1
fi
if [[ "${SATQUERY_MAC_ADAPTERS:-0}" == 1 ]]; then
  export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

if [[ "$frontend_command" == start ]]; then
  if (( rebuild )) || [[ ! -s frontend/.next/BUILD_ID ]]; then
    npm --prefix frontend run build
    if [[ ! -s frontend/.next/BUILD_ID ]]; then
      echo 'Production build missing frontend/.next/BUILD_ID. Check the build output above.' >&2
      exit 1
    fi
  else
    # Sources the build reads; tests and e2e specs do not change the served UI.
    stale=$(cd frontend && find app components lib animation public next.config.ts package.json package-lock.json \
      tsconfig.json tailwind.config.ts postcss.config.mjs components.json -newer .next/BUILD_ID -type f \
      ! -name '*.test.ts' ! -name '*.test.tsx' ! -path 'public/maplibre/*' 2>/dev/null | head -5)
    if [[ -n "$stale" ]]; then
      echo 'WARNING: the frontend build is older than these sources, so the UI served is stale:' >&2
      echo "$stale" | sed 's/^/  frontend\//' >&2
      echo 'Run `make build-frontend` (or launch with --rebuild) to serve the current UI.' >&2
    else
      echo "Serving the existing frontend build ($(cat frontend/.next/BUILD_ID))."
    fi
  fi
else
  npm --prefix frontend run copy-maplibre-worker
fi
require_free_ports

.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
backend=$!
frontend=
cleanup() {
  if [[ -n "$frontend" ]]; then
    kill "$frontend" 2>/dev/null || true
    wait "$frontend" 2>/dev/null || true
  fi
  kill "$backend" 2>/dev/null || true
  wait "$backend" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

backend_started=$SECONDS
until curl --max-time 1 -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; do
  if ! kill -0 "$backend" 2>/dev/null || (( SECONDS - backend_started > 75 )); then
    echo 'The demo backend did not become ready. Check the server output above.' >&2
    exit 1
  fi
  sleep 1
done
(
  cd frontend
  exec node node_modules/next/dist/bin/next "$frontend_command" --hostname 127.0.0.1 --port 3000
) &
frontend=$!

frontend_started=$SECONDS
until curl --max-time 2 -fsS http://127.0.0.1:3000/ask >/dev/null 2>&1; do
  if ! kill -0 "$frontend" 2>/dev/null || ! kill -0 "$backend" 2>/dev/null || (( SECONDS - frontend_started > 60 )); then
    echo 'The demo frontend did not become ready. Check the server output above.' >&2
    exit 1
  fi
  sleep 1
done

echo 'SatQuery Ask: http://127.0.0.1:3000/ask'
while kill -0 "$backend" 2>/dev/null && kill -0 "$frontend" 2>/dev/null; do sleep 1; done
echo 'A demo server stopped. Check the server output above.' >&2
exit 1
