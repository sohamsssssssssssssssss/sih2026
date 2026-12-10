.PHONY: api frontend test demo-check warmup build-frontend archive-trace verify-trace docker-cpu docker-gpu deploy-smoke docker-down

api:
	backend/.venv/bin/uvicorn backend.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

test:
	python3 -m pytest backend/test_api.py -q
	cd frontend && npm run build

# Freeze day: build the production frontend once. scripts/run-demo.sh then serves it without rebuilding.
build-frontend:
	@if lsof -nP -iTCP:3000 -sTCP:LISTEN >/dev/null; then echo 'Stop the frontend on port 3000 before rebuilding.' >&2; exit 1; fi
	npm --prefix frontend run build
	@test -s frontend/.next/BUILD_ID && echo "Built frontend $$(cat frontend/.next/BUILD_ID)"

# Finale morning, servers stopped: move the trace to data/runtime/trace/archive/ and start a new chain linked to it.
archive-trace:
	.venv/bin/python -m orchestrator.trace_archive archive

# Verify the current trace chain and every archive it links back to.
verify-trace:
	.venv/bin/python -m orchestrator.trace_archive verify

# With the demo servers up (docs/RUNBOOK.md): PASS/FAIL per finale item.
demo-check:
	.venv/bin/python -m eval.demo_check

# With the demo servers up: load the base model and both adapters before judges arrive. Prints WARM.
warmup:
	.venv/bin/python -m eval.warmup

# --- Docker deployment (docs/deploy.md) -------------------------------------
# One public URL through Caddy: /api/* -> backend, everything else -> frontend.
COMPOSE_CPU = docker compose -f docker-compose.yml
COMPOSE_GPU = docker compose -f docker-compose.yml -f docker-compose.gpu.yml
# deploy-smoke checks the stack started by docker-cpu (cpu) or docker-gpu (gpu).
SMOKE_MODE ?= gpu

docker-cpu:
	$(COMPOSE_CPU) up -d --build

docker-gpu:
	$(COMPOSE_GPU) up -d --build

deploy-smoke:
	deploy/smoke.sh $(SMOKE_MODE)

docker-down:
	$(COMPOSE_GPU) down
