.PHONY: install test run eval bench docker clean

install:
	pip install -e ".[server,dev]"

test:
	pytest -q

run:
	uvicorn edge_agent.server.app:app --host 0.0.0.0 --port 8000

chat:
	edge-agent

eval:
	./scripts/run_eval.sh

bench:
	./scripts/run_benchmarks.sh

docker:
	docker compose up --build

clean:
	rm -rf eval/results benchmarks/results .pytest_cache **/__pycache__
