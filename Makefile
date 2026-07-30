.PHONY: install server playground test run generate-traces grade help

help:
	@echo "Available commands:"
	@echo "  make install         - Install all project dependencies"
	@echo "  make server          - Launch the ambient Pub/Sub web service on port 8080"
	@echo "  make playground      - Launch the interactive ADK playground UI"
	@echo "  make test            - Run unit tests"
	@echo "  make run             - Run agent via CLI"
	@echo "  make generate-traces - Generate trace artifacts from basic evaluation dataset"
	@echo "  make grade           - Grade generated traces using evaluation metrics"

install:
	agents-cli install

server:
	uv run python -m app.fast_api_app

playground:
	agents-cli playground

test:
	uv run pytest

run:
	agents-cli run

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	uv run python -c "import json; from tests.eval.routing_correctness import evaluate as r; from tests.eval.security_containment import evaluate as s; traces=json.load(open('artifacts/traces/generated_traces.json'))['eval_cases']; print('\n--- Evaluation Summary ---\n'); print(f'{\"Eval Case ID\":<38} | {\"Routing\":<8} | {\"Security\":<8}'); print('-'*62); [print(f'{c[\"eval_case_id\"]:<38} | {r(c)[\"score\"]:^8.1f} | {s(c)[\"score\"]:^8.1f}') for c in traces]"

