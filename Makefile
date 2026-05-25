.PHONY: install test lint run clean demo

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v

lint:
	flake8 src/ tests/ examples/ --ignore=E501,E266
	black --check src/ tests/ examples/

format:
	black src/ tests/ examples/

demo:
	python -m PYTHONPATH=. examples/run_demo.py

run:
	python -m PYTHONPATH=. src.cli --config configs/example_experiment.yaml

clean:
	rm -rf __pycache__ .pytest_cache data/finetune/*.jsonl data/runs.db
