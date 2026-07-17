.PHONY: install test lint fast run dashboard clean

install:
	python -m pip install -e ".[dashboard,dev]"

test:
	pytest

lint:
	ruff check .

fast:
	python scripts/run_pipeline.py --config config/project.yaml --fast

run:
	python scripts/run_pipeline.py --config config/project.yaml

dashboard:
	python -m streamlit run app/dashboard.py

clean:
	rm -rf .pytest_cache .ruff_cache src/*.egg-info src/*/*.egg-info
