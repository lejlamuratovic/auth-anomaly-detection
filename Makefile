.PHONY: help install dev-install test format lint clean run-all

help:
	@echo "Available commands:"
	@echo "  make install       - Install production dependencies"
	@echo "  make dev-install   - Install with development dependencies"
	@echo "  make test          - Run tests with coverage"
	@echo "  make format        - Format code with black and isort"
	@echo "  make lint          - Run linting checks"
	@echo "  make clean         - Remove build artifacts and caches"
	@echo "  make run-all       - Run full experiment pipeline"

install:
	pip install -r requirements.txt

dev-install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v --cov=src/authdet --cov-report=term-missing --cov-report=html

format:
	black src/ tests/ scripts/
	isort src/ tests/ scripts/

lint:
	flake8 src/ tests/ --max-line-length=100
	mypy src/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/ dist/ .pytest_cache/ .coverage htmlcov/

run-all:
	python -m authdet.cli run-all --config configs/experiment.yaml

# Individual pipeline steps
prepare:
	python -m authdet.cli prepare --config configs/experiment.yaml

inject:
	python -m authdet.cli inject --config configs/experiment.yaml

features:
	python -m authdet.cli features --config configs/experiment.yaml

train:
	python -m authdet.cli train --config configs/experiment.yaml

evaluate:
	python -m authdet.cli evaluate --config configs/experiment.yaml
