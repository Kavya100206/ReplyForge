.PHONY: install run eval test dataset

install:
	pip install -r requirements.txt

dataset:
	python datasets/generate_dataset.py

run:
	python scripts/run_pipeline.py

eval:
	python scripts/run_pipeline.py --eval-only

validate:
	python evaluator/validate_judge.py

test:
	pytest tests/ -v --tb=short
