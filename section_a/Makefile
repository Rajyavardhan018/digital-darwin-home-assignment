.PHONY: eval test data

data:
	python scripts/generate_data.py

eval:
	python -m eval.run --input data/test_cases.jsonl --output out --report eval/results.json

test:
	pytest -v
