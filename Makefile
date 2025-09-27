.PHONY: setup download train sample test format

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && python -m spacy download en_core_web_sm

download:
	python -m scripts.download_data --out_dir data/raw

train:
	python -m scripts.run train --config configs/default.yaml

sample:
	python -m scripts.run sample --ckpt outputs/last.ckpt --start_tokens "The Where fight Gandalf" --num_tokens 128

test:
	pytest -q

format:
	ruff check --fix .
