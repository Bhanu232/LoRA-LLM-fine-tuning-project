PY ?= python

.PHONY: install data tiny smoke compare-smoke sweep-smoke test train compare sweep clean

install:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

data:
	$(PY) scripts/prepare_data.py --dataset support_tickets

tiny: data
	$(PY) scripts/make_tiny_model.py

test:
	$(PY) -m pytest -q

# --- CPU, no downloads ---------------------------------------------------
smoke: tiny
	$(PY) scripts/train.py --config configs/smoke_test.yaml
	$(PY) scripts/compare.py --config configs/smoke_test.yaml --adapter outputs/smoke_test/adapter --merged

sweep-smoke: tiny
	$(PY) scripts/run_experiments.py --sweep configs/sweep_smoke.yaml

# --- GPU, real model -----------------------------------------------------
train: data
	$(PY) scripts/train.py --config configs/lora_qwen0.5b.yaml

compare:
	$(PY) scripts/compare.py --config configs/lora_qwen0.5b.yaml --adapter outputs/lora_qwen0.5b/adapter --merged

sweep: data
	$(PY) scripts/run_experiments.py --sweep configs/sweep_qwen0.5b.yaml

clean:
	rm -rf outputs models/tiny-llama
