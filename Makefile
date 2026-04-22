SHELL         := /bin/bash

PYTHON        = .venv/bin/python
HYDRA_FULL_ERROR = 1
MODEL        ?= xgb
MODEL_PATH   ?= models/$(MODEL)/model.pkl
PIPELINE_PATH ?= models/pipeline.pkl
PORT         ?= 8000
HOST         ?= 0.0.0.0

TRAIN_LOG         = train.log
TRAIN_MODELS      = lr xgb rf mlp
FAMILY_TRAIN_LOG  = train_family.log
FAMILY_MODELS     = lr_family xgb_family rf_family mlp_family
FLOOD_TRAIN_LOG   = train_flood.log
FLOOD_MODELS      = lr_flood xgb_flood rf_flood mlp_flood
_SEP         = ================================================================================
_SEP_LIGHT   = --------------------------------------------------------------------------------

export HYDRA_FULL_ERROR

.PHONY: setup data train train-all train-family train-all-family train-flood train-all-flood serve simulate test lint docker clean health

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

data:
	$(PYTHON) scripts/download_data.py

train:
	$(PYTHON) scripts/train_pipeline.py model=$(MODEL)

train-all:
	@{ \
		echo "$(_SEP)"; \
		echo "TRAINING RUN STARTED: $$(date '+%Y-%m-%d %H:%M:%S')"; \
		echo "SEQUENCE: $(TRAIN_MODELS)"; \
		echo "$(_SEP)"; \
	} > $(TRAIN_LOG)
	@for model in $(TRAIN_MODELS); do \
		{ \
			echo ""; \
			echo "$(_SEP)"; \
			echo "MODEL: $$model  |  START: $$(date '+%Y-%m-%d %H:%M:%S')"; \
			echo "$(_SEP)"; \
		} >> $(TRAIN_LOG); \
		$(PYTHON) scripts/train_pipeline.py model=$$model >> $(TRAIN_LOG) 2>&1; \
		rc=$$?; \
		{ \
			echo ""; \
			echo "$(_SEP_LIGHT)"; \
			echo "MODEL: $$model  |  END: $$(date '+%Y-%m-%d %H:%M:%S')  |  EXIT: $$rc"; \
			echo "$(_SEP_LIGHT)"; \
		} >> $(TRAIN_LOG); \
	done
	@{ \
		echo ""; \
		echo "$(_SEP)"; \
		echo "TRAINING RUN COMPLETE: $$(date '+%Y-%m-%d %H:%M:%S')"; \
		echo "$(_SEP)"; \
	} >> $(TRAIN_LOG)

train-family:
	$(PYTHON) scripts/train_pipeline.py --config-name=config_family model=$(MODEL)

train-all-family:
	@{ \
		echo "$(_SEP)"; \
		echo "FAMILY TRAINING RUN STARTED: $$(date '+%Y-%m-%d %H:%M:%S')"; \
		echo "SEQUENCE: $(FAMILY_MODELS)"; \
		echo "$(_SEP)"; \
	} > $(FAMILY_TRAIN_LOG)
	@for model in $(FAMILY_MODELS); do \
		{ \
			echo ""; \
			echo "$(_SEP)"; \
			echo "MODEL: $$model  |  START: $$(date '+%Y-%m-%d %H:%M:%S')"; \
			echo "$(_SEP)"; \
		} >> $(FAMILY_TRAIN_LOG); \
		$(PYTHON) scripts/train_pipeline.py --config-name=config_family model=$$model >> $(FAMILY_TRAIN_LOG) 2>&1; \
		rc=$$?; \
		{ \
			echo ""; \
			echo "$(_SEP_LIGHT)"; \
			echo "MODEL: $$model  |  END: $$(date '+%Y-%m-%d %H:%M:%S')  |  EXIT: $$rc"; \
			echo "$(_SEP_LIGHT)"; \
		} >> $(FAMILY_TRAIN_LOG); \
	done
	@{ \
		echo ""; \
		echo "$(_SEP)"; \
		echo "FAMILY TRAINING RUN COMPLETE: $$(date '+%Y-%m-%d %H:%M:%S')"; \
		echo "$(_SEP)"; \
	} >> $(FAMILY_TRAIN_LOG)

train-flood:
	$(PYTHON) scripts/train_pipeline.py --config-name=config_flood model=$(MODEL)

train-all-flood:
	@{ \
		echo "$(_SEP)"; \
		echo "FLOOD TRAINING RUN STARTED: $$(date '+%Y-%m-%d %H:%M:%S')"; \
		echo "SEQUENCE: $(FLOOD_MODELS)"; \
		echo "$(_SEP)"; \
	} > $(FLOOD_TRAIN_LOG)
	@for model in $(FLOOD_MODELS); do \
		{ \
			echo ""; \
			echo "$(_SEP)"; \
			echo "MODEL: $$model  |  START: $$(date '+%Y-%m-%d %H:%M:%S')"; \
			echo "$(_SEP)"; \
		} >> $(FLOOD_TRAIN_LOG); \
		$(PYTHON) scripts/train_pipeline.py --config-name=config_flood model=$$model >> $(FLOOD_TRAIN_LOG) 2>&1; \
		rc=$$?; \
		{ \
			echo ""; \
			echo "$(_SEP_LIGHT)"; \
			echo "MODEL: $$model  |  END: $$(date '+%Y-%m-%d %H:%M:%S')  |  EXIT: $$rc"; \
			echo "$(_SEP_LIGHT)"; \
		} >> $(FLOOD_TRAIN_LOG); \
	done
	@{ \
		echo ""; \
		echo "$(_SEP)"; \
		echo "FLOOD TRAINING RUN COMPLETE: $$(date '+%Y-%m-%d %H:%M:%S')"; \
		echo "$(_SEP)"; \
	} >> $(FLOOD_TRAIN_LOG)

serve:
	MODEL_PATH=$(MODEL_PATH) PIPELINE_PATH=$(PIPELINE_PATH) \
	.venv/bin/uvicorn src.serving.app:app \
	  --host $(HOST) --port $(PORT) --workers 2

health:
	curl -sf http://localhost:$(PORT)/v1/health/ready | python3 -m json.tool

simulate:
	$(PYTHON) scripts/stream_simulator.py

test:
	.venv/bin/pytest tests/unit -v
	.venv/bin/pytest tests/integration -v
	.venv/bin/pytest tests/performance -v

lint:
	.venv/bin/ruff check src tests scripts
	.venv/bin/mypy src

docker:
	docker compose -f docker/docker-compose.yml build
	docker compose -f docker/docker-compose.yml up -d

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -name "*.pyc" -delete
	rm -rf mlruns .ruff_cache outputs .hydra reports
