# IoT Intrusion Detection System

> End-to-end machine learning pipeline for real-time IoT network intrusion detection — from raw packet captures to a live REST API with drift monitoring, explainability, and a full observability stack.

---

## Overview

This project builds a production-grade Intrusion Detection System (IDS) trained on the **CICIoT2023** benchmark dataset. It classifies network flow records into 34 categories (1 benign + 33 attack types) and deploys the best model as a streaming FastAPI service with real-time drift detection, Prometheus metrics, Grafana dashboards, and an interactive Streamlit UI.

The system is designed to reflect a realistic operational security workflow: handling class imbalance, preventing data leakage, comparing multiple model families, tuning decision thresholds for low false alarm rates, and monitoring for distribution shift after deployment.

---

## Results

| Model | Macro-F1 | Precision | Recall | FPR Benign |
|---|---|---|---|---|
| Logistic Regression | 0.551 | 0.570 | 0.590 | 0.474 |
| MLP Neural Network | 0.585 | 0.611 | 0.626 | 0.097 |
| Random Forest | 0.611 | 0.639 | 0.628 | 0.088 |
| **XGBoost** | **0.629** | **0.639** | **0.646** | **0.095** |

*Evaluated on the held-out test split after per-class threshold tuning (FPR budget ≤ 1%).*

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Data Layer                           │
│   CICIoT2023 CSVs → DuckDB → train / val / test Parquet    │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                     Training Pipeline                       │
│  Schema Validation → Feature Engineering (64 features)     │
│  → SMOTE → Preprocessing → Model Training → Evaluation     │
│  → Threshold Tuning → SHAP → MLflow → model.pkl            │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                    Serving Stack                            │
│                                                             │
│   FastAPI :8000          Streamlit UI :8501                 │
│   ├─ POST /v1/predict    ├─ Model selector                  │
│   ├─ POST /v1/batch-predict  ├─ Feature presets             │
│   ├─ POST /v1/explain    ├─ Probability chart               │
│   ├─ GET  /v1/drift      └─ SHAP attribution chart          │
│   └─ GET  /v1/health                                        │
│                                                             │
│   Prometheus :9090  →  Grafana :3000                        │
│   Fluent Bit  →  logs/iot-ids.log                           │
└─────────────────────────────────────────────────────────────┘
```

---

## Dataset

**[CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html)** — Canadian Institute for Cybersecurity, University of New Brunswick.

- **105 IoT devices** in a realistic testbed (cameras, smart TVs, thermostats, sensors)
- **34 traffic classes**: 1 BENIGN + 33 attack types
- **39 flow-level features** per record (TCP flags, rates, packet size statistics, protocol presence)
- Attack families: DDoS · DoS · Mirai Botnet · Reconnaissance · Web Attacks · Credential Attacks · Network Intrusion · Malware

Splits are file-based (by capture session) to prevent leakage from correlated flow records.

---

## Project Structure

```
iot-intrusion-detection/
├── configs/                    # Hydra/OmegaConf configuration files
│   ├── config.yaml             # Top-level pipeline config
│   ├── data.yaml               # Dataset paths and split settings
│   ├── features.yaml           # Feature engineering settings
│   ├── monitoring.yaml         # Drift thresholds and alert rules
│   ├── training.yaml           # Training hyperparameters
│   └── model/                  # Per-model config files (lr, rf, xgb, mlp)
├── data/
│   └── splits/                 # train.parquet · val.parquet · test.parquet
├── docker/
│   ├── docker-compose.yml      # Development stack (build from source)
│   ├── Dockerfile.serve        # FastAPI serving image
│   ├── Dockerfile.ui           # Streamlit UI image
│   ├── prometheus.yml          # Prometheus scrape config
│   ├── fluent-bit/             # Log aggregation config
│   └── grafana/provisioning/   # Pre-provisioned Grafana dashboard
├── models/
│   ├── pipeline.pkl            # Fitted preprocessing pipeline
│   ├── xgb/                    # XGBoost model + metadata
│   ├── lr/                     # Logistic Regression model + metadata
│   ├── rf/                     # Random Forest model + metadata
│   └── mlp/                    # MLP model + metadata
├── scripts/
│   ├── train_pipeline.py       # End-to-end training script
│   ├── stream_simulator.py     # Streaming prediction simulator
│   ├── download_data.py        # Dataset ingestion and split creation
│   └── make_pdf.py             # Report generation utility
├── src/
│   ├── data/                   # Loader, validator, splitter, label mapper
│   ├── features/               # Pipeline builder, transformers, leakage check
│   ├── models/                 # Base class, LR, RF, XGBoost, MLP, trainer, evaluator
│   ├── serving/                # FastAPI app, endpoints, predictor, schemas, metrics
│   ├── monitoring/             # Drift detector, streaming buffer, alert engine
│   └── ui/                     # Streamlit dashboard and UI metrics
├── tests/
│   ├── unit/                   # Schema and pipeline unit tests
│   ├── integration/            # API integration tests
│   └── performance/            # Model regression tests
├── logs/                       # Container log output (Fluent Bit)
├── REPORT.md                   # One-page technical report
├── PROJECT_REPORT.md           # Full technical documentation
└── pyproject.toml              # Dependencies and tooling config
```

---

## Quickstart

### Option A — Run from Docker Hub (no source code needed)

Download the deployment bundle from the shared Google Drive (or clone this repo and go to iot-ids-deploy directory), extract it, and run:

```bash
unzip iot-ids-deploy.zip
cd iot-ids-deploy
docker compose up -d
```

See `deliverables/instructions.md` for full details.

### Option B — Build from Source

**1. Clone and set up the environment:**

```bash
git clone https://github.com/Husseinchr/iot-intrusion-detection.git
cd iot-intrusion-detection
make setup
```

**2. Download and prepare the dataset:**

```bash
make data
```

**3. Train all models:**

```bash
make train-all         # 34-class (lr, rf, xgb, mlp)
make train-all-family  # 9-class attack families
make train-all-flood   # 8-class flood grouping
```

To train a single model only:

```bash
make train MODEL=xgb          # 34-class XGBoost
make train-family MODEL=rf    # 9-class Random Forest
make train-flood MODEL=mlp    # 8-class MLP
```

**4. Start the full stack:**

```bash
make docker
```

---

## Services

| Service | URL | Description |
|---|---|---|
| Streamlit UI | http://localhost:8501 | Interactive prediction dashboard |
| FastAPI | http://localhost:8000/docs | REST API with auto-generated docs |
| Grafana | http://localhost:3000 | Monitoring dashboard (`admin` / `admin`) |
| Prometheus | http://localhost:9090 | Raw metrics explorer |

Other useful commands:

```bash
make serve        # Run the API locally (outside Docker)
make simulate     # Stream test records through the API
make health       # Check API health endpoint
make test         # Run unit, integration, and performance tests
make lint         # Run ruff + mypy
make clean        # Remove caches and build artifacts
```

---

## API Reference

### Single Prediction

```bash
POST /v1/predict
Content-Type: application/json

{ "features": { "Header_Length": 20.0, "Rate": 20000.0, ... } }
```

### Batch Prediction (up to 1000 records)

```bash
POST /v1/batch-predict
```

### SHAP Explanation

```bash
POST /v1/explain
```

### Drift Status

```bash
GET /v1/drift
```

### Model Info

```bash
GET /v1/info
```

---

## Key Design Decisions

**File-based train/val/test splits** — Entire capture sessions are kept together to prevent leakage from temporally correlated flow records.

**Mutual information leakage audit** — Any feature with normalized MI > 0.95 relative to the label triggers a hard error before training begins.

**SMOTE in feature space** — Minority class oversampling is applied after preprocessing so synthetic samples are generated in the scaled, engineered feature space.

**Per-class threshold tuning** — A 2D grid search over benign/attack thresholds is run on the validation set to maximize macro-F1 subject to FPR\_benign ≤ 1%.

**Lazy evidently import** — The evidently drift library is imported lazily inside `DriftDetector` methods only, preventing startup failures from version incompatibilities.

---

## Monitoring

The `StreamingDriftMonitor` maintains a sliding window of 10,000 predictions and checks for drift using three independent signals:

| Signal | Method | Threshold |
|---|---|---|
| Feature distribution | KS test (8 key features) | p < 0.01 |
| Predicted class mix | Chi-square test | p < 0.01 |
| Alert rate spike | Non-benign fraction | > 30% |

All metrics are exposed via `/metrics` and scraped by Prometheus every 15 seconds.

---

## Docker Images

Pre-built images are available on Docker Hub:

```bash
docker pull maxplushchreif/iot-ids-serve:latest
docker pull maxplushchreif/iot-ids-ui:latest
```

---

## Primary Metric

**Macro-F1** — equal weight per class regardless of support — with per-class recall and FPR on benign traffic as secondary metrics. Accuracy is not used as a primary metric due to severe class imbalance.

---

## References

- CICIoT2023 Dataset: https://www.unb.ca/cic/datasets/iotdataset-2023.html
- CICIoT2023 Paper: https://www.mdpi.com/1424-8220/23/13/5941
- XGBoost: https://xgboost.readthedocs.io
- SHAP: https://shap.readthedocs.io
- Evidently AI: https://www.evidentlyai.com

---

## Author

**Hussein Chreif** — Université Saint-Joseph de Beyrouth  
Academic Year 2025–2026
