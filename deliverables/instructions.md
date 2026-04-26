# IoT Intrusion Detection System — Deployment Instructions

**University:** Université Saint-Joseph de Beyrouth  
**Date:** April 2026

---

## Prerequisites

Before proceeding, ensure the following is installed on your machine:

| Requirement | Verify |
|---|---|---|
| Docker Engine | `docker --version` |
| Docker Compose | `docker compose version` |

> **Note:** No Python installation, no source code, and no build step are required. All images are pre-built and hosted on Docker Hub.

---

## Step 1 — Download and Extract

Download `iot-ids-deploy.zip` from https://drive.google.com/drive/folders/1NXe6FD_L6Ly439ztp1mnJ3PYsy3amVs4?usp=drive_link (or enter the iot-ids-deploy folder in this repo), then extract it:

```bash
unzip iot-ids-deploy.zip
cd iot-ids-deploy
```

Your directory should look like this:

```
iot-ids-deploy/
├── docker-compose.yml
├── prometheus.yml
├── grafana/
│   └── provisioning/
│       ├── datasources/
│       │   └── datasources.yml
│       └── dashboards/
│           ├── provider.yml
│           └── iot_ids.json
├── configs/
│   └── monitoring.yaml
├── models/
│   ├── pipeline.pkl
│   ├── xgb/
│   │   ├── model.pkl
│   │   └── metadata.json
│   ├── lr/
│   │   ├── model.pkl
│   │   └── metadata.json
│   ├── rf/
│   │   ├── model.pkl
│   │   └── metadata.json
│   └── mlp/
│       ├── model.pkl
│       └── metadata.json
└── data/
    └── splits/
        └── val.parquet
```

---

## Step 2 — Start the Stack

From inside the `iot-ids-deploy` directory, run:

```bash
docker compose up -d
```

Docker will automatically pull all required images from Docker Hub on first run. This may take a few minutes depending on your internet connection.

To follow the startup logs in real time:

```bash
docker compose logs -f
```

To verify all containers are running:

```bash
docker compose ps
```

All four services should show status `Up` or `Up (healthy)` within 60 seconds.

---

## Step 3 — Access the Services

Once the stack is running, open the following in your browser:

| Service | URL | Credentials |
|---|---|---|
| **Streamlit UI** — Interactive model dashboard | http://localhost:8501 | None required |
| **REST API** — FastAPI with auto-generated docs | http://localhost:8000/docs | None required |
| **Grafana** — Monitoring dashboard | http://localhost:3000 | `admin` / `admin` |
| **Prometheus** — Raw metrics explorer | http://localhost:9090 | None required |

### Grafana Setup (first time only)

1. Open http://localhost:3000 and log in with `admin` / `admin`.
2. Navigate to **Dashboards → IoT Intrusion Detection**.
3. The dashboard is pre-provisioned and loads automatically.

---

## Step 4 — Using the System

### Making a Prediction via the UI

1. Open http://localhost:8501.
2. Select a model from the **Active Model** dropdown (XGBoost is recommended).
3. Choose a **Traffic Preset** from the sidebar or enter feature values manually.
4. Click **Analyze Traffic** to get a prediction with class probabilities.
5. Click **Explain with SHAP** to see which features drove the prediction.

### Making a Prediction via the API

Send a POST request to the prediction endpoint:

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "Header_Length": 20.0,
      "Protocol Type": 6.0,
      "Rate": 20000.0,
      "syn_flag_number": 0.95,
      "syn_count": 95.0,
      "ack_flag_number": 0.0,
      "Time_To_Live": 63.0,
      "fin_flag_number": 0.0,
      "rst_flag_number": 0.04,
      "psh_flag_number": 0.0,
      "ece_flag_number": 0.0,
      "cwr_flag_number": 0.0,
      "ack_count": 0.0,
      "fin_count": 0.0,
      "rst_count": 4.0,
      "HTTP": 0.0, "HTTPS": 0.0, "DNS": 0.0, "Telnet": 0.0,
      "SMTP": 0.0, "SSH": 0.0, "IRC": 0.0, "TCP": 0.98,
      "UDP": 0.01, "DHCP": 0.0, "ARP": 0.01, "ICMP": 0.0,
      "IGMP": 0.0, "IPv": 0.99, "LLC": 0.99,
      "Tot sum": 16716.0, "Min": 60.0, "Max": 174.0,
      "AVG": 167.16, "Std": 27.21, "Tot size": 167.16,
      "IAT": 0.00005, "Number": 100.0, "Variance": 740.378
    }
  }'
```

### Checking System Health

```bash
curl http://localhost:8000/v1/health/ready
curl http://localhost:8000/v1/drift
curl http://localhost:8000/v1/info
```

---

## Step 5 — Stop the Stack

To stop all containers while preserving data:

```bash
docker compose down
```

To stop and remove all stored metrics data (full reset):

```bash
docker compose down -v
```

---

## Troubleshooting

**Containers not starting / port conflict:**  
Ensure ports 8000, 8501, 8502, 9090, and 3000 are not in use by another application.

```bash
# Check which process is using a port (example for 8000)
lsof -i :8000
```

**Serve container is unhealthy:**  
The serve container loads ML models on startup which takes 20–30 seconds. Wait for the health check to pass before sending requests.

**Images not pulling:**  
Ensure you have an active internet connection. If behind a corporate proxy, configure Docker's proxy settings first.

---

## Image Registry

Both custom images are publicly available on Docker Hub:

| Image | Repository |
|---|---|
| API serving container | `maxplushchreif/iot-ids-serve:latest` |
| Streamlit UI container | `maxplushchreif/iot-ids-ui:latest` |

To manually pull the latest versions:

```bash
docker pull maxplushchreif/iot-ids-serve:latest
docker pull maxplushchreif/iot-ids-ui:latest
```
