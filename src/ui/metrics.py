import os

from prometheus_client import Counter, Histogram, start_http_server

UI_PREDICTIONS_TOTAL = Counter(
    "ui_predictions_total",
    "Total predictions made via the Streamlit UI",
    ["model", "label"],
)

UI_PREDICTION_CONFIDENCE = Histogram(
    "ui_prediction_confidence",
    "Prediction confidence scores from the Streamlit UI",
    ["model"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0],
)

UI_PREDICTION_LATENCY_SECONDS = Histogram(
    "ui_prediction_latency_seconds",
    "End-to-end prediction latency from the Streamlit UI",
    ["model"],
)

UI_COMPARE_RUNS_TOTAL = Counter(
    "ui_compare_runs_total",
    "Total compare-all-models runs from the Streamlit UI",
)

UI_SHAP_REQUESTS_TOTAL = Counter(
    "ui_shap_requests_total",
    "Total SHAP explanation requests from the Streamlit UI",
    ["model"],
)


def start_metrics_server() -> None:
    port = int(os.environ.get("METRICS_PORT", "8502"))
    start_http_server(port)
