from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS_TOTAL = Counter(
    "iot_ids_predictions_total",
    "Total predictions made by the model",
    ["label"],
)

PREDICTION_CONFIDENCE = Histogram(
    "iot_ids_prediction_confidence",
    "Confidence score of each prediction",
    ["label"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "iot_ids_request_latency_seconds",
    "End-to-end HTTP request latency",
    ["endpoint"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)

MODEL_LOADED = Gauge(
    "iot_ids_model_loaded",
    "1 if the model is loaded and ready, 0 otherwise",
)

DRIFT_DETECTED = Gauge(
    "iot_ids_drift_detected",
    "1 if data drift is currently detected, 0 otherwise",
)

DRIFT_BUFFER_FILL_RATIO = Gauge(
    "iot_ids_drift_buffer_fill_ratio",
    "Fraction of the drift detection window that is filled (0–1)",
)
