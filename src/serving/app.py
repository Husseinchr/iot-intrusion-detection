import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest

from src.monitoring.drift import StreamingDriftMonitor
from src.serving.endpoints import router
from src.serving.metrics import DRIFT_BUFFER_FILL_RATIO, DRIFT_DETECTED, MODEL_LOADED, REQUEST_LATENCY_SECONDS
from src.serving.predictor import Predictor

logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", "message": "%(message)s"}',
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor = Predictor()

    model_path_str = os.environ.get("MODEL_PATH")
    pipeline_path = os.environ.get("PIPELINE_PATH")
    api_key = os.environ.get("API_KEY")

    if model_path_str:
        model_path = Path(model_path_str)
        if not model_path.exists():
            raise RuntimeError(f"MODEL_PATH is set but file does not exist: {model_path}")
        predictor.load_artifact(model_path)
        MODEL_LOADED.set(1)
        metadata_path = model_path.parent / "metadata.json"
        if metadata_path.exists():
            predictor.load_metadata(metadata_path)

    if pipeline_path:
        predictor.load_feature_pipeline(Path(pipeline_path))

    drift_ref_path = os.environ.get("DRIFT_REFERENCE_PATH")
    drift_cfg_path = os.environ.get("DRIFT_CONFIG_PATH")
    if drift_ref_path and drift_cfg_path:
        try:
            import pandas as pd
            from omegaconf import OmegaConf
            ref_df = pd.read_parquet(drift_ref_path)
            sample_size = int(os.environ.get("DRIFT_REF_SAMPLE", "50000"))
            if len(ref_df) > sample_size:
                ref_df = ref_df.sample(n=sample_size, random_state=42)
                logger.info("Drift reference sampled to %d rows.", sample_size)
            drift_cfg = OmegaConf.load(drift_cfg_path)
            streaming_cfg = drift_cfg.get("streaming", {})
            label_col = next((c for c in ref_df.columns if c.lower() == "label"), None)
            feature_names = [c for c in ref_df.columns if c.lower() != "label"]
            ref_features = ref_df[feature_names].values
            ref_preds = ref_df[label_col].values if label_col else np.zeros(len(ref_df), dtype=str)
            monitor = StreamingDriftMonitor(
                reference_features=ref_features,
                reference_predictions=ref_preds,
                feature_names=feature_names,
                key_features=list(streaming_cfg.get("key_features", [])),
                window_size=int(streaming_cfg.get("window_size", 10_000)),
                ks_alpha=float(streaming_cfg.get("ks_alpha", 0.01)),
                alert_rate_threshold=float(streaming_cfg.get("alert_rate_threshold", 0.3)),
            )
            predictor.load_drift_monitor(monitor)
        except Exception as exc:
            logger.warning("Drift monitor not loaded: %s", exc)

    if not api_key:
        logger.info("Running in unauthenticated mode")

    app.state.predictor = predictor
    app.state.api_key = api_key
    yield


app = FastAPI(title="IoT Intrusion Detection API", version="1.0.0", lifespan=lifespan)

cors_origins_raw = os.environ.get("CORS_ORIGINS", "*")
cors_origins = [o.strip() for o in cors_origins_raw.split(",")] if cors_origins_raw != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)
    api_key: str | None = getattr(request.app.state, "api_key", None)
    if api_key:
        provided = request.headers.get("X-API-Key")
        if provided != api_key:
            return Response(
                content='{"detail": "Invalid or missing X-API-Key header"}',
                status_code=401,
                media_type="application/json",
            )
    return await call_next(request)


@app.middleware("http")
async def request_id_and_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = request_id

    start = time.perf_counter()
    response: Response = await call_next(request)
    latency_s = time.perf_counter() - start

    response.headers["X-Request-ID"] = request_id

    REQUEST_LATENCY_SECONDS.labels(endpoint=request.url.path).observe(latency_s)

    logger.info(
        "method=%s path=%s status_code=%d latency_ms=%.2f request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        latency_s * 1000,
        request_id,
    )

    return response


app.include_router(router, prefix="/v1")


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
        from prometheus_client import multiprocess as prom_mp
        registry = CollectorRegistry()
        prom_mp.MultiProcessCollector(registry)
        data = generate_latest(registry)
    else:
        data = generate_latest()

    predictor: Predictor | None = getattr(app.state, "predictor", None)
    if predictor is not None:
        drift_status = predictor.get_drift_status()
        DRIFT_DETECTED.set(1 if drift_status.drift_detected else 0)
        fill = drift_status.buffer_fill / max(drift_status.buffer_size, 1)
        DRIFT_BUFFER_FILL_RATIO.set(fill)

    return Response(content=data, media_type=CONTENT_TYPE_LATEST)
