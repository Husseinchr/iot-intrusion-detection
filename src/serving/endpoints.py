import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src.serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    DriftResponse,
    ExplainResponse,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)

router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
async def predict(request: Request, body: PredictRequest) -> PredictResponse:
    predictor = request.app.state.predictor
    return predictor.predict(body.features)


@router.post("/batch-predict", response_model=BatchPredictResponse)
async def batch_predict(request: Request, body: BatchPredictRequest) -> BatchPredictResponse:
    predictor = request.app.state.predictor
    start = time.perf_counter()
    records = [r.features for r in body.records]
    predictions = predictor.batch_predict(records)
    latency_ms = (time.perf_counter() - start) * 1000
    return BatchPredictResponse(
        predictions=predictions,
        total=len(predictions),
        latency_ms=latency_ms,
    )


@router.post("/explain", response_model=ExplainResponse)
async def explain(request: Request, body: PredictRequest) -> ExplainResponse:
    predictor = request.app.state.predictor
    return predictor.explain(body.features)


@router.get("/health/live")
async def health_live() -> dict:
    return {"status": "ok"}


@router.get("/health/ready")
async def health_ready(request: Request):
    predictor = request.app.state.predictor
    if predictor.is_loaded:
        return JSONResponse(
            status_code=200,
            content={"status": "ready", "model_loaded": True},
        )
    return JSONResponse(
        status_code=503,
        content={"status": "not_ready", "model_loaded": False},
    )


@router.get("/info", response_model=ModelInfoResponse)
async def info(request: Request) -> ModelInfoResponse:
    predictor = request.app.state.predictor
    data = predictor.get_model_info()
    return ModelInfoResponse(**data)


@router.get("/metrics", response_model=MetricsResponse)
async def metrics(request: Request) -> MetricsResponse:
    predictor = request.app.state.predictor
    data = predictor.get_metrics()
    return MetricsResponse(
        total_predictions=data["total_predictions"],
        predictions_per_class=data["predictions_per_class"],
    )


@router.get("/drift", response_model=DriftResponse)
async def drift(request: Request) -> DriftResponse:
    predictor = request.app.state.predictor
    return predictor.get_drift_status()
