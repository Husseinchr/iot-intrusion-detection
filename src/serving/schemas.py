from typing import Annotated

from pydantic import BaseModel, Field, model_validator

CICIOT2023_FEATURES: list[str] = [
    "Header_Length",
    "Protocol Type",
    "Time_To_Live",
    "Rate",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "ece_flag_number",
    "cwr_flag_number",
    "ack_count",
    "syn_count",
    "fin_count",
    "rst_count",
    "HTTP",
    "HTTPS",
    "DNS",
    "Telnet",
    "SMTP",
    "SSH",
    "IRC",
    "TCP",
    "UDP",
    "DHCP",
    "ARP",
    "ICMP",
    "IGMP",
    "IPv",
    "LLC",
    "Tot sum",
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot size",
    "IAT",
    "Number",
    "Variance",
]

_FEATURE_SET: frozenset[str] = frozenset(CICIOT2023_FEATURES)


class PredictRequest(BaseModel):
    features: dict[str, float]

    @model_validator(mode="after")
    def validate_features(self) -> "PredictRequest":
        missing = [f for f in CICIOT2023_FEATURES if f not in self.features]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        extra = [f for f in self.features if f not in _FEATURE_SET]
        if extra:
            raise ValueError(f"Unexpected extra features: {extra}")
        return self


class PredictResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


class BatchPredictRequest(BaseModel):
    records: Annotated[list[PredictRequest], Field(min_length=1, max_length=1000)]

    @model_validator(mode="after")
    def validate_records_length(self) -> "BatchPredictRequest":
        if not (1 <= len(self.records) <= 1000):
            raise ValueError("records must contain between 1 and 1000 items")
        return self


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    total: int
    latency_ms: float


class ExplainResponse(BaseModel):
    label: str
    confidence: float
    feature_attributions: dict[str, float]
    top_features: list[str]


class ModelInfoResponse(BaseModel):
    model_type: str
    model_version: str
    trained_at: str
    val_macro_f1: float | None
    feature_count: int
    class_count: int
    classes: list[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_type: str


class MetricsResponse(BaseModel):
    total_predictions: int
    predictions_per_class: dict[str, int]


class DriftResponse(BaseModel):
    drift_detected: bool
    buffer_fill: int
    buffer_size: int
    details: dict
