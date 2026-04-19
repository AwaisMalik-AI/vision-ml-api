from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class PredictionItem(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox | None = None


class PredictionResponse(BaseModel):
    model_id: int
    model_name: str
    model_type: str
    framework: str
    latency_ms: int
    predictions: List[PredictionItem]
    raw_metadata: Dict[str, Any] = Field(default_factory=dict)


class PredictionRequestBase64(BaseModel):
    image_base64: str
    confidence_threshold: float | None = None


class BatchImageInput(BaseModel):
    """Single item in a batch: file name hint or base64."""

    filename: str | None = None
    image_base64: str


class BatchPredictionRequest(BaseModel):
    items: List[BatchImageInput] = Field(..., min_length=1, max_length=32)
    confidence_threshold: float | None = None


class BatchPredictionResponse(BaseModel):
    results: List[PredictionResponse]
    errors: List[Dict[str, Any]] = Field(default_factory=list)


class PredictionResultInternal(BaseModel):
    """Internal structured result from inference engine."""

    predictions: List[PredictionItem]
    latency_ms: int
    input_metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}
