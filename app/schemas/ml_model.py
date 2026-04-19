from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.models.ml_models import Framework, ModelType


class MLModelCreate(BaseModel):
    name: str = Field(..., max_length=255)
    description: str | None = None
    model_type: ModelType
    framework: Framework
    version: str = "1.0.0"
    input_shape: Dict[str, Any] = Field(default_factory=dict)
    output_classes: List[Any] | None = None
    preprocessing_config: Dict[str, Any] = Field(default_factory=dict)
    accuracy: float | None = None


class MLModelUpdate(BaseModel):
    description: str | None = None
    version: str | None = None
    input_shape: Dict[str, Any] | None = None
    output_classes: List[Any] | None = None
    preprocessing_config: Dict[str, Any] | None = None
    accuracy: float | None = None
    is_active: bool | None = None
    is_default: bool | None = None


class MLModelRead(BaseModel):
    id: int
    name: str
    description: str | None
    model_type: ModelType
    framework: Framework
    version: str
    file_path: str
    input_shape: Dict[str, Any]
    output_classes: Optional[List[Any]]
    preprocessing_config: Dict[str, Any]
    is_active: bool
    is_default: bool
    accuracy: float | None
    total_predictions: int
    avg_latency_ms: float | None
    created_by_id: int
    created_at: datetime
    updated_at: datetime | None

    model_config = {"from_attributes": True}


class MLModelMetrics(BaseModel):
    model_id: int
    name: str
    total_predictions: int
    avg_latency_ms: float | None
    accuracy: float | None
    recent_latency_p50_ms: float | None = None
    recent_latency_p95_ms: float | None = None


class ModelVersionCreate(BaseModel):
    version_tag: str
    changelog: str | None = None
    metrics: Dict[str, Any] = Field(default_factory=dict)


class ModelVersionRead(BaseModel):
    id: int
    model_id: int
    version_tag: str
    file_path: str
    metrics: Dict[str, Any]
    changelog: str | None
    is_active: bool
    promoted_at: datetime | None
    created_by_id: int
    created_at: datetime

    model_config = {"from_attributes": True}


class ModelUploadResponse(BaseModel):
    model: MLModelRead
    message: str = "Model registered and artifact stored"
