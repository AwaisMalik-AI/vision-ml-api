from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    database: str
    redis: str
    version: str


class LoadedModelInfo(BaseModel):
    model_id: int
    name: str
    framework: str
    loaded: bool
    cache_key: str


class PredictionLogRead(BaseModel):
    id: int
    model_id: int
    image_path: str
    latency_ms: int
    predictions: List[Dict[str, Any]]
    created_at: datetime
    api_key_used: str | None

    model_config = {"from_attributes": True}


class LatencyStats(BaseModel):
    model_id: int
    model_name: str
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    sample_count: int


class AccuracyTrendPoint(BaseModel):
    bucket_start: datetime
    accuracy: float | None
    count: int


class AccuracyTrendsResponse(BaseModel):
    model_id: int | None
    points: List[AccuracyTrendPoint]
