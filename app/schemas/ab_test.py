from datetime import datetime
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from app.models.ml_models import ABTestStatus


class ABTestCreate(BaseModel):
    name: str = Field(..., max_length=255)
    model_a_id: int
    model_b_id: int
    traffic_split_percent: int = Field(default=50, ge=0, le=100)


class ABTestUpdate(BaseModel):
    name: str | None = None
    traffic_split_percent: int | None = Field(default=None, ge=0, le=100)
    status: ABTestStatus | None = None


class ABTestRead(BaseModel):
    id: int
    name: str
    model_a_id: int
    model_b_id: int
    traffic_split_percent: int
    status: ABTestStatus
    total_requests: int
    model_a_wins: int
    model_b_wins: int
    winner_model_id: int | None
    started_at: datetime | None
    ended_at: datetime | None
    created_by_id: int
    created_at: datetime

    model_config = {"from_attributes": True}


class ABTestResults(BaseModel):
    test_id: int
    name: str
    status: ABTestStatus
    total_requests: int
    model_a_id: int
    model_b_id: int
    model_a_wins: int
    model_b_wins: int
    winner_model_id: int | None
    metrics: Dict[str, Any] = Field(default_factory=dict)
