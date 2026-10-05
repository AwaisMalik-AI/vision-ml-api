from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.core.deps import get_current_user
from app.models.user import User
from app.services.drift import drift_report

router = APIRouter(tags=["drift"])


class DriftRequest(BaseModel):
    recent_labels: list[str] = Field(default_factory=list)
    baseline_labels: list[str] = Field(default_factory=list)


@router.post("/report")
async def prediction_drift(body: DriftRequest, _: User = Depends(get_current_user)) -> dict[str, Any]:
    return {"kind": "prediction_drift", **drift_report(body.recent_labels, body.baseline_labels)}
