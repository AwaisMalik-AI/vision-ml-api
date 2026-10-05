from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.core.deps import get_current_user
from app.models.user import User
from app.services.vision_agent import VisionExplainAgent
from app.tasks.agent_tasks import run_vision_explain_task

router = APIRouter(tags=["agents"])


class ExplainRequest(BaseModel):
    predictions: list[dict[str, Any]] = Field(default_factory=list)
    task: str = Field(default="classification", max_length=64)
    async_run: bool = False


class ExplainResponse(BaseModel):
    agent: str
    used_llm: bool
    explanation: str
    labels: list[str]
    extras: dict[str, Any]
    task_id: str | None = None


@router.post("/explain", response_model=ExplainResponse)
async def explain_predictions(
    body: ExplainRequest,
    _: User = Depends(get_current_user),
) -> ExplainResponse:
    if body.async_run:
        task = run_vision_explain_task.delay(body.predictions, body.task)
        return ExplainResponse(
            agent="vision_explain",
            used_llm=False,
            explanation="queued",
            labels=[],
            extras={},
            task_id=task.id,
        )
    result = VisionExplainAgent().run(body.predictions, body.task)
    return ExplainResponse(
        agent=result.agent,
        used_llm=result.used_llm,
        explanation=result.explanation,
        labels=result.labels,
        extras=result.extras,
    )
