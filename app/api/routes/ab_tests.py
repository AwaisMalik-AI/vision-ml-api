from datetime import datetime, timezone
from typing import Annotated, Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_session
from app.core.deps import get_current_user, require_roles
from app.models.ml_models import ABTest, ABTestStatus
from app.models.user import User, UserRole
from app.schemas.ab_test import ABTestCreate, ABTestRead, ABTestUpdate
from app.services.ml.ab_testing import ab_test_service

router = APIRouter()
require_ds = Depends(require_roles(UserRole.ADMIN, UserRole.DATA_SCIENTIST))


class ABRecordBody(BaseModel):
    model_id: int
    prediction: Optional[Dict[str, Any]] = None
    feedback: Optional[str] = Field(None, description="e.g. 'a' or 'b' for winner side")


@router.post("", response_model=ABTestRead, status_code=201, dependencies=[require_ds])
async def create_ab_test(
    body: ABTestCreate,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    if body.model_a_id == body.model_b_id:
        raise HTTPException(400, "Models must differ")
    row = ABTest(
        name=body.name,
        model_a_id=body.model_a_id,
        model_b_id=body.model_b_id,
        traffic_split_percent=body.traffic_split_percent,
        status=ABTestStatus.DRAFT,
        created_by_id=user.id,
    )
    db.add(row)
    await db.flush()
    await db.refresh(row)
    return row


@router.get("", response_model=list[ABTestRead])
async def list_ab_tests(
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    result = await db.execute(select(ABTest).order_by(ABTest.id.desc()))
    return list(result.scalars().all())


@router.get("/{test_id}", response_model=ABTestRead)
async def get_ab_test(
    test_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(ABTest, test_id)
    if not row:
        raise HTTPException(404, "A/B test not found")
    return row


@router.patch("/{test_id}", response_model=ABTestRead, dependencies=[require_ds])
async def update_ab_test(
    test_id: int,
    body: ABTestUpdate,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(ABTest, test_id)
    if not row:
        raise HTTPException(404, "A/B test not found")
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(row, k, v)
    await db.flush()
    await db.refresh(row)
    return row


@router.delete("/{test_id}", status_code=204, dependencies=[require_ds])
async def delete_ab_test(
    test_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(ABTest, test_id)
    if not row:
        raise HTTPException(404, "A/B test not found")
    await db.execute(delete(ABTest).where(ABTest.id == test_id))


@router.post("/{test_id}/start", response_model=ABTestRead, dependencies=[require_ds])
async def start_ab_test(
    test_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(ABTest, test_id)
    if not row:
        raise HTTPException(404, "A/B test not found")
    row.status = ABTestStatus.RUNNING
    row.started_at = datetime.now(timezone.utc)
    await db.flush()
    await db.refresh(row)
    return row


@router.post("/{test_id}/stop", response_model=ABTestRead, dependencies=[require_ds])
async def stop_ab_test(
    test_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(ABTest, test_id)
    if not row:
        raise HTTPException(404, "A/B test not found")
    row.status = ABTestStatus.COMPLETED
    row.ended_at = datetime.now(timezone.utc)
    await db.flush()
    await db.refresh(row)
    return row


@router.post("/{test_id}/evaluate", response_model=ABTestRead, dependencies=[require_ds])
async def evaluate_ab_test(
    test_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    try:
        return await ab_test_service.evaluate_test(db, test_id)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


@router.get("/{test_id}/results")
async def ab_test_results(
    test_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    try:
        return await ab_test_service.get_test_metrics(db, test_id)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


@router.post("/{test_id}/record")
async def record_ab_outcome(
    test_id: int,
    body: ABRecordBody,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    try:
        await ab_test_service.record_result(
            db, test_id, body.model_id, body.prediction, body.feedback
        )
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    return {"status": "ok"}
