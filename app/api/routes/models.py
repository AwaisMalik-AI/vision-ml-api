import json
from typing import Annotated, Optional

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_session
from app.core.deps import get_current_user, require_roles
from app.models.ml_models import ABTest, Framework, MLModel, ModelType, ModelVersion, PredictionLog
from app.models.user import User, UserRole
from app.schemas.ml_model import (
    MLModelCreate,
    MLModelMetrics,
    MLModelRead,
    MLModelUpdate,
    ModelUploadResponse,
    ModelVersionCreate,
    ModelVersionRead,
)
from app.services.ml.model_registry import registry_singleton

router = APIRouter()
require_ds = Depends(require_roles(UserRole.ADMIN, UserRole.DATA_SCIENTIST))


@router.get("", response_model=list[MLModelRead])
async def list_models(
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    active_only: bool = False,
):
    q = select(MLModel)
    if active_only:
        q = q.where(MLModel.is_active.is_(True))
    result = await db.execute(q.order_by(MLModel.id))
    return list(result.scalars().all())


@router.get("/{model_id}", response_model=MLModelRead)
async def get_model(
    model_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(MLModel, model_id)
    if not row:
        raise HTTPException(404, "Model not found")
    return row


@router.post("/upload", response_model=ModelUploadResponse, dependencies=[require_ds])
async def upload_model(
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    file: UploadFile = File(...),
    name: str = Form(...),
    model_type: str = Form(...),
    framework: str = Form(...),
    version: str = Form("1.0.0"),
    description: Optional[str] = Form(None),
    input_shape_json: str = Form("{}"),
    output_classes_json: str = Form("null"),
    preprocessing_json: str = Form("{}"),
):
    try:
        mt = ModelType(model_type)
        fw = Framework(framework)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    try:
        input_shape = json.loads(input_shape_json) if input_shape_json else {}
        output_classes = json.loads(output_classes_json) if output_classes_json else None
        preprocessing = json.loads(preprocessing_json) if preprocessing_json else {}
    except json.JSONDecodeError:
        raise HTTPException(400, "Invalid JSON in form fields")

    data = MLModelCreate(
        name=name,
        description=description,
        model_type=mt,
        framework=fw,
        version=version,
        input_shape=input_shape,
        output_classes=output_classes,
        preprocessing_config=preprocessing,
    )
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty file")
    row = await registry_singleton.register_model(
        db,
        data,
        artifact_filename=file.filename or "model.bin",
        file_bytes=raw,
        created_by_id=user.id,
    )
    await db.refresh(row)
    return ModelUploadResponse(model=MLModelRead.model_validate(row))


@router.patch("/{model_id}", response_model=MLModelRead, dependencies=[require_ds])
async def update_model(
    model_id: int,
    body: MLModelUpdate,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(MLModel, model_id)
    if not row:
        raise HTTPException(404, "Model not found")
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(row, k, v)
    await db.flush()
    await db.refresh(row)
    return row


@router.delete("/{model_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[require_ds])
async def delete_model(
    model_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(MLModel, model_id)
    if not row:
        raise HTTPException(404, "Model not found")
    blocked = await db.execute(
        select(ABTest.id)
        .where(
            or_(
                ABTest.model_a_id == model_id,
                ABTest.model_b_id == model_id,
                ABTest.winner_model_id == model_id,
            )
        )
        .limit(1)
    )
    if blocked.scalar_one_or_none():
        raise HTTPException(
            409,
            "Model is referenced by A/B tests; remove or complete tests first.",
        )
    registry_singleton.unload_model(model_id)
    await db.execute(delete(MLModel).where(MLModel.id == model_id))


@router.post("/{model_id}/activate", response_model=MLModelRead, dependencies=[require_ds])
async def activate_model(
    model_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(MLModel, model_id)
    if not row:
        raise HTTPException(404, "Model not found")
    row.is_active = True
    await db.flush()
    await db.refresh(row)
    return row


@router.post("/{model_id}/deactivate", response_model=MLModelRead, dependencies=[require_ds])
async def deactivate_model(
    model_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(MLModel, model_id)
    if not row:
        raise HTTPException(404, "Model not found")
    row.is_active = False
    registry_singleton.unload_model(model_id)
    await db.flush()
    await db.refresh(row)
    return row


@router.get("/{model_id}/metrics", response_model=MLModelMetrics)
async def model_metrics(
    model_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(MLModel, model_id)
    if not row:
        raise HTTPException(404, "Model not found")
    lat = (
        (
            await db.execute(
                select(PredictionLog.latency_ms)
                .where(PredictionLog.model_id == model_id)
                .order_by(PredictionLog.id.desc())
                .limit(5000)
            )
        )
        .scalars()
        .all()
    )
    p50 = p95 = None
    if lat:
        a = np.array(lat, dtype=np.float64)
        p50 = float(np.percentile(a, 50))
        p95 = float(np.percentile(a, 95))
    return MLModelMetrics(
        model_id=row.id,
        name=row.name,
        total_predictions=row.total_predictions,
        avg_latency_ms=row.avg_latency_ms,
        accuracy=row.accuracy,
        recent_latency_p50_ms=p50,
        recent_latency_p95_ms=p95,
    )


@router.post("/{model_id}/versions", response_model=ModelVersionRead, dependencies=[require_ds])
async def add_model_version(
    model_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    body: ModelVersionCreate,
    file: UploadFile = File(...),
):
    parent = await db.get(MLModel, model_id)
    if not parent:
        raise HTTPException(404, "Model not found")
    raw = await file.read()
    path = registry_singleton.copy_artifact_for_version(
        parent.file_path,
        parent.name,
        body.version_tag,
        file.filename or "model.bin",
        raw,
    )
    ver = ModelVersion(
        model_id=model_id,
        version_tag=body.version_tag,
        file_path=path,
        metrics=body.metrics,
        changelog=body.changelog,
        created_by_id=user.id,
    )
    db.add(ver)
    parent.version = body.version_tag
    parent.file_path = path
    await db.flush()
    await db.refresh(ver)
    return ver


@router.get("/{model_id}/versions", response_model=list[ModelVersionRead])
async def list_versions(
    model_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    result = await db.execute(select(ModelVersion).where(ModelVersion.model_id == model_id))
    return list(result.scalars().all())
