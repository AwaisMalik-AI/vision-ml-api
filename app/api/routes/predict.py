import base64
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_session
from app.core.deps import get_current_principal
from app.models.ml_models import APIKey, MLModel
from app.models.user import User
from app.schemas.prediction import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequestBase64,
    PredictionResponse,
)
from app.services.ml.inference_engine import inference_engine

router = APIRouter()


def _decode_b64(data: str) -> bytes:
    s = data.strip()
    if "," in s:
        s = s.split(",", 1)[1]
    return base64.b64decode(s, validate=True)


async def _resolve_model_id(db: AsyncSession, explicit: Optional[int]) -> int:
    if explicit is not None:
        row = await db.get(MLModel, explicit)
        if not row or not row.is_active:
            raise HTTPException(404, "Model not found or inactive")
        return explicit
    r = await db.execute(
        select(MLModel).where(MLModel.is_default.is_(True), MLModel.is_active.is_(True)).limit(1)
    )
    m = r.scalar_one_or_none()
    if m:
        return m.id
    r2 = await db.execute(select(MLModel).where(MLModel.is_active.is_(True)).order_by(MLModel.id).limit(1))
    m2 = r2.scalar_one_or_none()
    if not m2:
        raise HTTPException(503, "No active models registered")
    return m2.id


def _api_key_tag(key: Optional[APIKey]) -> Optional[str]:
    if key is None:
        return None
    return f"key_{key.id}"


async def _predict_bytes(
    db: AsyncSession,
    model_id: int,
    image_bytes: bytes,
    confidence: Optional[float],
    user: Optional[User],
    api_key: Optional[APIKey],
) -> PredictionResponse:
    if api_key:
        api_key.total_requests += 1
    out = await inference_engine.predict(
        db,
        model_id,
        image_bytes,
        confidence_threshold=confidence,
        created_by_id=user.id if user else None,
        api_key_used=_api_key_tag(api_key),
    )
    row = await db.get(MLModel, model_id)
    assert row is not None
    return PredictionResponse(
        model_id=model_id,
        model_name=row.name,
        model_type=row.model_type.value,
        framework=row.framework.value,
        latency_ms=out.latency_ms,
        predictions=out.predictions,
        raw_metadata=out.input_metadata,
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict_default_or_query(
    db: Annotated[AsyncSession, Depends(get_session)],
    principal: Annotated[tuple[Optional[User], Optional[APIKey]], Depends(get_current_principal)],
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    model_id: Optional[int] = Form(None),
    confidence_threshold: Optional[float] = Form(None),
):
    user, api_key = principal
    mid = await _resolve_model_id(db, model_id)
    if file is not None:
        raw = await file.read()
    elif image_base64:
        try:
            raw = _decode_b64(image_base64)
        except Exception as e:
            raise HTTPException(400, f"Invalid base64: {e}") from e
    else:
        raise HTTPException(400, "Provide multipart file or image_base64 form field")
    return await _predict_bytes(db, mid, raw, confidence_threshold, user, api_key)


@router.post("/predict/json", response_model=PredictionResponse)
async def predict_json_body(
    body: PredictionRequestBase64,
    db: Annotated[AsyncSession, Depends(get_session)],
    principal: Annotated[tuple[Optional[User], Optional[APIKey]], Depends(get_current_principal)],
    model_id: Optional[int] = Query(None),
):
    user, api_key = principal
    mid = await _resolve_model_id(db, model_id)
    try:
        raw = _decode_b64(body.image_base64)
    except Exception as e:
        raise HTTPException(400, f"Invalid base64: {e}") from e
    return await _predict_bytes(db, mid, raw, body.confidence_threshold, user, api_key)


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    body: BatchPredictionRequest,
    db: Annotated[AsyncSession, Depends(get_session)],
    principal: Annotated[tuple[Optional[User], Optional[APIKey]], Depends(get_current_principal)],
    model_id: Optional[int] = Query(None),
):
    user, api_key = principal
    mid = await _resolve_model_id(db, model_id)
    results: list[PredictionResponse] = []
    errors: list[dict] = []
    for i, item in enumerate(body.items):
        try:
            raw = _decode_b64(item.image_base64)
            pr = await _predict_bytes(db, mid, raw, body.confidence_threshold, user, api_key)
            results.append(pr)
        except Exception as e:
            errors.append({"index": i, "filename": item.filename, "error": str(e)})
    return BatchPredictionResponse(results=results, errors=errors)


@router.post("/predict/{model_id}", response_model=PredictionResponse)
async def predict_specific_model(
    model_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    principal: Annotated[tuple[Optional[User], Optional[APIKey]], Depends(get_current_principal)],
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    confidence_threshold: Optional[float] = Form(None),
):
    user, api_key = principal
    if file is not None:
        raw = await file.read()
    elif image_base64:
        try:
            raw = _decode_b64(image_base64)
        except Exception as e:
            raise HTTPException(400, f"Invalid base64: {e}") from e
    else:
        raise HTTPException(400, "Provide multipart file or image_base64 form field")
    mid = await _resolve_model_id(db, model_id)
    return await _predict_bytes(db, mid, raw, confidence_threshold, user, api_key)


@router.post("/predict/ab/{test_id}", response_model=PredictionResponse)
async def predict_via_ab_test(
    test_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    principal: Annotated[tuple[Optional[User], Optional[APIKey]], Depends(get_current_principal)],
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    confidence_threshold: Optional[float] = Form(None),
):
    from app.services.ml.ab_testing import ab_test_service

    user, api_key = principal
    try:
        chosen = await ab_test_service.route_request(db, test_id)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if file is not None:
        raw = await file.read()
    elif image_base64:
        try:
            raw = _decode_b64(image_base64)
        except Exception as e:
            raise HTTPException(400, f"Invalid base64: {e}") from e
    else:
        raise HTTPException(400, "Provide file or image_base64")
    return await _predict_bytes(db, chosen, raw, confidence_threshold, user, api_key)
