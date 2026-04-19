from datetime import datetime, timedelta, timezone
from typing import Annotated, List, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app import __version__ as app_version
from app.core.config import settings
from app.core.database import get_session
from app.core.deps import get_current_user, require_roles
from app.models.ml_models import MLModel, PredictionLog
from app.models.user import User
from app.schemas.monitoring import (
    AccuracyTrendPoint,
    AccuracyTrendsResponse,
    HealthResponse,
    LatencyStats,
    LoadedModelInfo,
    PredictionLogRead,
)
from app.services.ml.model_registry import registry_singleton

router = APIRouter()


async def _redis_ping() -> str:
    try:
        import redis.asyncio as redis

        r = redis.from_url(settings.REDIS_URL, encoding="utf-8", decode_responses=True)
        try:
            await r.ping()
            return "ok"
        finally:
            await r.aclose()
    except Exception as e:
        return f"unavailable: {e}"


@router.get("/health", response_model=HealthResponse)
async def health(db: Annotated[AsyncSession, Depends(get_session)]):
    db_status = "ok"
    try:
        from sqlalchemy import text

        await db.execute(text("SELECT 1"))
    except Exception as e:
        db_status = f"error: {e}"
    redis_status = await _redis_ping()
    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        database=db_status,
        redis=redis_status,
        version=app_version,
    )


@router.get("/models", response_model=List[LoadedModelInfo])
async def loaded_models(
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    loaded = registry_singleton.list_loaded_models()
    out: list[LoadedModelInfo] = []
    for item in loaded:
        mid = item["model_id"]
        row = await db.get(MLModel, mid)
        out.append(
            LoadedModelInfo(
                model_id=mid,
                name=row.name if row else "?",
                framework=item["framework"],
                loaded=True,
                cache_key=f"mem:{mid}",
            )
        )
    return out


@router.get("/predictions", response_model=List[PredictionLogRead])
async def recent_predictions(
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    limit: int = 50,
    model_id: Optional[int] = None,
):
    q = select(PredictionLog).order_by(PredictionLog.id.desc()).limit(min(limit, 500))
    if model_id is not None:
        q = q.where(PredictionLog.model_id == model_id)
    rows = (await db.execute(q)).scalars().all()
    return [PredictionLogRead.model_validate(r) for r in rows]


@router.get("/latency", response_model=List[LatencyStats])
async def latency_by_model(
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    mids = (await db.execute(select(MLModel.id, MLModel.name))).all()
    stats: list[LatencyStats] = []
    for mid, name in mids:
        lat = (
            (
                await db.execute(
                    select(PredictionLog.latency_ms)
                    .where(PredictionLog.model_id == mid)
                    .order_by(PredictionLog.id.desc())
                    .limit(2000)
                )
            )
            .scalars()
            .all()
        )
        if not lat:
            stats.append(
                LatencyStats(
                    model_id=mid,
                    model_name=name,
                    p50_ms=None,
                    p95_ms=None,
                    p99_ms=None,
                    sample_count=0,
                )
            )
            continue
        a = np.array(lat, dtype=np.float64)
        stats.append(
            LatencyStats(
                model_id=mid,
                model_name=name,
                p50_ms=float(np.percentile(a, 50)),
                p95_ms=float(np.percentile(a, 95)),
                p99_ms=float(np.percentile(a, 99)),
                sample_count=len(lat),
            )
        )
    return stats


@router.get("/accuracy", response_model=List[AccuracyTrendsResponse])
async def accuracy_trends(
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    model_id: Optional[int] = None,
    days: int = 14,
):
    """Bucketed accuracy from prediction logs where was_correct is set."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    q = select(PredictionLog).where(PredictionLog.created_at >= since)
    if model_id is not None:
        q = q.where(PredictionLog.model_id == model_id)
    rows = (await db.execute(q)).scalars().all()

    from collections import defaultdict

    buckets: dict[tuple[int, datetime], list] = defaultdict(list)
    for r in rows:
        if r.was_correct is None:
            continue
        day = r.created_at.replace(hour=0, minute=0, second=0, microsecond=0)
        buckets[(r.model_id, day)].append(1 if r.was_correct else 0)

    by_model: dict[int, list[AccuracyTrendPoint]] = defaultdict(list)
    for (mid, day), vals in sorted(buckets.items()):
        acc = sum(vals) / len(vals) if vals else None
        by_model[mid].append(
            AccuracyTrendPoint(bucket_start=day, accuracy=acc, count=len(vals))
        )

    if model_id is not None:
        return [
            AccuracyTrendsResponse(model_id=model_id, points=by_model.get(model_id, []))
        ]
    return [
        AccuracyTrendsResponse(model_id=mid, points=pts) for mid, pts in sorted(by_model.items())
    ]
