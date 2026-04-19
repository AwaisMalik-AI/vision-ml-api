"""Long-running ML jobs: batch inference, evaluation, dataset import."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.tasks.celery_app import celery_app


def _sync_db_url() -> str:
    from app.core.config import settings

    u = settings.DATABASE_URL
    return u.replace("+asyncpg", "")


async def _run_batch_prediction(model_id: int, image_paths: List[str]) -> Dict[str, Any]:
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.core.database import _async_database_url  # noqa: PLC2701
    from app.services.ml.inference_engine import inference_engine

    engine = create_async_engine(_async_database_url(_sync_db_url()), echo=False)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    async with factory() as session:
        for p in image_paths:
            try:
                data = Path(p).read_bytes()
                out = await inference_engine.predict(session, model_id, data)
                results.append(
                    {
                        "path": p,
                        "latency_ms": out.latency_ms,
                        "predictions": [x.model_dump() for x in out.predictions],
                    }
                )
            except Exception as e:
                errors.append({"path": p, "error": str(e)})
        await session.commit()
    await engine.dispose()
    return {"ok": len(results), "errors": errors, "results": results[:100]}


@celery_app.task(name="ml.batch_prediction_task")
def batch_prediction_task(model_id: int, image_paths: List[str]) -> Dict[str, Any]:
    return asyncio.run(_run_batch_prediction(model_id, image_paths))


async def _run_model_evaluation(model_id: int, dataset_id: int, limit: Optional[int]) -> Dict[str, Any]:
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.core.database import _async_database_url
    from app.services.ml.evaluation import evaluation_service

    engine = create_async_engine(_async_database_url(_sync_db_url()), echo=False)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        metrics = await evaluation_service.evaluate_model(session, model_id, dataset_id, limit=limit)
        await session.commit()
    await engine.dispose()
    return metrics


@celery_app.task(name="ml.model_evaluation_task")
def model_evaluation_task(model_id: int, dataset_id: int, limit: Optional[int] = None) -> Dict[str, Any]:
    return asyncio.run(_run_model_evaluation(model_id, dataset_id, limit))


@celery_app.task(name="ml.dataset_import_task")
def dataset_import_task(dataset_id: int, source_dir: str, label: Optional[str] = None) -> Dict[str, Any]:
    """Scan a directory, copy images into dataset storage, insert DatasetImage rows."""

    async def _inner() -> Dict[str, Any]:
        from sqlalchemy import func, select
        from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

        from app.core.database import _async_database_url
        from app.models.ml_models import Dataset, DatasetImage, DatasetSplit

        engine = create_async_engine(_async_database_url(_sync_db_url()), echo=False)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        imported = 0
        async with factory() as session:
            ds = await session.get(Dataset, dataset_id)
            if not ds:
                await engine.dispose()
                return {"error": "dataset not found"}
            root = Path(ds.storage_path)
            root.mkdir(parents=True, exist_ok=True)
            src = Path(source_dir)
            for fp in src.rglob("*"):
                if fp.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                    continue
                dest = root / fp.name
                dest.write_bytes(fp.read_bytes())
                session.add(
                    DatasetImage(
                        dataset_id=dataset_id,
                        image_path=fp.name,
                        label=label,
                        split=DatasetSplit.TRAIN,
                    )
                )
                imported += 1
            cnt = (
                await session.execute(
                    select(func.count()).select_from(DatasetImage).where(DatasetImage.dataset_id == dataset_id)
                )
            ).scalar_one()
            ds.total_images = int(cnt)
            await session.commit()
        await engine.dispose()
        return {"imported": imported}

    return asyncio.run(_inner())
