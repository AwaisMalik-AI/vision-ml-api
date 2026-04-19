from pathlib import Path
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_session
from app.core.deps import get_current_user, require_roles
from app.models.ml_models import Dataset, DatasetImage, DatasetSplit, DatasetTaskType
from app.models.user import User, UserRole
from app.schemas.dataset import (
    DatasetCreate,
    DatasetDistribution,
    DatasetImageRead,
    DatasetRead,
    DatasetUpdate,
)
from app.services.ml.evaluation import evaluation_service

router = APIRouter()
require_ds = Depends(require_roles(UserRole.ADMIN, UserRole.DATA_SCIENTIST))


@router.post("", response_model=DatasetRead, status_code=201, dependencies=[require_ds])
async def create_dataset(
    body: DatasetCreate,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    base = Path(settings.STORAGE_PATH) / "datasets" / body.name.replace(" ", "_")
    base.mkdir(parents=True, exist_ok=True)
    row = Dataset(
        name=body.name,
        description=body.description,
        task_type=body.task_type,
        storage_path=str(base.resolve()),
        created_by_id=user.id,
    )
    db.add(row)
    await db.flush()
    await db.refresh(row)
    return row


@router.get("", response_model=list[DatasetRead])
async def list_datasets(
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    result = await db.execute(select(Dataset).order_by(Dataset.id.desc()))
    return list(result.scalars().all())


@router.get("/{dataset_id}", response_model=DatasetRead)
async def get_dataset(
    dataset_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(Dataset, dataset_id)
    if not row:
        raise HTTPException(404, "Dataset not found")
    return row


@router.patch("/{dataset_id}", response_model=DatasetRead, dependencies=[require_ds])
async def update_dataset(
    dataset_id: int,
    body: DatasetUpdate,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    row = await db.get(Dataset, dataset_id)
    if not row:
        raise HTTPException(404, "Dataset not found")
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(row, k, v)
    await db.flush()
    await db.refresh(row)
    return row


@router.delete("/{dataset_id}", status_code=204, dependencies=[require_ds])
async def delete_dataset(
    dataset_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    from sqlalchemy import delete

    row = await db.get(Dataset, dataset_id)
    if not row:
        raise HTTPException(404, "Dataset not found")
    await db.execute(delete(DatasetImage).where(DatasetImage.dataset_id == dataset_id))
    await db.execute(delete(Dataset).where(Dataset.id == dataset_id))


@router.post("/{dataset_id}/images", response_model=list[DatasetImageRead], dependencies=[require_ds])
async def upload_dataset_images(
    dataset_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    files: list[UploadFile] = File(...),
    label: Optional[str] = Form(None),
    split: str = Form("train"),
):
    ds = await db.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(404, "Dataset not found")
    try:
        sp = DatasetSplit(split)
    except ValueError as e:
        raise HTTPException(400, "split must be train|val|test") from e

    root = Path(ds.storage_path)
    root.mkdir(parents=True, exist_ok=True)
    out: list[DatasetImage] = []
    for uf in files:
        raw = await uf.read()
        if not raw:
            continue
        fname = uf.filename or "image.bin"
        dest = root / fname
        dest.write_bytes(raw)
        rel = fname
        row = DatasetImage(
            dataset_id=dataset_id,
            image_path=str(rel),
            label=label,
            split=sp,
        )
        db.add(row)
        out.append(row)
    await db.flush()
    ds.total_images = (
        await db.execute(
            select(func.count()).select_from(DatasetImage).where(DatasetImage.dataset_id == dataset_id)
        )
    ).scalar_one()
    await db.flush()
    for r in out:
        await db.refresh(r)
    return out


@router.post("/{dataset_id}/evaluate", dependencies=[require_ds])
async def evaluate_on_dataset(
    dataset_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    model_id: int = Query(...),
    limit: Optional[int] = Query(None),
):
    return await evaluation_service.evaluate_model(db, model_id, dataset_id, limit=limit)


@router.get("/{dataset_id}/compare", dependencies=[require_ds])
async def compare_models_dataset(
    dataset_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    model_id_1: int = Query(...),
    model_id_2: int = Query(...),
    limit: int = Query(50, ge=1, le=500),
):
    return await evaluation_service.compare_models(db, model_id_1, model_id_2, dataset_id, limit=limit)


@router.get("/{dataset_id}/distribution", response_model=DatasetDistribution)
async def dataset_distribution(
    dataset_id: int,
    db: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
):
    ds = await db.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(404, "Dataset not found")

    imgs = (await db.execute(select(DatasetImage).where(DatasetImage.dataset_id == dataset_id))).scalars().all()
    by_split: dict[str, int] = {}
    by_label: dict[str, int] = {}
    for im in imgs:
        by_split[im.split.value] = by_split.get(im.split.value, 0) + 1
        lb = im.label or "_unlabeled"
        by_label[lb] = by_label.get(lb, 0) + 1

    return DatasetDistribution(
        dataset_id=dataset_id,
        total_images=len(imgs),
        by_split=by_split,
        by_label=by_label,
        class_distribution=ds.class_distribution,
    )
