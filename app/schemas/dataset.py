from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.models.ml_models import DatasetSplit, DatasetTaskType


class DatasetCreate(BaseModel):
    name: str = Field(..., max_length=255)
    description: str | None = None
    task_type: DatasetTaskType


class DatasetUpdate(BaseModel):
    name: str | None = None
    description: str | None = None


class DatasetRead(BaseModel):
    id: int
    name: str
    description: str | None
    task_type: DatasetTaskType
    total_images: int
    class_distribution: Optional[Dict[str, Any]]
    storage_path: str
    created_by_id: int
    created_at: datetime

    model_config = {"from_attributes": True}


class DatasetImageCreate(BaseModel):
    label: str | None = None
    split: DatasetSplit = DatasetSplit.TRAIN
    annotations: Dict[str, Any] | None = None


class DatasetImageRead(BaseModel):
    id: int
    dataset_id: int
    image_path: str
    label: str | None
    annotations: Optional[Dict[str, Any]]
    split: DatasetSplit
    created_at: datetime

    model_config = {"from_attributes": True}


class DatasetDistribution(BaseModel):
    dataset_id: int
    total_images: int
    by_split: Dict[str, int]
    by_label: Dict[str, int]
    class_distribution: Optional[Dict[str, Any]]
