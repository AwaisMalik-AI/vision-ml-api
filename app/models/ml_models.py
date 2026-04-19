import enum
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base

if TYPE_CHECKING:
    from app.models.user import User


class ModelType(str, enum.Enum):
    CLASSIFICATION = "classification"
    OBJECT_DETECTION = "object_detection"
    EMBEDDING = "embedding"
    SEGMENTATION = "segmentation"
    CUSTOM = "custom"


class Framework(str, enum.Enum):
    PYTORCH = "pytorch"
    ONNX = "onnx"
    TENSORFLOW = "tensorflow"
    SKLEARN = "sklearn"


class ABTestStatus(str, enum.Enum):
    DRAFT = "draft"
    RUNNING = "running"
    COMPLETED = "completed"


class DatasetTaskType(str, enum.Enum):
    CLASSIFICATION = "classification"
    DETECTION = "detection"


class DatasetSplit(str, enum.Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class MLModel(Base):
    __tablename__ = "ml_models"
    __table_args__ = (UniqueConstraint("name", name="uq_ml_models_name"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_type: Mapped[ModelType] = mapped_column(
        Enum(ModelType, values_callable=lambda x: [e.value for e in x]),
        nullable=False,
    )
    framework: Mapped[Framework] = mapped_column(
        Enum(Framework, values_callable=lambda x: [e.value for e in x]),
        nullable=False,
    )
    version: Mapped[str] = mapped_column(String(64), nullable=False, default="1.0.0")
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    input_shape: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    output_classes: Mapped[Optional[List[Any]]] = mapped_column(JSON, nullable=True)
    preprocessing_config: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_default: Mapped[bool] = mapped_column(Boolean, default=False)
    accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_predictions: Mapped[int] = mapped_column(Integer, default=0)
    avg_latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    creator: Mapped["User"] = relationship(back_populates="models", foreign_keys=[created_by_id])
    predictions: Mapped[List["PredictionLog"]] = relationship(back_populates="model")
    versions: Mapped[List["ModelVersion"]] = relationship(back_populates="model", foreign_keys="ModelVersion.model_id")
    ab_tests_a: Mapped[List["ABTest"]] = relationship(
        back_populates="model_a",
        foreign_keys="ABTest.model_a_id",
    )
    ab_tests_b: Mapped[List["ABTest"]] = relationship(
        back_populates="model_b",
        foreign_keys="ABTest.model_b_id",
    )


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(
        ForeignKey("ml_models.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    image_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    input_metadata: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    predictions: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    was_correct: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    feedback: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_by_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    api_key_used: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    model: Mapped["MLModel"] = relationship(back_populates="predictions")
    creator: Mapped[Optional["User"]] = relationship(back_populates="predictions")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(
        ForeignKey("ml_models.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version_tag: Mapped[str] = mapped_column(String(64), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    metrics: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    changelog: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    promoted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    model: Mapped["MLModel"] = relationship(
        back_populates="versions",
        foreign_keys=[model_id],
    )
    creator: Mapped["User"] = relationship(
        back_populates="versions",
        foreign_keys=[created_by_id],
    )


class ABTest(Base):
    __tablename__ = "ab_tests"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_a_id: Mapped[int] = mapped_column(ForeignKey("ml_models.id"), nullable=False)
    model_b_id: Mapped[int] = mapped_column(ForeignKey("ml_models.id"), nullable=False)
    traffic_split_percent: Mapped[int] = mapped_column(Integer, default=50)
    status: Mapped[ABTestStatus] = mapped_column(
        Enum(ABTestStatus, values_callable=lambda x: [e.value for e in x]),
        default=ABTestStatus.DRAFT,
    )
    total_requests: Mapped[int] = mapped_column(Integer, default=0)
    model_a_wins: Mapped[int] = mapped_column(Integer, default=0)
    model_b_wins: Mapped[int] = mapped_column(Integer, default=0)
    winner_model_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ml_models.id"), nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    model_a: Mapped["MLModel"] = relationship(
        foreign_keys=[model_a_id],
        back_populates="ab_tests_a",
    )
    model_b: Mapped["MLModel"] = relationship(
        foreign_keys=[model_b_id],
        back_populates="ab_tests_b",
    )
    creator: Mapped["User"] = relationship(
        back_populates="ab_tests",
        foreign_keys=[created_by_id],
    )


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    task_type: Mapped[DatasetTaskType] = mapped_column(
        Enum(DatasetTaskType, values_callable=lambda x: [e.value for e in x]),
        nullable=False,
    )
    total_images: Mapped[int] = mapped_column(Integer, default=0)
    class_distribution: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    storage_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    creator: Mapped["User"] = relationship(back_populates="datasets")
    images: Mapped[List["DatasetImage"]] = relationship(back_populates="dataset")


class DatasetImage(Base):
    __tablename__ = "dataset_images"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"), nullable=False, index=True)
    image_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    label: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    annotations: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    split: Mapped[DatasetSplit] = mapped_column(
        Enum(DatasetSplit, values_callable=lambda x: [e.value for e in x]),
        default=DatasetSplit.TRAIN,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    dataset: Mapped["Dataset"] = relationship(back_populates="images")


class APIKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    key_hash: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    rate_limit_per_min: Mapped[int] = mapped_column(Integer, default=60)
    total_requests: Mapped[int] = mapped_column(Integer, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    user: Mapped["User"] = relationship(back_populates="api_keys")
