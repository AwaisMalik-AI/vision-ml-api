import enum
from datetime import datetime
from typing import TYPE_CHECKING, List

from sqlalchemy import DateTime, Enum, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base

if TYPE_CHECKING:
    from app.models.ml_models import ABTest, APIKey, Dataset, MLModel, ModelVersion, PredictionLog


class UserRole(str, enum.Enum):
    ADMIN = "admin"
    DATA_SCIENTIST = "data_scientist"
    VIEWER = "viewer"


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    role: Mapped[UserRole] = mapped_column(Enum(UserRole, values_callable=lambda x: [e.value for e in x]), nullable=False)
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    models: Mapped[List["MLModel"]] = relationship(back_populates="creator")
    predictions: Mapped[List["PredictionLog"]] = relationship(back_populates="creator")
    versions: Mapped[List["ModelVersion"]] = relationship(back_populates="creator")
    ab_tests: Mapped[List["ABTest"]] = relationship(back_populates="creator")
    datasets: Mapped[List["Dataset"]] = relationship(back_populates="creator")
    api_keys: Mapped[List["APIKey"]] = relationship(back_populates="user")
