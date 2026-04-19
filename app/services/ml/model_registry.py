"""Model artifact storage, database registration, and in-memory LRU loading."""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import onnxruntime as ort
import torch
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.ml_models import Framework, MLModel
from app.schemas.ml_model import MLModelCreate

logger = logging.getLogger(__name__)

MAX_LOADED_MODELS = 8


@dataclass
class LoadedRuntime:
    """In-memory loaded model handle."""

    model_id: int
    framework: Framework
    handle: Any
    onnx_input_name: Optional[str] = None


class ModelRegistry:
    """Registers artifacts on disk, persists metadata, and caches loaded runtimes (LRU)."""

    def __init__(self) -> None:
        self._lru: OrderedDict[int, LoadedRuntime] = OrderedDict()
        self._lock = __import__("threading").Lock()

    def _touch(self, model_id: int) -> None:
        if model_id in self._lru:
            self._lru.move_to_end(model_id)

    def _evict_if_needed(self) -> None:
        while len(self._lru) > MAX_LOADED_MODELS:
            _, removed = self._lru.popitem(last=False)
            logger.info("Evicted model id=%s from memory (LRU)", removed.model_id)

    async def register_model(
        self,
        db: AsyncSession,
        data: MLModelCreate,
        *,
        artifact_filename: str,
        file_bytes: bytes,
        created_by_id: int,
    ) -> MLModel:
        """Persist artifact under MODEL_REGISTRY_PATH and create DB row."""
        base = Path(settings.MODEL_REGISTRY_PATH) / self._safe_segment(data.name) / self._safe_segment(data.version)
        base.mkdir(parents=True, exist_ok=True)
        dest = base / self._safe_segment(artifact_filename)
        dest.write_bytes(file_bytes)
        rel_path = str(dest.resolve())

        row = MLModel(
            name=data.name,
            description=data.description,
            model_type=data.model_type,
            framework=data.framework,
            version=data.version,
            file_path=rel_path,
            input_shape=data.input_shape,
            output_classes=data.output_classes,
            preprocessing_config=data.preprocessing_config,
            is_active=True,
            is_default=False,
            accuracy=data.accuracy,
            created_by_id=created_by_id,
        )
        db.add(row)
        await db.flush()
        await db.refresh(row)
        logger.info("Registered model id=%s name=%s path=%s", row.id, row.name, rel_path)
        return row

    @staticmethod
    def _safe_segment(name: str) -> str:
        return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)[:200]

    def _load_runtime(self, row: MLModel) -> LoadedRuntime:
        path = Path(row.file_path)
        if not path.exists():
            raise FileNotFoundError(f"Model artifact missing: {path}")

        if row.framework == Framework.ONNX:
            so = ort.InferenceSession(
                str(path),
                providers=settings.ONNX_PROVIDERS,
            )
            inp = so.get_inputs()[0]
            return LoadedRuntime(
                model_id=row.id,
                framework=row.framework,
                handle=so,
                onnx_input_name=inp.name,
            )

        if row.framework == Framework.PYTORCH:
            try:
                mod = torch.jit.load(str(path), map_location="cpu")
                mod.eval()
            except Exception:
                mod = torch.load(str(path), map_location="cpu", weights_only=False)
                if hasattr(mod, "eval"):
                    mod.eval()
            return LoadedRuntime(model_id=row.id, framework=row.framework, handle=mod)

        if row.framework == Framework.SKLEARN:
            est = joblib.load(path)
            return LoadedRuntime(model_id=row.id, framework=row.framework, handle=est)

        if row.framework == Framework.TENSORFLOW:
            try:
                import tensorflow as tf  # type: ignore

                model = tf.keras.models.load_model(str(path))
            except Exception as e:
                raise RuntimeError(
                    "TensorFlow models require tensorflow installed and a SavedModel/Keras path."
                ) from e
            return LoadedRuntime(model_id=row.id, framework=row.framework, handle=model)

        raise ValueError(f"Unsupported framework for load: {row.framework}")

    async def load_model(self, db: AsyncSession, model_id: int) -> LoadedRuntime:
        """Load model into memory; LRU-evict oldest if cache is full."""
        result = await db.execute(select(MLModel).where(MLModel.id == model_id))
        row = result.scalar_one_or_none()
        if row is None:
            raise ValueError(f"Model {model_id} not found")

        with self._lock:
            if model_id in self._lru:
                self._touch(model_id)
                return self._lru[model_id]

            runtime = self._load_runtime(row)
            self._lru[model_id] = runtime
            self._touch(model_id)
            self._evict_if_needed()
            return runtime

    def unload_model(self, model_id: int) -> bool:
        """Remove model from memory cache."""
        with self._lock:
            return self._lru.pop(model_id, None) is not None

    def list_loaded_models(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "model_id": mid,
                    "framework": rt.framework.value,
                    "onnx_input": rt.onnx_input_name,
                }
                for mid, rt in self._lru.items()
            ]

    async def get_model_info(self, db: AsyncSession, model_id: int) -> dict[str, Any]:
        result = await db.execute(select(MLModel).where(MLModel.id == model_id))
        row = result.scalar_one_or_none()
        if row is None:
            raise ValueError(f"Model {model_id} not found")
        loaded = model_id in self._lru
        return {
            "id": row.id,
            "name": row.name,
            "model_type": row.model_type.value,
            "framework": row.framework.value,
            "version": row.version,
            "file_path": row.file_path,
            "is_active": row.is_active,
            "is_default": row.is_default,
            "accuracy": row.accuracy,
            "total_predictions": row.total_predictions,
            "avg_latency_ms": row.avg_latency_ms,
            "loaded_in_memory": loaded,
            "input_shape": row.input_shape,
            "output_classes": row.output_classes,
        }

    def copy_artifact_for_version(
        self,
        source_path: str,
        model_name: str,
        version_tag: str,
        filename: str,
        file_bytes: bytes,
    ) -> str:
        base = Path(settings.MODEL_REGISTRY_PATH) / self._safe_segment(model_name) / self._safe_segment(version_tag)
        base.mkdir(parents=True, exist_ok=True)
        dest = base / self._safe_segment(filename)
        dest.write_bytes(file_bytes)
        return str(dest.resolve())


# Global singleton for process-wide cache
registry_singleton = ModelRegistry()
