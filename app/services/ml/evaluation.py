"""Offline evaluation: dataset sweep, metrics, and model comparison."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ml_models import Dataset, DatasetImage, DatasetTaskType
from app.services.ml.inference_engine import inference_engine

logger = logging.getLogger(__name__)


class EvaluationService:
    def compute_metrics(
        self,
        predictions: Sequence[Any],
        ground_truth: Sequence[Any],
        task_type: str,
    ) -> Dict[str, Any]:
        """Accuracy, precision, recall, F1, confusion matrix (classification labels)."""
        y_pred = list(predictions)
        y_true = list(ground_truth)
        if len(y_pred) != len(y_true):
            raise ValueError("predictions and ground_truth length mismatch")
        if not y_pred:
            return {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "confusion_matrix": [],
            }

        labels = sorted(set(y_true) | set(y_pred))
        acc = float(accuracy_score(y_true, y_pred))
        avg = "binary" if len(labels) <= 2 else "weighted"
        prec = float(precision_score(y_true, y_pred, average=avg, zero_division=0, labels=labels))
        rec = float(recall_score(y_true, y_pred, average=avg, zero_division=0, labels=labels))
        f1 = float(f1_score(y_true, y_pred, average=avg, zero_division=0, labels=labels))
        cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
            "labels": labels,
            "task_type": task_type,
        }

    def _top_label_from_prediction(self, preds: List[Dict[str, Any]]) -> Optional[str]:
        if not preds:
            return None
        best = max(preds, key=lambda x: float(x.get("confidence", 0)))
        return str(best.get("label", ""))

    async def evaluate_model(
        self,
        db: AsyncSession,
        model_id: int,
        dataset_id: int,
        *,
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run inference on dataset images with labels; compute aggregate metrics."""
        dres = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
        ds = dres.scalar_one_or_none()
        if ds is None:
            raise ValueError("Dataset not found")
        if ds.task_type != DatasetTaskType.CLASSIFICATION:
            raise ValueError("evaluate_model currently supports classification datasets with string labels")

        q = await db.execute(
            select(DatasetImage)
            .where(DatasetImage.dataset_id == dataset_id)
            .where(DatasetImage.label.isnot(None))
        )
        images = q.scalars().all()
        if limit:
            images = images[:limit]

        y_true: List[str] = []
        y_pred: List[str] = []
        errors: List[str] = []
        root = Path(ds.storage_path)

        for img in images:
            path = root / img.image_path if not Path(img.image_path).is_absolute() else Path(img.image_path)
            if not path.exists():
                errors.append(f"missing file {path}")
                continue
            try:
                data = path.read_bytes()
                out = await inference_engine.predict(
                    db,
                    model_id,
                    data,
                    created_by_id=None,
                )
                pred_label = self._top_label_from_prediction([p.model_dump() for p in out.predictions])
                if pred_label and img.label:
                    y_true.append(img.label)
                    y_pred.append(pred_label)
            except Exception as e:
                errors.append(str(e))
                logger.exception("eval row failed")

        metrics = self.compute_metrics(y_pred, y_true, "classification")
        metrics["samples_evaluated"] = len(y_true)
        metrics["errors"] = errors[:20]
        return metrics

    async def compare_models(
        self,
        db: AsyncSession,
        model_id_1: int,
        model_id_2: int,
        dataset_id: int,
        *,
        limit: Optional[int] = 50,
    ) -> Dict[str, Any]:
        """Head-to-head metrics on the same labeled subset."""
        m1 = await self.evaluate_model(db, model_id_1, dataset_id, limit=limit)
        m2 = await self.evaluate_model(db, model_id_2, dataset_id, limit=limit)
        return {
            "dataset_id": dataset_id,
            "model_1": {"id": model_id_1, "metrics": m1},
            "model_2": {"id": model_id_2, "metrics": m2},
            "delta_accuracy": (m1.get("accuracy") or 0) - (m2.get("accuracy") or 0),
        }


evaluation_service = EvaluationService()
