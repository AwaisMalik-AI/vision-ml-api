"""Framework-specific inference, preprocessing, postprocessing, and prediction logging."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.ml_models import Framework, MLModel, ModelType, PredictionLog
from app.schemas.prediction import BoundingBox, PredictionItem, PredictionResultInternal
from app.services.ml.image_processor import ImageProcessor
from app.services.ml.model_registry import LoadedRuntime, registry_singleton

logger = logging.getLogger(__name__)


def cv2_histogram(gray: np.ndarray) -> np.ndarray:
    hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten().astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return (e / np.sum(e)).astype(np.float32)


def postprocess_predictions(
    raw_output: Any,
    model_type: ModelType,
    classes: Optional[List[Any]],
    confidence_threshold: float,
) -> Tuple[List[PredictionItem], Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    items: List[PredictionItem] = []

    if model_type == ModelType.EMBEDDING:
        vec = np.asarray(raw_output).astype(np.float32).ravel()
        meta["embedding_dim"] = int(vec.size)
        meta["embedding_preview"] = vec[: min(16, vec.size)].tolist()
        items.append(PredictionItem(label="embedding", confidence=1.0, bbox=None))
        return items, meta

    arr = np.asarray(raw_output)
    if arr.ndim == 0 and model_type in (ModelType.CLASSIFICATION, ModelType.CUSTOM, ModelType.SEGMENTATION):
        idx = int(arr)
        label = str(classes[idx]) if classes and 0 <= idx < len(classes) else f"class_{idx}"
        items.append(PredictionItem(label=label, confidence=1.0, bbox=None))
        return items, meta

    if model_type == ModelType.OBJECT_DETECTION:
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 2 and arr.shape[1] >= 6:
            for row in arr:
                cls_id = int(row[0])
                score = float(row[1])
                if score < confidence_threshold:
                    continue
                label = (
                    str(classes[cls_id])
                    if classes and 0 <= cls_id < len(classes)
                    else f"class_{cls_id}"
                )
                bbox = BoundingBox(
                    x1=float(row[2]), y1=float(row[3]), x2=float(row[4]), y2=float(row[5])
                )
                items.append(PredictionItem(label=label, confidence=score, bbox=bbox))
        elif arr.ndim == 2 and arr.shape[1] == 5:
            for row in arr:
                score = float(row[4])
                if score < confidence_threshold:
                    continue
                cls_id = int(row[0])
                label = (
                    str(classes[cls_id])
                    if classes and 0 <= cls_id < len(classes)
                    else f"class_{cls_id}"
                )
                bbox = BoundingBox(
                    x1=float(row[1]), y1=float(row[2]), x2=float(row[3]), y2=float(row[4])
                )
                items.append(PredictionItem(label=label, confidence=score, bbox=bbox))
        else:
            meta["raw_shape"] = list(arr.shape)
            items.append(
                PredictionItem(
                    label="detection_raw",
                    confidence=float(np.max(arr)) if arr.size else 0.0,
                    bbox=None,
                )
            )
        return items, meta

    logits = arr
    if logits.ndim >= 2:
        logits = logits[0]
    probs = softmax(logits) if np.any(logits > 1.0) or np.any(logits < 0.0) else logits.astype(np.float32)
    if probs.ndim > 1:
        probs = probs.ravel()
    order = np.argsort(-probs)
    top_k = min(5, probs.size)
    for i in range(top_k):
        idx = int(order[i])
        p = float(probs[idx])
        if p < confidence_threshold:
            continue
        label = str(classes[idx]) if classes and idx < len(classes) else f"class_{idx}"
        items.append(PredictionItem(label=label, confidence=p, bbox=None))
    if not items and probs.size:
        idx = int(np.argmax(probs))
        label = str(classes[idx]) if classes and idx < len(classes) else f"class_{idx}"
        items.append(PredictionItem(label=label, confidence=float(probs[idx]), bbox=None))
    return items, meta


async def _update_model_stats(db: AsyncSession, model_id: int, latency_ms: int) -> None:
    result = await db.execute(select(MLModel).where(MLModel.id == model_id))
    m = result.scalar_one_or_none()
    if m is None:
        return
    n = (m.total_predictions or 0) + 1
    if m.avg_latency_ms is None:
        avg = float(latency_ms)
    else:
        avg = (m.avg_latency_ms * (n - 1) + latency_ms) / n
    m.total_predictions = n
    m.avg_latency_ms = avg


class InferenceEngine:
    """Main entry point for vision inference across ONNX, PyTorch, TensorFlow, and scikit-learn."""

    def __init__(self, registry=registry_singleton) -> None:
        self.registry = registry
        self.image_processor = ImageProcessor()

    def _preprocess_image(self, image_bytes: bytes, config: Dict[str, Any]) -> np.ndarray:
        """Resize, normalize, color mode — OpenCV + NumPy + Pillow via ImageProcessor."""
        target = config.get("target_size") or [224, 224]
        if isinstance(target, list):
            target = (int(target[0]), int(target[1]))
        else:
            target = (224, 224)
        normalize = config.get("normalize", True)
        color_mode = config.get("color_mode", "rgb")
        mean = tuple(config["mean"]) if config.get("mean") else None
        std = tuple(config["std"]) if config.get("std") else None
        return self.image_processor.preprocess(
            image_bytes,
            target_size=target,
            normalize=normalize,
            color_mode=color_mode,
            mean=mean,
            std=std,
        )

    def _tensor_nchw(self, arr_hwc: np.ndarray) -> np.ndarray:
        chw = self.image_processor.to_chw_nhwc(arr_hwc)
        return np.expand_dims(chw, axis=0).astype(np.float32)

    def _run_onnx_inference(self, runtime: LoadedRuntime, input_tensor: np.ndarray) -> Any:
        session = runtime.handle
        name = runtime.onnx_input_name or session.get_inputs()[0].name
        out = session.run(None, {name: input_tensor})
        return out[0] if len(out) == 1 else out

    def _run_pytorch_inference(self, runtime: LoadedRuntime, input_tensor: np.ndarray) -> Any:
        model = runtime.handle
        x = torch.from_numpy(input_tensor)
        with torch.no_grad():
            y = model(x)
            if isinstance(y, (list, tuple)):
                y = y[0]
            if isinstance(y, torch.Tensor):
                return y.cpu().numpy()
            return y

    def _run_sklearn_inference(self, model: Any, features: np.ndarray) -> Any:
        if hasattr(model, "predict_proba"):
            return model.predict_proba(features)
        return model.predict(features)

    def _postprocess(
        self,
        raw_output: Any,
        model_type: ModelType,
        classes: Optional[List[Any]],
        confidence_threshold: float,
    ) -> Tuple[List[PredictionItem], Dict[str, Any]]:
        """Map raw tensors to structured labels, scores, and optional boxes."""
        return postprocess_predictions(raw_output, model_type, classes, confidence_threshold)

    def _image_to_sklearn_features(self, arr_hwc: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        mode = config.get("sklearn_feature_mode", "flatten_rgb")
        if mode == "flatten_rgb":
            v = arr_hwc.astype(np.float32).ravel()
            return v.reshape(1, -1)
        if mode == "histogram":
            gray = np.mean(arr_hwc, axis=2).astype(np.uint8)
            hist = cv2_histogram(gray)
            return hist.reshape(1, -1)
        v = arr_hwc.astype(np.float32).ravel()
        return v.reshape(1, -1)

    async def predict(
        self,
        db: AsyncSession,
        model_id: int,
        image_bytes: bytes,
        *,
        confidence_threshold: Optional[float] = None,
        created_by_id: Optional[int] = None,
        api_key_used: Optional[str] = None,
    ) -> PredictionResultInternal:
        """Validate image, load model, run inference, log prediction, update rolling latency."""
        ok, msg = self.image_processor.validate_image(image_bytes)
        if not ok:
            raise ValueError(msg)

        threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else settings.DEFAULT_CONFIDENCE_THRESHOLD
        )

        result = await db.execute(select(MLModel).where(MLModel.id == model_id, MLModel.is_active.is_(True)))
        row = result.scalar_one_or_none()
        if row is None:
            raise ValueError("Model not found or inactive")

        cfg = row.preprocessing_config or {}
        t0 = time.perf_counter()
        runtime = await self.registry.load_model(db, model_id)

        def run_forward() -> Tuple[Any, Dict[str, Any]]:
            if row.framework == Framework.SKLEARN:
                arr_hwc = self._preprocess_image(image_bytes, cfg)
                feats = self._image_to_sklearn_features(arr_hwc, cfg)
                raw = self._run_sklearn_inference(runtime.handle, feats)
                return raw, {"feature_shape": list(feats.shape)}

            arr_hwc = self._preprocess_image(image_bytes, cfg)
            inp = self._tensor_nchw(arr_hwc)
            if row.framework == Framework.ONNX:
                raw = self._run_onnx_inference(runtime, inp)
            elif row.framework == Framework.PYTORCH:
                raw = self._run_pytorch_inference(runtime, inp)
            elif row.framework == Framework.TENSORFLOW:
                import tensorflow as tf  # type: ignore

                m = runtime.handle
                raw = m.predict(inp, verbose=0)
                raw = np.asarray(raw)
            else:
                raise ValueError(f"Unsupported framework: {row.framework}")
            return raw, {"input_shape": list(inp.shape)}

        raw_out, input_meta = await asyncio.to_thread(run_forward)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        items, meta = self._postprocess(
            raw_out,
            row.model_type,
            row.output_classes,
            threshold,
        )
        meta.update(input_meta)

        Path(settings.STORAGE_PATH).mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(image_bytes).hexdigest()[:24]
        rel = f"predictions/{h}.bin"
        dest = Path(settings.STORAGE_PATH) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(image_bytes)

        pred_rows = [p.model_dump() for p in items]
        log = PredictionLog(
            model_id=model_id,
            image_path=rel,
            input_metadata=meta,
            predictions=pred_rows,
            latency_ms=latency_ms,
            created_by_id=created_by_id,
            api_key_used=api_key_used,
        )
        db.add(log)
        await _update_model_stats(db, model_id, latency_ms)
        await db.flush()

        return PredictionResultInternal(
            predictions=items,
            latency_ms=latency_ms,
            input_metadata=meta,
        )


inference_engine = InferenceEngine()
