"""Computer vision preprocessing, augmentation, validation, and embedding utilities."""

from __future__ import annotations

import io
import logging
from typing import Any, Dict, Literal, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings

logger = logging.getLogger(__name__)

ColorMode = Literal["rgb", "bgr", "gray"]


class ImageProcessor:
    """OpenCV + NumPy + Pillow pipelines for serving and dataset prep."""

    @staticmethod
    def validate_image(image_bytes: bytes) -> Tuple[bool, str]:
        """Check format, size limit, and basic corruption."""
        max_bytes = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
        if len(image_bytes) > max_bytes:
            return False, f"Image exceeds max size {settings.MAX_IMAGE_SIZE_MB} MB"
        if len(image_bytes) < 32:
            return False, "Image too small or empty"
        try:
            with Image.open(io.BytesIO(image_bytes)) as im:
                im.verify()
            with Image.open(io.BytesIO(image_bytes)) as im2:
                im2.load()
                if im2.width < 2 or im2.height < 2:
                    return False, "Invalid dimensions"
        except Exception as e:
            return False, f"Corrupt or unsupported image: {e}"
        return True, "ok"

    @staticmethod
    def preprocess(
        image_bytes: bytes,
        target_size: Tuple[int, int] | None = None,
        normalize: bool = True,
        color_mode: ColorMode = "rgb",
        mean: Tuple[float, float, float] | None = None,
        std: Tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """
        Decode with OpenCV, resize, optional normalize to float32 CHW or HWC depending on downstream.
        Returns float32 array HWC in RGB or BGR, range [0,1] or normalized.
        """
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("OpenCV could not decode image")
        if color_mode == "rgb":
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif color_mode == "gray":
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            img = np.stack([img, img, img], axis=-1)
        else:
            img = bgr

        if target_size:
            img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

        tensor = img.astype(np.float32) / 255.0
        if normalize:
            m = mean or (0.485, 0.456, 0.406)
            s = std or (0.229, 0.224, 0.225)
            for c in range(min(3, tensor.shape[2])):
                tensor[:, :, c] = (tensor[:, :, c] - m[c]) / s[c]
        return tensor

    @staticmethod
    def to_chw_nhwc(arr_hwc: np.ndarray) -> np.ndarray:
        return np.transpose(arr_hwc, (2, 0, 1))

    @staticmethod
    def augment(
        image_bytes: bytes,
        augmentations: Dict[str, Any],
    ) -> bytes:
        """
        Apply simple augmentations for dataset preparation.
        augmentations keys: horizontal_flip (bool), rotate_deg (float),
        brightness (float factor ~1), contrast (float factor ~1)
        """
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode for augmentation")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        if augmentations.get("horizontal_flip"):
            pil = ImageOps.mirror(pil)
        rot = augmentations.get("rotate_deg")
        if rot:
            pil = pil.rotate(float(rot), expand=True, fillcolor=(128, 128, 128))
        br = augmentations.get("brightness")
        if br is not None:
            pil = ImageEnhance.Brightness(pil).enhance(float(br))
        ct = augmentations.get("contrast")
        if ct is not None:
            pil = ImageEnhance.Contrast(pil).enhance(float(ct))

        out = io.BytesIO()
        pil.save(out, format="PNG")
        return out.getvalue()

    _resnet_embed_model = None
    _resnet_transform = None

    @classmethod
    def _get_embedder(cls):
        if cls._resnet_embed_model is None:
            import torch
            import torchvision.models as tvm

            weights = tvm.ResNet18_Weights.IMAGENET1K_V1
            m = tvm.resnet18(weights=weights)
            m.fc = torch.nn.Identity()
            m.eval()
            cls._resnet_embed_model = m
            cls._resnet_transform = weights.transforms()
        return cls._resnet_embed_model, cls._resnet_transform

    @classmethod
    def extract_features(cls, image_bytes: bytes) -> np.ndarray:
        """512-d L2-normalized embedding from pretrained ResNet18 (ImageNet)."""
        import torch

        ok, msg = cls.validate_image(image_bytes)
        if not ok:
            raise ValueError(msg)
        model, tfm = cls._get_embedder()
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = tfm(pil).unsqueeze(0)
        with torch.no_grad():
            emb = model(x).squeeze(0).numpy()
        n = np.linalg.norm(emb) + 1e-12
        return (emb / n).astype(np.float32)

    @staticmethod
    def compute_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Cosine similarity for embedding search (embeddings expected L2-normalized)."""
        a = np.asarray(embedding1, dtype=np.float32).ravel()
        b = np.asarray(embedding2, dtype=np.float32).ravel()
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
        return float(np.dot(a, b) / denom)


# Optional async wrapper for DB logging hooks (portfolio pattern)
async def log_preprocess_metadata(db: AsyncSession, meta: dict) -> None:
    """Placeholder for tracing / audit; extend with your observability backend."""
    _ = db
    logger.debug("preprocess_meta %s", meta)
