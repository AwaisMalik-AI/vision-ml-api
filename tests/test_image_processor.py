import io
import unittest

from PIL import Image

from app.services.ml.image_processor import ImageProcessor


class TestImageProcessor(unittest.TestCase):
    def test_validate_image_png(self):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), color="red").save(buf, format="PNG")
        ok, msg = ImageProcessor.validate_image(buf.getvalue())
        self.assertTrue(ok, msg)

    def test_validate_image_too_large(self):
        from unittest.mock import patch

        with patch("app.services.ml.image_processor.settings") as s:
            s.MAX_IMAGE_SIZE_MB = 0
            ok, _ = ImageProcessor.validate_image(b"x" * 1000)
            self.assertFalse(ok)

    def test_compute_similarity(self):
        import numpy as np

        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([1.0, 0.0], dtype=np.float32)
        self.assertAlmostEqual(ImageProcessor.compute_similarity(a, b), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
