import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src import ocr_style_onnx
from src.config import PILLOW_FONTS


def _render_word(text: str, font_path: str, size: int = 18) -> np.ndarray:
    font = ImageFont.truetype(font_path, size=size)
    canvas = Image.new("RGB", (140, 36), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = max(4, bbox[2] - bbox[0])
    th = max(6, bbox[3] - bbox[1])
    img = Image.new("RGB", (tw + 8, th + 8), color=(255, 255, 255))
    ImageDraw.Draw(img).text((4 - bbox[0], 4 - bbox[1]), text, fill=(20, 20, 20), font=font)
    return np.asarray(img)


class TestOcrStyleOnnx(unittest.TestCase):
    def test_graceful_fallback_when_model_unavailable(self) -> None:
        with patch.object(ocr_style_onnx, "_load_runtime", return_value=False):
            self.assertFalse(ocr_style_onnx.is_ocr_style_available())
            self.assertIsNone(ocr_style_onnx.predict_word_styles([np.full((24, 60, 3), 255, dtype=np.uint8)]))

    def test_real_tiny_cnn_classifies_regular_bold_italic_and_short_words(self) -> None:
        if not ocr_style_onnx.is_ocr_style_available():
            self.skipTest("Modelo ONNX opcional assets/models/ocr_style não instalado.")

        crops = [
            _render_word("em", PILLOW_FONTS["sans"]["regular"], size=16),
            _render_word("production", PILLOW_FONTS["sans"]["regular"], size=16),
            _render_word("Production", PILLOW_FONTS["sans"]["bold"], size=16),
            _render_word("Production", PILLOW_FONTS["sans"]["italic"], size=16),
        ]
        preds = ocr_style_onnx.predict_word_styles(crops)
        self.assertIsNotNone(preds)
        assert preds is not None
        self.assertFalse(preds[0]["bold"], f"Falso positivo de negrito em 'em': {preds[0]}")
        self.assertFalse(preds[1]["bold"], f"Falso positivo em regular: {preds[1]}")
        self.assertTrue(preds[2]["bold"], f"Falhou em detectar negrito: {preds[2]}")
        self.assertTrue(preds[3]["italic"], f"Falhou em detectar itálico: {preds[3]}")


if __name__ == "__main__":
    unittest.main()
