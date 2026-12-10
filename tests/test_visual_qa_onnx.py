import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src import visual_qa_onnx


class TestVisualQAOnnx(unittest.TestCase):
    def test_graceful_fallback_when_model_unavailable(self) -> None:
        with patch.object(visual_qa_onnx, "_load_runtime", return_value=False):
            self.assertFalse(visual_qa_onnx.is_visual_qa_available())
            blank = np.full((416, 320), 255, dtype=np.uint8)
            self.assertIsNone(visual_qa_onnx.score_page_pair_arrays(blank, blank))

    def test_real_onnx_model_distinguishes_clean_page_from_shifted_and_clipped_defect(self) -> None:
        if not visual_qa_onnx.is_visual_qa_available():
            self.skipTest("Modelo ONNX opcional assets/models/visual_qa não instalado.")

        import pymupdf

        # Renderiza uma página de texto real via PyMuPDF (evita retângulos sólidos artificiais)
        with pymupdf.open() as d:
            pg = d.new_page(width=504.0, height=661.5)
            for idx in range(18):
                pg.insert_text(
                    (54, 70 + idx * 28),
                    f"Line {idx + 1}: Designing reliable and scalable machine learning systems in production.",
                    fontsize=10.5,
                )
            en = visual_qa_onnx._render_page_gray(pg)

        # Par OK (idêntico)
        ok_res = visual_qa_onnx.score_page_pair_arrays(en, en.copy())
        self.assertIsNotNone(ok_res)
        assert ok_res is not None

        # Par com defeito severo (metade central cortada + bloco deslocado/sobreposto)
        bad = en.copy()
        bad[100:220, 20:300] = 255
        bad[240:320, 40:315] = np.minimum(bad[240:320, 40:315], en[248:328, 10:285])
        bad_res = visual_qa_onnx.score_page_pair_arrays(en, bad)
        self.assertIsNotNone(bad_res)
        assert bad_res is not None
        self.assertGreater(bad_res["max_score"], ok_res["max_score"])
        self.assertTrue(bad_res["is_flagged"])
        self.assertIn("structural_max_score", bad_res)
        self.assertIn("structural_top_defect", bad_res)
        self.assertNotEqual(bad_res["structural_top_defect"], "weight_or_font_mismatch")
        self.assertGreaterEqual(bad_res["structural_max_score"], 0.0)
        self.assertLessEqual(bad_res["structural_max_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
