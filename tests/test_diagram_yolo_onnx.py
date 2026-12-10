import unittest
from unittest.mock import patch

import numpy as np

from src import diagram_yolo_onnx


class TestDiagramYoloOnnx(unittest.TestCase):
    def test_graceful_fallback_when_model_unavailable(self) -> None:
        with patch.object(diagram_yolo_onnx, "_load_runtime", return_value=False):
            self.assertFalse(diagram_yolo_onnx.is_diagram_yolo_available())
            blank = np.full((300, 300, 3), 255, dtype=np.uint8)
            self.assertEqual(diagram_yolo_onnx.detect_diagram_elements(blank), [])
            self.assertEqual(diagram_yolo_onnx.detect_protected_icon_boxes(blank), [])

    def test_real_yolo11n_detects_diagram_elements_on_synthetic_architecture(self) -> None:
        if not diagram_yolo_onnx.is_diagram_yolo_available():
            self.skipTest("Modelo ONNX opcional assets/models/diagram_yolo não instalado.")

        import cv2

        # Desenha um mini diagrama simples com caixa + cilindro DB + seta
        img = np.full((640, 640, 3), 255, dtype=np.uint8)
        cv2.rectangle(img, (80, 80), (260, 170), (60, 140, 185), 2)
        cv2.putText(img, "Web server", (110, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
        cv2.arrowedLine(img, (265, 125), (390, 125), (50, 95, 155), 2)
        cv2.rectangle(img, (400, 90), (450, 155), (45, 115, 195), -1)
        cv2.ellipse(img, (425, 90), (25, 8), 0, 0, 360, (45, 115, 195), -1)
        cv2.ellipse(img, (425, 90), (25, 8), 0, 0, 360, (30, 30, 30), 2)

        dets = diagram_yolo_onnx.detect_diagram_elements(img, conf_thresh=0.25)
        self.assertTrue(len(dets) > 0, "YOLO11n deveria detectar elementos no diagrama.")
        classes_found = {d["class"] for d in dets}
        self.assertTrue(
            bool(classes_found & {"diagram_box", "icon_or_symbol", "arrow_or_connector", "text_label"}),
            f"Classes inesperadas: {classes_found}",
        )

    def test_trim_regions_against_yolo_icons_shifts_left_edge_past_icon(self) -> None:
        from src.image_region_merger import trim_regions_against_yolo_icons

        img = np.full((300, 400, 3), 255, dtype=np.uint8)
        regions = [
            {
                "region_id": "r01",
                "bbox": [97, 190, 210, 212],
                "line_count": 1,
                "rotation": 0,
                "align": "left",
                "source_text": "query news",
            }
        ]
        icons = [[99, 191, 113, 210]]
        trimmed = trim_regions_against_yolo_icons(regions, img, yolo_icon_boxes=icons)
        self.assertEqual(trimmed, 1)
        self.assertEqual(regions[0]["bbox"][0], 116)

    def test_merge_closed_box_preserves_multicolor_and_small_bullet_callout(self) -> None:
        import cv2
        from src.image_region_merger import merge_ocr_regions_inside_closed_boxes

        img = np.full((300, 300, 3), 245, dtype=np.uint8)
        # Desenha caixa fechada com 2 bullets 10x10px à esquerda
        cv2.rectangle(img, (20, 20), (260, 220), (120, 100, 180), 2)
        cv2.circle(img, (40, 80), 5, (53, 29, 117), -1)
        cv2.circle(img, (40, 130), 5, (180, 120, 180), -1)
        regions = [
            {"region_id": "r01", "bbox": [55, 35, 190, 52], "line_count": 1, "rotation": 0, "align": "left", "bg_color": "#f5f5f5", "fg_color": "#351d75", "source_text": "TWO WAYS OUT"},
            {"region_id": "r02", "bbox": [55, 72, 200, 88], "line_count": 1, "rotation": 0, "align": "left", "bg_color": "#f5f5f5", "fg_color": "#1e293b", "source_text": "goal satisfaction"},
            {"region_id": "r03", "bbox": [55, 122, 210, 138], "line_count": 1, "rotation": 0, "align": "left", "bg_color": "#f5f5f5", "fg_color": "#778699", "source_text": "budget exhaustion"},
        ]
        out = merge_ocr_regions_inside_closed_boxes(img, regions)
        self.assertEqual(len(out), 3)


if __name__ == "__main__":
    unittest.main()
