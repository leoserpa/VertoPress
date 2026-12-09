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


if __name__ == "__main__":
    unittest.main()
