"""
Detector de Elementos de Diagrama (`YOLO11n` ONNX INT8 CPU, ~2,9 MB).

Detecta 4 classes estruturais em diagramas de arquitetura/fluxogramas:
  0: `icon_or_symbol`     (laptop, celular, cilindro DB, nuvem, servidor, círculos ①②)
  1: `arrow_or_connector` (setas retas, tracejadas e diagonais)
  2: `diagram_box`        (caixas de serviços/componentes)
  3: `text_label`         (rótulos de texto)

Roda 100% em CPU (`onnxruntime`, zero PyTorch/GPU, ~30–60 ms/imagem no Core i3)
com fallback gracioso caso `assets/models/diagram_yolo/model_quantized.onnx` não exista.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAGRAM_YOLO_DIR = _PROJECT_ROOT / "assets" / "models" / "diagram_yolo"
DIAGRAM_YOLO_ONNX = DIAGRAM_YOLO_DIR / "model_quantized.onnx"
DIAGRAM_YOLO_META = DIAGRAM_YOLO_DIR / "model_meta.json"

DEFAULT_IMGSZ = 640
DEFAULT_CLASSES = ("icon_or_symbol", "arrow_or_connector", "diagram_box", "text_label")

_LOCK = threading.Lock()
_SESSION: Any = None
_INPUT_NAME: str = "images"
_META: Dict[str, Any] = {}
_LOAD_ATTEMPTED: bool = False


def _load_runtime() -> bool:
    """Carrega a sessão ONNX INT8 do YOLO11n de diagramas uma única vez (thread-safe)."""
    global _SESSION, _INPUT_NAME, _META, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _SESSION is not None

    with _LOCK:
        if _LOAD_ATTEMPTED:
            return _SESSION is not None
        try:
            if not DIAGRAM_YOLO_ONNX.exists():
                return False
            try:
                import onnxruntime as ort
            except Exception:
                return False

            try:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                sess = ort.InferenceSession(
                    str(DIAGRAM_YOLO_ONNX),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                inp_name = sess.get_inputs()[0].name
                meta: Dict[str, Any] = {}
                if DIAGRAM_YOLO_META.exists():
                    try:
                        meta = json.loads(DIAGRAM_YOLO_META.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}

                _SESSION = sess
                _INPUT_NAME = inp_name
                _META = meta
                return True
            except Exception:
                _SESSION = None
                return False
        finally:
            _LOAD_ATTEMPTED = True


def is_diagram_yolo_available() -> bool:
    """Retorna True se o YOLO11n ONNX INT8 de diagramas estiver pronto na CPU."""
    return _load_runtime()


def _letterbox(img_rgb: np.ndarray, size: int = DEFAULT_IMGSZ) -> Tuple[np.ndarray, float, int, int]:
    h, w = img_rgb.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thresh]
    return keep


def detect_diagram_elements(
    img_rgb: np.ndarray,
    conf_thresh: float = 0.30,
    iou_thresh: float = 0.45,
) -> List[Dict[str, Any]]:
    """
    Detecta ícones, setas, caixas e rótulos de texto em `img_rgb`.
    Retorna `[]` silenciosamente se o modelo não estiver instalado.
    """
    if img_rgb is None or img_rgb.size == 0 or not _load_runtime():
        return []

    imgsz = int(_META.get("imgsz", DEFAULT_IMGSZ))
    classes = list(_META.get("classes") or DEFAULT_CLASSES)
    h_orig, w_orig = img_rgb.shape[:2]

    lb, scale, pad_x, pad_y = _letterbox(img_rgb, size=imgsz)
    inp = (lb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

    raw = _SESSION.run(None, {_INPUT_NAME: inp})[0]
    # YOLO11 ONNX output shape: (1, 4 + num_classes, N) -> transpõe para (N, 4 + num_classes)
    pred = raw[0]
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T

    cls_scores = pred[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(cls_scores)), cls_ids]

    keep_mask = confs >= conf_thresh
    if not np.any(keep_mask):
        return []

    pred = pred[keep_mask]
    cls_ids = cls_ids[keep_mask]
    confs = confs[keep_mask]

    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1 = (cx - bw / 2.0 - pad_x) / max(scale, 1e-6)
    y1 = (cy - bh / 2.0 - pad_y) / max(scale, 1e-6)
    x2 = (cx + bw / 2.0 - pad_x) / max(scale, 1e-6)
    y2 = (cy + bh / 2.0 - pad_y) / max(scale, 1e-6)

    x1 = np.clip(x1, 0, w_orig)
    y1 = np.clip(y1, 0, h_orig)
    x2 = np.clip(x2, 0, w_orig)
    y2 = np.clip(y2, 0, h_orig)
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    detections: List[Dict[str, Any]] = []
    for c_id in np.unique(cls_ids):
        m = cls_ids == c_id
        c_boxes = boxes[m]
        c_scores = confs[m]
        for k in _nms(c_boxes, c_scores, iou_thresh=iou_thresh):
            bx = c_boxes[k]
            if (bx[2] - bx[0]) < 6 or (bx[3] - bx[1]) < 6:
                continue
            cname = classes[int(c_id)] if int(c_id) < len(classes) else str(int(c_id))
            detections.append(
                {
                    "class": cname,
                    "conf": round(float(c_scores[k]), 4),
                    "bbox": [int(round(bx[0])), int(round(bx[1])), int(round(bx[2])), int(round(bx[3]))],
                }
            )

    detections.sort(key=lambda d: -d["conf"])
    return detections


def detect_protected_icon_boxes(
    img_rgb: np.ndarray,
    conf_thresh: float = 0.32,
) -> List[List[int]]:
    """Retorna os bboxes `[x1, y1, x2, y2]` de todos os ícones/símbolos detectados no diagrama."""
    return [
        d["bbox"]
        for d in detect_diagram_elements(img_rgb, conf_thresh=conf_thresh)
        if d["class"] == "icon_or_symbol"
    ]
