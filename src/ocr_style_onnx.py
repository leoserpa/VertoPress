"""
Classificador Tiny CNN de Estilo de Palavras em Gráficos/Diagramas (ONNX INT8, ~170 KB).

Classifica recortes de palavras extraídos por OCR em `[is_bold, is_italic]`
em `< 0,5 ms/palavra` na CPU do Core i3 (zero PyTorch/GPU), substituindo
heurísticas frágeis por espessura de traço em `src/image_ocr_rapid.py`, com
fallback gracioso caso `assets/models/ocr_style/model_quantized.onnx` não exista.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
OCR_STYLE_DIR = _PROJECT_ROOT / "assets" / "models" / "ocr_style"
OCR_STYLE_ONNX = OCR_STYLE_DIR / "model_quantized.onnx"
OCR_STYLE_META = OCR_STYLE_DIR / "model_meta.json"

IMG_H, IMG_W = 32, 96
DEFAULT_BOLD_THRESHOLD = 0.55
DEFAULT_ITALIC_THRESHOLD = 0.55

_LOCK = threading.Lock()
_SESSION: Any = None
_INPUT_NAME: str = "crop"
_META: Dict[str, Any] = {}
_LOAD_ATTEMPTED: bool = False


def _load_runtime() -> bool:
    """Carrega a sessão ONNX INT8 da TinyStyleCNN uma única vez (thread-safe)."""
    global _SESSION, _INPUT_NAME, _META, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _SESSION is not None

    with _LOCK:
        if _LOAD_ATTEMPTED:
            return _SESSION is not None
        try:
            if not OCR_STYLE_ONNX.exists():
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
                    str(OCR_STYLE_ONNX),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                inp_name = sess.get_inputs()[0].name
                meta: Dict[str, Any] = {}
                if OCR_STYLE_META.exists():
                    try:
                        meta = json.loads(OCR_STYLE_META.read_text(encoding="utf-8"))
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


def is_ocr_style_available() -> bool:
    """Retorna True se o modelo TinyStyleCNN ONNX INT8 estiver pronto na CPU."""
    return _load_runtime()


def _preprocess_word_crop(crop: np.ndarray) -> np.ndarray:
    """Normaliza recorte RGB/BGR/Gray para `(1, 32, 96)` float32 (texto escuro em fundo claro)."""
    if crop is None or crop.size == 0:
        return np.ones((1, IMG_H, IMG_W), dtype=np.float32)
    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    else:
        gray = crop

    arr = gray.astype(np.float32)
    if float(arr.mean()) < 127.5:
        arr = 255.0 - arr
    gray_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    ch, cw = gray_u8.shape[:2]
    scale = min((IMG_W - 4) / max(cw, 1), (IMG_H - 4) / max(ch, 1))
    nw = max(4, min(IMG_W, int(round(cw * scale))))
    nh = max(4, min(IMG_H, int(round(ch * scale))))
    resized = cv2.resize(gray_u8, (nw, nh), interpolation=cv2.INTER_LINEAR)

    bg = int(np.percentile(resized, 95))
    canvas = np.full((IMG_H, IMG_W), bg, dtype=np.uint8)
    ox = (IMG_W - nw) // 2
    oy = (IMG_H - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return (canvas.astype(np.float32) / 255.0)[None, :, :]


def predict_word_styles(
    crops: Sequence[np.ndarray],
    bold_threshold: Optional[float] = None,
    italic_threshold: Optional[float] = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Prediz `bold` e `italic` para uma lista de recortes de palavras em gráficos/diagramas.
    Retorna `None` se o modelo ONNX não estiver instalado.
    """
    if not crops:
        return []
    if not _load_runtime():
        return None

    b_thr = float(bold_threshold) if bold_threshold is not None else float(_META.get("bold_threshold", DEFAULT_BOLD_THRESHOLD))
    i_thr = float(italic_threshold) if italic_threshold is not None else float(_META.get("italic_threshold", DEFAULT_ITALIC_THRESHOLD))

    batch = np.stack([_preprocess_word_crop(c) for c in crops], axis=0).astype(np.float32)
    logits = _SESSION.run(None, {_INPUT_NAME: batch})[0].astype(np.float64)
    logits = np.clip(logits, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-logits))

    out: List[Dict[str, Any]] = []
    for row in probs:
        pb = float(row[0])
        pi = float(row[1])
        out.append(
            {
                "bold": pb >= b_thr,
                "italic": pi >= i_thr,
                "p_bold": round(pb, 4),
                "p_italic": round(pi, 4),
            }
        )
    return out
