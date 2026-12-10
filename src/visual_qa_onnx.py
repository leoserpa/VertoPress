"""
"Olho Mecânico" de QA Visual em ONNX INT8 CPU (`MobileNetV3-Small`, ~1,7 MB).

Compara cada página original (`EN`) com a página compilada (`PT-BR`) usando 3 canais
estruturais `[R=EN_gray, G=PT_gray, B=|EN - PT|]` em `320x416` px e prevê 6 tipos
de defeitos tipográficos/visuais em ~15-25 ms/página no Core i3 (zero PyTorch/GPU),
com fallback gracioso caso `assets/models/visual_qa/model_quantized.onnx` não exista.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import pymupdf

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
VISUAL_QA_DIR = _PROJECT_ROOT / "assets" / "models" / "visual_qa"
VISUAL_QA_ONNX = VISUAL_QA_DIR / "model_quantized.onnx"
VISUAL_QA_META = VISUAL_QA_DIR / "model_meta.json"

DEFAULT_INPUT_W = 320
DEFAULT_INPUT_H = 416
DEFAULT_VISUAL_THRESHOLD = 0.50
DEFAULT_DEFECT_NAMES = (
    "clipped_or_missing",
    "misaligned_or_shifted",
    "overlap_or_merged",
    "weight_or_font_mismatch",
    "margin_overflow",
    "artifact_or_underline",
)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

_LOCK = threading.Lock()
_SESSION: Any = None
_INPUT_NAME: str = "image"
_META: Dict[str, Any] = {}
_LOAD_ATTEMPTED: bool = False


def _load_runtime() -> bool:
    """Carrega a sessão ONNX INT8 do QA Visual uma única vez (thread-safe)."""
    global _SESSION, _INPUT_NAME, _META, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _SESSION is not None

    with _LOCK:
        if _LOAD_ATTEMPTED:
            return _SESSION is not None
        try:
            if not VISUAL_QA_ONNX.exists():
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
                    str(VISUAL_QA_ONNX),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                inp_name = sess.get_inputs()[0].name
                meta: Dict[str, Any] = {}
                if VISUAL_QA_META.exists():
                    try:
                        meta = json.loads(VISUAL_QA_META.read_text(encoding="utf-8"))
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


def is_visual_qa_available() -> bool:
    """Retorna True se o modelo ONNX INT8 de QA Visual estiver disponível."""
    return _load_runtime()


def get_visual_qa_defect_names() -> List[str]:
    _load_runtime()
    names = _META.get("defect_names")
    if isinstance(names, list) and names:
        return [str(n) for n in names]
    return list(DEFAULT_DEFECT_NAMES)


def get_visual_qa_threshold() -> float:
    _load_runtime()
    try:
        val = float(_META.get("suggested_threshold", DEFAULT_VISUAL_THRESHOLD))
        if 0.15 <= val <= 0.90:
            return val
    except (TypeError, ValueError):
        pass
    return DEFAULT_VISUAL_THRESHOLD


def _render_page_gray(page: pymupdf.Page, width: int = DEFAULT_INPUT_W, height: int = DEFAULT_INPUT_H) -> np.ndarray:
    rect = page.rect
    mat = pymupdf.Matrix(width / max(rect.width, 1.0), height / max(rect.height, 1.0))
    pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    if arr.shape != (height, width):
        arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)
    return arr


def _build_3ch_tensor(en_gray: np.ndarray, pt_gray: np.ndarray) -> np.ndarray:
    """
    Empilha `[R=EN_smooth, G=PT_smooth, B=|EN_smooth - PT_smooth|]` normalizado (3, H, W).
    O filtro horizontal (11x1) torna o modelo invariante à troca natural de palavras EN -> PT-BR.
    """
    if en_gray.shape != (DEFAULT_INPUT_H, DEFAULT_INPUT_W):
        en_gray = cv2.resize(en_gray, (DEFAULT_INPUT_W, DEFAULT_INPUT_H), interpolation=cv2.INTER_AREA)
    if pt_gray.shape != (DEFAULT_INPUT_H, DEFAULT_INPUT_W):
        pt_gray = cv2.resize(pt_gray, (DEFAULT_INPUT_W, DEFAULT_INPUT_H), interpolation=cv2.INTER_AREA)
    en_s = cv2.blur(en_gray, (11, 1))
    pt_s = cv2.blur(pt_gray, (11, 1))
    diff = cv2.absdiff(en_s, pt_s)
    rgb = np.stack([en_s, pt_s, diff], axis=0).astype(np.float32) / 255.0
    return (rgb - _IMAGENET_MEAN) / _IMAGENET_STD


def score_page_pair_arrays(
    en_gray: np.ndarray,
    pt_gray: np.ndarray,
    threshold: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Avalia um par de imagens grayscale `(EN, PT-BR)` e retorna probabilidades por defeito."""
    if not _load_runtime():
        return None
    eff_thr = float(threshold) if threshold is not None else get_visual_qa_threshold()
    defect_names = get_visual_qa_defect_names()

    x = _build_3ch_tensor(en_gray, pt_gray)[None, ...]
    logits = _SESSION.run(None, {_INPUT_NAME: x})[0][0].astype(np.float64)
    logits = np.clip(logits, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-logits))

    defects = {name: round(float(p), 4) for name, p in zip(defect_names, probs)}
    top_idx = int(np.argmax(probs))
    max_score = round(float(probs[top_idx]), 4)
    struct_pairs = [(name, float(p)) for name, p in zip(defect_names, probs) if name != "weight_or_font_mismatch"]
    if struct_pairs:
        s_name, s_score = max(struct_pairs, key=lambda kv: kv[1])
    else:
        s_name, s_score = defect_names[top_idx], float(probs[top_idx])
    return {
        "max_score": max_score,
        "top_defect": defect_names[top_idx],
        "structural_max_score": round(float(s_score), 4),
        "structural_top_defect": s_name,
        "is_flagged": max_score >= eff_thr,
        "threshold": round(eff_thr, 3),
        "defects": defects,
    }


def audit_pdf_visual_anomalies(
    source_pdf: Path,
    translated_pdf: Path,
    pages: Optional[Sequence[int]] = None,
    top_k: int = 15,
    threshold: Optional[float] = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """
    Varre o PDF traduzido lado a lado com o PDF original usando o MobileNetV3-Small
    ONNX INT8 e retorna as páginas visualmente mais suspeitas com o tipo de defeito.
    """
    if not _load_runtime() or not source_pdf.exists() or not translated_pdf.exists():
        return {
            "available": False,
            "pages_scanned": 0,
            "flagged_count": 0,
            "top_suspect_pages": [],
        }

    t0 = time.perf_counter()
    eff_thr = float(threshold) if threshold is not None else get_visual_qa_threshold()
    defect_names = get_visual_qa_defect_names()

    results: List[Dict[str, Any]] = []
    with pymupdf.open(source_pdf) as src_doc, pymupdf.open(translated_pdf) as dst_doc:
        n_pages = min(len(src_doc), len(dst_doc))
        if pages is not None:
            target_indices = [p - 1 for p in pages if 1 <= p <= n_pages]
        else:
            target_indices = list(range(n_pages))

        for start in range(0, len(target_indices), max(1, batch_size)):
            chunk_idx = target_indices[start : start + batch_size]
            batch_tensors = [
                _build_3ch_tensor(_render_page_gray(src_doc[i]), _render_page_gray(dst_doc[i]))
                for i in chunk_idx
            ]
            x = np.stack(batch_tensors, axis=0).astype(np.float32)
            logits = _SESSION.run(None, {_INPUT_NAME: x})[0].astype(np.float64)
            logits = np.clip(logits, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))

            for pi, row_p in zip(chunk_idx, probs):
                top_idx = int(np.argmax(row_p))
                max_sc = float(row_p[top_idx])
                struct_pairs = [
                    (name, float(p))
                    for name, p in zip(defect_names, row_p)
                    if name != "weight_or_font_mismatch"
                ]
                if struct_pairs:
                    s_name, s_sc = max(struct_pairs, key=lambda kv: kv[1])
                else:
                    s_name, s_sc = defect_names[top_idx], max_sc
                active = {
                    name: round(float(p), 4)
                    for name, p in zip(defect_names, row_p)
                    if float(p) >= 0.30
                }
                results.append(
                    {
                        "page": pi + 1,
                        "max_score": round(max_sc, 4),
                        "top_defect": defect_names[top_idx],
                        "structural_max_score": round(s_sc, 4),
                        "structural_top_defect": s_name,
                        "is_flagged": s_sc >= eff_thr,
                        "active_defects": active,
                    }
                )

    elapsed_s = round(time.perf_counter() - t0, 2)
    # Limiar adaptativo sobre os defeitos estruturais (exclui weight_or_font_mismatch, que
    # dispara globalmente em editoras como Packt/O'Reilly pela troca de família tipográfica).
    if len(results) >= 10:
        all_scores = np.array([r["structural_max_score"] for r in results], dtype=np.float64)
        book_median = float(np.median(all_scores))
        book_iqr = float(np.percentile(all_scores, 75) - np.percentile(all_scores, 25))
        adaptive_thr = max(eff_thr, min(0.95, book_median + max(0.06, 1.25 * book_iqr)))
    else:
        adaptive_thr = eff_thr

    for r in results:
        r["is_flagged"] = bool(r["structural_max_score"] >= adaptive_thr)

    flagged = [r for r in results if r["is_flagged"]]
    results.sort(key=lambda r: (r["structural_max_score"], r["max_score"]), reverse=True)
    return {
        "available": True,
        "pages_scanned": len(results),
        "elapsed_s": elapsed_s,
        "threshold": round(eff_thr, 3),
        "adaptive_threshold": round(adaptive_thr, 3),
        "flagged_count": len(flagged),
        "top_suspect_pages": results[: max(1, top_k)],
    }
