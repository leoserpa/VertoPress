"""
Detector Visual de Layout de PDF em ONNX CPU (`DocLayout-YOLO DocStructBench`).

Roda 100% em CPU comum via `onnxruntime` (sem PyTorch nem GPU) com acionamento inteligente
(*Smart Trigger*): só executa inferência nas páginas que apresentam sinais de fórmulas,
tabelas ou figuras, preservando velocidade em livros de 500+ páginas e com fallback automático
caso o arquivo `.onnx` não esteja baixado.
"""
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import pymupdf

from .config import BASE_DIR

DOCLAYOUT_MODEL_PATH = BASE_DIR / "assets" / "models" / "doclayout_yolo_docstructbench_imgsz1024.onnx"
DOCLAYOUT_MODEL_URL = (
    "https://huggingface.co/wybxc/DocLayout-YOLO-DocStructBench-onnx/resolve/main/"
    "doclayout_yolo_docstructbench_imgsz1024.onnx"
)

DOCLAYOUT_CLASSES: Dict[int, str] = {
    0: "title",
    1: "plain text",
    2: "abandon",
    3: "figure",
    4: "figure_caption",
    5: "table",
    6: "table_caption",
    7: "table_footnote",
    8: "isolate_formula",
    9: "formula_caption",
}

_EQ_NUM_WORD_RE = re.compile(r"^\(\d+(?:\.\d+)+\)$")
_MATH_SIGN_RE = re.compile(r"[=≤≥≈≠∑∏∫∂∇√∞∈∉⊂⊃∪∩∀∃αβγδεζηθικλμνξπρστυφχψωΔΣΩ±×÷]")

_ONNX_SESSION_CACHE: Dict[str, Any] = {"session": None, "path": None}


def ensure_doclayout_model(download: bool = False) -> Optional[Path]:
    """
    Retorna o caminho do modelo ONNX `DocLayout-YOLO` se já estiver em `assets/models/`.
    Se `download=True` e o arquivo não existir, baixa automaticamente do HuggingFace.
    """
    if DOCLAYOUT_MODEL_PATH.exists() and DOCLAYOUT_MODEL_PATH.stat().st_size > 1_000_000:
        return DOCLAYOUT_MODEL_PATH
    if not download:
        return None
    DOCLAYOUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = DOCLAYOUT_MODEL_PATH.with_suffix(".onnx.tmp")
    try:
        req = urllib.request.Request(
            DOCLAYOUT_MODEL_URL,
            headers={"User-Agent": "Traduz_Livro/2.6"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
        tmp_path.replace(DOCLAYOUT_MODEL_PATH)
        return DOCLAYOUT_MODEL_PATH
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return None


def page_needs_vision_layout(page: pymupdf.Page) -> bool:
    """
    Smart Trigger ultra-rápido (<1ms): retorna `True` apenas quando a página possui sinais
    de equações matemáticas, tabelas ou figuras/diagramas (evitando gastar CPU em texto corrido puro).
    """
    try:
        words = page.get_text("words")
    except Exception:
        return False

    pw = float(page.rect.width)
    math_hits = 0
    for w in words:
        wt = str(w[4] or "").strip()
        if not wt:
            continue
        if float(w[0]) > pw * 0.70 and _EQ_NUM_WORD_RE.match(wt):
            return True
        if _MATH_SIGN_RE.search(wt) or any((ord(c) < 32 and c not in "\n\r\t") or (0xF8E0 <= ord(c) <= 0xF8FF) for c in wt):
            math_hits += 1
            if math_hits >= 2:
                return True

    # Verifica presença de linhas horizontais de tabela/fração ou imagens raster parciais
    try:
        hlines = 0
        for d in page.get_drawings():
            r = d.get("rect")
            if r and (r[3] - r[1]) <= 2.5 and 18.0 <= (r[2] - r[0]) <= pw * 0.90:
                hlines += 1
                if hlines >= 3:
                    return True
    except Exception:
        pass

    try:
        if page.get_images(full=True):
            return True
    except Exception:
        pass

    return False


def _get_onnx_session(model_path: Path) -> Optional[Any]:
    if _ONNX_SESSION_CACHE["session"] is not None and _ONNX_SESSION_CACHE["path"] == str(model_path):
        return _ONNX_SESSION_CACHE["session"]
    try:
        import onnxruntime as ort
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        _ONNX_SESSION_CACHE["session"] = session
        _ONNX_SESSION_CACHE["path"] = str(model_path)
        return session
    except Exception:
        return None


def _letterbox(img: np.ndarray, new_size: int = 1024) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    h, w = img.shape[:2]
    scale = min(new_size / float(w), new_size / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
    dw = (new_size - nw) / 2.0
    dh = (new_size - nh) / 2.0
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, scale, (left, top)


def _nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> List[int]:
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


def detect_page_layout_zones(
    page: pymupdf.Page,
    conf_threshold: float = 0.30,
    imgsz: int = 1024,
    model_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Executa `DocLayout-YOLO` em ONNX CPU na página e retorna zonas de layout em coordenadas PDF:
    `[{"label": "isolate_formula", "score": 0.91, "bbox": [x0, y0, x1, y1]}, ...]`.
    Retorna `[]` silenciosamente se o modelo ONNX não estiver presente.
    """
    mpath = model_path or ensure_doclayout_model(download=False)
    if mpath is None or not mpath.exists():
        return []
    session = _get_onnx_session(mpath)
    if session is None:
        return []

    dpi = 144
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)

    lb_img, scale, (pad_x, pad_y) = _letterbox(img_rgb, new_size=imgsz)
    inp = lb_img.transpose(2, 0, 1).astype(np.float32) / 255.0
    inp = np.expand_dims(inp, axis=0)

    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: inp})
    if not outputs:
        return []
    raw = np.asarray(outputs[0])
    if raw.ndim == 3:
        raw = raw[0]

    pdf_scale_x = float(page.rect.width) / float(pix.width)
    pdf_scale_y = float(page.rect.height) / float(pix.height)
    zones: List[Dict[str, Any]] = []

    # Caso A: saída já pós-processada com NMS [N, 6] -> [x1, y1, x2, y2, score, cls_id]
    if raw.ndim == 2 and raw.shape[1] == 6:
        for row in raw:
            score = float(row[4])
            if score < conf_threshold:
                continue
            cls_id = int(round(float(row[5])))
            x1 = max(0.0, (float(row[0]) - pad_x) / scale) * pdf_scale_x
            y1 = max(0.0, (float(row[1]) - pad_y) / scale) * pdf_scale_y
            x2 = min(float(pix.width), (float(row[2]) - pad_x) / scale) * pdf_scale_x
            y2 = min(float(pix.height), (float(row[3]) - pad_y) / scale) * pdf_scale_y
            if x2 > x1 + 2.0 and y2 > y1 + 2.0:
                zones.append({
                    "label": DOCLAYOUT_CLASSES.get(cls_id, f"class_{cls_id}"),
                    "score": round(score, 3),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                })
        return zones

    # Caso B: saída bruta YOLOv8/v10 [4 + C, N] ou [N, 4 + C]
    if raw.ndim == 2:
        if raw.shape[0] < raw.shape[1] and raw.shape[0] <= 32:
            raw = raw.T
        if raw.shape[1] >= 5:
            cx, cy, bw, bh = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
            cls_scores = raw[:, 4:]
            cls_ids = np.argmax(cls_scores, axis=1)
            scores = cls_scores[np.arange(len(raw)), cls_ids]
            mask = scores >= conf_threshold
            if np.any(mask):
                x1 = cx[mask] - bw[mask] / 2.0
                y1 = cy[mask] - bh[mask] / 2.0
                x2 = cx[mask] + bw[mask] / 2.0
                y2 = cy[mask] + bh[mask] / 2.0
                boxes = np.stack([x1, y1, x2, y2], axis=1)
                f_scores = scores[mask]
                f_cls = cls_ids[mask]
                for idx in _nms_numpy(boxes, f_scores, iou_thresh=0.45):
                    bx1 = max(0.0, (float(boxes[idx, 0]) - pad_x) / scale) * pdf_scale_x
                    by1 = max(0.0, (float(boxes[idx, 1]) - pad_y) / scale) * pdf_scale_y
                    bx2 = min(float(pix.width), (float(boxes[idx, 2]) - pad_x) / scale) * pdf_scale_x
                    by2 = min(float(pix.height), (float(boxes[idx, 3]) - pad_y) / scale) * pdf_scale_y
                    if bx2 > bx1 + 2.0 and by2 > by1 + 2.0:
                        zones.append({
                            "label": DOCLAYOUT_CLASSES.get(int(f_cls[idx]), f"class_{int(f_cls[idx])}"),
                            "score": round(float(f_scores[idx]), 3),
                            "bbox": [round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)],
                        })
    return zones


def is_rect_in_vision_formula(
    rect: pymupdf.Rect,
    vision_zones: List[Dict[str, Any]],
    min_score: float = 0.35,
) -> bool:
    """
    Retorna `True` se `rect` tiver >= 55% da sua área (ou seu centro) contido dentro de uma
    zona `"isolate_formula"` detectada pelo `DocLayout-YOLO`.
    """
    if not vision_zones or rect.is_empty:
        return False
    area = max(1.0, rect.get_area())
    cx = (rect.x0 + rect.x1) / 2.0
    cy = (rect.y0 + rect.y1) / 2.0
    for z in vision_zones:
        if z.get("label") != "isolate_formula" or float(z.get("score", 0.0)) < min_score:
            continue
        zr = pymupdf.Rect(z["bbox"])
        inter = rect & zr
        if not inter.is_empty and (inter.get_area() / area) >= 0.55:
            return True
        if zr.x0 <= cx <= zr.x1 and zr.y0 <= cy <= zr.y1 and rect.width <= zr.width * 1.15:
            return True
    return False


def score_page_layout_confidence(
    page_blocks: List[Dict[str, Any]],
    page_width: float = 612.0,
) -> Dict[str, Any]:
    """
    Calcula um índice determinístico e ultrarrápido (<0.5 ms) de confiança estrutural da extração
    nativa de uma página (`0.0` = página difícil/ambígua, `1.0` = página limpa de prosa padrão).
    Identifica automaticamente os ~5–10% de páginas complexas (sobreposições de bboxes, colunas
    irregulares ou alta densidade de rótulos dispersos) para revisão prioritária ou roteamento seletivo.
    """
    if not page_blocks:
        return {"confidence": 1.0, "needs_layout_vision": False, "reasons": []}

    bboxes: List[Tuple[float, float, float, float]] = []
    short_labels = 0
    for b in page_blocks:
        bb = b.get("bbox")
        if bb and len(bb) >= 4:
            bboxes.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
        plain = re.sub(r"<[^>]+>", "", str(b.get("source_text") or "")).strip()
        if 1 <= len(plain) <= 24:
            short_labels += 1

    overlap_pairs = 0
    n = len(bboxes)
    for i in range(n):
        ax0, ay0, ax1, ay1 = bboxes[i]
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = bboxes[j]
            ix = min(ax1, bx1) - max(ax0, bx0)
            iy = min(ay1, by1) - max(ay0, by0)
            if ix > 4.0 and iy > 4.0:
                overlap_pairs += 1

    pw = max(1.0, float(page_width))
    x_buckets = sorted({int((bb[0] / pw) * 10) for bb in bboxes if (bb[2] - bb[0]) < pw * 0.45})

    penalty = 0.0
    reasons: List[str] = []
    if overlap_pairs >= 2:
        penalty += min(0.45, 0.15 * overlap_pairs)
        reasons.append(f"bbox_overlaps:{overlap_pairs}")
    if short_labels >= 18:
        penalty += 0.30
        reasons.append(f"dense_short_labels:{short_labels}")
    if len(x_buckets) >= 4 and len(bboxes) >= 12:
        penalty += 0.25
        reasons.append(f"multi_column_x_buckets:{len(x_buckets)}")

    confidence = round(max(0.0, 1.0 - penalty), 3)
    return {
        "confidence": confidence,
        "needs_layout_vision": confidence < 0.75,
        "reasons": reasons,
    }
