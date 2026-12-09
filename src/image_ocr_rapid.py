"""Motor neural híbrido RapidOCR (ONNX CPU), detecção física de negrito e coloração inline de palavras em diagramas."""
import math
import re
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import pytesseract

from .image_structural_mask import (
    _crosses_structural_barrier,
    _has_internal_divider_line,
    _hex_to_rgb_arr,
    _rgb_to_hex,
    _sample_region_colors,
    _trim_graphic_bar_from_word_bbox,
)


_RAPIDOCR_ENGINE: Any = None
_RAPIDOCR_CHECKED: bool = False


def get_rapidocr_engine() -> Optional[Any]:
    """Carrega preguiçosamente o motor neural RapidOCR (ONNX CPU, ~15 MB). Retorna None se não instalado."""
    global _RAPIDOCR_ENGINE, _RAPIDOCR_CHECKED
    if not _RAPIDOCR_CHECKED:
        _RAPIDOCR_CHECKED = True
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            _RAPIDOCR_ENGINE = RapidOCR()
        except Exception:
            _RAPIDOCR_ENGINE = None
    return _RAPIDOCR_ENGINE


def compute_adaptive_ocr_scale(width: int, height: int) -> float:
    """
    Calcula fator de upscale adaptativo pré-OCR para figuras pequenas/miniaturas de slides:
    imagens com largura entre 120px e 999px (e altura >= 80px) são ampliadas até 1200px (máx. 2.0x)
    em memória antes do RapidOCR, melhorando drasticamente a leitura de fontes 5–6 pt sem custo
    em figuras já grandes (`>= 1000px`).
    """
    if width < 120 or width >= 1000 or height < 80:
        return 1.0
    return round(min(2.0, 1200.0 / float(width)), 3)


def _detect_lines_rapidocr(
    img_rgb: np.ndarray,
    structural_mask: Optional[np.ndarray],
) -> Optional[List[Dict[str, Any]]]:
    """
    Detector neural de linhas de texto em diagramas via RapidOCR (DBNet + SVTR em ONNX CPU)
    com upscale adaptativo pré-OCR em figuras pequenas e resgate de espaçamento via Tesseract
    `--psm 7` (2× LANCZOS) apenas nas linhas coladas.
    Retorna lista de `line_segments` compatível com o agrupador vertical, ou `None` se RapidOCR indisponível.
    """
    engine = get_rapidocr_engine()
    if engine is None:
        return None

    h_orig, w_orig, _ = img_rgb.shape
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ocr_scale = compute_adaptive_ocr_scale(w_orig, h_orig)
    if ocr_scale > 1.0:
        ocr_input = cv2.resize(
            img_bgr,
            (int(round(w_orig * ocr_scale)), int(round(h_orig * ocr_scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        ocr_input = img_bgr
    try:
        raw_res, _ = engine(ocr_input)
    except Exception:
        return None
    if not raw_res:
        return []

    _ICON_NOISE = {"x", "xx", "vx", "vy", "iv", "v", "o", "oo", "q", "|", "—", "-"}
    line_segments: List[Dict[str, Any]] = []
    for box, txt_raw, score in raw_res:
        txt = (txt_raw or "").strip()
        if not txt or float(score) < 0.58:
            continue
        if txt.lower() in _ICON_NOISE:
            continue
        if not re.search(r"[A-Za-z0-9]", txt):
            continue
        # Ignora tokens puramente numéricos / percentuais isolados (ex: '5%', '95%', '2', '3')
        if re.fullmatch(r"[\d\s.,%+\-=/()\[\]]+", txt):
            continue

        scaled_box = (
            [[float(pt[0]) / ocr_scale, float(pt[1]) / ocr_scale] for pt in box]
            if ocr_scale > 1.0
            else [[float(pt[0]), float(pt[1])] for pt in box]
        )
        xs = [int(round(pt[0])) for pt in scaled_box]
        ys = [int(round(pt[1])) for pt in scaled_box]
        x1, x2 = max(0, min(xs)), min(w_orig, max(xs))
        y1, y2 = max(0, min(ys)), min(h_orig, max(ys))
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 7 or bh > int(h_orig * 0.28):
            continue

        # Calcula o ângulo real da linha de base a partir do polígono 4-pontos do RapidOCR
        dx_top = float(scaled_box[1][0]) - float(scaled_box[0][0])
        dy_top = float(scaled_box[1][1]) - float(scaled_box[0][1])
        angle_deg = round(math.degrees(math.atan2(dy_top, dx_top)), 1)
        if angle_deg > 90.0:
            angle_deg -= 180.0
        elif angle_deg < -90.0:
            angle_deg += 180.0
        quad_pts = [[int(round(pt[0])), int(round(pt[1]))] for pt in scaled_box]

        # Apara eventuais barras gráficas sólidas nas extremidades da linha (apenas texto horizontal)
        if abs(angle_deg) <= 8.0:
            trimmed = _trim_graphic_bar_from_word_bbox(img_rgb, x1, y1, x2, y2, txt)
            if trimmed is None:
                continue
            x1, y1, x2, y2 = trimmed

        # Resgate híbrido de espaços: se RapidOCR colou palavras inglesas condensadas
        # (ex: 'Totalnumberofrelevantdocuments', 'Searchquery'), lê o recorte exato da linha com Tesseract --psm 7 (2x)
        if len(txt) >= 10 and (txt.count(" ") / float(len(txt))) < 0.06 and re.search(r"[A-Za-z]{6,}", txt):
            cx1, cy1 = max(0, x1 - 4), max(0, y1 - 3)
            cx2, cy2 = min(w_orig, x2 + 4), min(h_orig, y2 + 3)
            crop = img_rgb[cy1:cy2, cx1:cx2]
            if crop.size > 0:
                crop_pil = Image.fromarray(crop)
                crop_2x = crop_pil.resize((crop.shape[1] * 2, crop.shape[0] * 2), Image.Resampling.LANCZOS)
                try:
                    t_txt = pytesseract.image_to_string(crop_2x, lang="eng", config="--psm 7").strip()
                    t_txt = re.sub(r"\s+", " ", t_txt)
                    if txt.startswith("I") and re.match(r"^[|l]\s+[a-z]", t_txt):
                        t_txt = "I" + t_txt[1:]
                    if not txt.startswith((")", "|", "[")):
                        t_txt = re.sub(r"^[)|\[\]]+\s*", "", t_txt)
                    if not txt.endswith(("|", "}", "]")):
                        t_txt = re.sub(r"\s*[|}\]]+$", "", t_txt)
                    t_alnum = re.sub(r"[^A-Za-z0-9]", "", t_txt)
                    r_alnum = re.sub(r"[^A-Za-z0-9]", "", txt)
                    if (
                        t_txt
                        and t_txt.count(" ") > txt.count(" ")
                        and len(t_alnum) >= int(len(r_alnum) * 0.72)
                        and len(t_txt) <= int(len(txt) * 1.45)
                        and re.findall(r"\d+", t_txt) == re.findall(r"\d+", txt)
                    ):
                        txt = t_txt
                except Exception:
                    pass

        # Separa eventuais linhas do RapidOCR que cruzam uma divisória vertical fina entre células (ex: 'Input | Output')
        sub_boxes: List[Tuple[str, int, int, int, int]] = [(txt, x1, y1, x2, y2)]
        if structural_mask is not None and (x2 - x1) >= 32 and (y2 - y1) >= 8:
            inner_x1, inner_x2 = x1 + 6, x2 - 6
            if inner_x2 > inner_x1:
                col_cov = structural_mask[y1:y2, inner_x1:inner_x2].mean(axis=0)
                wall_cols = np.where(col_cov >= 0.72)[0]
                if wall_cols.size > 0:
                    # Agrupa colunas contíguas da divisória vertical em centros de corte
                    splits: List[Tuple[int, int]] = []
                    w_start = int(wall_cols[0])
                    w_prev = w_start
                    for wc in wall_cols[1:]:
                        if int(wc) == w_prev + 1:
                            w_prev = int(wc)
                        else:
                            splits.append((inner_x1 + w_start, inner_x1 + w_prev + 1))
                            w_start = w_prev = int(wc)
                    splits.append((inner_x1 + w_start, inner_x1 + w_prev + 1))
                    # Só divide se as fatias resultantes tiverem largura mínima de célula (>= 10px)
                    slices: List[Tuple[int, int]] = []
                    cur_x = x1
                    for sx1, sx2 in splits:
                        if sx1 - cur_x >= 10:
                            slices.append((cur_x, sx1))
                        cur_x = sx2
                    if x2 - cur_x >= 10:
                        slices.append((cur_x, x2))
                    if len(slices) >= 2:
                        split_res: List[Tuple[str, int, int, int, int]] = []
                        words_all = txt.split()
                        for s_idx, (sl_x1, sl_x2) in enumerate(slices):
                            sl_crop = img_rgb[max(0, y1 - 2):min(h_orig, y2 + 2), max(0, sl_x1):min(w_orig, sl_x2)]
                            sl_txt = ""
                            if sl_crop.size > 0:
                                try:
                                    sl_pil = Image.fromarray(sl_crop).resize(
                                        (max(2, sl_crop.shape[1] * 2), max(2, sl_crop.shape[0] * 2)),
                                        Image.Resampling.LANCZOS,
                                    )
                                    sl_txt = re.sub(
                                        r"\s+", " ", pytesseract.image_to_string(sl_pil, lang="eng", config="--psm 7").strip()
                                    )
                                except Exception:
                                    sl_txt = ""
                            if not sl_txt and len(words_all) == len(slices):
                                sl_txt = words_all[s_idx]
                            if sl_txt and re.search(r"[A-Za-z0-9]", sl_txt):
                                split_res.append((sl_txt, sl_x1, y1, sl_x2, y2))
                        if len(split_res) == len(slices) and len(split_res) >= 2:
                            sub_boxes = split_res

        for seg_txt, sx1, sy1, sx2, sy2 in sub_boxes:
            colors = _sample_region_colors(img_rgb, [sx1, sy1, sx2, sy2], structural_mask)
            line_segments.append({
                "text": seg_txt,
                "x1": sx1,
                "y1": sy1,
                "x2": sx2,
                "y2": sy2,
                "angle_deg": angle_deg,
                "quad": quad_pts if len(sub_boxes) == 1 else None,
                "fg_color": colors["fg_color"],
                "bg_color": colors["bg_color"],
            })

    # Passada complementar de OCR rotacionado (±45°) apenas quando o diagrama possui setas diagonais longas
    # (captura rótulos como 'get friends data' ao longo de setas inclinadas que o DBNet horizontal não lê)
    _append_diagonal_arrow_labels(img_rgb, line_segments, engine, structural_mask)

    return _merge_horizontal_rapidocr_segments(line_segments, img_rgb, structural_mask)


def _append_diagonal_arrow_labels(
    img_rgb: np.ndarray,
    existing_segments: List[Dict[str, Any]],
    engine: Any,
    structural_mask: Optional[np.ndarray],
) -> None:
    """Detecta rótulos inclinados (~±45°) ao longo de setas diagonais sem duplicar regiões existentes."""
    h_img, w_img = img_rgb.shape[:2]
    if h_img < 120 or w_img < 120 or h_img * w_img > 4_000_000:
        return
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=45, minLineLength=45, maxLineGap=8)
    if lines is None:
        return

    has_down_right = False
    has_up_right = False
    for ln in lines.reshape(-1, 4):
        dx = float(ln[2] - ln[0])
        dy = float(ln[3] - ln[1])
        if abs(dx) < 12.0 or abs(dy) < 12.0:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        if 25.0 <= ang <= 65.0 or -155.0 <= ang <= -115.0:
            has_down_right = True
        elif -65.0 <= ang <= -25.0 or 115.0 <= ang <= 155.0:
            has_up_right = True

    angles_to_try: List[float] = []
    if has_down_right:
        angles_to_try.append(45.0)
    if has_up_right:
        angles_to_try.append(-45.0)
    if not angles_to_try:
        return

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cx, cy = w_img / 2.0, h_img / 2.0

    for rot_ang in angles_to_try:
        # rot_ang > 0 (CCW em cv2): desinclina texto que desce para a direita (+45°)
        rot_mat = cv2.getRotationMatrix2D((cx, cy), rot_ang, 1.0)
        cos_a, sin_a = abs(rot_mat[0, 0]), abs(rot_mat[0, 1])
        nw = int(h_img * sin_a + w_img * cos_a)
        nh = int(h_img * cos_a + w_img * sin_a)
        rot_mat[0, 2] += (nw / 2.0) - cx
        rot_mat[1, 2] += (nh / 2.0) - cy
        rotated = cv2.warpAffine(
            img_bgr,
            rot_mat,
            (nw, nh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        try:
            res, _ = engine(rotated)
        except Exception:
            continue
        if not res:
            continue

        inv_mat = cv2.invertAffineTransform(rot_mat)
        for box, raw_txt, conf in res:
            txt = " ".join(str(raw_txt or "").split()).strip()
            if len(txt) < 5 or float(conf or 0.0) < 0.72:
                continue
            if not re.search(r"[A-Za-z]{3,}", txt):
                continue
            pts = np.array(box, dtype=np.float32)
            # Só aceita caixas que ficaram praticamente horizontais na imagem rotacionada
            bw_r = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            bh_r = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            if bw_r < bh_r * 1.6:
                continue
            # Mapeia os 4 cantos de volta para o espaço original
            ones = np.ones((4, 1), dtype=np.float32)
            orig_pts = (np.hstack([pts, ones]) @ inv_mat.T)
            ox1 = max(0, int(np.floor(np.min(orig_pts[:, 0]))))
            oy1 = max(0, int(np.floor(np.min(orig_pts[:, 1]))))
            ox2 = min(w_img, int(np.ceil(np.max(orig_pts[:, 0]))))
            oy2 = min(h_img, int(np.ceil(np.max(orig_pts[:, 1]))))
            if ox2 - ox1 < 12 or oy2 - oy1 < 12:
                continue
            ocx, ocy = (ox1 + ox2) / 2.0, (oy1 + oy2) / 2.0
            # Ignora se o centro já estiver coberto por qualquer segmento existente
            if any(
                (s["x1"] - 6) <= ocx <= (s["x2"] + 6) and (s["y1"] - 6) <= ocy <= (s["y2"] + 6)
                for s in existing_segments
            ):
                continue
            colors = _sample_region_colors(img_rgb, [ox1, oy1, ox2, oy2], structural_mask)
            existing_segments.append({
                "text": txt,
                "x1": ox1,
                "y1": oy1,
                "x2": ox2,
                "y2": oy2,
                "angle_deg": float(rot_ang),
                "quad": orig_pts.tolist(),
                "fg_color": colors["fg_color"],
                "bg_color": colors["bg_color"],
            })


def _merge_horizontal_rapidocr_segments(
    segments: List[Dict[str, Any]],
    img_rgb: np.ndarray,
    structural_mask: Optional[np.ndarray],
) -> List[Dict[str, Any]]:
    """
    Reúne palavras isoladas da mesma linha horizontal que o DBNet do RapidOCR fragmentou
    (ex.: manchetes/banners grandes como 'We' + 'run' + 'the' + 'infra.' com gap pequeno e mesma
    linha de base), respeitando barreiras estruturais, divisórias de tabela e mudança de cor.
    """
    if len(segments) < 2:
        return segments

    ordered = sorted(segments, key=lambda s: (s["x1"], s["y1"]))
    groups: List[List[Dict[str, Any]]] = []
    for seg in ordered:
        wy1, wy2 = seg["y1"], seg["y2"]
        wh = max(1, wy2 - wy1)
        wy_mid = (wy1 + wy2) / 2.0
        best_idx: Optional[int] = None
        best_gap = float("inf")
        for g_idx, grp in enumerate(groups):
            prev = grp[-1]
            # Nunca funde textos inclinados/diagonais (ex.: rótulos rotacionados de eixo X ou curvas de gráficos)
            seg_ang = float(seg.get("angle_deg", 0.0))
            prev_ang = float(prev.get("angle_deg", 0.0))
            if abs(seg_ang) > 10.0 or abs(prev_ang) > 10.0 or abs(seg_ang - prev_ang) > 8.0:
                continue
            py1, py2 = prev["y1"], prev["y2"]
            ph = max(1, py2 - py1)
            max_h = max(wh, ph)
            min_h = min(wh, ph)
            h_gap = seg["x1"] - prev["x2"]
            # Limite proporcional à altura do texto: generoso para palavras coladas em banners grandes,
            # conservador para células pequenas sem borda
            max_gap = max(max_h * 0.65, 16.0) if max_h >= 35 else max(max_h * 0.55, 12.0)
            if h_gap < -min(8, int(min_h * 0.25)) or h_gap > max_gap:
                continue
            if (min_h / float(max_h)) < 0.50:
                continue
            v_overlap = min(wy2, py2) - max(wy1, py1)
            if v_overlap < min_h * 0.55:
                continue
            py_mid = (py1 + py2) / 2.0
            same_baseline = abs(wy2 - py2) <= max_h * 0.22
            same_mid = abs(wy_mid - py_mid) <= max_h * 0.30
            if not (same_baseline or same_mid):
                continue
            # Não funde ícones/bolinhas de legenda lidos como 'O'/'0'/'■'/'●'/'○' entre rótulos de legenda
            # (ex.: 'TARGET  ●  CLOSED (BELOW TARGET)' onde a bolinha cinza vira a letra 'O')
            _seg_t = (seg.get("text") or "").strip()
            _prev_t = (prev.get("text") or "").strip()
            if (
                (_seg_t in ("O", "o", "0", "■", "●", "○") or _prev_t in ("O", "o", "0", "■", "●", "○"))
                and h_gap >= max(6.0, max_h * 0.30)
            ):
                continue
            fg_diff = float(np.linalg.norm(_hex_to_rgb_arr(prev["fg_color"]) - _hex_to_rgb_arr(seg["fg_color"])))
            bg_diff = float(np.linalg.norm(_hex_to_rgb_arr(prev["bg_color"]) - _hex_to_rgb_arr(seg["bg_color"])))
            if fg_diff > 45.0 or bg_diff > 38.0:
                continue
            if h_gap > 1:
                # Permite unir fragmentos curtos da mesma palavra partidos por uma seta vertical fina
                # (ex.: 'ree' + 'ds' -> 'reads' em diagramas de arquitetura)
                _is_split_word_frag = (
                    h_gap <= 6
                    and 1 <= len(_prev_t) <= 4
                    and 1 <= len(_seg_t) <= 4
                    and _prev_t.isalpha()
                    and _seg_t.isalpha()
                    and (_prev_t.islower() or _seg_t.islower())
                )
                if not _is_split_word_frag:
                    gx1, gx2 = prev["x2"] - 1, seg["x1"] + 1
                    gy1, gy2 = min(py1, wy1) + 2, max(py2, wy2) - 2
                    if structural_mask is not None and _crosses_structural_barrier(
                        structural_mask, gx1, gy1, gx2, gy2, direction="vertical"
                    ):
                        continue
                    if _has_internal_divider_line(img_rgb, structural_mask, gx1, gy1, gx2, gy2, axis="vertical"):
                        continue
            if h_gap < best_gap:
                best_gap = h_gap
                best_idx = g_idx
        if best_idx is not None:
            groups[best_idx].append(seg)
        else:
            groups.append([seg])

    merged_out: List[Dict[str, Any]] = []
    for grp in groups:
        if len(grp) == 1:
            merged_out.append(grp[0])
            continue
        x1 = min(s["x1"] for s in grp)
        y1 = min(s["y1"] for s in grp)
        x2 = max(s["x2"] for s in grp)
        y2 = max(s["y2"] for s in grp)
        txt = " ".join(s["text"].strip() for s in grp if s["text"].strip())
        colors = _sample_region_colors(img_rgb, [x1, y1, x2, y2], structural_mask)
        merged_out.append({
            "text": txt,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "fg_color": colors["fg_color"],
            "bg_color": colors["bg_color"],
        })
    return merged_out


def _detect_bold_stroke(
    img_rgb: np.ndarray,
    bbox: List[int],
    text: str,
    bg_hex: str,
    is_all_caps: bool,
    structural_mask: Optional[np.ndarray] = None,
) -> bool:
    """
    Detector físico de negrito por espessura real de haste via `cv2.distanceTransform` (3×),
    invariante a espaçamento entre palavras, calibrado por resolução (display alta resolução vs rótulos pequenos)
    e compensado para descendentes (`g, j, p, q, y`) e blocos multilinha.
    """
    h_img, w_img, _ = img_rgb.shape
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    if x2 - x1 < 6 or y2 - y1 < 7:
        return False

    roi = img_rgb[y1:y2, x1:x2]
    clean_txt = (text or "").strip()

    # 1. Prefere a TinyStyleCNN ONNX INT8 (~170 KB) em rótulos curtos de baixa/média resolução
    # (1-2 palavras, altura <= 56px — elimina falsos negritos em '1 KB', 'User B', etc., mantendo
    # distanceTransform físico exato para banners de alta resolução >= 60px).
    if "\n" not in clean_txt and len(clean_txt.split()) <= 2 and (y2 - y1) <= 56:
        try:
            from .ocr_style_onnx import is_ocr_style_available, predict_word_styles

            if is_ocr_style_available():
                styled = predict_word_styles([roi])
                if styled:
                    return bool(styled[0]["bold"])
        except Exception:
            pass

    if is_all_caps and len(clean_txt) >= 7 and not any(ch.isdigit() for ch in clean_txt):
        return True

    h_bg = (bg_hex or "#ffffff").lstrip("#")
    bg_vec = np.array([int(h_bg[0:2], 16), int(h_bg[2:4], 16), int(h_bg[4:6], 16)], dtype=np.float32) if len(h_bg) == 6 else np.array([255.0, 255.0, 255.0], dtype=np.float32)
    ink_mask = np.linalg.norm(roi.astype(np.float32) - bg_vec, axis=2) > 45.0
    if structural_mask is not None:
        sm_roi = structural_mask[y1:y2, x1:x2]
        if float(sm_roi.mean()) <= 0.55:
            ink_mask = ink_mask & (~sm_roi)

    ink_ratio = float(ink_mask.mean()) if ink_mask.size > 0 else 0.0
    if ink_ratio >= 0.36:
        return True
    if int(ink_mask.sum()) < 16:
        return False

    # Mede espessura real de haste via distanceTransform 3x com limiar nítido (>85).
    # Em texto de alta resolução (altura da linha >= 40px), sem inflação discreta de pixelização,
    # fontes Regular têm p75/h_eff ~0.050 e SemiBold/Bold/ExtraBold >= 0.068; em rótulos pequenos (<40px)
    # mantém-se o limiar 0.095 contra anti-aliasing.
    lines_clean = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    n_lines = max(1, len(lines_clean))
    if n_lines <= 3:
        sharp_ink = np.linalg.norm(roi.astype(np.float32) - bg_vec, axis=2) > 85.0
        if structural_mask is not None:
            sm_roi = structural_mask[y1:y2, x1:x2]
            if float(sm_roi.mean()) <= 0.55:
                sharp_ink = sharp_ink & (~sm_roi)
        ys, xs = np.where(sharp_ink)
        if ys.size >= 16:
            tight = sharp_ink[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1].astype(np.uint8)
            th, tw = tight.shape
            line_h = th / float(n_lines)
            if th >= 9 and tw >= 6 and (n_lines == 1 or line_h >= 24.0):
                scale_up = 1 if line_h >= 60.0 else 3
                up = tight if scale_up == 1 else cv2.resize(tight, (tw * scale_up, th * scale_up), interpolation=cv2.INTER_NEAREST)
                dt = cv2.distanceTransform(up, cv2.DIST_L2, 5)
                nz = dt[up > 0]
                if nz.size >= 16:
                    p75 = float(np.percentile(nz, 75))
                    has_desc = any(ch in (text or "") for ch in "gjpqy")
                    # Em blocos multilinha, o espaçamento entre linhas infla a altura total em ~1.22x por linha extra
                    effective_lines = n_lines + max(0, n_lines - 1) * 0.25
                    h_eff = (float(up.shape[0]) / effective_lines) * (0.76 if has_desc else 1.0)
                    bold_thresh = 0.068 if line_h >= 40.0 else 0.095
                    if h_eff > 0 and (p75 / h_eff) >= bold_thresh:
                        return True
    return False


def _detect_inline_word_colors(
    img_rgb: np.ndarray,
    bbox: List[int],
    text: str,
    dominant_fg_hex: str,
    bg_hex: str,
    structural_mask: Optional[np.ndarray] = None,
    detect_inline_bold: bool = False,
) -> str:
    """
    Detecta automaticamente palavras ou trechos com cor diferente dentro da mesma linha horizontal
    (ex: '1- Document #40' com 'Document #40' em azul, ou citações '[1][2][3]' coloridas ao final de uma frase)
    e envolve apenas esses segmentos em `<span style="color:#HEX">...</span>`, unindo palavras vizinhas da mesma cor.
    """
    if not text or "\n" in text or "<span" in text:
        return text
    words = text.split()
    if len(words) < 2:
        return text

    h_img, w_img, _ = img_rgb.shape
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 20 or bh < 8:
        return text

    def _hex_to_vec(hx: str, default: Tuple[float, float, float]) -> np.ndarray:
        s = (hx or "").lstrip("#")
        if len(s) != 6:
            return np.array(default, dtype=np.float32)
        return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32)

    bg_vec = _hex_to_vec(bg_hex, (255.0, 255.0, 255.0))
    dom_fg_vec = _hex_to_vec(dominant_fg_hex, (20.0, 20.0, 20.0))

    roi = img_rgb[y1:y2, x1:x2]
    diffs = np.linalg.norm(roi.astype(np.float32) - bg_vec, axis=2)
    ink_mask = diffs > 38.0
    if structural_mask is not None:
        sm_roi = structural_mask[y1:y2, x1:x2]
        if float(sm_roi.mean()) <= 0.55:
            ink_mask = ink_mask & (~sm_roi)

    col_has_ink = np.any(ink_mask, axis=0)
    ink_cols = np.where(col_has_ink)[0]
    if ink_cols.size < 10:
        return text

    # Tenta segmentar em grupos horizontais separados por vãos em branco (espaços entre palavras)
    ink_start, ink_end = int(ink_cols[0]), int(ink_cols[-1]) + 1
    gap_thresh = max(2, int(round(bh * 0.16)))
    raw_runs: List[Tuple[int, int]] = []
    in_run = False
    r_start = ink_start
    gap_cnt = 0
    for c in range(ink_start, ink_end):
        if col_has_ink[c]:
            if not in_run:
                r_start = c
                in_run = True
            gap_cnt = 0
        else:
            if in_run:
                gap_cnt += 1
                if gap_cnt >= gap_thresh:
                    raw_runs.append((r_start, c - gap_cnt + 1))
                    in_run = False
                    gap_cnt = 0
    if in_run:
        raw_runs.append((r_start, ink_end))

    # Mapeia cada palavra para um intervalo horizontal [sx1, sx2]
    if len(raw_runs) == len(words):
        word_spans = raw_runs
    else:
        # Fallback proporcional ao comprimento em caracteres de cada palavra + espaços
        total_chars = sum(len(w) for w in words) + (len(words) - 1) * 0.6
        span_w = max(1, ink_end - ink_start)
        word_spans = []
        cursor = 0.0
        for w_str in words:
            wx1 = ink_start + int(round((cursor / total_chars) * span_w))
            cursor += len(w_str)
            wx2 = ink_start + int(round((cursor / total_chars) * span_w))
            cursor += 0.6
            word_spans.append((max(ink_start, wx1), min(ink_end, max(wx1 + 1, wx2))))

    word_colors: List[Optional[np.ndarray]] = []
    for sx1, sx2 in word_spans:
        sub_mask = ink_mask[:, sx1:sx2]
        if int(sub_mask.sum()) < 6:
            word_colors.append(None)
            continue
        sub_px = roi[:, sx1:sx2][sub_mask].astype(np.float32)
        sub_d = np.linalg.norm(sub_px - bg_vec, axis=1)
        # Usa o tercil mais distante do fundo para evitar diluição por anti-aliasing cinza nas bordas
        top_k = max(4, int(len(sub_d) * 0.35))
        top_idx = np.argsort(sub_d)[-top_k:]
        word_colors.append(np.median(sub_px[top_idx], axis=0))

    valid_vecs = [v for v in word_colors if v is not None]
    if len(valid_vecs) < 2:
        return text

    # Determina a cor dominante real entre as palavras (maioria) para nunca envolver a linha inteira
    dom_sat = float(np.max(dom_fg_vec) - np.min(dom_fg_vec))
    dom_lum = float(np.mean(dom_fg_vec))
    accent_flags: List[Optional[Tuple[str, np.ndarray]]] = []
    accent_count = 0
    for vec in word_colors:
        if vec is None:
            accent_flags.append(None)
            continue
        dist_dom = float(np.linalg.norm(vec - dom_fg_vec))
        dist_bg = float(np.linalg.norm(vec - bg_vec))
        w_sat = float(np.max(vec) - np.min(vec))
        w_lum = float(np.mean(vec))
        if dist_dom >= 68.0 and dist_bg >= 50.0 and (abs(w_sat - dom_sat) >= 35.0 or abs(w_lum - dom_lum) >= 55.0):
            hx = "#{:02x}{:02x}{:02x}".format(int(round(vec[0])), int(round(vec[1])), int(round(vec[2])))
            accent_flags.append((hx, vec))
            accent_count += 1
        else:
            accent_flags.append(None)

    # Detecção opcional de negrito parcial por palavra:
    # 1. Prefere a TinyStyleCNN ONNX INT8 (~170 KB) quando instalada (elimina falsos negritos em palavras curtas);
    # 2. Fallback para espessura de traço (`distanceTransform`) quando o modelo ONNX não existe.
    bold_flags: List[bool] = [False] * len(words)
    if detect_inline_bold and bh >= 16 and len(words) >= 3:
        used_cnn_style = False
        try:
            from .ocr_style_onnx import is_ocr_style_available, predict_word_styles

            if is_ocr_style_available():
                word_crops = [roi[:, sx1:sx2] for sx1, sx2 in word_spans]
                styled = predict_word_styles(word_crops)
                if styled is not None and len(styled) == len(words):
                    used_cnn_style = True
                    cnn_b = [bool(st["bold"]) for st in styled]
                    if 0 < sum(cnn_b) < len(words):
                        bold_flags = cnn_b
        except Exception:
            used_cnn_style = False

        if not used_cnn_style:
            word_strokes: List[Optional[float]] = []
            for sx1, sx2 in word_spans:
                sub_mask = ink_mask[:, sx1:sx2]
                if int(sub_mask.sum()) < 16 or (sx2 - sx1) < 10:
                    word_strokes.append(None)
                    continue
                up = cv2.resize(
                    sub_mask.astype(np.uint8) * 255,
                    ((sx2 - sx1) * 3, bh * 3),
                    interpolation=cv2.INTER_NEAREST,
                )
                dt = cv2.distanceTransform((up > 0).astype(np.uint8), cv2.DIST_L2, 5)
                nz = dt[dt > 0]
                if nz.size >= 16:
                    word_strokes.append(float(np.percentile(nz, 85)) / 3.0)
                else:
                    word_strokes.append(None)
            valid_strokes = sorted(s for s in word_strokes if s is not None)
            if len(valid_strokes) >= 3:
                # Base = mediana da metade mais fina das palavras (evita distorção quando metade da linha é negrito)
                base_s = float(np.median(valid_strokes[: max(1, len(valid_strokes) // 2 + 1)]))
                if base_s >= 0.8:
                    raw_b = [bool(s is not None and s >= base_s * 1.32 and s >= 1.75) for s in word_strokes]
                    # Evita falso positivo de negrito em preposições/palavras isoladas de 1–2 letras (ex.: 'in', 'of', 'to')
                    # cujas hastes verticais elevam artificialmente o percentil de espessura em fontes pequenas de gráficos.
                    for idx_w, (w_txt, is_b) in enumerate(zip(words, raw_b)):
                        if not is_b:
                            continue
                        alnum_w = re.sub(r"[^A-Za-zÀ-ÿ0-9]", "", w_txt)
                        if len(alnum_w) <= 2:
                            prev_b = raw_b[idx_w - 1] if idx_w > 0 else False
                            next_b = raw_b[idx_w + 1] if (idx_w + 1) < len(raw_b) else False
                            if not prev_b and not next_b:
                                raw_b[idx_w] = False
                    if 0 < sum(raw_b) < len(words):
                        bold_flags = raw_b

    has_color_accent = 0 < accent_count < len(words)
    has_bold_accent = any(bold_flags)
    if not has_color_accent and not has_bold_accent:
        return text

    parts: List[str] = []
    cur_hex: Optional[str] = None
    cur_vec: Optional[np.ndarray] = None
    cur_bold: bool = False
    cur_words: List[str] = []

    def _flush() -> None:
        nonlocal cur_hex, cur_vec, cur_bold, cur_words
        if not cur_words:
            return
        chunk = " ".join(cur_words)
        if cur_hex:
            chunk = f'<span style="color:{cur_hex}">{chunk}</span>'
        if cur_bold:
            chunk = f"<b>{chunk}</b>"
        parts.append(chunk)
        cur_hex = None
        cur_vec = None
        cur_bold = False
        cur_words = []

    for w_str, acc, is_b in zip(words, accent_flags, bold_flags):
        hx = acc[0] if (has_color_accent and acc is not None) else None
        vec = acc[1] if (has_color_accent and acc is not None) else None
        if cur_words:
            same_color = (hx is None and cur_hex is None) or (
                vec is not None and cur_vec is not None and float(np.linalg.norm(vec - cur_vec)) <= 40.0
            )
            if same_color and is_b == cur_bold:
                cur_words.append(w_str)
                continue
            _flush()
        cur_hex, cur_vec, cur_bold, cur_words = hx, vec, is_b, [w_str]
    _flush()
    return " ".join(parts)

