"""Pipeline avançado de detecção e extração de texto em imagens rasterizadas, diagramas e capa do PDF."""
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import pymupdf
import pytesseract

from .config import PDF_EXTRACT_TEXT_FLAGS, WORK_DIR

from .image_structural_mask import (
    _crosses_structural_barrier,
    _has_internal_divider_line,
    _hex_to_rgb_arr,
    _rgb_to_hex,
    _sample_region_colors,
    _trim_graphic_bar_from_word_bbox,
    classify_diagram_image_kind,
    compute_structural_border_mask,
)
from .image_region_merger import (
    _finalize_segment,
    _find_leaf_closed_boxes,
    attach_container_boxes_to_regions,
    mark_hybrid_vector_overlapped_regions,
    merge_ocr_regions_inside_closed_boxes,
    trim_regions_against_yolo_icons,
)
from .image_ocr_rapid import (
    _detect_bold_stroke,
    _detect_inline_word_colors,
    _detect_lines_rapidocr,
    get_rapidocr_engine,
)


_PURE_URL_OR_QUERY_RE = re.compile(
    r"^(?:https?://\S+|&?[A-Za-z0-9_.-]+=[A-Za-z0-9_.\-%\[\]]+(?:&[A-Za-z0-9_.-]+=[A-Za-z0-9_.\-%\[\]]+)*)$"
)
_PURE_PANDAS_DTYPE_RE = re.compile(r"(?:^|\b)(?:dtype:\s*(?:int|float|object|bool|datetime)\w*|Name:\s*\w+,\s*dtype:)", re.IGNORECASE)
_PURE_JSON_LINE_RE = re.compile(r'^\s*(?:[\{\[]\s*)?"[^"\n]{1,40}"\s*:\s*')
_PURE_HTTP_LOG_RE = re.compile(r'^(?:INFO|DEBUG|WARNING|ERROR):\s*HTTP\s+Request:|HTTP/\d\.\d"\s+\d{3}', re.IGNORECASE)
_PURE_BOOL_NULL_RE = re.compile(r"^(?:True|False|None|NaN|null|/null)(?:\s+(?:True|False|None|NaN|null|/null))*$")
_PURE_SNAKE_COL_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")
_PURE_SQL_COL_TYPE_RE = re.compile(
    r"^[a-z][a-z0-9_]*\s+(?:bigint|integer|smallint|varchar|nvarchar|text|boolean|numeric|decimal|timestamp|timestamptz|date|uuid|jsonb|float4|float8|int4|int8)$",
    re.IGNORECASE,
)


def is_pure_console_or_code_output_region(text: str) -> bool:
    """
    Detecta regiões OCR que são saída pura de console, JSON, URLs/query strings, metadados pandas
    (`dtype: int64`), logs HTTP, cabeçalhos SQL (`title text`, `rental_count bigint`) ou cabeçalhos
    de colunas puramente em `snake_case`, que devem ser preservadas intactas (`skip_region=True`).
    """
    plain = re.sub(r"<[^>]+>", " ", text or "").strip()
    if not plain:
        return False
    if _PURE_URL_OR_QUERY_RE.match(plain):
        return True
    if _PURE_PANDAS_DTYPE_RE.search(plain):
        return True
    if _PURE_JSON_LINE_RE.match(plain):
        return True
    if _PURE_HTTP_LOG_RE.search(plain):
        return True
    if _PURE_BOOL_NULL_RE.match(plain):
        return True
    if _PURE_SQL_COL_TYPE_RE.match(" ".join(plain.split())):
        return True
    tokens = [tok.strip(",;:[](){}") for tok in plain.split() if tok.strip(",;:[](){}")]
    if tokens and all(_PURE_SNAKE_COL_RE.match(tok) for tok in tokens):
        return True
    return False


def _detect_text_regions_ocr(
    img_pil: Image.Image,
    is_cover: bool = False,
    ocr_engine: str = "auto",
    out_meta: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Executa OCR em diagramas e capas com remoção morfológica de bordas (`compute_structural_border_mask`):
    - Para diagramas internos (`not is_cover`), usa o detector neural híbrido RapidOCR (DBNet + SVTR ONNX CPU)
      com resgate de espaços via Tesseract `--psm 7` quando instalado (`ocr_engine='auto'|'rapidocr'`).
    - Faz fallback automático para o pipeline Tesseract multi-passe 2× LANCZOS em capas ou se RapidOCR não estiver disponível.
    """
    img_rgb = np.array(img_pil.convert("RGB"))
    structural_mask, ocr_clean_rgb = compute_structural_border_mask(img_rgb)
    clean_pil = Image.fromarray(ocr_clean_rgb)

    h_orig, w_orig, _ = img_rgb.shape
    line_segments: Optional[List[Dict[str, Any]]] = None
    if not is_cover and ocr_engine in ("auto", "rapidocr"):
        line_segments = _detect_lines_rapidocr(img_rgb, structural_mask)

    if line_segments is None:
        # Fallback: pipeline Tesseract multi-passe com upscaling 2× LANCZOS
        # Inclui capas <= 1200x1600 para melhorar detecção de bullets brancos pequenos e títulos estilizados
        ocr_scale = 2 if ((not is_cover and w_orig < 1100 and h_orig < 1100) or (is_cover and w_orig <= 1200 and h_orig <= 1600)) else 1
        if ocr_scale > 1:
            ocr_clean_pil = clean_pil.resize((w_orig * ocr_scale, h_orig * ocr_scale), Image.Resampling.LANCZOS)
            ocr_orig_pil = img_pil.convert("RGB").resize((w_orig * ocr_scale, h_orig * ocr_scale), Image.Resampling.LANCZOS)
            ocr_inv_pil = Image.fromarray(255 - np.array(ocr_orig_pil))
        else:
            ocr_clean_pil = clean_pil
            ocr_orig_pil = img_pil
            ocr_inv_pil = Image.fromarray(255 - img_rgb)

        data_sparse = pytesseract.image_to_data(ocr_clean_pil, lang="eng", config="--psm 11", output_type=pytesseract.Output.DICT)
        data_std = pytesseract.image_to_data(ocr_orig_pil, lang="eng", config="--psm 3", output_type=pytesseract.Output.DICT)
        data_inv = pytesseract.image_to_data(ocr_inv_pil, lang="eng", config="--psm 11", output_type=pytesseract.Output.DICT)

        raw_words: List[Dict[str, Any]] = []
        collected_boxes: List[List[int]] = []

        for pass_idx, data in enumerate((data_sparse, data_std, data_inv)):
            n = len(data["text"])
            for i in range(n):
                txt = (data["text"][i] or "").strip()
                conf = float(data["conf"][i]) if data["conf"][i] != "-1" else -1.0
                if not txt:
                    continue
                is_clean_alpha_or_formula = (
                    (len(txt) >= 4 and txt.isalpha())
                    or bool(re.fullmatch(r"@[A-Za-z0-9]{1,2}|#[0-9]{1,4}", txt))
                )
                min_conf = 28.0 if is_clean_alpha_or_formula else 44.0
                if conf < min_conf:
                    continue
                if re.match(r"^[^A-Za-z0-9\[\]()@#]+$", txt) or txt.lower() in ("eee", "eeee", "oo", "ooo", "iii", "lll"):
                    continue
                if len(txt) > 2 and txt[-1] in ("}", "|") and not txt.startswith("{"):
                    txt = txt[:-1].strip()
                if not txt:
                    continue

                w = max(1, int(round(int(data["width"][i]) / float(ocr_scale))))
                h = max(1, int(round(int(data["height"][i]) / float(ocr_scale))))
                _SHORT_VALID_WORDS = {
                    "a", "i", "in", "to", "of", "on", "by", "is", "up", "or",
                    "as", "at", "an", "no", "so", "it", "be", "do", "we", "my", "if",
                }
                is_valid_short = (txt.lower() in _SHORT_VALID_WORDS and conf >= 38.0) or (
                    len(txt) == 1 and txt.isdigit() and conf >= 70.0
                )
                if is_valid_short:
                    if w < 4 or h < 7 or h > img_rgb.shape[0] * 0.25:
                        continue
                else:
                    if w < 8 or h < 9 or h > img_rgb.shape[0] * 0.25:
                        continue
                x1 = max(0, int(round(int(data["left"][i]) / float(ocr_scale))))
                y1 = max(0, int(round(int(data["top"][i]) / float(ocr_scale))))
                x2 = min(w_orig, x1 + w)
                y2 = min(h_orig, y1 + h)

                trimmed = _trim_graphic_bar_from_word_bbox(img_rgb, x1, y1, x2, y2, txt)
                if trimmed is None:
                    continue
                x1, y1, x2, y2 = trimmed
                w, h = x2 - x1, y2 - y1

                already_found = False
                replace_idx: Optional[int] = None
                new_area = max(1, w * h)
                for idx_b, (bx1, by1, bx2, by2) in enumerate(collected_boxes):
                    inter_w = min(x2, bx2) - max(x1, bx1)
                    inter_h = min(y2, by2) - max(y1, by1)
                    if inter_w > 0 and inter_h > 0:
                        inter_area = inter_w * inter_h
                        exist_area = max(1, (bx2 - bx1) * (by2 - by1))
                        min_area = min(new_area, exist_area)
                        if inter_area >= 0.38 * min_area:
                            exist_txt = raw_words[idx_b]["text"]
                            if (
                                len(txt) >= len(exist_txt) + 2
                                and new_area >= exist_area * 1.5
                                and inter_area >= 0.55 * exist_area
                                and conf >= 55.0
                            ):
                                replace_idx = idx_b
                            else:
                                already_found = True
                            break
                if already_found:
                    continue

                w_colors = _sample_region_colors(img_rgb, [x1, y1, x2, y2], structural_mask)
                word_obj = {
                    "text": txt,
                    "conf": conf,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "fg_color": w_colors["fg_color"],
                    "bg_color": w_colors["bg_color"],
                }
                if replace_idx is not None:
                    collected_boxes[replace_idx] = [x1, y1, x2, y2]
                    raw_words[replace_idx] = word_obj
                else:
                    collected_boxes.append([x1, y1, x2, y2])
                    raw_words.append(word_obj)

        if not raw_words:
            return []

        _SHORT_JOIN_WORDS = {
            "a", "i", "in", "to", "of", "on", "by", "is", "up", "or",
            "as", "at", "an", "no", "so", "it", "be", "do", "we", "my", "if",
        }
        raw_words.sort(key=lambda w: (w["x1"], w["y1"]))
        open_segs: List[List[Dict[str, Any]]] = []
        for w_item in raw_words:
            wy1, wy2 = w_item["y1"], w_item["y2"]
            wy_mid = (wy1 + wy2) / 2.0
            wh = max(1, wy2 - wy1)
            curr_is_icon_char = (
                len(w_item["text"]) == 1
                and w_item["text"].lower() not in _SHORT_JOIN_WORDS
                and not w_item["text"].isdigit()
            )
            best_seg_idx: Optional[int] = None
            best_score = float("inf")
            for s_idx, seg_words in enumerate(open_segs):
                prev_w = seg_words[-1]
                py1, py2 = prev_w["y1"], prev_w["y2"]
                ph = max(1, py2 - py1)
                avg_h = (ph + wh) / 2.0
                h_gap = w_item["x1"] - prev_w["x2"]
                prev_is_icon_char = (
                    len(prev_w["text"]) == 1
                    and prev_w["text"].lower() not in _SHORT_JOIN_WORDS
                    and not prev_w["text"].isdigit()
                )
                max_word_gap = max(avg_h * 0.55, 8.0) if (prev_is_icon_char or curr_is_icon_char) else max(avg_h * 1.10, 18.0)
                if h_gap < -min(4, int(avg_h * 0.35)) or h_gap > max_word_gap:
                    continue
                ly1 = sum(lw["y1"] for lw in seg_words) / len(seg_words)
                ly2 = sum(lw["y2"] for lw in seg_words) / len(seg_words)
                ly_mid = (ly1 + ly2) / 2.0
                lh = max(1.0, ly2 - ly1)
                v_overlap = min(wy2, py2) - max(wy1, py1)
                height_ratio = min(wh, ph) / float(max(wh, ph))
                same_baseline = abs(wy2 - py2) <= max(wh, ph) * 0.42
                same_mid = abs(wy_mid - ly_mid) <= max(wh, lh) * 0.58
                if not (height_ratio >= 0.42 and (same_mid or same_baseline) and v_overlap >= min(wh, ph) * 0.40):
                    continue
                bg_diff = float(np.linalg.norm(_hex_to_rgb_arr(prev_w["bg_color"]) - _hex_to_rgb_arr(w_item["bg_color"])))
                if bg_diff > 48.0:
                    continue
                crosses_wall = _crosses_structural_barrier(
                    structural_mask,
                    prev_w["x2"] - 1,
                    min(py1, wy1) + 1,
                    w_item["x1"] + 1,
                    max(py2, wy2) - 1,
                    direction="vertical",
                )
                if crosses_wall:
                    continue
                score = abs(h_gap) + abs(wy_mid - ((py1 + py2) / 2.0)) * 2.0
                if score < best_score:
                    best_score = score
                    best_seg_idx = s_idx
            if best_seg_idx is not None:
                open_segs[best_seg_idx].append(w_item)
            else:
                open_segs.append([w_item])

        line_segments = [_finalize_segment(seg) for seg in open_segs]

    line_segments = line_segments or []
    line_segments.sort(key=lambda s: (s["y1"], s["x1"]))

    # Agrupa linhas verticalmente próximas dentro da mesma caixa (sem atravessar barreiras ou divisórias de tabela!)
    merged_regions: List[Dict[str, Any]] = []
    used = [False] * len(line_segments)

    for i, seg in enumerate(line_segments):
        if used[i]:
            continue
        used[i] = True
        group = [seg]
        for j in range(i + 1, len(line_segments)):
            if used[j]:
                continue
            cand = line_segments[j]
            last = group[-1]
            # Nunca funde linhas inclinadas/diagonais (ex.: rótulos rotacionados de eixos X ou curvas de gráficos)
            if abs(float(cand.get("angle_deg", 0.0))) > 10.0 or abs(float(last.get("angle_deg", 0.0))) > 10.0:
                continue
            last_h = max(1, last["y2"] - last["y1"])
            cand_h = max(1, cand["y2"] - cand["y1"])
            v_gap = cand["y1"] - last["y2"]
            h_overlap = min(last["x2"], cand["x2"]) - max(last["x1"], cand["x1"])
            center_diff = abs(((last["x1"] + last["x2"]) / 2.0) - ((cand["x1"] + cand["x2"]) / 2.0))
            left_diff = abs(last["x1"] - cand["x1"])
            fg_diff = float(np.linalg.norm(_hex_to_rgb_arr(last["fg_color"]) - _hex_to_rgb_arr(cand["fg_color"])))
            bg_diff = float(np.linalg.norm(_hex_to_rgb_arr(last["bg_color"]) - _hex_to_rgb_arr(cand["bg_color"])))

            # Faixa X de varredura para divisória horizontal entre linhas
            div_x1 = max(last["x1"], cand["x1"])
            div_x2 = min(last["x2"], cand["x2"])
            if div_x2 - div_x1 < 18:
                div_x1, div_x2 = min(last["x1"], cand["x1"]), max(last["x2"], cand["x2"])
            if v_gap >= 0:
                div_y1, div_y2 = last["y2"] - 1, cand["y1"] + 1
            else:
                div_y1, div_y2 = last["y1"] + (last_h // 2), cand["y1"] + (cand_h // 2)

            crosses_wall = _crosses_structural_barrier(
                structural_mask,
                div_x1,
                div_y1,
                div_x2,
                div_y2,
                direction="horizontal",
            ) or _has_internal_divider_line(
                img_rgb,
                structural_mask,
                div_x1,
                div_y1,
                div_x2,
                div_y2,
                axis="horizontal",
            )

            # Não funde verticalmente se qualquer um dos segmentos for apenas ticks numéricos/porcentagens de eixo (ex: '20%', '100')
            if last["text"].rstrip().endswith("%)") or re.match(r"^[\d\s.,%+-]+$", last["text"].strip()) or re.match(r"^[\d\s.,%+-]+$", cand["text"].strip()):
                continue

            min_h = min(last_h, cand_h)
            min_v_gap = -max(7.0, min_h * 0.42)
            # Limites estritos: evita fundir título de seção UI com rótulo de campo abaixo (ex: 'Index structure' + 'Name')
            # ou textos em fundos distintos (ex: cartão branco + botão azul)!
            aligned_ok = (left_diff <= max(min_h * 1.15, 22.0)) or (center_diff <= 22.0)
            if (
                cand["y1"] > last["y1"] + 3
                and min_v_gap <= v_gap <= max(min_h * 0.55, 11.0)
                and abs(last_h - cand_h) <= max(min_h * 0.25, 5.0)
                and (h_overlap > 10 or center_diff < 22)
                and aligned_ok
                and fg_diff <= 48.0
                and bg_diff <= 38.0
                and not crosses_wall
            ):
                group.append(cand)
                used[j] = True

        full_text = "\n".join(g["text"] for g in group).strip() if len(group) > 1 else group[0]["text"].strip()
        if not re.search(r"[A-Za-z]{2,}", full_text):
            continue

        x1 = min(g["x1"] for g in group)
        y1 = min(g["y1"] for g in group)
        x2 = max(g["x2"] for g in group)
        y2 = max(g["y2"] for g in group)
        colors = _sample_region_colors(img_rgb, [x1, y1, x2, y2], structural_mask)
        is_all_caps = full_text.isupper() and len(full_text) >= 3

        # Detecção física de negrito por espessura real de haste (`distanceTransform` 3x)
        is_bold_detected = _detect_bold_stroke(
            img_rgb, [x1, y1, x2, y2], full_text, colors.get("bg_color", "#ffffff"), is_all_caps, structural_mask
        )

        is_vertical_box = len(group) == 1 and (x2 - x1) <= 65 and (y2 - y1) > max(1, (x2 - x1)) * 1.45
        if not is_cover and not is_vertical_box and 1 <= len(group) <= 3:
            styled_lines: List[str] = []
            for g_ln in group:
                g_txt = (g_ln.get("text") or "").strip()
                if g_txt:
                    styled_lines.append(
                        _detect_inline_word_colors(
                            img_rgb,
                            [int(g_ln["x1"]), int(g_ln["y1"]), int(g_ln["x2"]), int(g_ln["y2"])],
                            g_txt,
                            colors.get("fg_color", "#141414"),
                            colors.get("bg_color", "#ffffff"),
                            structural_mask,
                            detect_inline_bold=(not is_bold_detected),
                        )
                    )
            src_clean = " ".join(styled_lines).strip() or full_text.replace("\n", " ")
        else:
            src_clean = full_text.replace("\n", " ")

        reg_angle = float(group[0].get("angle_deg", 0.0)) if len(group) == 1 else 0.0
        reg_quad = group[0].get("quad") if (len(group) == 1 and abs(reg_angle) > 8.0) else None
        # Infere alinhamento real (left/right/center) a partir da geometria das linhas originais
        img_w_px = float(img_rgb.shape[1])
        if is_vertical_box or abs(reg_angle) > 8.0:
            inferred_align = "center"
        elif len(group) >= 2:
            x1s = [float(g["x1"]) for g in group]
            x2s = [float(g["x2"]) for g in group]
            cxs = [(float(g["x1"]) + float(g["x2"])) / 2.0 for g in group]
            ws = [float(g["x2"] - g["x1"]) for g in group]
            avg_lh = sum(max(1.0, float(g["y2"] - g["y1"])) for g in group) / float(len(group))
            left_spread = max(x1s) - min(x1s)
            right_spread = max(x2s) - min(x2s)
            center_spread = max(cxs) - min(cxs)
            if left_spread <= max(avg_lh * 0.65, 16.0) and (
                center_spread > left_spread + 6.0 or (max(ws) - min(ws)) > avg_lh * 1.1
            ):
                inferred_align = "left"
            elif right_spread <= max(avg_lh * 0.65, 16.0) and center_spread > right_spread + 6.0:
                inferred_align = "right"
            elif center_spread <= max(avg_lh * 0.55, 14.0) and left_spread > center_spread + 6.0:
                inferred_align = "center"
            elif len(src_clean) >= 45:
                inferred_align = "left"
            else:
                inferred_align = "center"
        else:
            if is_cover and x1 < img_w_px * 0.15:
                inferred_align = "left"
            elif len(src_clean) >= 18 and x1 < img_w_px * 0.22 and (img_w_px - x2) > max(20.0, x1 * 1.35):
                inferred_align = "left"
            else:
                inferred_align = "center"

        reg_entry = {
            "region_id": f"r{len(merged_regions) + 1:02d}",
            "source_text": src_clean,
            "translated_text": None,
            "bbox": [x1, y1, x2, y2],
            "line_count": len(group),
            "rotation": 90 if is_vertical_box else 0,
            "all_caps": is_all_caps,
            "bold": is_bold_detected,
            "font_category": "mono" if (full_text.startswith("[") and full_text.endswith("]")) else "sans",
            "align": inferred_align,
            **colors,
        }
        if abs(reg_angle) > 8.0 and not is_vertical_box:
            reg_entry["angle_deg"] = round(reg_angle, 1)
            if reg_quad:
                reg_entry["quad"] = reg_quad
        if not is_cover and is_pure_console_or_code_output_region(src_clean):
            reg_entry["skip_region"] = True
            reg_entry["translated_text"] = src_clean
            reg_entry["skip_reason"] = "pure_code_or_console_output"
        merged_regions.append(reg_entry)

    # Passe 4 (Eixos Y verticais rotacionados 90°): rotaciona a faixa esquerda -90° (horário)
    # — e também a faixa central em gráficos lado a lado (`w_orig >= 1200`) — para detectar
    # rótulos verticais como "Generation Quality" ou "# OF EMPLOYEES" via RapidOCR (com fallback Tesseract)
    if not is_cover and img_rgb.shape[0] >= 120 and img_rgb.shape[1] >= 180:
        h_orig, w_orig, _ = img_rgb.shape
        strip_w = max(56, int(w_orig * 0.24))
        strip_ranges: List[Tuple[int, int]] = [(0, strip_w)]
        if w_orig >= 1200:
            mid_x0 = int(w_orig * 0.42)
            mid_x1 = min(w_orig, int(w_orig * 0.65))
            if mid_x1 - mid_x0 >= 60:
                strip_ranges.append((mid_x0, mid_x1))
        for strip_x0, strip_x1 in strip_ranges:
            left_strip = clean_pil.crop((strip_x0, 0, strip_x1, h_orig))
            rot_strip = left_strip.rotate(-90, expand=True)
            # Dimensões de rot_strip: width = h_orig, height = strip_x1 - strip_x0
            # Mapeamento inverso de ponto (rx, ry) em rot_strip -> (ox, oy) em orig:
            # ox = strip_x0 + ry, oy = h_orig - rx
            v_candidates: List[Tuple[str, int, int, int, int]] = []
            used_rapid_v = False
            if ocr_engine in ("auto", "rapidocr"):
                v_eng = get_rapidocr_engine()
                if v_eng is not None:
                    try:
                        rot_bgr = cv2.cvtColor(np.array(rot_strip.convert("RGB")), cv2.COLOR_RGB2BGR)
                        raw_v, _ = v_eng(rot_bgr)
                        for box, txt_raw, score in (raw_v or []):
                            t = (txt_raw or "").strip()
                            if not t or float(score) < 0.62 or not re.search(r"[A-Za-z]{2,}", t):
                                continue
                            xs = [int(round(pt[0])) for pt in box]
                            ys = [int(round(pt[1])) for pt in box]
                            rx1, rx2 = max(0, min(xs)), min(rot_strip.width, max(xs))
                            ry1, ry2 = max(0, min(ys)), min(rot_strip.height, max(ys))
                            rw, rh = rx2 - rx1, ry2 - ry1
                            # Exige geometria de linha horizontal na faixa rotacionada (evita texto horizontal lido de lado)
                            if rw < 14 or rh < 8 or rw < rh * 1.15:
                                continue
                            v_candidates.append((t, rx1, ry1, rx2, ry2))
                        used_rapid_v = len(v_candidates) > 0
                    except Exception:
                        used_rapid_v = False

            if not used_rapid_v:
                rot_data = pytesseract.image_to_data(rot_strip, lang="eng", config="--psm 11", output_type=pytesseract.Output.DICT)
                rot_words: List[Dict[str, Any]] = []
                for i in range(len(rot_data["text"])):
                    t = (rot_data["text"][i] or "").strip()
                    c = float(rot_data["conf"][i]) if rot_data["conf"][i] != "-1" else -1.0
                    if not t or c < 55.0 or not re.search(r"[A-Za-z]{2,}", t):
                        continue
                    rw, rh = int(rot_data["width"][i]), int(rot_data["height"][i])
                    if rw < 10 or rh < 10:
                        continue
                    rx1, ry1 = int(rot_data["left"][i]), int(rot_data["top"][i])
                    rx2, ry2 = rx1 + rw, ry1 + rh
                    rot_words.append({"text": t, "rx1": rx1, "ry1": ry1, "rx2": rx2, "ry2": ry2})
                rot_words.sort(key=lambda w: (round(w["ry1"] / 12.0), w["rx1"]))
                v_groups: List[List[Dict[str, Any]]] = []
                for rw_item in rot_words:
                    placed = False
                    for vg in v_groups:
                        last = vg[-1]
                        if abs(rw_item["ry1"] - last["ry1"]) <= 14 and (rw_item["rx1"] - last["rx2"]) <= 35:
                            vg.append(rw_item)
                            placed = True
                            break
                    if not placed:
                        v_groups.append([rw_item])
                for vg in v_groups:
                    v_candidates.append((
                        " ".join(w["text"] for w in vg).strip(),
                        min(w["rx1"] for w in vg),
                        min(w["ry1"] for w in vg),
                        max(w["rx2"] for w in vg),
                        max(w["ry2"] for w in vg),
                    ))

            for v_text, rx1, ry1, rx2, ry2 in v_candidates:
                ox1, ox2 = max(0, strip_x0 + ry1), min(w_orig, strip_x0 + ry2)
                oy1, oy2 = max(0, h_orig - rx2), min(h_orig, h_orig - rx1)
                if ox2 <= ox1 or oy2 <= oy1:
                    continue
                overlapping_idxs = [
                    idx_r
                    for idx_r, r in enumerate(merged_regions)
                    if (min(ox2, r["bbox"][2]) - max(ox1, r["bbox"][0])) > 4
                    and (min(oy2, r["bbox"][3]) - max(oy1, r["bbox"][1])) > 4
                ]
                if overlapping_idxs:
                    # Se todos os overlaps forem apenas fragmentos verticais parciais (ex.: 'Score' ou 'AIN' de
                    # 'Difference in Avg. Skip Score' / '# OF COMPLAINTS'), substitui pelo rótulo completo do Passe 4!
                    v_h = oy2 - oy1
                    can_replace_partial = all(
                        merged_regions[idx_r].get("rotation") == 90
                        and (
                            len(v_text) > len(merged_regions[idx_r].get("source_text") or "") * 1.25
                            or v_h > (merged_regions[idx_r]["bbox"][3] - merged_regions[idx_r]["bbox"][1]) * 1.25
                        )
                        for idx_r in overlapping_idxs
                    )
                    if can_replace_partial:
                        for idx_r in sorted(overlapping_idxs, reverse=True):
                            merged_regions.pop(idx_r)
                    else:
                        continue
                v_colors = _sample_region_colors(img_rgb, [ox1, oy1, ox2, oy2], structural_mask)
                merged_regions.append({
                    "region_id": f"r{len(merged_regions) + 1:02d}",
                    "source_text": v_text,
                    "translated_text": None,
                    "bbox": [ox1, oy1, ox2, oy2],
                    "line_count": 1,
                    "rotation": 90,
                    "all_caps": v_text.isupper() and len(v_text) >= 3,
                    "bold": False,
                    "font_category": "sans",
                    "align": "center",
                    **v_colors,
                })

    image_kind = classify_diagram_image_kind(img_rgb, merged_regions) if not is_cover else "cover"
    if out_meta is not None:
        out_meta["image_kind"] = image_kind
    if not is_cover and len(merged_regions) >= 4:
        merged_regions = merge_ocr_regions_inside_closed_boxes(
            img_rgb,
            merged_regions,
            structural_mask=structural_mask,
            image_kind=image_kind,
        )

    if not is_cover and merged_regions:
        trim_regions_against_yolo_icons(merged_regions, img_rgb)
        attach_container_boxes_to_regions(img_rgb, merged_regions, structural_mask=structural_mask)

    # Propagação de alinhamento à esquerda entre irmãos verticalmente empilhados com a mesma margem esquerda:
    # 1) Se um título de 1 linha compartilha x1 (<= 18px) com um parágrafo/subtítulo 'left' próximo (<= 120px),
    #    herda 'left' (ex.: 'Daily makeup use' acima de '% REPORTING DAILY USE' ou 'RECOMMEND:' acima do parágrafo).
    # 2) Se >= 3 rótulos horizontais empilhados compartilham o mesmo x1 (<= 16px) — ex.: legendas à direita de barras
    #    como 'NOT SEARCHING' / 'PASSIVELY SEARCHING' / 'ACTIVELY SEARCHING' — todos viram 'left'.
    if not is_cover and len(merged_regions) >= 2:
        horiz_regs = [
            r for r in merged_regions
            if int(r.get("rotation") or 0) == 0 and abs(float(r.get("angle_deg") or 0.0)) <= 8.0
        ]
        # Regra 2: coluna de >= 3 rótulos alinhados pela esquerda
        for r in horiz_regs:
            rx1 = int(r["bbox"][0])
            col_peers = [p for p in horiz_regs if abs(int(p["bbox"][0]) - rx1) <= 16]
            if len(col_peers) >= 3:
                for p in col_peers:
                    if p.get("align") == "center":
                        p["align"] = "left"
        # Regra 1: propagação de irmão 'left' verticalmente próximo
        for _ in range(2):
            for r in horiz_regs:
                if r.get("align") != "center":
                    continue
                rx1, ry1, rx2, ry2 = [int(v) for v in r["bbox"]]
                for p in horiz_regs:
                    if p is r or p.get("align") != "left":
                        continue
                    px1, py1, px2, py2 = [int(v) for v in p["bbox"]]
                    v_gap = max(py1 - ry2, ry1 - py2)
                    if abs(rx1 - px1) <= 18 and -10 <= v_gap <= 140:
                        r["align"] = "left"
                        break

    return merged_regions



def extract_pdf_images(
    pdf_path: Path,
    book_id: str,
    page_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """
    Extrai todas as imagens rasterizadas únicas do PDF (incluindo capa rasterizada e diagramas),
    executa detecção OCR estrutural de regiões de texto e salva o manifesto em `work/<book_id>/images/images_manifest.json`.
    """
    project_dir = WORK_DIR / book_id
    images_dir = project_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    scanned_ocr_pages: set[int] = set()
    manifest_json_path = project_dir / "manifest.json"
    if manifest_json_path.is_file():
        try:
            m_data = json.loads(manifest_json_path.read_text(encoding="utf-8"))
            scanned_ocr_pages = {int(p) for p in (m_data.get("scanned_ocr_pages") or [])}
        except (OSError, json.JSONDecodeError):
            scanned_ocr_pages = set()

    doc = pymupdf.open(str(pdf_path))
    try:
        total_pages = len(doc)
        start_p = page_range[0] if page_range else 1
        end_p = min(page_range[1], total_pages) if page_range else total_pages

        xref_all_pages: Dict[int, List[int]] = {}
        if scanned_ocr_pages:
            for pi in range(start_p - 1, end_p):
                pn = pi + 1
                for im_i in doc[pi].get_images(full=True):
                    xref_all_pages.setdefault(im_i[0], []).append(pn)

        seen_xrefs: Dict[int, Dict[str, Any]] = {}

        for page_idx in range(start_p - 1, end_p):
            page_num = page_idx + 1
            page = doc[page_idx]
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                if xref in seen_xrefs:
                    if page_num not in seen_xrefs[xref]["pages"]:
                        seen_xrefs[xref]["pages"].append(page_num)
                    continue

                try:
                    pix = pymupdf.Pixmap(doc, xref)
                    if pix.colorspace is None or pix.colorspace.name not in ("DeviceRGB", "DeviceGray") or (pix.n - pix.alpha) > 3:
                        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                except Exception:
                    continue

                # Ignora ícones minúsculos ou faixas muito finas (ex: tirinhas de 1 linha de tokenização de 36px de altura)
                if pix.width < 60 or pix.height < 48:
                    continue

                orig_filename = f"orig_xref_{xref}.png"
                orig_path = images_dir / orig_filename
                pix.save(str(orig_path))

                with Image.open(orig_path) as raw_pil:
                    pil_img = raw_pil.copy()
                if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
                    rgba = pil_img.convert("RGBA")
                    white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    pil_img = Image.alpha_composite(white_bg, rgba).convert("RGB")
                    pil_img.save(str(orig_path))

                import hashlib
                img_sha256 = hashlib.sha256(orig_path.read_bytes()).hexdigest() if orig_path.exists() else None

                if scanned_ocr_pages and all(
                    p in scanned_ocr_pages for p in xref_all_pages.get(xref, [page_num])
                ):
                    seen_xrefs[xref] = {
                        "xref": xref,
                        "pages": list(dict.fromkeys(xref_all_pages.get(xref, [page_num]))),
                        "is_cover_candidate": False,
                        "image_kind": "scanned_page_vectorized",
                        "skip_image": True,
                        "width": pix.width,
                        "height": pix.height,
                        "original_file": orig_filename,
                        "image_sha256": img_sha256,
                        "translated_file": None,
                        "proof_file": None,
                        "has_translatable_text": False,
                        "regions": [],
                    }
                    continue

                is_cover = (page_num == 1 and pix.width >= 300 and pix.height >= 300)
                ocr_meta: Dict[str, Any] = {}
                regions = _detect_text_regions_ocr(pil_img, is_cover=is_cover, out_meta=ocr_meta)
                if regions and not is_cover:
                    img_rects_on_page = page.get_image_rects(xref)
                    if img_rects_on_page:
                        p_dict = page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
                        p_span_rects: List[pymupdf.Rect] = []
                        for blk in p_dict.get("blocks", []):
                            if blk.get("type") != 0:
                                continue
                            for ln in blk.get("lines", []):
                                for sp in ln.get("spans", []):
                                    if (sp.get("text") or "").strip():
                                        p_span_rects.append(pymupdf.Rect(sp["bbox"]))
                        mark_hybrid_vector_overlapped_regions(
                            regions, (pix.width, pix.height), img_rects_on_page[0], p_span_rects
                        )

                seen_xrefs[xref] = {
                    "xref": xref,
                    "pages": [page_num],
                    "is_cover_candidate": is_cover,
                    "image_kind": ocr_meta.get("image_kind", "cover" if is_cover else "architecture_diagram"),
                    "width": pix.width,
                    "height": pix.height,
                    "original_file": orig_filename,
                    "image_sha256": img_sha256,
                    "translated_file": f"translated_xref_{xref}.png" if regions else None,
                    "proof_file": f"proof_xref_{xref}.png" if regions else None,
                    "has_translatable_text": len(regions) > 0,
                    "regions": regions,
                }
    finally:
        doc.close()

    translatable_images = [v for v in seen_xrefs.values() if v["has_translatable_text"]]
    manifest = {
        "book_id": book_id,
        "total_unique_images": len(seen_xrefs),
        "translatable_images_count": len(translatable_images),
        "instructions": (
            "Para cada imagem com 'has_translatable_text': true, traduza cada região ('regions') "
            "do inglês para Português do Brasil (PT-BR) preenchendo 'translated_text'. "
            "Use termos técnicos concisos em PT-BR para caber perfeitamente nas caixas dos diagramas e na capa."
        ),
        "images": list(seen_xrefs.values()),
    }
    manifest_path = images_dir / "images_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    inject_glossary_into_images_manifest(book_id)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def inject_glossary_into_images_manifest(book_id: str) -> int:
    """
    Injeta em cada entrada de `images_manifest.json` um campo `glossary_hints` contendo os termos
    canônicos de `work/<book_id>/glossary.json` que aparecem nas regiões OCR daquela figura.
    Garante consistência terminológica exata entre o corpo do texto e os diagramas do mesmo capítulo.
    """
    project_dir = WORK_DIR / book_id
    manifest_path = project_dir / "images" / "images_manifest.json"
    glossary_path = project_dir / "glossary.json"
    if not manifest_path.exists() or not glossary_path.exists():
        return 0

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        glossary = json.loads(glossary_path.read_text(encoding="utf-8"))
    except Exception:
        return 0

    terms_map: Dict[str, str] = {}
    if isinstance(glossary, dict):
        # 1. Formato nativo do projeto (`enforced_translations` + `mandatory_pt_br_terms`)
        enforced = glossary.get("enforced_translations")
        if isinstance(enforced, dict):
            for en, info in enforced.items():
                if not isinstance(en, str) or len(en.strip()) < 3:
                    continue
                raw_pt = None
                if isinstance(info, dict):
                    raw_pt = info.get("canonical_pt_br") or info.get("pt")
                elif isinstance(info, str):
                    raw_pt = info
                pt = raw_pt.strip() if isinstance(raw_pt, str) else ""
                if pt:
                    terms_map[en.strip()] = pt
        mandatory = glossary.get("mandatory_pt_br_terms")
        if isinstance(mandatory, dict):
            for en, pt in mandatory.items():
                if isinstance(en, str) and isinstance(pt, str) and "/" not in en and len(en.strip()) >= 3 and pt.strip():
                    terms_map.setdefault(en.strip(), pt.strip())
        # 2. Formato `terms` (lista ou dict) ou dicionário plano `{en: pt}`
        raw_terms = glossary.get("terms") if "terms" in glossary else glossary
        if isinstance(raw_terms, list):
            for entry in raw_terms:
                if not isinstance(entry, dict):
                    continue
                raw_en = entry.get("term_en") or entry.get("en")
                raw_pt = entry.get("term_pt") or entry.get("pt")
                en = raw_en.strip() if isinstance(raw_en, str) else ""
                pt = raw_pt.strip() if isinstance(raw_pt, str) else ""
                if en and pt and len(en) >= 3:
                    terms_map.setdefault(en, pt)
        elif isinstance(raw_terms, dict):
            for en, pt in raw_terms.items():
                if en in ("locale", "editorial_standard", "book_id"):
                    continue
                if isinstance(en, str) and isinstance(pt, str) and len(en.strip()) >= 3 and pt.strip():
                    terms_map.setdefault(en.strip(), pt.strip())
    elif isinstance(glossary, list):
        for entry in glossary:
            if not isinstance(entry, dict):
                continue
            raw_en = entry.get("term_en") or entry.get("en")
            raw_pt = entry.get("term_pt") or entry.get("pt")
            en = raw_en.strip() if isinstance(raw_en, str) else ""
            pt = raw_pt.strip() if isinstance(raw_pt, str) else ""
            if en and pt and len(en) >= 3:
                terms_map[en] = pt

    compiled = [
        (en, pt, re.compile(rf"(?<!\w){re.escape(en)}(?!\w)", re.IGNORECASE))
        for en, pt in terms_map.items()
    ]
    enriched_images = 0
    for img in manifest.get("images", []):
        joined_src = " ".join(
            re.sub(r"<[^>]+>", "", r.get("source_text") or "") for r in img.get("regions", [])
        )
        hints: Dict[str, str] = {}
        if joined_src.strip() and compiled:
            for en, pt, pat in compiled:
                if pat.search(joined_src):
                    hints[en] = pt
        if hints:
            img["glossary_hints"] = hints
            enriched_images += 1
        else:
            img.pop("glossary_hints", None)

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return enriched_images


def sync_duplicate_image_translations(
    book_id: str,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Identifica figuras idênticas no livro via SHA-256 do PNG original (`image_sha256`)
    e propaga as regiões traduzidas do exemplar mais completo/formatado para clones
    menos traduzidos ou desatualizados, evitando retrabalho em gráficos repetidos.
    """
    import copy
    import hashlib

    base_dir = Path(work_dir) if work_dir is not None else WORK_DIR
    images_dir = base_dir / book_id / "images"
    manifest_path = images_dir / "images_manifest.json"
    if not manifest_path.exists():
        return {"book_id": book_id, "duplicate_groups": 0, "clones_synced": 0, "synced_xrefs": []}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = manifest.get("images", [])
    dirty = False

    by_hash: Dict[str, List[Dict[str, Any]]] = {}
    for img in images:
        sha = img.get("image_sha256")
        if not sha:
            of = img.get("original_file")
            if of and (images_dir / of).exists():
                sha = hashlib.sha256((images_dir / of).read_bytes()).hexdigest()
                img["image_sha256"] = sha
                dirty = True
        if sha:
            by_hash.setdefault(sha, []).append(img)

    def _entry_score(entry: Dict[str, Any]) -> tuple:
        regs = entry.get("regions") or []
        resolved = [r for r in regs if r.get("skip_region") or (r.get("translated_text") or "").strip()]
        tr_regs = [r for r in regs if not r.get("skip_region") and (r.get("translated_text") or "").strip()]
        styled = sum(
            1 for r in tr_regs
            if "<span" in str(r.get("translated_text") or "").lower()
            or "<b>" in str(r.get("translated_text") or "").lower()
        )
        return (len(resolved), styled)

    duplicate_groups = 0
    clones_synced = 0
    synced_xrefs: List[int] = []

    for sha, group in by_hash.items():
        if len(group) < 2:
            continue
        duplicate_groups += 1
        scored = sorted(group, key=_entry_score, reverse=True)
        master = scored[0]
        master_score = _entry_score(master)
        if master_score[0] == 0:
            continue
        for clone in scored[1:]:
            if _entry_score(clone) < master_score:
                clone["regions"] = copy.deepcopy(master.get("regions") or [])
                clone["has_translatable_text"] = True
                xr = clone.get("xref")
                if not clone.get("translated_file") and xr is not None:
                    clone["translated_file"] = f"translated_xref_{xr}.png"
                if not clone.get("proof_file") and xr is not None:
                    clone["proof_file"] = f"proof_xref_{xr}.png"
                clones_synced += 1
                if xr is not None:
                    synced_xrefs.append(int(xr))
                dirty = True

    if dirty:
        from .tm_store import _atomic_write_json

        _atomic_write_json(manifest_path, manifest)

    return {
        "book_id": book_id,
        "duplicate_groups": duplicate_groups,
        "clones_synced": clones_synced,
        "synced_xrefs": sorted(synced_xrefs),
    }

