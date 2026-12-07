"""
Detector de Equações Vetoriais (Curvas InDesign/MathTools) e Sublinhados/Tachados Vetoriais Inline:
Módulo desacoplado do extrator principal para manter responsabilidade única e alta testabilidade.
"""
import re
from typing import Any, Dict, List, Optional
import pymupdf

from .config import PDF_EXTRACT_TEXT_FLAGS, TARGET_EXPANSION_BUDGET_RATIO


def detect_vector_outlined_equations_on_page(
    page: pymupdf.Page,
    page_num: int,
    seq_start: int = 1,
    tm_cache: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """
    Detecta automaticamente equações de fração exportadas pelo InDesign/MathTools como curvas vetoriais
    sem glifos de fonte selecionáveis (`page.get_drawings()`), bem como equações mistas com grandes
    operadores matemáticos (∑, ∏, ∫) cercados de palavras em inglês.
    """
    try:
        drawings = page.get_drawings()
    except Exception:
        return []
    if len(drawings) < 15:
        return []

    raw_dict = page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
    text_rects = [pymupdf.Rect(b["bbox"]) for b in raw_dict.get("blocks", []) if b.get("type") == 0]
    img_rects: List[pymupdf.Rect] = []
    for img in page.get_images(full=True):
        img_rects.extend(page.get_image_rects(img[0]))

    glyph_rects: List[pymupdf.Rect] = []
    bar_rects: List[pymupdf.Rect] = []
    small_bar_rects: List[pymupdf.Rect] = []
    big_op_rects: List[pymupdf.Rect] = []
    large_boxes: List[pymupdf.Rect] = []

    for d in drawings:
        r = d.get("rect")
        if not r or r.width <= 0 or r.height <= 0:
            continue
        if any(r.intersects(ir) for ir in img_rects) or any(r.intersects(tr) for tr in text_rects):
            continue
        if r.width >= 45.0 and r.height <= 2.5:
            bar_rects.append(pymupdf.Rect(r))
        elif 6.0 <= r.width < 45.0 and r.height <= 1.8:
            small_bar_rects.append(pymupdf.Rect(r))
        elif 7.5 <= r.width <= 18.0 and 13.5 <= r.height <= 24.0:
            big_op_rects.append(pymupdf.Rect(r))
        elif r.width <= 22.0 and 1.5 <= r.height <= 16.0:
            glyph_rects.append(pymupdf.Rect(r))
        elif r.width > 25.0 and r.height > 18.0:
            large_boxes.append(pymupdf.Rect(r))

    if len(glyph_rects) < 12:
        return []

    import io
    import pytesseract
    from PIL import Image

    def _render_clip_to_pil(
        clip_r: pymupdf.Rect,
        dpi: int = 250,
        min_w: float = 12.0,
        min_h: float = 5.0,
    ) -> Optional[Image.Image]:
        clipped = pymupdf.Rect(clip_r) & page.rect
        if clipped.is_empty or clipped.width < min_w or clipped.height < min_h:
            return None
        pix = page.get_pixmap(clip=clipped, dpi=dpi)
        if pix.width < 2 or pix.height < 2:
            return None
        return Image.open(io.BytesIO(pix.tobytes("png")))

    def _ocr_strip(clip_r: pymupdf.Rect) -> str:
        pil_im = _render_clip_to_pil(clip_r, dpi=250, min_w=12.0, min_h=5.0)
        if pil_im is None:
            return ""
        txt = pytesseract.image_to_string(pil_im, config="--psm 7").strip()
        return " ".join(txt.split())

    eq_blocks: List[Dict[str, Any]] = []
    claimed_bands: List[pymupdf.Rect] = []
    seq = seq_start

    # Fase 1: Equações de fração com barra horizontal longa (w >= 45pt)
    for bar_r in sorted(bar_rects, key=lambda r: r.y0):
        band_y0 = bar_r.y0 - 16.0
        band_y1 = bar_r.y1 + 16.0
        band_rect = pymupdf.Rect(40.0, band_y0, page.rect.width - 40.0, band_y1)
        if any(band_rect.intersects(tr) for tr in text_rects) or any(band_rect.intersects(lb) for lb in large_boxes):
            continue
        band_glyphs = [g for g in glyph_rects if g.y0 >= band_y0 and g.y1 <= band_y1]
        if len(band_glyphs) < 15:
            continue
        num_glyphs = [g for g in band_glyphs if g.y1 <= bar_r.y1 + 1.0 and g.x0 >= bar_r.x0 - 4.0 and g.x1 <= bar_r.x1 + 4.0]
        den_glyphs = [g for g in band_glyphs if g.y0 >= bar_r.y0 - 1.0 and g.x0 >= bar_r.x0 - 4.0 and g.x1 <= bar_r.x1 + 4.0]
        if len(num_glyphs) < 4 or len(den_glyphs) < 4:
            continue

        cluster = pymupdf.Rect(bar_r)
        for g in band_glyphs:
            cluster |= g

        lhs_txt = ""
        if bar_r.x0 - cluster.x0 >= 18.0:
            lhs_clip = pymupdf.Rect(cluster.x0 - 5.0, cluster.y0 - 3.0, bar_r.x0 - 1.5, cluster.y1 + 3.0)
            lhs_txt = _ocr_strip(lhs_clip)
            if lhs_txt and not lhs_txt.endswith("="):
                lhs_txt = lhs_txt.rstrip("-— ") + " ="

        num_clip = pymupdf.Rect(bar_r.x0 - 4.0, cluster.y0 - 4.0, bar_r.x1 + 4.0, bar_r.y0 - 0.5)
        den_clip = pymupdf.Rect(bar_r.x0 - 4.0, bar_r.y1 + 0.5, bar_r.x1 + 4.0, cluster.y1 + 4.0)
        num_txt = _ocr_strip(num_clip)
        den_txt = _ocr_strip(den_clip)

        if len(re.findall(r"[A-Za-z]{3,}", num_txt + " " + den_txt)) < 3:
            continue

        src_text = f"{lhs_txt} ({num_txt}) / ({den_txt})".strip() if lhs_txt else f"({num_txt}) / ({den_txt})"
        bbox_list = [round(cluster.x0, 2), round(cluster.y0, 2), round(cluster.x1, 2), round(cluster.y1, 2)]
        claimed_bands.append(band_rect)
        eq_blocks.append({
            "id": f"p{page_num:03d}_eq{seq:03d}",
            "page": page_num,
            "type": "MATH_BLOCK",
            "category": "MATH_BLOCK",
            "bbox": bbox_list,
            "redact_bbox": bbox_list,
            "skip_redact": True,
            "erase_vector_drawings": True,
            "source_text": src_text,
            "translated_text": (tm_cache or {}).get(src_text),
            "orig_line_count": 2,
            "source_char_count": len(src_text),
            "target_char_budget": int(round(len(src_text) * TARGET_EXPANSION_BUDGET_RATIO)),
            "font_category": "serif",
            "orig_font_name": "NewBaskervilleStd-Roman",
            "font_size": 9.5,
            "bold": False,
            "italic": False,
            "color": "#000000",
            "align": "center",
            "line_height": 1.2,
            "first_line_indent": 0.0,
            "protected_tokens": {},
            "vector_fraction": {
                "lhs": lhs_txt,
                "numerator": num_txt,
                "denominator": den_txt,
                "font_size": 9.5,
            },
        })
        seq += 1

    # Fase 2: Equações vetoriais mistas com grandes operadores matemáticos (∑, ∏, ∫)
    for op_r in sorted(big_op_rects, key=lambda r: r.y0):
        band_y0 = op_r.y0 - 12.0
        band_y1 = op_r.y1 + 12.0
        band_rect = pymupdf.Rect(40.0, band_y0, page.rect.width - 40.0, band_y1)
        if any(band_rect.intersects(cb) for cb in claimed_bands):
            continue
        if any(band_rect.intersects(tr) for tr in text_rects) or any(band_rect.intersects(lb) for lb in large_boxes):
            continue
        band_glyphs = [g for g in glyph_rects if g.y0 >= band_y0 and g.y1 <= band_y1]
        if len(band_glyphs) < 12:
            continue

        core_x0 = op_r.x0 - 2.0
        for sb in small_bar_rects:
            if band_y0 <= sb.y0 <= band_y1 and (op_r.x0 - 22.0) <= sb.x0 <= op_r.x0:
                core_x0 = min(core_x0, sb.x0 - 2.0)
        core_x1 = op_r.x1 + 2.0
        op_cy = (op_r.y0 + op_r.y1) / 2.0

        def _make_mixed_math_block(glyphs_side: List[pymupdf.Rect], side_align: str, is_left: bool) -> None:
            nonlocal seq
            if len(glyphs_side) < 8:
                return
            side_r = pymupdf.Rect(glyphs_side[0])
            for g in glyphs_side[1:]:
                side_r |= g
            pad_l = 3.0 if is_left else 0.8
            pad_r = 0.8 if is_left else 3.0
            clip_r = pymupdf.Rect(side_r.x0 - pad_l, side_r.y0 - 3.0, side_r.x1 + pad_r, side_r.y1 + 3.0)
            ocr_txt = _ocr_strip(clip_r).lstrip("| ").rstrip("| ")
            _math_funcs = {
                "gelu", "relu", "swiglu", "tanh", "sinh", "cosh", "softmax", "sigmoid",
                "exp", "log", "sin", "cos", "tan", "sqrt", "argmax", "argmin", "norm",
                "max", "min", "sum", "avg", "var", "std", "det", "dim", "mod",
            }
            words_3 = [w for w in re.findall(r"[A-Za-z]{3,}", ocr_txt) if w.lower() not in _math_funcs]
            words_4 = [w for w in re.findall(r"[A-Za-z]{4,}", ocr_txt) if w.lower() not in _math_funcs]
            if is_left:
                if len(words_3) < 2:
                    return
                if not ocr_txt.endswith("="):
                    ocr_txt = ocr_txt.rstrip("-— ") + " ="
                box_x0 = max(54.0, side_r.x0 - 24.0)
                box_x1 = core_x0 - 1.5
            else:
                if len(words_4) < 2 or "×" in ocr_txt or "Precision@" in ocr_txt:
                    return
                box_x0 = core_x1 + 0.5
                box_x1 = min(page.rect.width - 42.0, side_r.x1 + 22.0)

            box_y0 = round(op_cy - 6.5, 2)
            box_y1 = round(op_cy + 6.5, 2)
            bbox_list = [round(box_x0, 2), box_y0, round(box_x1, 2), box_y1]
            erase_list = [round(side_r.x0 - 2.0, 2), round(side_r.y0 - 2.0, 2), round(side_r.x1 + 2.0, 2), round(side_r.y1 + 2.0, 2)]
            eq_blocks.append({
                "id": f"p{page_num:03d}_eq{seq:03d}",
                "page": page_num,
                "type": "MATH_BLOCK",
                "category": "MATH_BLOCK",
                "bbox": bbox_list,
                "redact_bbox": bbox_list,
                "erase_rect": erase_list,
                "skip_redact": True,
                "erase_vector_drawings": True,
                "source_text": ocr_txt,
                "translated_text": (tm_cache or {}).get(ocr_txt),
                "orig_line_count": 1,
                "source_char_count": len(ocr_txt),
                "target_char_budget": int(round(len(ocr_txt) * TARGET_EXPANSION_BUDGET_RATIO)),
                "font_category": "serif",
                "orig_font_name": "NewBaskervilleStd-Roman",
                "font_size": 9.3,
                "bold": False,
                "italic": False,
                "color": "#000000",
                "align": side_align,
                "line_height": 1.15,
                "first_line_indent": 0.0,
                "protected_tokens": {},
            })
            seq += 1

        left_g = [g for g in band_glyphs if g.x1 <= core_x0 - 1.5 and abs(((g.y0 + g.y1) / 2.0) - op_cy) <= 7.5]
        right_g = [g for g in band_glyphs if g.x0 >= core_x1 and abs(((g.y0 + g.y1) / 2.0) - op_cy) <= 7.5]
        before_cnt = len(eq_blocks)
        _make_mixed_math_block(left_g, "right", is_left=True)
        _make_mixed_math_block(right_g, "left", is_left=False)
        if len(eq_blocks) > before_cnt:
            claimed_bands.append(band_rect)

    # Fase 3: Rótulos de gráficos/diagramas exportados pelo Matplotlib/Illustrator como curvas vetoriais sem fonte
    # (horizontais como 'Examples seen', 'Training accuracy', 'Validation accuracy', 'Epochs' e verticais 90° como 'Accuracy', 'Loss', 'Learning rate')
    plot_glyphs = [
        g for g in glyph_rects
        if 0.8 <= g.width <= 9.5
        and 0.8 <= g.height <= 9.5
        and (g.width >= 2.0 or g.height >= 2.0)
        and not any(g.intersects(cb) for cb in claimed_bands)
    ]
    if len(plot_glyphs) >= 10:
        _math_or_noise_words = {
            "gelu", "relu", "swiglu", "tanh", "sinh", "cosh", "softmax", "sigmoid",
            "exp", "log", "sin", "cos", "tan", "sqrt", "argmax", "argmin", "norm",
            "lout", "bout", "dour", "dout", "din",
        }

        def _is_valid_vector_plot_label(txt: str) -> bool:
            if not txt or len(txt) < 4 or len(txt) > 65:
                return False
            if not re.match(r"^[A-Za-z0-9\s(),.\-=/]+$", txt):
                return False
            if re.search(r"([A-Za-z0-9])\1{2,}", txt):
                return False
            if any(op in txt for op in ("+",)) or ("=" in txt and not txt.lower().startswith("temperature")):
                return False
            words = [w for w in re.findall(r"[A-Za-z]{4,}", txt) if w.lower() not in _math_or_noise_words]
            if not words:
                return False
            for w in words:
                if any(c in "aeiouyAEIOUY" for c in w) and any(c not in "aeiouyAEIOUY" for c in w):
                    return True
            return False

        n_pg = len(plot_glyphs)
        h_parent = list(range(n_pg))

        def _h_find(i: int) -> int:
            while h_parent[i] != i:
                h_parent[i] = h_parent[h_parent[i]]
                i = h_parent[i]
            return i

        for i in range(n_pg):
            a = plot_glyphs[i]
            acy = (a.y0 + a.y1) / 2.0
            for j in range(i + 1, n_pg):
                b = plot_glyphs[j]
                bcy = (b.y0 + b.y1) / 2.0
                if abs(acy - bcy) <= 3.2 and max(a.y0, b.y0) - min(a.y1, b.y1) <= 1.0:
                    gx = max(a.x0, b.x0) - min(a.x1, b.x1)
                    if -1.5 <= gx <= 5.5:
                        h_parent[_h_find(i)] = _h_find(j)

        h_clusters: Dict[int, List[pymupdf.Rect]] = {}
        for i in range(n_pg):
            h_clusters.setdefault(_h_find(i), []).append(plot_glyphs[i])

        claimed_glyph_idxs = set()
        for root_idx, cl in h_clusters.items():
            if len(cl) < 4:
                continue
            u = pymupdf.Rect(cl[0])
            for g in cl[1:]:
                u |= g
            if u.width >= 13.5 and 3.0 <= u.height <= 10.5 and u.width > u.height * 1.5:
                for i in range(n_pg):
                    if _h_find(i) == root_idx:
                        claimed_glyph_idxs.add(i)
                clip_r = pymupdf.Rect(u.x0 - 2.0, u.y0 - 2.0, u.x1 + 2.0, u.y1 + 2.0)
                raw_ocr = _ocr_strip(clip_r).strip("| ")
                if _is_valid_vector_plot_label(raw_ocr):
                    f_sz = round(max(6.2, min(8.2, u.height * 1.02)), 2)
                    bbox_l = [round(u.x0 - 0.5, 2), round(u.y0 - 1.2, 2), round(u.x1 + 14.0, 2), round(u.y1 + 1.8, 2)]
                    erase_l = [round(u.x0 - 1.0, 2), round(u.y0 - 1.0, 2), round(u.x1 + 1.0, 2), round(u.y1 + 1.0, 2)]
                    eq_blocks.append({
                        "id": f"p{page_num:03d}_eq{seq:03d}",
                        "page": page_num,
                        "type": "DIAGRAM_LABEL",
                        "bbox": bbox_l,
                        "redact_bbox": erase_l,
                        "erase_rect": erase_l,
                        "skip_redact": True,
                        "erase_vector_drawings": True,
                        "source_text": raw_ocr,
                        "translated_text": (tm_cache or {}).get(raw_ocr),
                        "orig_line_count": 1,
                        "source_char_count": len(raw_ocr),
                        "target_char_budget": int(round(len(raw_ocr) * TARGET_EXPANSION_BUDGET_RATIO)),
                        "font_category": "sans",
                        "orig_font_name": "ArialMT",
                        "font_size": f_sz,
                        "bold": False,
                        "italic": False,
                        "color": "#000000",
                        "align": "left",
                        "line_height": 1.15,
                        "first_line_indent": 0.0,
                        "protected_tokens": {},
                    })
                    seq += 1

        # Clusteriza rótulos verticais rotacionados 90° (eixos Y de gráficos como 'Accuracy', 'Loss', 'Learning rate')
        v_indices = [i for i in range(n_pg) if i not in claimed_glyph_idxs]
        if len(v_indices) >= 4:
            v_parent = {i: i for i in v_indices}

            def _v_find(i: int) -> int:
                while v_parent[i] != i:
                    v_parent[i] = v_parent[v_parent[i]]
                    i = v_parent[i]
                return i

            for idx_a, i in enumerate(v_indices):
                a = plot_glyphs[i]
                acx = (a.x0 + a.x1) / 2.0
                for j in v_indices[idx_a + 1:]:
                    b = plot_glyphs[j]
                    bcx = (b.x0 + b.x1) / 2.0
                    if abs(acx - bcx) <= 3.2 and max(a.x0, b.x0) - min(a.x1, b.x1) <= 1.0:
                        gy = max(a.y0, b.y0) - min(a.y1, b.y1)
                        if -1.5 <= gy <= 5.5:
                            v_parent[_v_find(i)] = _v_find(j)

            v_clusters: Dict[int, List[pymupdf.Rect]] = {}
            for i in v_indices:
                v_clusters.setdefault(_v_find(i), []).append(plot_glyphs[i])

            for cl in v_clusters.values():
                if len(cl) < 4:
                    continue
                u = pymupdf.Rect(cl[0])
                for g in cl[1:]:
                    u |= g
                if u.height >= 12.0 and 3.0 <= u.width <= 10.5 and u.height > u.width * 1.5:
                    clip_r = pymupdf.Rect(u.x0 - 2.0, u.y0 - 2.0, u.x1 + 2.0, u.y1 + 2.0)
                    pil_im = _render_clip_to_pil(clip_r, dpi=300, min_w=3.0, min_h=12.0)
                    if pil_im is None:
                        continue
                    pil_im = pil_im.rotate(-90, expand=True)
                    raw_ocr = " ".join(pytesseract.image_to_string(pil_im, config="--psm 7").strip().split()).strip("| ")
                    if _is_valid_vector_plot_label(raw_ocr):
                        f_sz = round(max(6.2, min(8.0, u.width * 1.05)), 2)
                        erase_l = [round(u.x0 - 1.0, 2), round(u.y0 - 1.0, 2), round(u.x1 + 1.0, 2), round(u.y1 + 1.0, 2)]
                        eq_blocks.append({
                            "id": f"p{page_num:03d}_eq{seq:03d}",
                            "page": page_num,
                            "type": "DIAGRAM_LABEL",
                            "bbox": erase_l,
                            "redact_bbox": erase_l,
                            "erase_rect": erase_l,
                            "skip_redact": True,
                            "erase_vector_drawings": True,
                            "rotation": 90,
                            "dir": [0.0, -1.0],
                            "origin": [round(u.x1 - 0.8, 2), round(u.y1, 2)],
                            "source_text": raw_ocr,
                            "translated_text": (tm_cache or {}).get(raw_ocr),
                            "orig_line_count": 1,
                            "source_char_count": len(raw_ocr),
                            "target_char_budget": int(round(len(raw_ocr) * TARGET_EXPANSION_BUDGET_RATIO)),
                            "font_category": "sans",
                            "orig_font_name": "ArialMT",
                            "font_size": f_sz,
                            "bold": False,
                            "italic": False,
                            "color": "#000000",
                            "align": "left",
                            "line_height": 1.15,
                            "first_line_indent": 0.0,
                            "protected_tokens": {},
                        })
                        seq += 1

    return eq_blocks


def annotate_inline_vector_underlines_and_strikethroughs(
    page: pymupdf.Page,
    page_blocks: List[Dict[str, Any]],
) -> int:
    """
    Detecta linhas horizontais vetoriais curtas (sublinhados e tachados/strikethroughs decorativos em diagramas/tabelas)
    e envolve automaticamente o texto correspondente em `<u>...</u>` ou `<s>...</s>` já durante a extração.
    Ignora barras de fração de equações display `(X.Y)` e blocos matemáticos (`<m>`, `<sub>`, `<sup>`, `=`).
    """
    if not page_blocks:
        return 0
    drawings = page.get_drawings()
    hlines: List[pymupdf.Rect] = []
    for d in drawings:
        dr = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        dcol = d.get("fill") or d.get("color")
        if dr.height <= 2.5 and 4.0 <= dr.width <= 200.0 and dcol and len(dcol) >= 3:
            hlines.append(dr)
    if not hlines:
        return 0

    # Coleta faixas verticais de equações numeradas (ex: "(2.27)") na margem direita para nunca marcar barra de fração como <s>/<u>
    eq_y_bands: List[tuple[float, float]] = []
    eq_num_re = re.compile(r"^\(\d+(?:\.\d+)+\)$")
    all_page_word_rects: List[pymupdf.Rect] = []
    try:
        for w in page.get_text("words"):
            wr = pymupdf.Rect(w[:4])
            all_page_word_rects.append(wr)
            wt = str(w[4] or "").strip()
            if float(w[0]) > page.rect.width * 0.70 and eq_num_re.match(wt):
                eq_y_bands.append((float(w[1]) - 16.0, float(w[3]) + 16.0))
    except Exception:
        pass

    tagged = 0
    for b in page_blocks:
        if int(b.get("orig_line_count", 1)) != 1:
            continue
        src = b.get("source_text") or ""
        if not src or "<u>" in src or "<s>" in src:
            continue
        if any(k in src for k in ("<m ", "<sub>", "<sup>", "=")):
            continue
        bx0, by0, bx1, by1 = b["bbox"]
        if any(ey0 <= by1 and by0 <= ey1 for ey0, ey1 in eq_y_bands):
            continue
        bw = max(1.0, bx1 - bx0)
        bh = max(1.0, by1 - by0)
        for hr in hlines:
            if hr.x0 < bx0 - 3.0 or hr.x1 > bx1 + 4.5:
                continue
            cov = min(bx1, hr.x1) - max(bx0, hr.x0)
            if cov < bw * 0.62:
                continue
            line_y = (hr.y0 + hr.y1) / 2.0
            # Se houver palavras tanto acima quanto abaixo de `hr`, trata-se de barra de fração matemática (não sublinhado/tachado)
            has_text_above = any(
                (min(r.x1, hr.x1) - max(r.x0, hr.x0)) > 6.0 and (line_y - 16.0) <= r.y0 < r.y1 <= (line_y + 2.0)
                for r in all_page_word_rects
            )
            has_text_below = any(
                (min(r.x1, hr.x1) - max(r.x0, hr.x0)) > 6.0 and (line_y - 2.0) <= r.y0 < r.y1 <= (line_y + 18.0)
                for r in all_page_word_rects
            )
            if has_text_above and has_text_below:
                continue
            if (by0 + bh * 0.25) <= line_y <= (by0 + bh * 0.70):
                b["source_text"] = f"<s>{src}</s>"
                tagged += 1
                break
            elif (by0 + bh * 0.72) <= line_y <= (by1 + 2.8):
                b["source_text"] = f"<u>{src}</u>"
                tagged += 1
                break
    return tagged


def _fit_circle_kasa(points: List[tuple[float, float]]) -> Optional[tuple[float, float, float, float]]:
    """
    Ajuste algébrico de círculo por mínimos quadrados (método de Kåsa) para N >= 6 pontos (x, y).
    Retorna (cx, cy, radius, max_radial_error) ou None se os pontos forem colineares.
    """
    import math

    n = len(points)
    if n < 6:
        return None
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n

    suu = suv = svv = suuu = svvv = suvv = svuu = 0.0
    for x, y in points:
        u = x - mx
        v = y - my
        uu = u * u
        vv = v * v
        suu += uu
        suv += u * v
        svv += vv
        suuu += uu * u
        svvv += vv * v
        suvv += u * vv
        svuu += v * uu

    det = suu * svv - suv * suv
    if abs(det) < 1e-6:
        return None

    uc = 0.5 * ((suuu + suvv) * svv - (svvv + svuu) * suv) / det
    vc = 0.5 * (suu * (svvv + svuu) - suv * (suuu + suvv)) / det
    cx = mx + uc
    cy = my + vc
    radii = [math.hypot(x - cx, y - cy) for x, y in points]
    r_mean = sum(radii) / n
    if r_mean <= 1.0:
        return None
    max_err = max(abs(r - r_mean) for r in radii)
    return (cx, cy, r_mean, max_err)


def detect_and_merge_circular_arc_blocks(
    page_blocks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Auto-detector universal de texto em anel/arco circular de 360°:
    Quando um diagrama contém N >= 8 blocos de 1 caractere rotacionados (dir != [1, 0])
    com mesmo tamanho de fonte e cor distribuídos ao longo de uma circunferência de raio R,
    funde-os automaticamente em um único bloco `DIAGRAM_LABEL` com metadados `"circular_arc"`.
    """
    import math

    if len(page_blocks) < 8:
        return page_blocks

    candidates_by_style: Dict[tuple[int, float, str], List[int]] = {}
    for idx, b in enumerate(page_blocks):
        if b.get("circular_arc"):
            continue
        plain = re.sub(r"<[^>]+>", "", str(b.get("source_text") or "")).strip()
        if len(plain) != 1:
            continue
        b_dir = b.get("dir") or [1.0, 0.0]
        if len(b_dir) == 2 and abs(float(b_dir[0]) - 1.0) < 0.05 and abs(float(b_dir[1])) < 0.05:
            continue
        key = (int(b.get("page", 1)), round(float(b.get("font_size", 10.0)), 1), str(b.get("color", "#000000")).lower())
        candidates_by_style.setdefault(key, []).append(idx)

    merged_indices_to_remove = set()
    new_arc_blocks: List[tuple[int, Dict[str, Any]]] = []

    for (_pnum, fsize, color), idxs in candidates_by_style.items():
        if len(idxs) < 8:
            continue
        pts: List[tuple[float, float]] = []
        for i in idxs:
            b = page_blocks[i]
            orig = b.get("origin")
            if orig and len(orig) == 2:
                pts.append((float(orig[0]), float(orig[1])))
            else:
                bx0, by0, bx1, by1 = b["bbox"]
                pts.append(((bx0 + bx1) / 2.0, (by0 + by1) / 2.0))

        fit = _fit_circle_kasa(pts)
        if not fit:
            continue
        cx, cy, radius, max_err = fit
        if not (15.0 <= radius <= 280.0) or max_err > max(4.5, radius * 0.14):
            continue

        # Ordena os caracteres pelo ângulo polar [-180°, +180°) e localiza a maior lacuna angular como início da frase
        char_items = []
        for i, (px, py) in zip(idxs, pts):
            ang_deg = math.degrees(math.atan2(py - cy, px - cx))
            ch = re.sub(r"<[^>]+>", "", str(page_blocks[i].get("source_text") or "")).strip()
            char_items.append((ang_deg, i, ch))
        char_items.sort(key=lambda t: t[0])

        m = len(char_items)
        gaps = []
        for k in range(m):
            a_curr = char_items[k][0]
            a_next = char_items[(k + 1) % m][0]
            diff = (a_next - a_curr) % 360.0
            gaps.append((diff, k))

        max_gap, max_k = max(gaps, key=lambda t: t[0])
        start_pos = (max_k + 1) % m
        ordered = [char_items[(start_pos + offset) % m] for offset in range(m)]

        step_angles = [
            ((ordered[k + 1][0] - ordered[k][0]) % 360.0)
            for k in range(m - 1)
        ]
        sorted_steps = sorted(step_angles)
        median_step = sorted_steps[len(sorted_steps) // 2] if sorted_steps else 12.0

        chars_with_spaces: List[str] = []
        for k, (_ang, _idx, ch) in enumerate(ordered):
            chars_with_spaces.append(ch)
            if k < m - 1 and step_angles[k] > max(median_step * 1.65, median_step + 4.5):
                chars_with_spaces.append(" ")

        reconstructed = "".join(chars_with_spaces).strip()
        if len(reconstructed) < 6:
            continue

        start_angle_deg = ordered[0][0]
        span_angle_deg = round(360.0 - max_gap + median_step * 0.8, 1)
        first_idx = ordered[0][1]
        base_b = dict(page_blocks[first_idx])
        all_bboxes = [page_blocks[i]["bbox"] for i in idxs]
        union_bbox = [
            round(min(bb[0] for bb in all_bboxes), 2),
            round(min(bb[1] for bb in all_bboxes), 2),
            round(max(bb[2] for bb in all_bboxes), 2),
            round(max(bb[3] for bb in all_bboxes), 2),
        ]
        base_b["type"] = "DIAGRAM_LABEL"
        base_b["source_text"] = reconstructed
        base_b["translated_text"] = None
        base_b["orig_line_count"] = 1
        base_b["source_char_count"] = len(reconstructed)
        base_b["target_char_budget"] = int(round(len(reconstructed) * TARGET_EXPANSION_BUDGET_RATIO))
        base_b["bbox"] = union_bbox
        base_b["redact_bbox"] = union_bbox
        base_b["dir"] = [1.0, 0.0]
        base_b["circular_arc"] = {
            "cx": round(cx, 2),
            "cy": round(cy, 2),
            "radius": round(radius, 2),
            "start_angle_deg": round(start_angle_deg, 1),
            "span_angle_deg": min(350.0, max(120.0, span_angle_deg)),
            "font_size": round(fsize, 2),
        }
        merged_indices_to_remove.update(idxs)
        new_arc_blocks.append((min(idxs), base_b))

    if not merged_indices_to_remove:
        return page_blocks

    insert_map = {pos: blk for pos, blk in new_arc_blocks}
    out_blocks: List[Dict[str, Any]] = []
    for idx, b in enumerate(page_blocks):
        if idx in insert_map:
            out_blocks.append(insert_map[idx])
        if idx not in merged_indices_to_remove:
            out_blocks.append(b)
    return out_blocks
