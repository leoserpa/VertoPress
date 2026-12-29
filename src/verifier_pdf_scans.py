"""Scanners determinísticos de PDF compilado (links internos, colisões de layout/glifos, invasão de margem, cabeçalhos/títulos e vazamento de inglês)."""
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont
import pymupdf

from .config import PDF_DICT_TEXT_FLAGS, PDF_EXTRACT_TEXT_FLAGS
from .font_manager import get_pillow_font_path
from .lang_detector import detect_mixed_language_prompt_or_box, detect_residual_english, is_lingua_available


def _is_nonempty_pdf(pdf_path: Optional[Path]) -> bool:
    """Retorna True somente quando o caminho existe como arquivo regular com tamanho > 0 bytes."""
    if not pdf_path:
        return False
    p = Path(pdf_path)
    return p.is_file() and p.stat().st_size > 0


def _is_effectively_empty_translation(trn: str) -> bool:
    """Retorna True para blocos apagados/omitidos ou compostos apenas por caracteres zero-width."""
    s = (trn or "").strip()
    if s in ("", "[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
        return True
    plain = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"[\s\u200b\u200c\u200d\ufeff\u2060]+", "", plain) == ""


def verify_internal_pdf_links(pdf_path: Path) -> Dict[str, Any]:
    """
    Valida deterministicamente 100% dos links internos (`LINK_GOTO`) e marcadores do Sumário (`doc.get_toc()`)
    no PDF final compilado, garantindo que todos apontem para índices de páginas existentes (`0 <= page < len(doc)`).
    """
    if not _is_nonempty_pdf(pdf_path):
        return {"total_internal_links": 0, "broken_internal_links": [], "total_toc_bookmarks": 0, "broken_toc_bookmarks": []}

    broken_links: List[Dict[str, Any]] = []
    broken_toc: List[Dict[str, Any]] = []
    total_internal = 0
    total_toc = 0

    with pymupdf.open(str(pdf_path)) as doc:
        num_pages = len(doc)
        for p_idx in range(num_pages):
            page = doc[p_idx]
            for lnk in page.get_links():
                if lnk.get("kind") == pymupdf.LINK_GOTO:
                    total_internal += 1
                    dest_page = int(lnk.get("page", -1))
                    if not (0 <= dest_page < num_pages):
                        broken_links.append({
                            "source_page": p_idx + 1,
                            "target_page_0based": dest_page,
                            "total_pages": num_pages,
                        })
        for idx, item in enumerate(doc.get_toc(simple=True)):
            total_toc += 1
            dest_pnum = int(item[2])
            if not (1 <= dest_pnum <= num_pages):
                broken_toc.append({
                    "toc_index": idx,
                    "title": item[1],
                    "target_page_1based": dest_pnum,
                    "total_pages": num_pages,
                })

    return {
        "total_internal_links": total_internal,
        "broken_internal_links": broken_links,
        "total_toc_bookmarks": total_toc,
        "broken_toc_bookmarks": broken_toc,
    }


def scan_compiled_pdf_for_layout_collisions(
    output_pdf: Path,
    source_pdf: Path,
    all_blocks: List[Dict[str, Any]],
    start_page: int = 1,
) -> Dict[str, Any]:
    """
    Auditoria geométrica e visual automatizada sobre o PDF compilado:
    1. `callout_badge_collisions`: verifica se algum bloco traduzido não-branco invadiu/apagou
       dígitos brancos de chamada dentro de círculos escuros (ex: ❶ ❷ ❸ com color=0xffffff).
    2. `block_bbox_overlaps`: verifica se dois blocos traduzidos na mesma página têm bboxes que se sobrepõem (> 3.0 pt²).
    """
    callout_collisions: List[Dict[str, Any]] = []
    block_overlaps: List[Dict[str, Any]] = []

    if not output_pdf.exists() or not source_pdf.exists():
        return {"callout_badge_collisions": [], "block_bbox_overlaps": []}

    blocks_by_page: Dict[int, List[Dict[str, Any]]] = {}
    for b in all_blocks:
        src_p = (b.get("source_text") or "").strip()
        trn_p = (b.get("translated_text") or "").strip()
        if _is_effectively_empty_translation(trn_p) or b.get("skip_redact") or (src_p and trn_p == src_p and "<" not in src_p):
            continue
        blocks_by_page.setdefault(int(b["page"]), []).append(b)

    if not _is_nonempty_pdf(source_pdf) or not _is_nonempty_pdf(output_pdf):
        return {"callout_badge_collisions": [], "block_bbox_overlaps": []}

    src_doc = pymupdf.open(str(source_pdf))
    out_doc = None
    try:
        out_doc = pymupdf.open(str(output_pdf))
        is_sliced_pdf = (start_page > 1 and len(out_doc) < len(src_doc))
        for pnum, pblocks in sorted(blocks_by_page.items()):
            if not (1 <= pnum <= len(src_doc)):
                continue
            # Ignora capa e quarta-capa (páginas de arte de fundo escuro com texto branco normal)
            if pnum in (1, len(src_doc)):
                continue

            src_page = src_doc[pnum - 1]
            pd = src_page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)

            # 1. Coleta dígitos/rótulos brancos curtos (callouts ❶ ❷ ❸) no PDF original
            white_callouts: List[Tuple[str, pymupdf.Rect]] = []
            for rb in pd.get("blocks", []):
                if rb.get("type") != 0:
                    continue
                for rl in rb.get("lines", []):
                    for sp in rl.get("spans", []):
                        stxt = (sp.get("text") or "").strip()
                        is_badge_token = bool(
                            stxt
                            and len(stxt) <= 3
                            and (not stxt.isalpha() or len(stxt) == 1)
                        )
                        if is_badge_token and int(sp.get("color", 0)) == 0xFFFFFF:
                            white_callouts.append((stxt, pymupdf.Rect(sp["bbox"])))

            # Audita colisões de callout contra os glifos efetivamente renderizados no PDF compilado
            t_idx = (pnum - start_page) if is_sliced_pdf else (pnum - 1)
            if white_callouts and 0 <= t_idx < len(out_doc):
                out_pd = out_doc[t_idx].get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
                out_nonwhite_spans: List[Tuple[str, pymupdf.Rect]] = []
                out_white_spans: List[Tuple[str, pymupdf.Rect]] = []
                for orb in out_pd.get("blocks", []):
                    if orb.get("type") != 0:
                        continue
                    for orl in orb.get("lines", []):
                        for osp in orl.get("spans", []):
                            otxt = (osp.get("text") or "").strip()
                            if not otxt:
                                continue
                            orect = pymupdf.Rect(osp["bbox"])
                            if int(osp.get("color", 0)) == 0xFFFFFF:
                                out_white_spans.append((otxt, orect))
                            else:
                                out_nonwhite_spans.append((otxt, orect))

                for wtxt, wrect in white_callouts:
                    # Verifica se algum bloco não-branco traduzido sobrepôs o callout OU o apagou no PDF final
                    hit_block_id = None
                    for b in pblocks:
                        if (b.get("color") or "").lower() == "#ffffff":
                            continue
                        brect = pymupdf.Rect(b.get("redact_bbox", b["bbox"]))
                        inter_b = brect & wrect
                        if not inter_b.is_empty and (inter_b.width * inter_b.height) >= 1.5:
                            hit_block_id = b["id"]
                            break
                    callout_still_present = any(
                        otxt == wtxt and not (orect & wrect).is_empty
                        for otxt, orect in out_white_spans
                    )
                    overwritten_by_rendered = any(
                        not (orect & wrect).is_empty and ((orect & wrect).width * (orect & wrect).height) >= 1.5
                        for _, orect in out_nonwhite_spans
                    )
                    if overwritten_by_rendered or (hit_block_id is not None and not callout_still_present):
                        callout_collisions.append({
                            "page": pnum,
                            "block_id": hit_block_id or "rendered_span",
                            "callout_text": wtxt,
                            "callout_bbox": [round(x, 1) for x in wrect],
                        })

            # 2. Colisão entre blocos traduzidos da mesma página (mesma direção de texto)
            n_b = len(pblocks)
            b_boxes = [tuple(float(v) for v in b["bbox"]) for b in pblocks]
            b_dirs = [b.get("dir", [1.0, 0.0]) for b in pblocks]
            for i in range(n_b):
                bi = pblocks[i]
                ax0, ay0, ax1, ay1 = b_boxes[i]
                if ax1 <= ax0 or ay1 <= ay0:
                    continue
                di = b_dirs[i]
                area_a = max(1.0, (ax1 - ax0) * (ay1 - ay0))
                for j in range(i + 1, n_b):
                    if di != b_dirs[j]:
                        continue
                    bx0, by0, bx1, by1 = b_boxes[j]
                    if bx1 <= bx0 or by1 <= by0:
                        continue
                    iw = min(ax1, bx1) - max(ax0, bx0)
                    if iw <= 2.5:
                        continue
                    ih = min(ay1, by1) - max(ay0, by0)
                    if ih <= 2.5:
                        continue
                    area = iw * ih
                    min_a = min(area_a, max(1.0, (bx1 - bx0) * (by1 - by0)))
                    if area / min_a >= 0.22:
                        bj = pblocks[j]
                        block_overlaps.append({
                            "page": pnum,
                            "block_a": bi["id"],
                            "block_b": bj["id"],
                            "overlap_area_pt2": round(area, 1),
                        })
    finally:
        src_doc.close()
        if out_doc is not None:
            out_doc.close()

    return {
        "callout_badge_collisions": callout_collisions,
        "block_bbox_overlaps": block_overlaps,
    }


def scan_compiled_pdf_for_missing_rendered_blocks(
    output_pdf: Path,
    all_blocks: List[Dict[str, Any]],
    start_page: int = 1,
) -> List[Dict[str, Any]]:
    """
    Auditor de Glifos Renderizados no PDF Compilado:
    Verifica se 100% dos blocos traduzidos (não-marca-d'água) possuem de fato caracteres/palavras
    renderizados dentro da sua `bbox` no PDF final após `apply_redactions()`.
    Detecta imediatamente qualquer rótulo apagado por redaction vizinha (como 'Id: C001' ou 'API').
    """
    missing_rendered: List[Dict[str, Any]] = []
    if not output_pdf or not output_pdf.exists():
        return missing_rendered

    blocks_by_page: Dict[int, List[Dict[str, Any]]] = {}
    for b in all_blocks:
        trn = (b.get("translated_text") or "").strip()
        if _is_effectively_empty_translation(trn):
            continue
        blocks_by_page.setdefault(int(b["page"]), []).append(b)

    if not _is_nonempty_pdf(output_pdf):
        return []

    doc = pymupdf.open(str(output_pdf))
    try:
        max_block_page = max(blocks_by_page.keys(), default=0)
        is_sliced_pdf = (start_page > 1 and len(doc) < max_block_page)
        for pnum, pblocks in sorted(blocks_by_page.items()):
            t_idx = (pnum - start_page) if is_sliced_pdf else (pnum - 1)
            if not (0 <= t_idx < len(doc)):
                continue
            page = doc[t_idx]
            words = page.get_text("words", flags=PDF_EXTRACT_TEXT_FLAGS)
            word_entries = [
                (float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip())
                for w in words
                if float(w[0]) < float(w[2]) and float(w[1]) < float(w[3]) and str(w[4]).strip()
            ]

            for b in pblocks:
                bx0, by0, bx1, by1 = b["bbox"]
                b_dir = b.get("dir", [1.0, 0.0])
                is_rot = abs(float(b_dir[0]) - 1.0) > 0.05 or abs(float(b_dir[1])) > 0.05
                pad = 12.0 if is_rot else 3.5
                px0, py0, px1, py1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + pad
                hit_words = [
                    wtxt
                    for wx0, wy0, wx1, wy1, wtxt in word_entries
                    if px0 < wx1 and px1 > wx0 and py0 < wy1 and py1 > wy0
                ]
                raw_tr_html = re.sub(r"<br\s*/?>", " ", str(b.get("translated_text") or ""), flags=re.IGNORECASE)
                plain_tr = re.sub(r"<[^>]+>", "", raw_tr_html).strip()
                plain_tr = plain_tr.replace("\u00ad", "")

                rendered_ok = False
                if hit_words:
                    # Confirma correspondência textual real para evitar que uma palavra vizinha mascare um bloco apagado
                    expected_toks = [
                        tok.lower()
                        for tok in re.findall(r"[A-Za-zÀ-ÿ0-9]{2,}", plain_tr)
                    ]
                    if not expected_toks:
                        rendered_ok = True
                    else:
                        joined_hits = " ".join(hit_words).replace("\u00ad", "").replace("-\n", "").replace("- ", "").lower()
                        hit_toks = set(re.findall(r"[A-Za-zÀ-ÿ0-9]{2,}", joined_hits))
                        rendered_ok = any(
                            (et in hit_toks)
                            or (len(et) >= 3 and et in joined_hits)
                            or (len(et) >= 4 and et[:4] in joined_hits)
                            for et in expected_toks[:8]
                        )
                if not rendered_ok:
                    missing_rendered.append({
                        "page": pnum,
                        "block_id": b["id"],
                        "bbox": [round(x, 1) for x in b["bbox"]],
                        "translated_text": plain_tr[:80],
                    })
    finally:
        doc.close()

    return missing_rendered


def scan_compiled_pdf_for_glyph_overlaps(
    pdf_path: Path,
    pages: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Varre os glifos reais renderizados no PDF traduzido compilado em busca de colisões visuais
    entre linhas horizontais distintas (sobreposição vertical > 42% da altura da linha ou texto duplicado sobreposto).
    Ignora rótulos rotacionados/diagonais, arte ASCII puramente não-alfanumérica e delimitadores matemáticos gigantes.
    """
    if not _is_nonempty_pdf(pdf_path):
        return []
    overlaps: List[Dict[str, Any]] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        target_indices = [p - 1 for p in pages if 1 <= p <= len(doc)] if pages else list(range(len(doc)))
        for pno in target_indices:
            p = doc[pno]
            d = p.get_text("dict", flags=PDF_DICT_TEXT_FLAGS)
            lines = []
            for b in d.get("blocks", []):
                if b.get("type") != 0:
                    continue
                for ln in b.get("lines", []):
                    ldir = ln.get("dir", (1.0, 0.0))
                    if abs(float(ldir[0]) - 1.0) > 0.05 or abs(float(ldir[1])) > 0.05:
                        continue
                    txt = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
                    is_toc_dots = bool(re.fullmatch(r"[\.\s]{5,}", txt))
                    if not txt or (not any(c.isalnum() for c in txt) and not is_toc_dots):
                        continue
                    x0, y0, x1, y1 = (float(v) for v in ln["bbox"])
                    w = x1 - x0
                    h = y1 - y0
                    if w < 2.0 or h < 2.0 or h > 16.5:
                        continue
                    fsize = float(ln["spans"][0].get("size", 10.0)) if ln.get("spans") else 10.0
                    lines.append((x0, y0, x1, y1, w, h, txt, fsize))
            n_lines = len(lines)
            for i in range(n_lines):
                x0_1, y0_1, x1_1, y1_1, w1, h1, t1, s1 = lines[i]
                for j in range(i + 1, n_lines):
                    x0_2, y0_2, x1_2, y1_2, w2, h2, t2, s2 = lines[j]
                    if abs(s1 - s2) > 3.5:
                        continue
                    iw = min(x1_1, x1_2) - max(x0_1, x0_2)
                    if iw <= 0.0:
                        continue
                    ih = min(y1_1, y1_2) - max(y0_1, y0_2)
                    if ih <= 0.0:
                        continue
                    min_h = h1 if h1 < h2 else h2
                    min_w = w1 if w1 < w2 else w2
                    if ih > min_h * 0.42 and iw > min(12.0, min_w * 0.35):
                        # Ignora sobreposição natural de limites sobrescritos/subscritos (ex.: 'd', 'i=1', 'n')
                        # encostados na caixa alta de operadores matemáticos grandes (∑, ∏, ∫, ∮, √).
                        big_ops = "∑∏∫∮√"
                        is_math_limit_pair = (
                            (any(op in t1 for op in big_ops) and len(t2) <= 4 and w2 <= 16.0)
                            or (any(op in t2 for op in big_ops) and len(t1) <= 4 and w1 <= 16.0)
                        )
                        if is_math_limit_pair:
                            continue
                        # Ignora também pares puros de subscrito/sobrescrito/fração em equações matemáticas
                        # originais intocadas (ex.: 'h(1)' <-> '2', '|V|' <-> 'k=1 C(wk) + |V|', '1' <-> 'N .')
                        _has_pt_word1 = bool(re.search(r"[a-záéíóúâêôãõç]{4,}", t1))
                        _has_pt_word2 = bool(re.search(r"[a-záéíóúâêôãõç]{4,}", t2))
                        _is_math_prob_frac = (
                            bool(re.search(r"[pP]\s*\(|[C]\s*\(|=", t1))
                            and bool(re.search(r"[C]\s*\(", t2))
                            and not re.search(r"[áéíóúâêôãõç]", t1 + t2)
                        )
                        if _is_math_prob_frac or (not _has_pt_word1 and not _has_pt_word2):
                            _tiny_math_1 = len(t1) <= 5 and w1 <= 24.0
                            _tiny_math_2 = len(t2) <= 5 and w2 <= 24.0
                            _math_expr_1 = bool(re.search(r"[=+\-*/|(){}\[\]≤≥≈≠∈∑∏∫]|k=1|i=1|N\s*=1", t1))
                            _math_expr_2 = bool(re.search(r"[=+\-*/|(){}\[\]≤≥≈≠∈∑∏∫]|k=1|i=1|N\s*=1", t2))
                            _frac_pair = _math_expr_1 and _math_expr_2 and ("(" in t1 or "(" in t2) and (")" in t1 or ")" in t2)
                            if (_tiny_math_1 and (_math_expr_2 or len(t2) <= 20)) or (_tiny_math_2 and (_math_expr_1 or len(t1) <= 20)) or _frac_pair:
                                continue
                        overlaps.append({
                            "page": pno + 1,
                            "line_1": t1[:60],
                            "line_2": t2[:60],
                            "bbox_1": [round(x0_1, 1), round(y0_1, 1), round(x1_1, 1), round(y1_1, 1)],
                            "bbox_2": [round(x0_2, 1), round(y0_2, 1), round(x1_2, 1), round(y1_2, 1)],
                            "overlap_h": round(ih, 2),
                            "overlap_w": round(iw, 2),
                        })
    finally:
        doc.close()
    return overlaps


def _collect_single_page_stroke_and_box_crossings(
    page: pymupdf.Page,
    pnum: int,
) -> List[Dict[str, Any]]:
    """Extrai escapes de caixas com borda e cortes de linhas de grade verticais/horizontais em uma página."""
    hits: List[Dict[str, Any]] = []
    pw, ph = float(page.rect.width), float(page.rect.height)
    v_rules: List[Tuple[float, float, float]] = []
    h_rules: List[Tuple[float, float, float]] = []
    stroked_boxes: List[pymupdf.Rect] = []

    for d in page.get_drawings() or []:
        stroke = d.get("color")
        s_width = float(d.get("width") or 0.0)
        if not isinstance(stroke, (tuple, list)) or len(stroke) < 3 or s_width < 0.20:
            continue
        if min(float(stroke[0]), float(stroke[1]), float(stroke[2])) >= 0.94:
            continue
        raw_r = d.get("rect")
        if raw_r is None:
            continue
        rx0, ry0, rx1, ry1 = float(raw_r[0]), float(raw_r[1]), float(raw_r[2]), float(raw_r[3])
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw > pw * 0.90 and rh > ph * 0.85:
            continue
        if ph > 0 and (ry1 < ph * 0.075 or ry0 > ph * 0.925):
            continue

        items = d.get("items") or []
        if rw <= 2.5 and rh >= 18.0:
            v_rules.append(((rx0 + rx1) * 0.5, ry0, ry1))
            continue
        if rh <= 2.5 and 75.0 <= rw <= pw * 0.92:
            h_rules.append((rx0, rx1, (ry0 + ry1) * 0.5))
            continue
        if 24.0 <= rw <= pw * 0.88 and 14.0 <= rh <= ph * 0.80:
            has_rect = any(it and it[0] == "re" for it in items)
            line_cnt = sum(1 for it in items if it and it[0] == "l")
            if has_rect or (bool(d.get("closePath")) and line_cnt >= 3):
                stroked_boxes.append(pymupdf.Rect(rx0, ry0, rx1, ry1))

    if not v_rules and not h_rules and not stroked_boxes:
        return hits

    # Ordena caixas da menor área para a maior para associar o texto sempre ao contêiner folha mais interno
    stroked_boxes.sort(key=lambda r: r.width * r.height)

    pd = page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
    horiz_lines: List[Tuple[float, float, float, float, str]] = []
    for rb in pd.get("blocks", []):
        if rb.get("type") != 0:
            continue
        for rl in rb.get("lines", []):
            ldir = rl.get("dir", (1.0, 0.0))
            if abs(float(ldir[0]) - 1.0) > 0.05 or abs(float(ldir[1])) > 0.05:
                continue
            ltxt = "".join(s.get("text", "") for s in rl.get("spans", [])).strip()
            if not ltxt or not any(ch.isalnum() for ch in ltxt):
                continue
            lx0, ly0, lx1, ly1 = (float(v) for v in rl["bbox"])
            if (lx1 - lx0) >= 6.0 and 4.0 <= (ly1 - ly0) <= 24.0:
                horiz_lines.append((lx0, ly0, lx1, ly1, ltxt))

    # A) Escape pela borda direita de caixas fechadas (`box_border_escape`) + C) Corte de linha horizontal de tabela
    for lx0, ly0, lx1, ly1, ltxt in horiz_lines:
        l_cy = (ly0 + ly1) * 0.5
        lh = ly1 - ly0
        lw = lx1 - lx0
        for box in stroked_boxes:
            if (
                box.x0 + 1.5 <= lx0 <= box.x1 - 10.0
                and box.y0 + 1.5 <= l_cy <= box.y1 - 1.5
                and (min(lx1, box.x1) - lx0) >= 12.0
            ):
                if lx1 > box.x1 + 2.5:
                    hits.append({
                        "page": pnum,
                        "kind": "box_border_escape",
                        "text": ltxt[:70],
                        "text_bbox": [round(lx0, 1), round(ly0, 1), round(lx1, 1), round(ly1, 1)],
                        "box_rect": [round(box.x0, 1), round(box.y0, 1), round(box.x1, 1), round(box.y1, 1)],
                    })
                break

        for hx0, hx1, hy in h_rules:
            rule_w = hx1 - hx0
            # Garante que a linha horizontal é uma grade/divisória larga (>= 75pt e >= largura da linha + 25pt),
            # jamais um sublinhado `<u>` ou tachado `<s>` inline desenhado sobre o próprio span!
            if rule_w < max(75.0, lw + 25.0):
                continue
            if lx0 >= hx0 - 4.0 and lx1 <= hx1 + 4.0 and (ly0 + lh * 0.28) <= hy <= (ly1 - lh * 0.28):
                hits.append({
                    "page": pnum,
                    "kind": "horizontal_rule_crossing",
                    "text": ltxt[:70],
                    "text_bbox": [round(lx0, 1), round(ly0, 1), round(lx1, 1), round(ly1, 1)],
                    "rule_y": round(hy, 1),
                })
                break

    # B) Palavra individual atravessando divisória vertical de coluna de tabela (`vertical_rule_crossing`)
    if v_rules:
        for w in page.get_text("words") or []:
            wx0, wy0, wx1, wy1, wtxt = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4] or "").strip()
            if (wx1 - wx0) < 8.0 or (wy1 - wy0) > 22.0 or not any(ch.isalnum() for ch in wtxt):
                continue
            # Ignora palavras pertencentes a linhas rotacionadas: exige que caiba em alguma horiz_line
            if not any(
                wx0 >= hlx0 - 2.0 and wx1 <= hlx1 + 2.0 and wy0 >= hly0 - 2.0 and wy1 <= hly1 + 2.0
                for hlx0, hly0, hlx1, hly1, _ in horiz_lines
            ):
                continue
            for vx, vy0, vy1 in v_rules:
                if (wy0 + 1.5) >= (vy0 - 1.0) and (wy1 - 1.5) <= (vy1 + 1.0) and wx0 <= (vx - 2.2) and wx1 >= (vx + 2.2):
                    hits.append({
                        "page": pnum,
                        "kind": "vertical_rule_crossing",
                        "text": wtxt[:50],
                        "text_bbox": [round(wx0, 1), round(wy0, 1), round(wx1, 1), round(wy1, 1)],
                        "rule_x": round(vx, 1),
                    })
                    break

    return hits


def scan_compiled_pdf_for_stroke_and_box_crossings(
    compiled_pdf: Path,
    source_pdf: Optional[Path] = None,
    start_page: int = 1,
    end_page: Optional[int] = None,
    pages: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Detector pós-build de invasão de bordas de caixas vetoriais e grades de tabelas:
    - `box_border_escape`: texto traduzido que começa dentro de uma caixa com borda e vaza pela parede direita.
    - `vertical_rule_crossing`: palavra cortada ao meio por uma linha vertical de coluna de tabela.
    - `horizontal_rule_crossing`: linha de texto cortada ao meio por uma divisória horizontal de tabela
      (excluindo sublinhados `<u>` e tachados `<s>` inline).
    Quando `source_pdf` é informado, descarta cruzamentos que já existiam identicamente no PDF original.
    """
    if not _is_nonempty_pdf(compiled_pdf):
        return []

    crossings: List[Dict[str, Any]] = []
    comp_doc = pymupdf.open(str(compiled_pdf))
    orig_doc = pymupdf.open(str(source_pdf)) if (source_pdf is not None and _is_nonempty_pdf(source_pdf)) else None
    try:
        total = len(comp_doc)
        is_sliced_partial = bool(end_page is not None and start_page > 1 and total == (end_page - start_page + 1))
        page_offset = (start_page - 1) if is_sliced_partial else 0
        if pages is not None:
            page_indices = [
                (int(p) - page_offset) - 1
                for p in sorted(set(pages))
                if 1 <= (int(p) - page_offset) <= total
            ]
        elif is_sliced_partial:
            page_indices = list(range(total))
        else:
            p_end = min(total, end_page) if end_page is not None else total
            page_indices = list(range(max(0, start_page - 1), p_end))

        for p_idx in page_indices:
            pnum = p_idx + 1 + page_offset
            # Pula capa inicial em livros completos (> 2 páginas) onde artes sobrepostas são intencionais
            if total > 2 and pnum == 1:
                continue
            page_hits = _collect_single_page_stroke_and_box_crossings(comp_doc[p_idx], pnum)
            if not page_hits:
                continue
            if orig_doc is not None and 1 <= pnum <= len(orig_doc):
                orig_hits = _collect_single_page_stroke_and_box_crossings(orig_doc[pnum - 1], pnum)
                if orig_hits:
                    def _geom_sig_and_overhang(h: Dict[str, Any]) -> Tuple[Tuple[Any, ...], float]:
                        tb = h["text_bbox"]
                        k = h["kind"]
                        if k == "box_border_escape":
                            br = h.get("box_rect") or [0.0, 0.0, 0.0, 0.0]
                            anchor = round(float(br[2]) / 4.0)
                            overhang = max(0.0, float(tb[2]) - float(br[2]))
                        elif k == "vertical_rule_crossing":
                            anchor = round(float(h.get("rule_x") or 0.0) / 4.0)
                            overhang = float(tb[2]) - float(tb[0])
                        else:
                            anchor = round(float(h.get("rule_y") or 0.0) / 4.0)
                            overhang = 0.0
                        return (k, round(float(tb[0]) / 6.0), round(float(tb[1]) / 6.0), anchor), overhang

                    orig_overhang_by_geom: Dict[Tuple[Any, ...], float] = {}
                    for oh in orig_hits:
                        sig, ov = _geom_sig_and_overhang(oh)
                        orig_overhang_by_geom[sig] = max(orig_overhang_by_geom.get(sig, 0.0), ov)

                    filtered_hits: List[Dict[str, Any]] = []
                    for ch in page_hits:
                        sig, ov = _geom_sig_and_overhang(ch)
                        if sig in orig_overhang_by_geom and ov <= orig_overhang_by_geom[sig] + 4.0:
                            continue
                        filtered_hits.append(ch)
                    page_hits = filtered_hits
            crossings.extend(page_hits)
    finally:
        comp_doc.close()
        if orig_doc is not None:
            orig_doc.close()
    return crossings


def scan_compiled_pdf_for_margin_overflows(
    pdf_path: Path,
    min_margin_pt: float = 8.0,
    pages: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Varre os glifos reais renderizados no PDF traduzido compilado para verificar se alguma linha
    de texto ultrapassou os limites laterais seguros da página (`x0 < min_margin_pt` ou `x1 > page.rect.width - min_margin_pt`).
    """
    if not _is_nonempty_pdf(pdf_path):
        return []
    overflows: List[Dict[str, Any]] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        target_indices = [p - 1 for p in pages if 1 <= p <= len(doc)] if pages else list(range(len(doc)))
        for pno in target_indices:
            p = doc[pno]
            pw = float(p.rect.width)
            max_x = pw - min_margin_pt
            d = p.get_text("dict", flags=PDF_DICT_TEXT_FLAGS)
            for b in d.get("blocks", []):
                if b.get("type") != 0:
                    continue
                for ln in b.get("lines", []):
                    txt = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
                    if not txt or not any(c.isalnum() for c in txt):
                        continue
                    x0, y0, x1, y1 = (float(v) for v in ln["bbox"])
                    if x0 < min_margin_pt or x1 > max_x:
                        overflows.append({
                            "page": pno + 1,
                            "text": txt[:70],
                            "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                            "page_width": round(pw, 1),
                        })
    finally:
        doc.close()
    return overflows


_PT_OR_TECH_SHORT_ACRONYMS = {
    "A", "E", "O", "AS", "OS", "DA", "DE", "DO", "EM", "NA", "NO", "OU", "UM", "SE", "AO", "POR", "COM", "SEM", "SOB", "PARA", "DOS", "DAS", "NAS", "NOS", "PELO", "PELA",
    "IA", "AI", "ML", "DL", "UI", "UX", "IO", "ID", "DB", "BI", "CI", "CD", "QA", "IT", "OS", "IP", "VM", "PR", "DR",
    "API", "SQL", "LLM", "RAG", "GPU", "CPU", "TPU", "SDK", "CLI", "ETL", "ELT", "ELT", "NLP", "OCR", "PDF", "URL", "URI", "XML", "CSV", "TSV", "JWT", "SSO", "IAM", "VPC", "DNS", "CDN", "SLA", "SLO", "KPI", "ROI", "CDC", "DLT", "UDF", "UDAF", "MCP", "RLS", "CLS", "PII", "PHI", "SOC", "HIPAA", "GDPR", "LGPD", "OLTP", "OLAP", "ACID", "JSON", "YAML", "HTML", "HTTP", "HTTPS", "REST", "GRPC", "ODBC", "JDBC", "RBAC", "ABAC", "CUDA", "ONNX", "LLMS", "APIS", "GPUS", "CPUS", "APPS", "GENAI", "MLOPS", "LLMO", "AIOPS", "DEVOPS", "FINOPS", "MLFLOW", "PYSPARK", "SPARK", "DELTA", "RAY", "REACT",
}

_UNTRANSLATED_EXACT_HEADINGS = {
    "conclusion", "introduction", "pre-training", "pretraining", "summary", "overview",
    "references", "acknowledgments", "acknowledgements", "preface", "foreword", "appendix",
    "index", "table of contents", "contents", "about the author", "about the authors",
    "about the technical reviewer", "about the technical reviewers", "next steps",
    "key takeaways", "best practices", "getting started", "architecture", "evaluation",
    "deployment", "monitoring", "security", "governance", "prerequisites",
    "troubleshooting", "recommendations", "limitations", "future work", "motivation",
    "background", "methodology", "implementation", "results", "discussion",
    "custom llm", "further reading", "wrapping up", "exercises",
}

_UNTRANSLATED_HEADING_CUE_RE = re.compile(
    r"\b("
    r"what\s+is|how\s+to|why\s+use|why\s+does|when\s+to|where\s+to|"
    r"custom\s+llm|app\s+authorization|user\s+authorization|"
    r"chapter\s+\d+|section\s+\d+|part\s+[ivxlcdm\d]+|"
    r"from\s+[a-z]+\s+to\s+[a-z]+|getting\s+started|working\s+with|"
    r"building\s+[a-z]+|understanding\s+[a-z]+|introducing\s+[a-z]+|"
    r"using\s+[a-z]+\s+for|best\s+practices|key\s+takeaways|next\s+steps|"
    r"praise\s+for|about\s+the\s+authors?|table\s+of\s+contents"
    r")\b",
    re.IGNORECASE,
)

_UNTRANSLATED_HEADER_RE = re.compile(
    r"^\s*(?:CHAPTER\s+\d+\b|ABOUT\s+THE\s+AUTHORS?\b|TABLE\s+OF\s+CONTENTS\b|PRAISE\s+FOR\b|INDEX(?:\s+\d+)?\s*$)",
    re.IGNORECASE,
)

_CODE_LINE_IN_TOP_RE = re.compile(
    r"(?:==|!=|<=|>=|->|::|\s=\s|\w\.\w+\(|^\s*from\s+\S+\s+import\s|\b(?:def|class|import|return|SELECT|CREATE|INSERT)\s)"
)

_UNTRANSLATED_CAPTION_RE = re.compile(
    r"^\s*(?:Figure|Table|Listing|Example)\s+[A-Z0-9]+(?:[.\-–]\d+)?(?:\s*[.:]\s+\S|\s+[A-Z][a-z]+)",
)


def scan_compiled_pdf_for_heading_and_header_defects(
    source_pdf: Path,
    compiled_pdf: Path,
    start_page: int = 1,
    pages: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Auditor diferencial `source_pdf` × `compiled_pdf` (100% offline, custo zero de IA):
    1. Detecta cabeçalhos correntes mutilados por `/ActualText` (ex: `BOU HE HORS`, `ON DATABR KS`, `Sumário EN S`)
       ou deixados em inglês (`CHAPTER 2 ...`, `ABOUT THE AUTHORS`).
    2. Detecta títulos curtos não traduzidos (`Pre-Training`, `Conclusion`, `Custom LLM`, `What Is Ray?`)
       que escapam ao detector de prosa por terem menos de 3 stopwords inglesas.
    Quando `pages` é informado, audita e limita apenas essas páginas antes do teto de 40 ocorrências.
    """
    broken_headers: List[Dict[str, Any]] = []
    untranslated_headings: List[Dict[str, Any]] = []
    pages_filter = {int(p) for p in pages} if pages else None

    with pymupdf.open(str(source_pdf)) as sdoc, pymupdf.open(str(compiled_pdf)) as tdoc:
        total_t = len(tdoc)
        for idx in range(total_t):
            pnum = start_page + idx if total_t < len(sdoc) else (idx + 1)
            if not (1 <= pnum <= len(sdoc)):
                continue
            if pages_filter is not None and pnum not in pages_filter:
                continue
            spage = sdoc[pnum - 1]
            tpage = tdoc[idx]

            sdict = spage.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
            tdict = tpage.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)

            orig_header_words: set = set()
            orig_headings_norm: set = set()
            for blk in sdict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for ln in blk.get("lines", []):
                    ltxt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                    if not ltxt:
                        continue
                    y0 = float(ln["bbox"][1])
                    max_sz = max((float(sp.get("size", 10.0)) for sp in ln.get("spans", [])), default=10.0)
                    is_bold = any(bool(sp.get("flags", 0) & 16) or "bold" in str(sp.get("font", "")).lower() for sp in ln.get("spans", []))
                    if y0 < 85.0 and max_sz <= 12.2:
                        for w in re.findall(r"[A-Za-z]{4,}", ltxt):
                            orig_header_words.add(w.upper())
                    if max_sz >= 12.0 or (is_bold and len(ltxt.split()) <= 10 and max_sz >= 10.0):
                        norm = re.sub(r"\s+", " ", ltxt).strip().lower()
                        if len(norm) >= 4:
                            orig_headings_norm.add(norm)

            for blk in tdict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for ln in blk.get("lines", []):
                    ltxt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                    if not ltxt:
                        continue
                    y0 = float(ln["bbox"][1])
                    max_sz = max((float(sp.get("size", 10.0)) for sp in ln.get("spans", [])), default=10.0)
                    is_bold = any(bool(sp.get("flags", 0) & 16) or "bold" in str(sp.get("font", "")).lower() for sp in ln.get("spans", []))

                    # 1. Cabeçalhos correntes (y0 < 85)
                    header_flagged = False
                    if y0 < 85.0 and max_sz <= 12.2 and not _CODE_LINE_IN_TOP_RE.search(ltxt):
                        if _UNTRANSLATED_HEADER_RE.match(ltxt):
                            broken_headers.append({
                                "page": pnum,
                                "kind": "untranslated_header",
                                "text": ltxt[:100],
                            })
                            header_flagged = True
                        elif orig_header_words:
                            caps_tokens = re.findall(r"\b[A-Z]{2,}\b", ltxt)
                            trunc_hits = []
                            for tok in caps_tokens:
                                if tok in _PT_OR_TECH_SHORT_ACRONYMS or tok in orig_header_words:
                                    continue
                                # Só conta como fragmento truncado se for substring estrita de alguma palavra do cabeçalho
                                # original que NÃO seja simples plural/flexão (ex: AGENT vs AGENTS) nem palavra longa válida
                                matched_broken = False
                                for ow in orig_header_words:
                                    if tok in ow and tok != ow:
                                        if ow in (tok + "S", tok + "ES", tok + "ED", tok + "ING"):
                                            continue
                                        # Se o token tem >=5 letras e forma uma palavra completa por prefixo/sufixo em composto (ex: AGENTBRICKS -> BRICKS),
                                        # só considera truncado se não for uma palavra inteira conhecida (ou se cortar no meio da palavra)
                                        if len(tok) >= 5 and (ow.startswith(tok) or ow.endswith(tok)) and len(ow) - len(tok) >= 4:
                                            continue
                                        matched_broken = True
                                        break
                                if matched_broken:
                                    trunc_hits.append(tok)
                            if len(trunc_hits) >= 2:
                                broken_headers.append({
                                    "page": pnum,
                                    "kind": "truncated_actualtext_header",
                                    "text": ltxt[:100],
                                    "fragments": trunc_hits[:8],
                                })
                                header_flagged = True

                    # 2. Títulos curtos e legendas não traduzidas (Figure/Table/Listing X-Y)
                    if not header_flagged and _UNTRANSLATED_CAPTION_RE.match(ltxt):
                        untranslated_headings.append({
                            "page": pnum,
                            "kind": "untranslated_caption",
                            "text": ltxt[:100],
                        })
                    elif not header_flagged and (max_sz >= 12.0 or (is_bold and len(ltxt.split()) <= 10 and max_sz >= 10.0)):
                        # Ignora trechos de código/saída de terminal e citações bibliográficas (ex.: '(n.d.).', 'Medium.')
                        is_code_or_citation = bool(
                            any(tok in ltxt for tok in ("=", "['", '["', "()", "return_tensors", " | ", "(n.d.)"))
                            or ltxt.endswith(("Medium.", "(n.d.).", ".to"))
                        )
                        if not is_code_or_citation:
                            norm = re.sub(r"\s+", " ", ltxt).strip().lower()
                            if norm in orig_headings_norm:
                                # Remove numeração inicial opcional ("2.1 Conclusion" -> "conclusion")
                                bare = re.sub(r"^(?:\d+(?:\.\d+)*\.?\s+)", "", norm).strip()
                                if bare in _UNTRANSLATED_EXACT_HEADINGS or _UNTRANSLATED_HEADING_CUE_RE.search(bare):
                                    untranslated_headings.append({
                                        "page": pnum,
                                        "text": ltxt[:100],
                                    })

    return {
        "broken_running_headers_count": len(broken_headers),
        "broken_running_headers": broken_headers[:40],
        "untranslated_headings_count": len(untranslated_headings),
        "untranslated_headings": untranslated_headings[:40],
    }


_EN_LEAK_STOPWORDS = {
    "the", "and", "with", "that", "this", "from", "have", "about", "which",
    "would", "there", "their", "what", "when", "into", "more", "also", "been",
    "were", "will", "how", "addition", "shared", "your", "they", "should",
    "could", "through", "between", "because", "without", "following", "used",
    "shows", "indicates", "book", "chapter", "constant", "width",
}
_PT_STOPWORDS = {
    "que", "para", "com", "uma", "por", "mais", "como", "mas", "foi", "são",
    "dos", "das", "pelo", "pela", "sobre", "entre", "também", "este", "esta",
    "isso", "muito", "pode", "quando", "onde", "porque", "ainda", "seus", "suas",
}


def _scan_compiled_pdf_for_english_leaks(pdf_path: Path, start_page: int = 1) -> List[Dict[str, Any]]:
    """
    Varre o PDF compilado em busca de parágrafos ou cabeçalhos em prosa que escaparam em inglês.
    Ignora URLs, e-mails e linhas que parecem código-fonte.
    """
    leaks: List[Dict[str, Any]] = []
    if not _is_nonempty_pdf(pdf_path):
        return leaks
    doc = pymupdf.open(str(pdf_path))
    try:
        for idx, page in enumerate(doc):
            pnum = start_page + idx
            txt = page.get_text("text", flags=PDF_EXTRACT_TEXT_FLAGS)
            for line in txt.splitlines():
                stripped = line.strip()
                if not stripped or len(stripped) < 10:
                    continue
                if "http://" in stripped or "https://" in stripped or "@" in stripped:
                    continue
                if any(sym in stripped for sym in ("=", "{", "}", "();", "->", "=>", "def ", "import ")):
                    continue
                words = re.findall(r"[A-Za-zÀ-ÿ]+", stripped.lower())
                if len(words) < 2:
                    continue
                en_hits = [w for w in words if w in _EN_LEAK_STOPWORDS]
                pt_hits = [w for w in words if w in _PT_STOPWORDS]
                if (len(en_hits) >= 3 and len(pt_hits) == 0) or (
                    len(words) <= 4 and "constant" in words and "width" in words
                ):
                    leaks.append({
                        "page": pnum,
                        "snippet": stripped[:110],
                        "en_hits": sorted(set(en_hits)),
                    })
    finally:
        doc.close()
    return leaks


def _collect_single_page_vector_text_overlaps(
    page: pymupdf.Page,
    pnum: int,
) -> List[Dict[str, Any]]:
    """Coleta sobreposições entre caminhos vetoriais escuros preenchidos e texto selecionável em uma página."""
    overlaps: List[Dict[str, Any]] = []
    drawings = page.get_drawings()
    vec_candidates: List[Tuple[pymupdf.Rect, float, int]] = []
    for d in drawings:
        dr = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        fill = d.get("fill")
        stroke = d.get("color")
        n_items = len(d.get("items", []))
        if fill is None or stroke is not None or len(fill) < 3 or n_items < 15:
            continue
        if min(fill[:3]) >= 0.80:
            continue
        if not (3.0 <= dr.height <= 45.0 and dr.width >= 3.0):
            continue
        fill_lum = 0.299 * float(fill[0]) + 0.587 * float(fill[1]) + 0.114 * float(fill[2])
        vec_candidates.append((dr, fill_lum, n_items))

    if not vec_candidates:
        return overlaps

    pd = page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
    text_spans: List[Tuple[pymupdf.Rect, float, str]] = []
    for rb in pd.get("blocks", []):
        if rb.get("type") != 0:
            continue
        for rl in rb.get("lines", []):
            for sp in rl.get("spans", []):
                stxt = (sp.get("text") or "").strip()
                if not stxt or not sp.get("bbox"):
                    continue
                c_int = int(sp.get("color", 0))
                r_c = ((c_int >> 16) & 255) / 255.0
                g_c = ((c_int >> 8) & 255) / 255.0
                b_c = (c_int & 255) / 255.0
                sp_lum = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
                text_spans.append((pymupdf.Rect(sp["bbox"]), sp_lum, stxt))

    for dr, fill_lum, n_items in vec_candidates:
        dr_area = max(dr.width * dr.height, 1e-6)
        dr_pad = pymupdf.Rect(dr.x0 - 3.5, dr.y0 - 3.5, dr.x1 + 3.5, dr.y1 + 3.5)
        is_container_shape = (
            (dr.width >= 36.0 and dr.height >= 36.0)
            or (dr.width >= 120.0 and dr.height >= 20.0 and n_items <= 40)
        )
        for sp_r, sp_lum, stxt in text_spans:
            if abs(sp_lum - fill_lum) >= 0.45:
                continue
            # Caixas/círculos de diagrama ou banners largos de callout que contêm o rótulo (com folga de 3.5pt nas bordas)
            if is_container_shape and dr_pad.contains(sp_r) and dr_area >= 3.5 * max(sp_r.width * sp_r.height, 1.0):
                continue
            inter = dr & sp_r
            if inter.is_empty:
                continue
            inter_area = inter.width * inter.height
            min_area = max(min(dr_area, sp_r.width * sp_r.height), 1e-6)
            if inter_area >= 4.0 and (inter_area / min_area) >= 0.20:
                overlaps.append({
                    "page": pnum,
                    "vector_rect": [round(x, 1) for x in dr],
                    "vector_items": n_items,
                    "text_snippet": stxt[:60],
                    "overlap_area": round(inter_area, 1),
                })
                break

    return overlaps


def scan_compiled_pdf_for_vector_text_overlaps(
    pdf_path: Path,
    start_page: int = 1,
    source_pdf: Optional[Path] = None,
    end_page: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Detecta caminhos vetoriais de texto delineado (vector-outlined glyphs: caminhos preenchidos sem borda
    com >= 15 curvas/segmentos e altura <= 45pt) que sobreviveram à redaction e colidem com texto
    selecionável renderizado na mesma página (ex.: capas internas MEAP, dígitos '1'/'2' de abertura de
    capítulo e rótulos 'NOTE'/'TIP' sobrepostos ao texto traduzido).
    Ignora badges/ícones escuros contendo texto branco legível (diferença de luminância >= 0.45),
    caixas/contêineres largos e emblemas idênticos já presentes sem alteração no PDF fonte.
    """
    overlaps: List[Dict[str, Any]] = []
    if not _is_nonempty_pdf(pdf_path):
        return overlaps

    doc = pymupdf.open(str(pdf_path))
    orig_doc = pymupdf.open(str(source_pdf)) if (source_pdf is not None and _is_nonempty_pdf(source_pdf)) else None
    try:
        num_pages = len(doc)
        is_sliced_partial = bool(end_page is not None and start_page > 1 and num_pages == (end_page - start_page + 1))
        for idx, page in enumerate(doc):
            if orig_doc is not None and num_pages == len(orig_doc) and not is_sliced_partial:
                pnum = idx + 1
            else:
                pnum = start_page + idx
            if pnum == 1 or (start_page == 1 and idx == num_pages - 1):
                continue

            page_hits = _collect_single_page_vector_text_overlaps(page, pnum)
            if not page_hits:
                continue

            if orig_doc is not None and 1 <= pnum <= len(orig_doc):
                orig_hits = _collect_single_page_vector_text_overlaps(orig_doc[pnum - 1], pnum)
                if orig_hits:
                    orig_untouched_sigs = {
                        (
                            tuple(round(float(v) / 2.0) for v in oh["vector_rect"]),
                            oh["text_snippet"],
                        )
                        for oh in orig_hits
                    }
                    page_hits = [
                        ch
                        for ch in page_hits
                        if (
                            tuple(round(float(v) / 2.0) for v in ch["vector_rect"]),
                            ch["text_snippet"],
                        )
                        not in orig_untouched_sigs
                    ]

            overlaps.extend(page_hits)
    finally:
        doc.close()
        if orig_doc is not None:
            orig_doc.close()
    return overlaps


def scan_compiled_pdf_for_emptied_colored_boxes(
    source_pdf: Path,
    compiled_pdf: Path,
    start_page: int = 1,
    end_page: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Detecta caixas/faixas vetoriais coloridas (ex.: quadros de `key lessons` / callouts) que continham
    texto legível no PDF original (`>= 15` chars) mas ficaram completamente vazias (`0` chars) no PDF
    compilado — capturando bugs de redaction órfã ou texto branco deslocado para fora da caixa.
    """
    emptied: List[Dict[str, Any]] = []
    if not _is_nonempty_pdf(source_pdf) or not _is_nonempty_pdf(compiled_pdf):
        return emptied
    orig_doc = pymupdf.open(str(source_pdf))
    comp_doc = None
    try:
        comp_doc = pymupdf.open(str(compiled_pdf))
        total = min(len(orig_doc), len(comp_doc))
        p_end = min(total, end_page) if end_page is not None else total
        for p_idx in range(max(0, start_page - 1), p_end):
            op = orig_doc[p_idx]
            cp = comp_doc[p_idx]
            pw, ph = float(op.rect.width), float(op.rect.height)
            seen_rects: List[Tuple[float, float, float, float]] = []
            for d in op.get_drawings() or []:
                fill = d.get("fill")
                if not isinstance(fill, (tuple, list)) or len(fill) < 3:
                    continue
                r_c, g_c, b_c = float(fill[0]), float(fill[1]), float(fill[2])
                # Ignora fundos brancos/quase brancos (exige cor ou tom escuro/sombreado visível)
                if min(r_c, g_c, b_c) > 0.94:
                    continue
                dr = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
                if dr.is_empty or dr.width < 80.0 or dr.height < 35.0:
                    continue
                if dr.width > pw * 0.96 and dr.height > ph * 0.85:
                    continue
                key = (round(dr.x0, 0), round(dr.y0, 0), round(dr.x1, 0), round(dr.y1, 0))
                if key in seen_rects:
                    continue
                seen_rects.append(key)
                orig_txt = re.sub(r"\s+", " ", op.get_text("text", clip=dr) or "").strip()
                if len(orig_txt) < 15 or not re.search(r"[A-Za-z]{3,}", orig_txt):
                    continue
                comp_txt = re.sub(r"\s+", " ", cp.get_text("text", clip=dr) or "").strip()
                if len(comp_txt) == 0:
                    emptied.append({
                        "page": p_idx + 1,
                        "box": [round(dr.x0, 1), round(dr.y0, 1), round(dr.x1, 1), round(dr.y1, 1)],
                        "orig_text_sample": orig_txt[:80],
                    })
    finally:
        orig_doc.close()
        if comp_doc is not None:
            comp_doc.close()
    return emptied


_RESIDUAL_EN_STOPWORDS = frozenset({
    "the", "and", "with", "for", "that", "this", "from", "are", "was", "were",
    "will", "have", "has", "can", "into", "your", "their", "which", "would",
    "could", "should", "about", "when", "where", "what", "how", "only", "not",
    "all", "more", "most", "using", "based", "current", "following", "market",
    "portfolio", "company", "stock", "price", "agent", "answer", "thought",
})
_RESIDUAL_PT_STOPWORDS = frozenset({
    "de", "da", "do", "dos", "das", "em", "no", "na", "nos", "nas", "para",
    "com", "que", "uma", "um", "por", "como", "mais", "seu", "sua", "seus",
    "suas", "não", "são", "está", "foi", "ser", "entre", "sobre", "após",
    "até", "pela", "pelo", "ou", "ao", "aos", "às",
})
_RESIDUAL_PT_DIACRITICS_RE = re.compile(r"[ãõçêâôáéíóúàÃÕÇÊÂÔÁÉÍÓÚÀ]")
_RESIDUAL_PT_FUNC_WORD_RE = re.compile(
    r"\b(?:e|ou|em|de|do|da|dos|das|no|na|nos|nas|ao|aos|para|por|com|sem|que|como|um|uma|seu|sua)\b",
    re.IGNORECASE,
)
_RESIDUAL_FSTRING_URL_RE = re.compile(
    r"\{(?![^{}\n]*['\"][A-Za-z0-9_\-]+['\"]\s*:)[^{}\n]{0,45}[A-Za-z_][A-Za-z0-9_]*[^{}\n]{0,55}\}|https?://[^\s\"'<>)\]]+"
)
_RESIDUAL_CODE_LINE_RE = re.compile(
    r'^\s*(?:(?:def|class|import|from\s+\S+\s+import|return|SELECT|INSERT|UPDATE)\b|(?:if|elif|while|for)\s+.+:\s*$)|[;]|\\"|'
    r'\bfor\s+[A-Za-z_][A-Za-z0-9_,\s]{0,24}\s+in\s+[A-Za-z_][A-Za-z0-9_.\(\)\[\]]*'
)
_RESIDUAL_PURE_TQ_DELIM_RE = re.compile(
    r'^\s*(?:(?:[A-Za-z_][A-Za-z0-9_]*\s*=\s*(?:[A-Za-z_][A-Za-z0-9_.]*\s*\+\s*)?)|(?:\+\s*))?[frbuFRBU]{0,2}(?:"""|\'\'\')\s*,?\s*\)?\s*$'
)
_RESIDUAL_TELEMETRY_RE = re.compile(
    r"^\s*\[\s*\]\s+(?:agent|tool|llm|span|step)\b|^\s*(?:ticker|symbol)\s+verdict\b.*\b(?:tools|errs|cost\$?|ms)\b",
    re.IGNORECASE,
)
_RESIDUAL_SHELL_CMD_RE = re.compile(
    r"^\s*(?:\$\s*)?(?:pip3?|uv|poetry|conda|python3?|node|npm|npx|yarn|pnpm|git|docker|kubectl|curl|wget|brew|apt(?:-get)?|chmod|mkdir|cd|ls|export|uvicorn|streamlit|pytest)\s+",
    re.IGNORECASE,
)
_RESIDUAL_CODE_LITERAL_RE = re.compile(
    r"""Literal\[|['"]\s*,\s*['"]|['"][A-Za-z0-9_\-]+['"]\s+if\s+.+\s+else\s+['"][A-Za-z0-9_\-]+['"]|"[A-Za-z0-9_ ]+"\s*:\s*(?:\d|true\b|false\b|null\b|[A-Za-z_][A-Za-z0-9_.]*\(|[A-Za-z_][A-Za-z0-9_]*\[|"[A-Z0-9_]+(?:\s*\|\s*[A-Z0-9_]+)+"|\[(?:string|number|integer|boolean|object|float|int)(?:\s*,\s*(?:string|number|integer|boolean|object|float|int))*\])"""
)


def scan_compiled_pdf_for_residual_english(
    compiled_pdf: Path,
    start_page: int = 1,
    end_page: Optional[int] = None,
    pages: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Varre automaticamente o PDF compilado em busca de linhas em prosa inglesa não traduzidas
    dentro de caixas escuras de saída de agente, strings verdes de prompt, comentários quebrados
    e caixas com mistura de idiomas (EN + PT-BR no mesmo quadro), combinando heurística rápida
    de stopwords com detecção estatística via `lingua-language-detector` (`src/lang_detector.py`).
    """
    use_lingua = is_lingua_available()
    empty_res: Dict[str, Any] = {
        "pages_count": 0,
        "lingua_enabled": use_lingua,
        "dark_box_pages": [],
        "colored_prompt_pages": [],
        "comment_pages": [],
        "mixed_box_pages": [],
        "findings_sample": [],
    }
    if not _is_nonempty_pdf(compiled_pdf):
        return empty_res

    dark_pages: set[int] = set()
    prompt_pages: set[int] = set()
    comment_pages: set[int] = set()
    mixed_box_pages: set[int] = set()
    findings: List[Dict[str, Any]] = []

    comp_doc = pymupdf.open(str(compiled_pdf))
    try:
        total = len(comp_doc)
        is_sliced_partial = bool(end_page is not None and start_page > 1 and total == (end_page - start_page + 1))
        page_offset = (start_page - 1) if is_sliced_partial else 0
        if pages is not None:
            page_indices = [
                (int(p) - page_offset) - 1
                for p in sorted(set(pages))
                if 1 <= (int(p) - page_offset) <= total
            ]
        elif is_sliced_partial:
            page_indices = list(range(total))
        else:
            p_end = min(total, end_page) if end_page is not None else total
            page_indices = list(range(max(0, start_page - 1), p_end))
        for p_idx in page_indices:
            page = comp_doc[p_idx]
            pno = p_idx + 1 + page_offset
            dark_boxes: List[pymupdf.Rect] = []
            light_boxes: List[pymupdf.Rect] = []
            for d in page.get_drawings() or []:
                r = d.get("rect")
                fill = d.get("fill")
                if r and isinstance(fill, (tuple, list)) and len(fill) >= 3:
                    dr = pymupdf.Rect(r)
                    if dr.width >= 150.0 and dr.height >= 20.0:
                        f0, f1, f2 = float(fill[0]), float(fill[1]), float(fill[2])
                        mn_f, mx_f = min(f0, f1, f2), max(f0, f1, f2)
                        if mx_f <= 0.35:
                            dark_boxes.append(dr)
                        elif dr.width >= 180.0 and dr.height >= 40.0 and (mx_f - mn_f) <= 0.06 and 0.85 <= mn_f <= 0.995:
                            light_boxes.append(dr)

            all_boxes = [("dark", db) for db in dark_boxes] + [("light", lb) for lb in light_boxes]
            box_has_en = [False] * len(all_boxes)
            box_has_pt = [False] * len(all_boxes)

            raw_dict = page.get_text("dict")
            for b in raw_dict.get("blocks", []):
                if b.get("type") != 0:
                    continue
                for ln in b.get("lines", []):
                    spans = ln.get("spans", [])
                    txt = "".join(s.get("text", "") for s in spans).strip()
                    if not txt or _RESIDUAL_CODE_LINE_RE.search(txt) or _RESIDUAL_SHELL_CMD_RE.match(txt):
                        continue
                    if _RESIDUAL_PURE_TQ_DELIM_RE.match(txt) or _RESIDUAL_TELEMETRY_RE.search(txt):
                        continue
                    probe_txt = _RESIDUAL_FSTRING_URL_RE.sub(" ", txt)
                    # Ignora atribuições Python puras (ex.: `model = "gpt-4o-mini"`), mas inspeciona
                    # strings de prompt em argumentos nomeados/variáveis (ex.: `input="What is the last price..."`).
                    if "=" in probe_txt and '"""' not in probe_txt and "'''" not in probe_txt:
                        m_pa = _RESIDUAL_PROMPT_ASSIGN_RE.match(probe_txt)
                        if m_pa and m_pa.group("var").lower() not in _RESIDUAL_NON_PROSE_VARS:
                            probe_txt = m_pa.group("inner").strip()
                        else:
                            continue
                    if _RESIDUAL_CODE_LITERAL_RE.search(probe_txt):
                        continue
                    words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]{2,}", probe_txt)]
                    if len(words) < 3:
                        continue
                    en_hits = sum(1 for w in words if w in _RESIDUAL_EN_STOPWORDS)
                    pt_hits = sum(1 for w in words if w in _RESIDUAL_PT_STOPWORDS)
                    has_pt_diac = bool(_RESIDUAL_PT_DIACRITICS_RE.search(probe_txt))
                    lr = pymupdf.Rect(ln.get("bbox", (0, 0, 0, 0)))
                    cols = {int(s.get("color", 0) or 0) for s in spans if (s.get("text") or "").strip()}

                    in_dark = any(db.intersects(lr) for db in dark_boxes)
                    is_green = any(
                        (max((c >> 16) & 255, (c >> 8) & 255, c & 255) - min((c >> 16) & 255, (c >> 8) & 255, c & 255)) >= 40
                        and ((c >> 8) & 255) >= ((c >> 16) & 255) + 25
                        and ((c >> 8) & 255) >= (c & 255) + 10
                        for c in cols
                    )
                    is_gray_comment = any(
                        (max((c >> 16) & 255, (c >> 8) & 255, c & 255) - min((c >> 16) & 255, (c >> 8) & 255, c & 255)) <= 18
                        and 120 <= ((c >> 16) & 255) <= 185
                        for c in cols
                    )

                    is_en_line = (en_hits >= 2 and pt_hits == 0 and not has_pt_diac and len(words) >= 5)
                    is_intra_line_mixed = False
                    # Fallback estatístico leve via `lingua` para frases curtas em inglês (3..12 palavras)
                    # dentro de caixas escuras, prompts verdes ou comentários cinza sem diacríticos PT-BR
                    if (
                        not is_en_line
                        and use_lingua
                        and (in_dark or is_green or is_gray_comment)
                        and pt_hits == 0
                        and not has_pt_diac
                        and not _RESIDUAL_PT_FUNC_WORD_RE.search(probe_txt)
                        and 3 <= len(words) <= 12
                        and not re.search(r"_[a-z0-9]+|\w\(", probe_txt)
                    ):
                        # Remove chaves JSON antes de consultar lingua para evitar falso positivo em `"key": "val"`
                        lingua_probe = re.sub(r'^\s*"[^"\n]{1,60}"\s*:\s*', "", probe_txt).strip(' "\',{}[]')
                        if len(re.findall(r"[A-Za-z]{2,}", lingua_probe)) >= 3:
                            if detect_residual_english(lingua_probe, min_confidence=0.92, min_words=3) is not None:
                                is_en_line = True
                    # Mistura EN + PT-BR na mesma linha dentro de caixa escura/clara/prompt verde
                    if (
                        not is_en_line
                        and use_lingua
                        and (in_dark or is_green or any(lb.intersects(lr) for lb in light_boxes))
                        and en_hits >= 2
                        and (has_pt_diac or pt_hits >= 1)
                        and len(words) >= 8
                    ):
                        if detect_mixed_language_prompt_or_box(probe_txt, require_pt_context=True, min_words=5) is not None:
                            is_en_line = True
                            is_intra_line_mixed = True

                    # Rastreia mistura de idiomas dentro da mesma caixa escura ou clara
                    for bi, (_, brect) in enumerate(all_boxes):
                        if brect.intersects(lr):
                            if is_intra_line_mixed:
                                box_has_pt[bi] = True
                                box_has_en[bi] = True
                            elif (pt_hits >= 1 and pt_hits >= en_hits) or has_pt_diac:
                                box_has_pt[bi] = True
                            elif is_en_line:
                                box_has_en[bi] = True

                    if not is_en_line:
                        continue
                    kind = None
                    if in_dark:
                        dark_pages.add(pno)
                        kind = "dark_box"
                    elif is_green:
                        prompt_pages.add(pno)
                        kind = "colored_prompt"
                    elif is_gray_comment:
                        comment_pages.add(pno)
                        kind = "comment"
                    if kind and len(findings) < 40:
                        findings.append({
                            "page": pno,
                            "kind": kind,
                            "text_sample": txt[:90],
                        })

            if any(box_has_en[bi] and box_has_pt[bi] for bi in range(len(all_boxes))):
                mixed_box_pages.add(pno)
    finally:
        comp_doc.close()

    all_pages = dark_pages | prompt_pages | comment_pages | mixed_box_pages
    return {
        "pages_count": len(all_pages),
        "lingua_enabled": use_lingua,
        "dark_box_pages": sorted(dark_pages),
        "colored_prompt_pages": sorted(prompt_pages),
        "comment_pages": sorted(comment_pages),
        "mixed_box_pages": sorted(mixed_box_pages),
        "findings_sample": findings,
    }


_RESIDUAL_PROMPT_ASSIGN_RE = re.compile(
    r"""^\s*(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*[frbuFRBU]{0,2}(?P<q>['"])(?P<inner>(?:(?!(?P=q)|\\).|\\.)+)(?P=q)\s*,?\s*[\)\}\]]*\s*;?\s*$"""
)
_RESIDUAL_NON_PROSE_VARS = frozenset({
    "name", "model", "model_name", "model_id", "id", "uid", "uuid", "url", "uri",
    "endpoint", "base_url", "path", "filepath", "file_path", "filename", "file_name",
    "key", "api_key", "secret", "token", "role", "type", "ticker", "symbol",
    "encoding", "format", "fmt", "pattern", "regex", "cmd", "command", "sql",
    "table", "column", "field", "header", "env", "method", "mode", "level",
    "status", "state", "version", "host", "region", "project", "dataset", "bucket",
    "final_decision", "final", "blocked_at",
})
_ALIGN_AUDIT_SYM_CHARS = ("•", "◦", "▪", "■", "▸", "‣", "◆", "◇", "○", "●", "□")
_ALIGN_AUDIT_NUM_LEAD_RE = re.compile(r"^(?:\d{1,2}[.)]|[a-z]\)|\(\d{1,2}\)|\([a-z]\))\s+\S")
_ALIGN_AUDIT_MARKER_ONLY_RE = re.compile(r"^(?:[•◦▪■▸‣◆◇○●□]|\d{1,2}[.)]|[a-z]\)|\(\d{1,2}\)|\([a-z]\))$")


def scan_compiled_pdf_for_horizontal_alignment_drift(
    compiled_pdf_path: Path,
    all_blocks: Optional[List[Dict[str, Any]]] = None,
    *,
    start_page: int = 1,
    end_page: Optional[int] = None,
    max_drift_pt: float = 6.5,
) -> List[Dict[str, Any]]:
    """
    Audita o PDF compilado verificando se itens de lista (marcadores simbólicos ou
    numerados com `hanging_indent`) sofreram desvio horizontal (`|x0_real - x0_orig| > max_drift_pt`)
    no marcador ou perda de recuo deslocado nas linhas de continuação.
    """
    compiled_pdf_path = Path(compiled_pdf_path)
    if not compiled_pdf_path.is_file() or not all_blocks:
        return []

    by_page: Dict[int, List[Dict[str, Any]]] = {}
    for b in all_blocks:
        pno = int(b.get("page", 0) or 0)
        if pno < start_page or (end_page is not None and pno > end_page):
            continue
        by_page.setdefault(pno, []).append(b)

    if not by_page:
        return []

    drifts: List[Dict[str, Any]] = []
    with pymupdf.open(str(compiled_pdf_path)) as doc:
        total_pages = len(doc)
        for pno, pblocks in sorted(by_page.items()):
            if pno < 1 or pno > total_pages:
                continue

            # Filtra somente itens de lista elegíveis para auditoria de alinhamento horizontal
            candidates: List[Dict[str, Any]] = []
            for b in pblocks:
                if b.get("type", "PROSE") not in ("PROSE", "LIST_ITEM"):
                    continue
                if b.get("align", "left") not in ("left", "justify"):
                    continue
                if (
                    b.get("toc_entry")
                    or b.get("merged_bullet_prose")
                    or b.get("is_scanned_ocr_block")
                    or b.get("skip_redact")
                    or b.get("vector_fraction")
                    or b.get("circular_arc")
                    or b.get("table_col_bounds")
                ):
                    continue
                bdir = b.get("dir")
                if isinstance(bdir, (list, tuple)) and len(bdir) == 2:
                    if abs(float(bdir[0]) - 1.0) > 0.1 or abs(float(bdir[1])) > 0.1:
                        continue
                trn = str(b.get("translated_text") or "").strip()
                if trn in ("", "[REDACT_ONLY]", "[REMOVE_WATERMARK]"):
                    continue
                if float(b.get("first_line_indent") or 0.0) > 2.0:
                    continue
                bbox = b.get("bbox") or [0.0, 0.0, 0.0, 0.0]
                if len(bbox) != 4 or (float(bbox[2]) - float(bbox[0])) < 70.0:
                    continue
                fsize = float(b.get("font_size") or 10.0)
                if fsize > 13.0:
                    continue
                plain = re.sub(r"<[^>]+>", "", trn).lstrip()
                hang_pt = float(b.get("hanging_indent") or 0.0)
                is_sym = plain.startswith(_ALIGN_AUDIT_SYM_CHARS)
                is_num = (not is_sym) and hang_pt >= 6.0 and bool(_ALIGN_AUDIT_NUM_LEAD_RE.match(plain))
                if is_sym or is_num:
                    candidates.append(b)

            if not candidates:
                continue

            page = doc[pno - 1]
            pdict = page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
            page_lines: List[Tuple[float, float, float, float, str]] = []
            for blk in pdict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for ln in blk.get("lines", []):
                    txt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                    if not txt:
                        continue
                    lx0, ly0, lx1, ly1 = [float(v) for v in ln.get("bbox", (0, 0, 0, 0))]
                    page_lines.append((lx0, ly0, lx1, ly1, txt))

            if not page_lines:
                continue

            for b in candidates:
                x0, y0, x1, y1 = [float(v) for v in b["bbox"]]
                fsize = float(b.get("font_size") or 10.0)
                hang_pt = float(b.get("hanging_indent") or 0.0)
                # Limite vertical superior/inferior respeitando vizinhos na mesma coluna
                y_upper = y0 - 3.5
                y_lower = y1 + 5.0
                for ob in pblocks:
                    if ob.get("id") == b.get("id"):
                        continue
                    obb = ob.get("bbox")
                    if not obb or len(obb) != 4:
                        continue
                    ox0, oy0, ox1, oy1 = [float(v) for v in obb]
                    if min(x1, ox1) - max(x0, ox0) < 12.0:
                        continue
                    if oy0 >= y1 - 1.5:
                        y_lower = min(y_lower, oy0 - 1.0)
                    if oy1 <= y0 + 1.5:
                        y_upper = max(y_upper, oy1 + 1.0)

                x_max_start = min(x1 + 10.0, x0 + max(hang_pt, 24.0) + 36.0)
                matched = [
                    ln for ln in page_lines
                    if (y_upper <= (ln[1] + ln[3]) * 0.5 <= y_lower)
                    and (x0 - 12.0 <= ln[0] <= x_max_start)
                    and ln[2] > x0 - 2.0
                ]
                if not matched:
                    continue

                min_y0 = min(ln[1] for ln in matched)
                y_tol = max(4.5, fsize * 0.45)
                top_lines = [ln for ln in matched if abs(ln[1] - min_y0) <= y_tol]
                actual_marker_x0 = min(ln[0] for ln in top_lines)
                marker_drift = actual_marker_x0 - x0
                if abs(marker_drift) > max_drift_pt:
                    drifts.append({
                        "page": pno,
                        "block_id": b.get("id", ""),
                        "kind": "list_marker_x0_drift",
                        "expected_x0": round(x0, 2),
                        "actual_x0": round(actual_marker_x0, 2),
                        "drift_pt": round(marker_drift, 2),
                    })
                    continue

                if hang_pt >= 6.0:
                    expected_text_x0 = x0 + hang_pt
                    cont_lines = [
                        ln for ln in matched
                        if ln[1] > min_y0 + max(5.5, fsize * 0.55)
                        and not _ALIGN_AUDIT_MARKER_ONLY_RE.match(ln[4])
                        and not ln[4].startswith(_ALIGN_AUDIT_SYM_CHARS)
                        and not _ALIGN_AUDIT_NUM_LEAD_RE.match(ln[4])
                    ]
                    for cl in cont_lines:
                        if (expected_text_x0 - cl[0]) > max_drift_pt and cl[0] <= x0 + hang_pt * 0.45:
                            drifts.append({
                                "page": pno,
                                "block_id": b.get("id", ""),
                                "kind": "list_hanging_continuation_drift",
                                "expected_x0": round(expected_text_x0, 2),
                                "actual_x0": round(cl[0], 2),
                                "drift_pt": round(cl[0] - expected_text_x0, 2),
                            })
                            break

    return drifts


def _save_page_comparison(orig_pil: Image.Image, trans_pil: Image.Image, page_num: int, out_path: Path) -> None:
    w, h = orig_pil.size
    header_h = 38
    gap = 18
    canvas = Image.new("RGB", (w * 2 + gap * 3, h + header_h + gap), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(get_pillow_font_path("sans", bold=True), 16)

    draw.text((gap, 10), f"PÁGINA {page_num} — ORIGINAL (EN)", font=font, fill=(210, 215, 225))
    draw.text((w + gap * 2, 10), f"PÁGINA {page_num} — TRADUZIDA (PT-BR)", font=font, fill=(110, 231, 183))

    canvas.paste(orig_pil, (gap, header_h))
    canvas.paste(trans_pil, (w + gap * 2, header_h))
    canvas.save(str(out_path))
