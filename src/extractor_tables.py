"""Detecção geométrica de tabelas (incluindo booktabs/colspan), métricas de linha, bullets e diagramas vetoriais."""
import re
from typing import Any, Dict, List, Optional, Tuple
import pymupdf

from .extractor_text_norm import (
    BULLET_START_RE,
    normalize_extracted_pdf_ligatures,
)
from .font_manager import (
    detect_font_category,
    detect_span_style,
    int_color_to_hex,
)


def _rect_intersects_any(rect: pymupdf.Rect, regions: List[pymupdf.Rect], pad: float = 4.0) -> bool:
    """Verifica se um retângulo intersecta alguma região vetorial (ex: caixas de diagrama)."""
    expanded = pymupdf.Rect(rect.x0 - pad, rect.y0 - pad, rect.x1 + pad, rect.y1 + pad)
    for r in regions:
        if expanded.intersects(r):
            return True
    return False


def _get_vector_bullets(page: pymupdf.Page) -> List[pymupdf.Rect]:
    """
    Identifica pequenos marcadores vetoriais de listas (bolinhas/quadrados de 2.5pt a 9pt) desenhados na página.
    """
    bullets: List[pymupdf.Rect] = []
    try:
        drawings = page.get_drawings()
    except Exception:
        return bullets

    for d in drawings:
        r = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        if 2.2 <= r.width <= 9.5 and 2.2 <= r.height <= 9.5 and abs(r.width - r.height) <= 2.5:
            bullets.append(r)
    return bullets


def _has_vector_bullet_to_left(line_bbox: List[float], vector_bullets: List[pymupdf.Rect]) -> bool:
    """Verifica se há um marcador vetorial de lista (bullet) imediatamente à esquerda da linha."""
    x0, y0, _, y1 = line_bbox
    for b in vector_bullets:
        if (x0 - 26.0) <= b.x0 <= (x0 - 2.0) and (y0 - 4.0) <= b.y0 <= (y1 + 2.0):
            return True
    return False


def _has_table_column_peer(line_bbox: List[float], all_page_lines: List[Dict[str, Any]]) -> bool:
    """
    Verifica se existe outra célula/coluna na mesma coordenada Y horizontal na página
    (indicando que esta linha faz parte de uma linha de tabela multi-coluna).
    """
    x0, y0, x1, y1 = line_bbox
    for other in all_page_lines:
        ox0, oy0, ox1, oy1 = other["bbox"]
        if [ox0, oy0, ox1, oy1] == line_bbox:
            continue
        if abs(oy0 - y0) <= 3.5 and abs(oy1 - y1) <= 4.0 and (ox1 < x0 - 12.0 or ox0 > x1 + 12.0):
            return True
    return False


def _split_span_for_midline_superscript(
    host_spans: List[Dict[str, Any]],
    sup_line: Dict[str, Any],
    is_superscript: bool = True,
) -> List[Dict[str, Any]]:
    """
    Insere uma chamada sobrescrita (ex: '22') ou subscrita matemática (ex: 't', '1', '2')
    na posição horizontal proporcional exata dentro do span hospedeiro.
    """
    sx0, _, sx1, _ = sup_line["bbox"]
    new_spans: List[Dict[str, Any]] = []
    inserted = False

    for sp in host_spans:
        spx0, spy0, spx1, spy1 = sp.get("bbox", [0, 0, 0, 0])
        txt = sp.get("text", "")
        if not inserted and (spx0 - 2.0) <= sx0 <= (spx1 - 2.0) and len(txt) >= 2:
            rel = (sx0 - spx0) / max(1.0, spx1 - spx0)
            approx_idx = int(round(rel * len(txt)))
            w_start = max(0, approx_idx - 14)
            w_end = min(len(txt), approx_idx + 14)
            window = txt[w_start:w_end]
            split_idx = None
            best_dist = 999
            pat = r"[.,;:!?…”')\]](?=\s)" if is_superscript else r"[A-Za-z0-9)](?=[\s.,;:!?])"
            for m in re.finditer(pat, window):
                cand_idx = w_start + m.end()
                dist = abs(cand_idx - approx_idx)
                if dist < best_dist:
                    best_dist = dist
                    split_idx = cand_idx
            if split_idx is None:
                for m in re.finditer(r"\s", window):
                    cand_idx = w_start + m.start()
                    dist = abs(cand_idx - approx_idx)
                    if dist < best_dist:
                        best_dist = dist
                        split_idx = cand_idx

            if split_idx is not None and 0 < split_idx < len(txt):
                left_sp = dict(sp)
                left_sp["text"] = txt[:split_idx]
                right_sp = dict(sp)
                right_sp["text"] = txt[split_idx:]
                new_spans.append(left_sp)
                for ssp in sup_line.get("spans", []):
                    ssp_copy = dict(ssp)
                    if is_superscript:
                        ssp_copy["flags"] = int(ssp_copy.get("flags", 0)) | 1
                    new_spans.append(ssp_copy)
                new_spans.append(right_sp)
                inserted = True
                continue
        new_spans.append(sp)

    if not inserted:
        for ssp in sup_line.get("spans", []):
            ssp_copy = dict(ssp)
            if is_superscript:
                ssp_copy["flags"] = int(ssp_copy.get("flags", 0)) | 1
            new_spans.append(ssp_copy)
    return new_spans


def _get_vector_diagram_regions(page: pymupdf.Page) -> List[pymupdf.Rect]:
    """
    Identifica regiões na página que contêm desenhos vetoriais (diagramas, fluxogramas, tabelas desenhadas).
    Ignora retângulos do tamanho da página inteira (bordas/fundos de página).
    """
    page_area = page.rect.width * page.rect.height
    regions: List[pymupdf.Rect] = []
    try:
        drawings = page.get_drawings()
    except Exception:
        return regions

    for d in drawings:
        r = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        area = r.width * r.height
        if area <= 4 or area > page_area * 0.75:
            continue
        if 15 <= r.width <= page.rect.width * 0.85 and 12 <= r.height <= page.rect.height * 0.65:
            regions.append(r)
    return regions


def _line_metrics(line: Dict[str, Any]) -> Dict[str, Any]:
    """Extrai métricas consolidadas de uma linha do PyMuPDF (com desligadura Unicode automática)."""
    for sp in line.get("spans", []):
        if sp.get("text"):
            sp["text"] = normalize_extracted_pdf_ligatures(sp["text"])
    spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
    if not spans:
        spans = line.get("spans", [])
    text = "".join(s.get("text", "") for s in line.get("spans", []))
    if not spans:
        return {
            "text": text,
            "size": 10.0,
            "category": "serif",
            "bold": False,
            "italic": False,
            "color": "#000000",
            "bbox": list(line.get("bbox", [0, 0, 0, 0])),
            "spans": [],
        }

    prop_spans = [
        s for s in spans
        if detect_font_category(s.get("font", ""), s.get("flags", 0)) != "mono"
        and not (s.get("text", "").strip() in ("■", "▪", "•", "◆", "¡", "\uf0a1", "\uf0b7") and float(s.get("size", 10.0)) <= 7.0)
    ]
    dom = max(prop_spans or spans, key=lambda s: len(s.get("text", "").strip()))
    cat = detect_font_category(dom.get("font", ""), dom.get("flags", 0))
    style = detect_span_style(dom.get("font", ""), dom.get("flags", 0))
    first_orig = spans[0].get("origin", (line.get("bbox", [0, 0, 0, 0])[0], line.get("bbox", [0, 0, 0, 0])[3]))
    return {
        "text": text,
        "size": float(dom.get("size", 10.0)),
        "category": cat,
        "bold": style["bold"],
        "italic": style["italic"],
        "color": int_color_to_hex(dom.get("color", 0)),
        "bbox": [float(x) for x in line.get("bbox", [0, 0, 0, 0])],
        "dir": [round(float(x), 4) for x in line.get("dir", (1.0, 0.0))],
        "origin": [round(float(x), 2) for x in first_orig],
        "spans": line.get("spans", []),
    }


def _extract_col_bounds_from_pymupdf_table(tbl: Any) -> List[Tuple[float, float]]:
    """
    Extrai as fronteiras horizontais `(x0, x1)` reais de cada coluna de uma tabela PyMuPDF usando `tbl.rows`
    (em vez de `idx % col_count` em `tbl.cells`, que desloca colunas sempre que há células mescladas/colspan).
    """
    col_cnt = int(getattr(tbl, "col_count", 0))
    t_bbox = [float(x) for x in tbl.bbox]
    t_width = max(1.0, t_bbox[2] - t_bbox[0])
    rows = list(getattr(tbl, "rows", []) or [])

    col_xs: Dict[int, List[Tuple[float, float]]] = {}
    if rows:
        for row in rows:
            rcells = list(getattr(row, "cells", []) or [])
            for c_idx, cell in enumerate(rcells):
                if cell is None:
                    continue
                cx0, cx1 = float(cell[0]), float(cell[2])
                if cx1 <= cx0:
                    continue
                # Ignora células de colspan largo que abrangem >65% da largura total da tabela ao computar coluna individual
                if col_cnt >= 2 and (cx1 - cx0) > t_width * 0.65:
                    continue
                col_xs.setdefault(c_idx, []).append((cx0, cx1))
    else:
        cells = list(getattr(tbl, "cells", []) or [])
        if col_cnt > 0 and len(cells) % col_cnt == 0:
            for idx, cell in enumerate(cells):
                if cell is None:
                    continue
                col_xs.setdefault(idx % col_cnt, []).append((float(cell[0]), float(cell[2])))

    raw_bounds: List[Tuple[float, float]] = []
    for c_idx in sorted(col_xs.keys()):
        xs = col_xs[c_idx]
        if not xs:
            continue
        x0s = sorted(p[0] for p in xs)
        x1s = sorted(p[1] for p in xs)
        # Usa mediana para que um único cabeçalho com colspan não contamine toda a coluna
        med_x0 = x0s[len(x0s) // 2]
        med_x1 = x1s[len(x1s) // 2]
        if med_x1 > med_x0 + 1.0:
            raw_bounds.append((med_x0, med_x1))

    # Ordena por x0 e funde sub-colunas fantasma muito estreitas (<18pt, típicas de recuo/ícone de 1ª coluna)
    raw_bounds.sort(key=lambda b: b[0])
    merged: List[Tuple[float, float]] = []
    for bx0, bx1 in raw_bounds:
        if merged and (merged[-1][1] - merged[-1][0]) < 18.0 and abs(bx0 - merged[-1][1]) <= 4.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], bx1))
        elif merged and bx0 < merged[-1][1] - 6.0:
            # Colunas fortemente sobrepostas -> mescla apenas se uma estiver quase contida na outra
            if bx1 <= merged[-1][1] + 4.0:
                continue
            merged.append((max(bx0, merged[-1][1]), bx1))
        else:
            merged.append((bx0, bx1))
    return merged


def extract_page_table_regions(page: pymupdf.Page) -> List[Dict[str, Any]]:
    """
    Detecta tabelas nativas da página via `PyMuPDF.find_tables()` (C++, ~5ms/página),
    com fallback para tabelas estilo *booktabs* (apenas réguas horizontais, sem grades verticais),
    retornando `bbox` e fronteiras horizontais de cada coluna (`col_bounds`) para isolar
    células sem misturar colunas adjacentes nem quebrar texto justificado na mesma célula.
    """
    regions: List[Dict[str, Any]] = []
    try:
        finder = page.find_tables()
        tables = list(getattr(finder, "tables", None) or [])
    except Exception:
        tables = []

    if not tables:
        # Fallback para tabelas *booktabs* (somente réguas horizontais, comuns em Apress/Springer/LaTeX)
        try:
            bt_finder = page.find_tables(horizontal_strategy="lines", vertical_strategy="text")
            bt_tables = list(getattr(bt_finder, "tables", None) or [])
            # Só aceita se a página realmente possuir >= 2 réguas horizontais largas (evita falsos positivos em prosa)
            h_rules = 0
            for d in page.get_drawings():
                r = d.get("rect")
                if r is not None and (r.x1 - r.x0) >= 140.0 and (r.y1 - r.y0) <= 3.0:
                    h_rules += 1
            if h_rules >= 2:
                tables = bt_tables
        except Exception:
            tables = []

    for tbl in tables:
        try:
            col_cnt = int(getattr(tbl, "col_count", 0))
            row_cnt = int(getattr(tbl, "row_count", 0))
            t_bbox = [float(x) for x in tbl.bbox]
            if col_cnt < 2 or row_cnt < 2:
                continue
            if (t_bbox[2] - t_bbox[0]) < 140.0 or (t_bbox[3] - t_bbox[1]) < 36.0:
                continue
            col_bounds = _extract_col_bounds_from_pymupdf_table(tbl)
            if len(col_bounds) >= 2:
                regions.append({
                    "bbox": t_bbox,
                    "col_count": len(col_bounds),
                    "row_count": row_cnt,
                    "col_bounds": col_bounds,
                })
        except Exception:
            continue
    return regions


def _find_table_col_for_bbox(
    bbox: List[float],
    table_regions: Optional[List[Dict[str, Any]]],
) -> Optional[Tuple[int, int, Tuple[float, float]]]:
    """
    Retorna `(table_idx, col_idx, (col_x0, col_x1))` se o centro de `bbox` cair dentro de uma coluna
    de alguma tabela detectada por `extract_page_table_regions`; caso contrário, `None`.
    """
    if not table_regions:
        return None
    cx = (float(bbox[0]) + float(bbox[2])) / 2.0
    cy = (float(bbox[1]) + float(bbox[3])) / 2.0
    for ti, treg in enumerate(table_regions):
        tb = treg["bbox"]
        if not (tb[0] - 4.0 <= cx <= tb[2] + 4.0 and tb[1] - 4.0 <= cy <= tb[3] + 4.0):
            continue
        for ci, (cx0, cx1) in enumerate(treg["col_bounds"]):
            if (cx0 - 3.0) <= cx <= (cx1 + 3.0):
                return (ti, ci, (cx0, cx1))
    return None



def _is_table_cell_continuation(prev_line: Dict[str, Any], curr_line: Dict[str, Any]) -> bool:
    """
    Verifica se `curr_line` (na mesma coluna X de uma tabela) é a continuação da mesma célula/frase de `prev_line`.
    """
    if abs(curr_line["bbox"][0] - prev_line["bbox"][0]) > 3.5:
        return False
    avg_size = (prev_line["size"] + curr_line["size"]) / 2.0
    v_gap = curr_line["bbox"][1] - prev_line["bbox"][3]
    dy1 = curr_line["bbox"][3] - prev_line["bbox"][3]
    min_v_gap = -4.8 if (avg_size * 0.70 <= dy1 <= avg_size * 1.75) else -2.0
    if v_gap < min_v_gap or v_gap > avg_size * 0.85:
        return False
    if abs(curr_line["size"] - prev_line["size"]) >= 1.1:
        return False
    if prev_line["bold"] != curr_line["bold"] or prev_line["italic"] != curr_line["italic"]:
        return False

    prev_txt = prev_line["text"].strip()
    curr_txt = curr_line["text"].strip()
    if not prev_txt or not curr_txt:
        return False
    if prev_txt.lower() == curr_txt.lower():
        return False
    if re.match(
        r"^(?:appendix\s+[A-Z0-9]|chapter\s+\d+|part\s+\d+|section\s+\d+|preface\b|acknowledgments\b|about\s+this\s+book\b|about\s+the\s+author\b|about\s+the\s+cover\b|index\b)",
        curr_txt,
        re.IGNORECASE,
    ):
        return False
    if re.search(r"(?:,\s*|\s+)\d+(?:[–\-]\d+)?(?:\s*,\s*\d+(?:[–\-]\d+)?)*$", prev_txt):
        return False
    if re.search(r"(?:\u2002|\u2003|\s{2,})(?:\d+|[ivxlcdm]{1,6})\s*$", prev_line["text"]):
        return False
    if prev_txt.endswith((".", "!", "?", "”", '"')):
        return False

    first_alpha = next((ch for ch in curr_txt if ch.isalpha()), "")
    if first_alpha and first_alpha.islower():
        return True
    if prev_txt.lower().endswith((
        " of", " and", " or", " to", " for", " in", " with", " by", " on", " as",
        " the", " an", " that", " which", " into", "-",
    )):
        return True
    return False

