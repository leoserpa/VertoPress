"""
Análise geométrica de página para extração de PDFs:
- Fusão de linhas colineares (`_merge_collinear_lines`) e separação de drop-caps;
- Segmentação em parágrafos lógicos, tabelas multi-coluna e Sumários (`_segment_block_into_logical_paragraphs`);
- Detecção dinâmica de alinhamento (`_detect_alignment`) e ordenação de leitura em 2 colunas (`sort_page_blocks_column_aware`).
"""
import re
from typing import Any, Dict, List, Optional, Tuple
import pymupdf

from .extractor_line_merge import _merge_collinear_lines
from .extractor_tables import (
    _extract_col_bounds_from_pymupdf_table,
    _find_table_col_for_bbox,
    _get_vector_bullets,
    _get_vector_diagram_regions,
    _has_table_column_peer,
    _has_vector_bullet_to_left,
    _is_table_cell_continuation,
    _line_metrics,
    _rect_intersects_any,
    _split_span_for_midline_superscript,
    extract_page_table_regions,
)
from .extractor_text_norm import (
    BULLET_START_RE,
    _is_neutral_body_color,
    normalize_extracted_pdf_ligatures,
)
from .font_manager import (
    detect_font_category,
    detect_span_style,
    int_color_to_hex,
)

_NUMBERED_TOC_ROW_RE = re.compile(r"^\s*\d{1,2}\s+[A-Z]")
_CALLOUT_ANNOTATION_RE = re.compile(r"^\s*#[A-Z]\s+\S")


def _segment_block_into_logical_paragraphs(
    raw_block: Dict[str, Any],
    vector_bullets: Optional[List[pymupdf.Rect]] = None,
    all_page_lines: Optional[List[Dict[str, Any]]] = None,
    table_regions: Optional[List[Dict[str, Any]]] = None,
    horizontal_rules: Optional[List[Tuple[float, float, float]]] = None,
) -> List[List[Dict[str, Any]]]:
    """
    Divide um bloco de linhas em parágrafos lógicos independentes.
    Considera bullets vetoriais, linhas de tabelas multi-coluna e o teorema geométrico de quebra de linha.
    """
    raw_lines = raw_block.get("lines", [])
    if not raw_lines:
        return []

    enriched = [_line_metrics(ln) for ln in raw_lines]
    if not enriched:
        return []

    block_x0 = min(ln["bbox"][0] for ln in enriched)
    block_x1 = max(ln["bbox"][2] for ln in enriched)
    block_width = max(block_x1 - block_x0, 1.0)
    v_bullets = vector_bullets or []
    page_lines = all_page_lines or enriched
    h_rules = horizontal_rules or []

    def _has_hrule_between(b1: List[float], b2: List[float]) -> bool:
        if not h_rules:
            return False
        y_top, y_bot = b1[3] - 2.0, b2[1] + 2.0
        x_lo, x_hi = min(b1[0], b2[0]), max(b1[2], b2[2])
        return any(
            y_top <= hy <= y_bot and (min(x_hi, hx1) - max(x_lo, hx0)) >= 8.0
            for hx0, hx1, hy in h_rules
        )

    n_ln = len(enriched)
    parent = list(range(n_ln))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n_ln):
        a = enriched[i]
        if a["size"] > 9.6 or abs(a.get("dir", [1.0, 0.0])[0] - 1.0) > 0.05:
            continue
        for j in range(n_ln):
            if i == j:
                continue
            b = enriched[j]
            if abs(a["size"] - b["size"]) >= 0.6 or a["color"] != b["color"] or a["bold"] != b["bold"]:
                continue
            if abs(b.get("dir", [1.0, 0.0])[0] - 1.0) > 0.05:
                continue
            ab, bb = a["bbox"], b["bbox"]
            v_gap_ab = bb[1] - ab[3]
            if not (-1.5 <= v_gap_ab <= a["size"] * (0.62 if a["size"] <= 7.6 else 0.45)):
                continue
            centered = abs(((ab[0] + ab[2]) / 2.0) - ((bb[0] + bb[2]) / 2.0)) <= 3.0
            left_aligned = abs(ab[0] - bb[0]) <= 2.5
            if a["size"] <= 7.6:
                if not (centered or left_aligned):
                    continue
            elif not centered or left_aligned:
                continue
            if min(ab[2], bb[2]) <= max(ab[0], bb[0]):
                continue
            if _has_hrule_between(ab, bb):
                continue
            a_txt = a["text"].strip()
            b_txt = b["text"].strip()
            if a_txt.lower() == b_txt.lower() or a_txt.endswith((".", "!", "?")):
                continue
            if re.search(r"(?:,\s*|\s+)\d+(?:[–\-]\d+)?(?:\s*,\s*\d+(?:[–\-]\d+)?)*$", a_txt):
                continue
            if re.search(r"(?:\u2002|\u2003|\s{2,})\d+\s*$", a["text"]) or BULLET_START_RE.match(b["text"]):
                continue
            parent[_find(j)] = _find(i)

    clusters: Dict[int, List[Dict[str, Any]]] = {}
    for i in range(n_ln):
        clusters.setdefault(_find(i), []).append(enriched[i])
    forced_groups = [sorted(c, key=lambda ln: ln["bbox"][1]) for c in clusters.values() if len(c) > 1]
    forced_ids = {id(ln) for g in forced_groups for ln in g}
    enriched = [ln for ln in enriched if id(ln) not in forced_ids]
    if not enriched:
        return sorted(forced_groups, key=lambda g: (round(g[0]["bbox"][1] / 4.0), g[0]["bbox"][0]))

    def _has_toc_row_peer(target_bbox: Tuple[float, float, float, float]) -> bool:
        """Retorna True se houver número de página à direita ou prefixo 'chapter N' à esquerda na mesma linha."""
        t_ymid = (target_bbox[1] + target_bbox[3]) * 0.5
        for ln in page_lines:
            lb = ln["bbox"]
            if lb == target_bbox:
                continue
            if abs(((lb[1] + lb[3]) * 0.5) - t_ymid) > 4.5:
                continue
            lt = (ln.get("text") or "".join(s.get("text", "") for s in ln.get("spans", []))).strip()
            if not lt:
                continue
            if lb[0] > target_bbox[2] + 15.0 and re.fullmatch(r"(?:\d{1,4}|[ivxlcdm]{1,6})", lt, re.IGNORECASE):
                return True
            if lb[2] < target_bbox[0] - 5.0 and re.match(
                r"^(?:chapter\s+\d+|part\s+\d+|introduction|what['’]s\s+next)\b",
                lt,
                re.IGNORECASE,
            ):
                return True
        return False

    groups: List[List[Dict[str, Any]]] = [[enriched[0]]]

    for curr in enriched[1:]:
        prev = groups[-1][-1]
        curr_bbox = curr["bbox"]
        prev_bbox = prev["bbox"]

        if _has_table_column_peer(curr_bbox, page_lines) or abs(curr_bbox[0] - prev_bbox[0]) > 20.0:
            attached_to_col_group = False
            if not _has_toc_row_peer(curr_bbox):
                for g in reversed(groups):
                    cand_prev = g[-1]
                    if _has_hrule_between(cand_prev["bbox"], curr_bbox) or _has_toc_row_peer(cand_prev["bbox"]):
                        continue
                    if _is_table_cell_continuation(cand_prev, curr):
                        g.append(curr)
                        attached_to_col_group = True
                        break
            if attached_to_col_group:
                continue

        split = False
        v_gap = curr_bbox[1] - prev_bbox[3]
        avg_size = (prev["size"] + curr["size"]) / 2.0

        prev_all_mono = all(
            detect_font_category(s.get("font", ""), s.get("flags", 0)) == "mono"
            for s in prev.get("spans", []) if s.get("text", "").strip()
        )
        curr_all_mono = all(
            detect_font_category(s.get("font", ""), s.get("flags", 0)) == "mono"
            for s in curr.get("spans", []) if s.get("text", "").strip()
        )
        prev_all_type3 = bool(prev.get("spans")) and all(
            "type3" in str(s.get("font", "")).lower()
            for s in prev.get("spans", []) if s.get("text", "").strip()
        )
        curr_all_type3 = bool(curr.get("spans")) and all(
            "type3" in str(s.get("font", "")).lower()
            for s in curr.get("spans", []) if s.get("text", "").strip()
        )
        prev_all_code_font = prev_all_mono or prev_all_type3
        curr_all_code_font = curr_all_mono or curr_all_type3

        curr_words = curr["text"].strip().split()
        first_word = curr_words[0] if curr_words else ""
        first_word_w = len(first_word) * avg_size * 0.48

        prev_d = prev.get("dir", [1.0, 0.0])
        curr_d = curr.get("dir", [1.0, 0.0])
        prev_s = prev["text"].strip()
        curr_s = curr["text"].strip()
        dy1 = curr_bbox[3] - prev_bbox[3]
        min_v_gap = -4.8 if (avg_size * 0.70 <= dy1 <= avg_size * 1.75) else -2.0
        prev_tc = _find_table_col_for_bbox(prev_bbox, table_regions)
        curr_tc = _find_table_col_for_bbox(curr_bbox, table_regions)
        if _has_hrule_between(prev_bbox, curr_bbox):
            split = True
        elif prev_tc is not None and curr_tc is not None and prev_tc[0] == curr_tc[0] and prev_tc[1] != curr_tc[1]:
            split = True
        elif abs(prev_d[0] - 1.0) > 0.05 or abs(prev_d[1]) > 0.05 or abs(curr_d[0] - 1.0) > 0.05 or abs(curr_d[1]) > 0.05:
            split = True
        elif prev_s.lower() == curr_s.lower():
            split = True
        elif re.search(r"(?:\u2002|\u2003|\s{2,}|(?:\.\s*){3,}\s*)(?:\d+|[ivxlcdm]{1,6})\s*$", prev["text"]):
            split = True
        elif _has_toc_row_peer(prev_bbox) or _has_toc_row_peer(curr_bbox):
            split = True
        elif re.match(
            r"^(?:appendix\s+[A-Z0-9]|preface\b|acknowledgments\b|about\s+this\s+book\b|about\s+the\s+author\b|about\s+the\s+cover\b|index\b)",
            curr_s,
            re.IGNORECASE,
        ):
            split = True
        elif avg_size <= 9.2 and re.search(r"(?:,\s*|\s+)\d+(?:[–\-]\d+)?(?:\s*,\s*\d+(?:[–\-]\d+)?)*$", prev_s):
            split = True
        elif abs(curr["size"] - prev["size"]) >= 1.1:
            split = True
        elif prev_all_code_font != curr_all_code_font:
            split = True
        elif curr_all_code_font and prev_all_code_font:
            split = abs(curr_bbox[0] - prev_bbox[0]) > 25.0 or (v_gap > avg_size * 0.95)
        elif prev["bold"] != curr["bold"] and (prev["bold"] or curr["bold"]):
            split = True
        elif (prev["italic"] != curr["italic"]) and len(groups[-1]) == 1 and prev["italic"] and (
            all(detect_span_style(s.get("font", ""), s.get("flags", 0))["italic"] for s in prev.get("spans", []) if s.get("text", "").strip())
            or (block_x1 - prev_bbox[2]) > 35.0
        ):
            split = True
        elif (
            not prev["italic"]
            and curr["italic"]
            and all(
                detect_span_style(s.get("font", ""), s.get("flags", 0))["italic"]
                for s in curr.get("spans", [])
                if s.get("text", "").strip()
            )
            and (
                curr_s.startswith(("—", "–", "-"))
                or (curr_bbox[0] - prev_bbox[0]) >= 28.0
                or (
                    v_gap >= max(1.8, avg_size * 0.35)
                    and prev_s.endswith((".", "!", "?", "”", "\"", "'", "’"))
                )
            )
        ):
            # Assinaturas/atribuições em itálico após citação (ex.: "—Laurence Moroney, AI and ML Lead, Google")
            split = True
        elif re.match(r"^[-–—=_]{4,}$", prev_s) or re.match(r"^[-–—=_]{4,}$", curr_s):
            # Linhas separadoras ASCII (ex.: '----------' em Notes) nunca devem ser fundidas com o texto adjacente
            split = True
        elif re.match(r"^(?:1\s+)?[A-Za-zµμ]{1,4}\s*=", curr_s) and not prev_s.endswith((",", ";")):
            # Linhas de definição/conversão de unidades (ex.: 'ns = nanosecond...', '1 ns = 10^-9 seconds')
            split = True
        elif re.match(r"^(?:Step|Stage|Phase)\s+\d+\b", curr_s):
            # Linhas numeradas de etapa (ex.: 'Step 1 Understand the problem...') sempre iniciam bloco próprio
            split = True
        elif v_gap > avg_size * 0.85 or v_gap < min_v_gap:
            split = True
        elif BULLET_START_RE.match(curr["text"]) or _has_vector_bullet_to_left(curr_bbox, v_bullets):
            split = True
        elif (
            groups
            and groups[-1]
            and (
                BULLET_START_RE.match(groups[-1][0]["text"])
                or _has_vector_bullet_to_left(groups[-1][0]["bbox"], v_bullets)
            )
            and curr_bbox[0] <= groups[-1][0]["bbox"][0] - 8.0
        ):
            split = True
        elif (
            _NUMBERED_TOC_ROW_RE.match(curr["text"])
            and _NUMBERED_TOC_ROW_RE.match(prev_s)
            and not prev_s.endswith((".", ",", ";"))
        ):
            split = True
        elif _CALLOUT_ANNOTATION_RE.match(curr["text"]):
            # Anotações de listagem estilo Manning (#A ..., #B ..., #C ...) devem ficar em blocos separados
            split = True
        elif _has_table_column_peer(curr_bbox, page_lines) or _has_table_column_peer(prev_bbox, page_lines):
            if not _is_table_cell_continuation(prev, curr):
                split = True
        elif (
            (
                (prev_bbox[2] < curr_bbox[2] - 40.0)
                and any(
                    (ln["bbox"] != prev_bbox)
                    and (ln["bbox"][0] >= prev_bbox[2] - 2.0)
                    and (min(prev_bbox[3], ln["bbox"][3]) - max(prev_bbox[1], ln["bbox"][1]) > 4.0)
                    for ln in page_lines
                )
            )
            or (
                (curr_bbox[2] < prev_bbox[2] - 40.0)
                and any(
                    (ln["bbox"] != curr_bbox)
                    and (ln["bbox"][0] >= curr_bbox[2] - 2.0)
                    and (min(curr_bbox[3], ln["bbox"][3]) - max(curr_bbox[1], ln["bbox"][1]) > 4.0)
                    for ln in page_lines
                )
            )
        ):
            # Jamais funde linha parcial (antes de fórmula matemática inline como ∑/∫ ou coluna vizinha)
            # com linha completa acima/abaixo, evitando criar bboxes retangulares em "L" sobre fórmulas!
            split = True
        elif (
            avg_size <= 9.6
            and min_v_gap <= v_gap <= avg_size * 0.52
            and abs(curr["size"] - prev["size"]) < 0.6
            and prev["color"] == curr["color"]
            and prev["bold"] == curr["bold"]
            and (
                (
                    abs(((curr_bbox[0] + curr_bbox[2]) / 2.0) - ((prev_bbox[0] + prev_bbox[2]) / 2.0)) <= 4.0
                    and abs(curr_bbox[0] - prev_bbox[0]) > 2.5
                )
                or (
                    abs(curr_bbox[2] - prev_bbox[2]) <= 3.0
                    and prev_bbox[0] > block_x0 + 120.0
                    and not prev_s.endswith((".", "!", "?", ":"))
                )
            )
            and min(prev_bbox[2], curr_bbox[2]) > max(prev_bbox[0], curr_bbox[0])
            and not _has_vector_bullet_to_left(curr_bbox, v_bullets)
        ):
            split = False
        elif (
            avg_size < 16.5
            and (block_x1 - prev_bbox[2]) > block_width * 0.25
            and block_width > 160
            and prev["text"].rstrip().endswith((".", "!", "?", ":", "”", '"', "’", ")"))
        ):
            split = True
        elif (
            first_word
            and block_width > 160
            and not prev["text"].rstrip().endswith("-")
            and not ("■" in prev_s and prev_s.rfind("■") > prev_s.rfind("\u2003"))
            and (prev_bbox[2] + first_word_w + 26.0) < (max(ln["bbox"][2] for ln in groups[-1]) if len(groups[-1]) >= 2 else block_x1)
            and ((max(ln["bbox"][2] for ln in groups[-1]) if len(groups[-1]) >= 2 else block_x1) - prev_bbox[2]) > 50.0
            and (abs(prev_bbox[0] - block_x0) < block_width * 0.30 or curr_bbox[0] <= prev_bbox[0] + 4.0)
            and not (
                avg_size <= 9.5
                and abs(curr_bbox[0] - prev_bbox[0]) <= 2.5
                and v_gap <= avg_size * 0.55
                and not prev_s.endswith((".", "!", "?", ":", ";"))
                and (first_word[0].islower() or prev_s.lower().endswith((" of", " and", " or", " to", " for", " in", " with", " by", " on", " as", " the", " a", " an")))
            )
        ):
            split = True
        elif min(prev_bbox[2], curr_bbox[2]) <= max(prev_bbox[0], curr_bbox[0]):
            split = True
        elif curr_bbox[0] < (prev_bbox[0] - avg_size * 0.65):
            indent_diff = prev_bbox[0] - curr_bbox[0]
            is_normal_first_line_wrap = (
                len(groups[-1]) == 1
                and indent_diff <= 36.0
                and prev["color"] == curr["color"]
                and (block_x1 - prev_bbox[2]) <= (first_word_w + 26.0)
            )
            if not is_normal_first_line_wrap:
                split = True
        elif curr_bbox[0] > (prev_bbox[0] + avg_size * 0.65):
            # Novo parágrafo com recuo de 1ª linha (estilo Springer/acadêmico):
            # se a linha anterior terminou frase ('.', '!', '?', '”', '"') e não é cabeçalho de lista com recuo pendente,
            # um recuo súbito para a direita sempre inicia novo parágrafo (nunca hanging wrap).
            _prev_ends_sentence = prev_s.endswith((".", "!", "?", "”", '"', "’"))
            _prev_is_hanging_lead = bool(
                len(groups[-1]) == 1
                and (
                    BULLET_START_RE.match(prev_s)
                    or re.match(r"^(?:\(\d+\)|\d+[.)]|[A-Za-z]\))\s+", prev_s)
                )
            )
            is_hanging_wrap = (
                (block_x1 - prev_bbox[2]) <= (first_word_w + 26.0)
                and (not _prev_ends_sentence or _prev_is_hanging_lead)
            )
            if not is_hanging_wrap:
                split = True
        elif abs(curr_bbox[1] - prev_bbox[1]) <= 3.5 and (curr_bbox[0] - prev_bbox[2]) > 28.0:
            split = True

        if not split:
            prev_vis = [s for s in prev.get("spans", []) if s.get("text", "").strip()]
            curr_vis = [s for s in curr.get("spans", []) if s.get("text", "").strip()]
            if prev_vis and curr_vis:
                prev_last_col = int_color_to_hex(prev_vis[-1].get("color", 0)).lower()
                curr_first_col = int_color_to_hex(curr_vis[0].get("color", 0)).lower()
                curr_has_accent = any(
                    not _is_neutral_body_color(int_color_to_hex(s.get("color", 0)).lower())
                    for s in curr_vis[1:]
                )
                if (
                    not _is_neutral_body_color(prev_last_col)
                    and _is_neutral_body_color(curr_first_col)
                    and curr_has_accent
                    and "," in curr_vis[0].get("text", "")
                ):
                    split = True

        if split:
            groups.append([curr])
        else:
            groups[-1].append(curr)

    if forced_groups:
        groups = groups + forced_groups
        groups.sort(key=lambda g: (round(g[0]["bbox"][1] / 4.0), g[0]["bbox"][0]))
    return groups


def _detect_alignment(
    lines: List[Dict[str, Any]],
    bbox: List[float],
    in_diagram: bool,
    vector_regions: Optional[List[pymupdf.Rect]] = None,
    page_left_margin: float = 72.0,
    page_width: Optional[float] = None,
) -> Tuple[str, float]:
    """
    Detecta o alinhamento ('left', 'justify', 'center', 'right') e o recuo de primeira linha (em pt)
    de forma 100% dinâmica para qualquer editora ou layout de página.
    """
    x0, y0, x1, y1 = bbox
    width = max(x1 - x0, 1.0)
    full_text = " ".join(ln["text"].strip() for ln in lines).strip()

    if full_text.startswith(("—", "–")) and x0 > (page_left_margin + 120.0) and width < 240.0:
        return ("right", 0.0)

    dom_fsize = max((float(ln.get("size", 10.0)) for ln in lines), default=10.0)
    if dom_fsize >= 18.0 and x0 > (page_left_margin + 80.0) and x1 >= 440.0:
        return ("right", 0.0)

    is_bullet_block = bool(lines and BULLET_START_RE.match((lines[0].get("text") or "").lstrip()))

    if len(lines) == 1:
        if in_diagram and width < 180 and vector_regions:
            enclosing = [
                r for r in vector_regions
                if r.x0 - 4.0 <= x0 and r.x1 + 4.0 >= x1 and r.y0 - 4.0 <= y0 and r.y1 + 4.0 >= y1
            ]
            if enclosing:
                smallest_box = min(enclosing, key=lambda r: r.width * r.height)
                left_pad = x0 - smallest_box.x0
                right_pad = smallest_box.x1 - x1
                is_tight_centered = (left_pad >= 2.0 and right_pad >= 2.0 and abs(left_pad - right_pad) <= 4.5)
                is_wide_centered = (left_pad > 8.0 and right_pad > 8.0 and abs(left_pad - right_pad) <= max(14.0, smallest_box.width * 0.12))
                if (is_tight_centered or is_wide_centered) and smallest_box.width < 220.0:
                    return ("center", 0.0)
        if (
            not in_diagram
            and not is_bullet_block
            and page_width is not None
            and page_width >= 200.0
            and len(full_text) >= 4
            and not full_text.isdigit()
        ):
            left_margin = x0
            right_margin = page_width - x1
            line_center = (x0 + x1) / 2.0
            page_center = page_width / 2.0
            if (
                left_margin >= 88.0
                and right_margin >= 88.0
                and width <= page_width * 0.72
                and abs(line_center - page_center) <= 8.0
            ):
                return ("center", 0.0)
        return ("left", 0.0)

    if is_bullet_block:
        first_indent = 0.0
    else:
        first_indent = max(0.0, lines[0]["bbox"][0] - min(ln["bbox"][0] for ln in lines[1:]))
        if first_indent < 4.0:
            first_indent = 0.0

    right_gaps_all = [x1 - ln["bbox"][2] for ln in lines]
    left_gaps_all = [ln["bbox"][0] - x0 for ln in lines]
    if (
        width < 240.0
        and x0 > (page_left_margin + 80.0)
        and first_indent == 0.0
        and max(right_gaps_all) < 4.0
        and max(left_gaps_all) > 8.0
    ):
        return ("right", 0.0)

    block_center = (x0 + x1) / 2.0
    centers_diff = [abs(((ln["bbox"][0] + ln["bbox"][2]) / 2.0) - block_center) for ln in lines]
    line_sym_diffs = [abs((ln["bbox"][0] - x0) - (x1 - ln["bbox"][2])) for ln in lines]
    is_first_line_indented_prose = (first_indent >= 6.0 and max((ln["bbox"][0] - x0) for ln in lines[1:]) < 3.5)
    if (
        not is_bullet_block
        and not is_first_line_indented_prose
        and max(centers_diff) < 6.0
        and max(left_gaps_all) > 8.0
        and max(line_sym_diffs) < 6.0
    ):
        return ("center", 0.0)

    non_final = lines[:-1]
    right_gaps = [x1 - ln["bbox"][2] for ln in non_final]
    all_spans = [
        sp for ln in lines for sp in ln.get("spans", [])
        if sp.get("text", "").strip()
    ]
    max_line_sz = max(
        [float(sp.get("size", 10.0)) for sp in all_spans]
        + [float(ln.get("size", 10.0)) for ln in lines],
        default=10.0,
    )
    all_bold_short_heading = (
        len(lines) <= 3
        and (
            (
                bool(all_spans)
                and all(
                    bool(sp.get("flags", 0) & 16) or "bold" in str(sp.get("font", "")).lower()
                    for sp in all_spans
                )
            )
            or (not all_spans and all(bool(ln.get("bold")) for ln in lines))
        )
    )
    can_justify_bullet = (
        not is_bullet_block
        or (
            len(lines) >= 3
            and (page_width is None or x1 >= page_width - max(page_left_margin, 50.0) - 12.0)
        )
    )
    if (
        can_justify_bullet
        and non_final
        and max_line_sz < 16.0
        and not all_bold_short_heading
        and sum(1 for g in right_gaps if g < 8.0) / len(non_final) >= 0.65
        and width > 140
    ):
        return ("justify", first_indent)

    return ("left", first_indent)


def sort_page_blocks_column_aware(
    page_blocks: List[Dict[str, Any]],
    page_width: float = 595.0,
) -> List[Dict[str, Any]]:
    """
    Detector geométrico universal de layouts de 2 colunas (artigos acadêmicos, livros Springer/MIT/Wiley, sidebars):
    ordena Coluna 1 (topo -> base) seguida da Coluna 2 (topo -> base), preservando divisores de largura inteira.
    """
    if len(page_blocks) < 4:
        return page_blocks

    mid_x = page_width * 0.50
    left_prose = [
        b for b in page_blocks
        if b.get("type") == "PROSE"
        and int(b.get("orig_line_count", 1)) >= 2
        and (b["bbox"][2] - b["bbox"][0]) >= 85.0
        and b["bbox"][2] <= page_width * 0.53
        and b["bbox"][1] >= 46.0
    ]
    right_prose = [
        b for b in page_blocks
        if b.get("type") == "PROSE"
        and int(b.get("orig_line_count", 1)) >= 2
        and (b["bbox"][2] - b["bbox"][0]) >= 85.0
        and b["bbox"][0] >= page_width * 0.47
        and b["bbox"][1] >= 46.0
    ]
    if len(left_prose) < 2 or len(right_prose) < 2:
        return page_blocks

    l_y0 = min(b["bbox"][1] for b in left_prose)
    l_y1 = max(b["bbox"][3] for b in left_prose)
    r_y0 = min(b["bbox"][1] for b in right_prose)
    r_y1 = max(b["bbox"][3] for b in right_prose)
    if (min(l_y1, r_y1) - max(l_y0, r_y0)) < 40.0:
        return page_blocks

    gutter_x = (max(b["bbox"][2] for b in left_prose) + min(b["bbox"][0] for b in right_prose)) / 2.0
    if not (page_width * 0.35 <= gutter_x <= page_width * 0.65):
        gutter_x = mid_x

    pre_sorted = sorted(page_blocks, key=lambda b: (float(b["bbox"][1]), float(b["bbox"][0])))
    ordered: List[Dict[str, Any]] = []
    col_band: List[Dict[str, Any]] = []

    def _flush_col_band() -> None:
        if not col_band:
            return
        col1 = [b for b in col_band if ((b["bbox"][0] + b["bbox"][2]) / 2.0) < gutter_x]
        col2 = [b for b in col_band if ((b["bbox"][0] + b["bbox"][2]) / 2.0) >= gutter_x]
        if col1 and col2:
            for b in col1:
                b["column_index"] = 1
                b["total_columns"] = 2
            for b in col2:
                b["column_index"] = 2
                b["total_columns"] = 2
            ordered.extend(sorted(col1, key=lambda b: (float(b["bbox"][1]), float(b["bbox"][0]))))
            ordered.extend(sorted(col2, key=lambda b: (float(b["bbox"][1]), float(b["bbox"][0]))))
        else:
            ordered.extend(col_band)
        col_band.clear()

    for b in pre_sorted:
        bx0, by0, bx1, _by1 = b["bbox"]
        spans_gutter = (bx0 < gutter_x - 18.0 and bx1 > gutter_x + 18.0) or by0 < 46.0
        if spans_gutter:
            _flush_col_band()
            b["column_index"] = 0
            b["total_columns"] = 2
            ordered.append(b)
        else:
            col_band.append(b)
    _flush_col_band()

    for seq_idx, b in enumerate(ordered, start=1):
        pnum = int(b.get("page", 1))
        if "_eq" not in str(b.get("id", "")):
            b["id"] = f"p{pnum:03d}_b{seq_idx:03d}"
    return ordered
