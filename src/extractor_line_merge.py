"""Fusão de linhas horizontais colineares, anexação de sobrescritos/subscritos e separação de capitulares (Drop-Caps)."""
import re
from typing import Any, Dict, List, Optional

from .extractor_tables import (
    _find_table_col_for_bbox,
    _split_span_for_midline_superscript,
)
from .font_manager import detect_font_category


def _merge_collinear_lines(
    raw_lines: List[Dict[str, Any]],
    table_regions: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Funde objetos `line` que o PDF emitiu separadamente na mesma linha horizontal (mesma coordenada Y),
    como ocorre quando há código inline, itálico no meio de uma frase ou número sobrescrito de nota de rodapé.
    Separa automaticamente capitulares gigantes (Drop-Caps) para não deslocar a 1ª linha do parágrafo.
    """
    split_dropcap_lines: List[Dict[str, Any]] = []
    for ln in raw_lines:
        spans = [s for s in ln.get("spans", []) if s.get("text", "")]
        if len(spans) >= 2:
            s0_txt = spans[0].get("text", "").strip()
            s0_sz = float(spans[0].get("size", 10.0))
            s1_sz = float(spans[1].get("size", 10.0))
            if (len(s0_txt) == 1 and s0_sz >= max(20.0, s1_sz * 1.85)) or (
                s0_txt.isdigit() and len(s0_txt) <= 2 and s0_sz >= max(16.0, s1_sz * 1.45)
            ):
                dc_bbox = list(spans[0].get("bbox", ln.get("bbox", [0, 0, 0, 0])))
                rest_spans = spans[1:]
                rx0 = min((float(s["bbox"][0]) for s in rest_spans if s.get("bbox")), default=float(dc_bbox[0]))
                ry0 = min((float(s["bbox"][1]) for s in rest_spans if s.get("bbox")), default=float(dc_bbox[1]))
                rx1 = max((float(s["bbox"][2]) for s in rest_spans if s.get("bbox")), default=float(dc_bbox[2]))
                ry1 = max((float(s["bbox"][3]) for s in rest_spans if s.get("bbox")), default=float(dc_bbox[3]))
                split_dropcap_lines.append({"bbox": dc_bbox, "spans": [spans[0]], "dir": ln.get("dir", (1.0, 0.0))})
                split_dropcap_lines.append({"bbox": [rx0, ry0, rx1, ry1], "spans": rest_spans, "dir": ln.get("dir", (1.0, 0.0))})
                continue
        split_dropcap_lines.append(ln)

    valid = [ln for ln in split_dropcap_lines if "".join(s.get("text", "") for s in ln.get("spans", [])).strip()]
    if not valid:
        return []

    def _ltxt(ln: Dict[str, Any]) -> str:
        return "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()

    def _horizontal(ln: Dict[str, Any]) -> bool:
        d = ln.get("dir", (1.0, 0.0))
        return abs(d[0] - 1.0) <= 0.05 and abs(d[1]) <= 0.05

    ghost_ids = set()
    for a in valid:
        ta = _ltxt(a)
        if len(ta) > 12 or not _horizontal(a):
            continue
        ax0, ay0, ax1, ay1 = a["bbox"]
        area_a = max((ax1 - ax0) * (ay1 - ay0), 0.01)
        for b in valid:
            if b is a or not _horizontal(b):
                continue
            tb = _ltxt(b)
            if len(tb) <= len(ta) or ta not in tb:
                continue
            bx0, by0, bx1, by1 = b["bbox"]
            iw = min(ax1, bx1) - max(ax0, bx0)
            ih = min(ay1, by1) - max(ay0, by0)
            if iw > 0 and ih > 0 and (iw * ih) / area_a >= 0.8:
                ghost_ids.add(id(a))
                break
    if ghost_ids:
        valid = [ln for ln in valid if id(ln) not in ghost_ids]

    dedup_valid: List[Dict[str, Any]] = []
    seen_exact_layers = set()
    for ln in valid:
        ta = _ltxt(ln)
        lx0, ly0, lx1, ly1 = ln["bbox"]
        d = ln.get("dir", (1.0, 0.0))
        layer_key = (round(lx0, 0), round(ly0, 0), round(lx1, 0), round(ly1, 0), round(d[0], 1), round(d[1], 1), ta)
        if layer_key in seen_exact_layers:
            continue
        seen_exact_layers.add(layer_key)
        dedup_valid.append(ln)
    valid = dedup_valid

    superscripts: List[Dict[str, Any]] = []
    subscripts: List[Dict[str, Any]] = []
    normal_lines: List[Dict[str, Any]] = []
    all_sizes = [
        float(s.get("size", 10.0))
        for ln in valid
        for s in ln.get("spans", [])
        if s.get("text", "").strip()
    ]
    body_size = max(all_sizes) if all_sizes else 12.0
    long_sizes = [
        float(ln["spans"][0].get("size", 10.0))
        for ln in valid
        if ln.get("spans") and len("".join(s.get("text", "") for s in ln["spans"]).strip()) >= 15
    ]
    if long_sizes:
        long_sizes.sort()
        body_size = long_sizes[len(long_sizes) // 2]

    for ln in valid:
        txt = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
        h = ln["bbox"][3] - ln["bbox"][1]
        sp0 = ln["spans"][0] if ln.get("spans") else {}
        sp_sz = float(sp0.get("size", body_size))
        sp_col = int(sp0.get("color", 0))
        if sp_col == 0xFFFFFF:
            normal_lines.append(ln)
        elif h < 14.0 and ((len(txt) <= 3 and txt.isdigit()) or txt.lower() in ("th", "st", "nd", "rd")):
            superscripts.append(ln)
        elif sp_sz <= min(6.5, body_size * 0.72) and len(txt) <= 6 and h < 12.0:
            subscripts.append(ln)
        else:
            normal_lines.append(ln)

    unattached_scripts: List[Dict[str, Any]] = []
    for sup in superscripts:
        sx0, sy0, sx1, sy1 = sup["bbox"]
        sup_sp0 = sup["spans"][0] if sup.get("spans") else {}
        sup_sz = float(sup_sp0.get("size", body_size))
        sup_col = int(sup_sp0.get("color", 0))
        attached = False
        for host in normal_lines:
            hx0, hy0, hx1, hy1 = host["bbox"]
            host_sp0 = host["spans"][0] if host.get("spans") else {}
            host_sz = float(host_sp0.get("size", body_size))
            host_col = int(host_sp0.get("color", 0))
            if sup_col != host_col or sup_sz > host_sz * 0.85:
                continue
            if (hy0 - 6.0) <= sy0 <= (hy0 + 4.0) and (hy0 + 0.5) < sy1 <= (hy1 + 1.0) and (hx0 - 1.0) <= sx0 <= (hx1 + 8.0):
                if sx0 >= hx1 - 8.0:
                    spans = list(host.get("spans", []))
                    for sp in sup.get("spans", []):
                        sp_copy = dict(sp)
                        sp_copy["flags"] = int(sp_copy.get("flags", 0)) | 1
                        spans.append(sp_copy)
                    host["spans"] = spans
                else:
                    host["spans"] = _split_span_for_midline_superscript(list(host.get("spans", [])), sup, is_superscript=True)
                host["bbox"] = [min(hx0, sx0), min(hy0, sy0), max(hx1, sx1), hy1]
                attached = True
                break
            if (hy0 + 2.5) <= sy0 <= (hy1 + 1.5) and sy1 <= (hy1 + 6.0) and (hx0 - 1.0) <= sx0 <= (hx1 + 6.0):
                if sx0 >= hx1 - 6.0:
                    spans = list(host.get("spans", []))
                    spans.extend(dict(sp) for sp in sup.get("spans", []))
                    host["spans"] = spans
                else:
                    host["spans"] = _split_span_for_midline_superscript(list(host.get("spans", [])), sup, is_superscript=False)
                host["bbox"] = [min(hx0, sx0), min(hy0, sy0), max(hx1, sx1), max(hy1, sy1)]
                attached = True
                break
        if not attached:
            unattached_scripts.append(sup)

    for sub in subscripts:
        sx0, sy0, sx1, sy1 = sub["bbox"]
        sub_sp0 = sub["spans"][0] if sub.get("spans") else {}
        sub_sz = float(sub_sp0.get("size", body_size))
        sub_col = int(sub_sp0.get("color", 0))
        attached = False
        for host in normal_lines:
            hx0, hy0, hx1, hy1 = host["bbox"]
            host_sp0 = host["spans"][0] if host.get("spans") else {}
            host_sz = float(host_sp0.get("size", body_size))
            host_col = int(host_sp0.get("color", 0))
            if sub_col != host_col or sub_sz > host_sz * 0.80:
                continue
            if (hy0 + 2.0) <= sy0 <= (hy1 + 2.0) and sy1 <= (hy1 + 6.5) and (hx0 - 1.0) <= sx0 <= (hx1 + 6.0):
                if sx0 >= hx1 - 6.0:
                    spans = list(host.get("spans", []))
                    spans.extend(dict(sp) for sp in sub.get("spans", []))
                    host["spans"] = spans
                else:
                    host["spans"] = _split_span_for_midline_superscript(list(host.get("spans", [])), sub, is_superscript=False)
                host["bbox"] = [min(hx0, sx0), min(hy0, sy0), max(hx1, sx1), max(hy1, sy1)]
                attached = True
                break
        if not attached:
            unattached_scripts.append(sub)

    valid = normal_lines + unattached_scripts
    valid.sort(key=lambda ln: (ln["bbox"][1], ln["bbox"][0]))
    row_ordered: List[Dict[str, Any]] = []
    curr_row: List[Dict[str, Any]] = []
    for ln in valid:
        if not curr_row:
            curr_row.append(ln)
            continue
        ref = curr_row[0]
        if abs(ln["bbox"][3] - ref["bbox"][3]) <= 4.5 and abs(ln["bbox"][1] - ref["bbox"][1]) <= 4.5:
            curr_row.append(ln)
        else:
            curr_row.sort(key=lambda r: r["bbox"][0])
            row_ordered.extend(curr_row)
            curr_row = [ln]
    if curr_row:
        curr_row.sort(key=lambda r: r["bbox"][0])
        row_ordered.extend(curr_row)
    valid = row_ordered
    merged: List[Dict[str, Any]] = [valid[0]]

    for curr in valid[1:]:
        prev = merged[-1]
        py0, py1 = prev["bbox"][1], prev["bbox"][3]
        cy0, cy1 = curr["bbox"][1], curr["bbox"][3]
        gap_x = curr["bbox"][0] - prev["bbox"][2]

        prev_spans_non_bullet = [
            s for s in prev.get("spans", [])
            if s.get("text", "").strip() and not (s.get("text", "").strip() in ("■", "▪", "•", "◆", "¡") and float(s.get("size", 10.0)) <= 6.5)
        ]
        curr_spans_non_bullet = [
            s for s in curr.get("spans", [])
            if s.get("text", "").strip() and not (s.get("text", "").strip() in ("■", "▪", "•", "◆", "¡") and float(s.get("size", 10.0)) <= 6.5)
        ]
        prev_sp = prev_spans_non_bullet[-1] if prev_spans_non_bullet else (prev.get("spans") or [{}])[-1]
        curr_sp = curr_spans_non_bullet[0] if curr_spans_non_bullet else (curr.get("spans") or [{}])[0]
        prev_cat = detect_font_category(prev_sp.get("font", ""), prev_sp.get("flags", 0))
        curr_cat = detect_font_category(curr_sp.get("font", ""), curr_sp.get("flags", 0))
        prev_sz = float(prev_sp.get("size", 10.0))
        curr_sz = float(curr_sp.get("size", 10.0))
        prev_col = int(prev_sp.get("color", 0))
        curr_col = int(curr_sp.get("color", 0))
        prev_txt = "".join(s.get("text", "") for s in prev.get("spans", [])).strip()
        curr_txt = "".join(s.get("text", "") for s in curr.get("spans", [])).strip()
        prev_d = prev.get("dir", (1.0, 0.0))
        curr_d = curr.get("dir", (1.0, 0.0))
        is_rot = (abs(prev_d[0] - 1.0) > 0.05 or abs(prev_d[1]) > 0.05 or abs(curr_d[0] - 1.0) > 0.05 or abs(curr_d[1]) > 0.05)

        is_diagram_or_table_sz = min(prev_sz, curr_sz) <= 9.2
        is_inline_delimiter = prev_txt in ("{", "[", "(", "+", "•") or curr_txt in ("}", "]", ")", "+")
        is_caption_prefix = bool(
            re.match(
                r"^(?:Figure|Fig\.|Table|Listing|Algorithm|Box|Chart|Example|Note|Tip|Warning)\s+[A-Z0-9]+(?:[.\-]\d+)?[:.]?$",
                prev_txt,
                re.IGNORECASE,
            )
        )
        is_inline_toc_page_num = bool(
            not is_diagram_or_table_sz
            and prev_col == curr_col
            and abs(cy1 - py1) <= 3.0
            and re.match(r"^(?:\d{1,4}|[ivxlcdm]{1,6})$", curr_txt)
            and re.search(r"[A-Za-z]{3,}", prev_txt)
            and not re.match(r"^(?:appendix|chapter|part|section)\s*$", prev_txt, re.IGNORECASE)
        )
        is_inline_toc_bullet_cont = bool(
            not is_diagram_or_table_sz
            and abs(cy1 - py1) <= 3.0
            and curr_txt
            and curr_txt[0] in ("■", "▪", "•", "◆", "¡")
            and re.search(r"(?:^|\s)\d{1,4}$", prev_txt)
        )
        if is_caption_prefix:
            max_collinear_gap = 22.0
        elif is_inline_toc_page_num or is_inline_toc_bullet_cont:
            max_collinear_gap = 16.0
        elif is_diagram_or_table_sz:
            max_collinear_gap = 2.0 if (prev_col != curr_col and not is_inline_delimiter) else 3.2
        else:
            max_collinear_gap = 14.0 if (prev_cat != curr_cat) else 6.0

        # Texto justificado emitido palavra-a-palavra na mesma linha de base (mesma fonte/cor, ex.: Manning Verdana 8.24pt
        # ou caixas de dica O'Reilly) pode ter espaços esticados até ~1.2x o corpo da fonte (~9.9-11.5pt),
        # ainda bem abaixo de calhas de coluna (>=14pt). Colunas de tabela distintas são barradas por `diff_table_cols`.
        if (
            not is_caption_prefix
            and not is_inline_toc_page_num
            and not is_inline_toc_bullet_cont
            and prev_cat == curr_cat
            and prev_col == curr_col
            and prev_sp.get("font") == curr_sp.get("font")
            and abs(cy0 - py0) <= 1.5
            and abs(cy1 - py1) <= 1.5
            and (not is_diagram_or_table_sz or prev_sp.get("text", "").endswith(" "))
        ):
            max_collinear_gap = max(max_collinear_gap, min(11.5, prev_sz * 1.2))

        # Consciência nativa de colunas de tabela (PyMuPDF.find_tables):
        # - Palavras na mesma coluna de tabela com texto justificado podem ter gap até 28pt e DEVEM fundir;
        # - Palavras em colunas diferentes da mesma tabela JAMAIS devem fundir!
        prev_tcol = _find_table_col_for_bbox(prev["bbox"], table_regions)
        curr_tcol = _find_table_col_for_bbox(curr["bbox"], table_regions)
        diff_table_cols = bool(
            prev_tcol is not None
            and curr_tcol is not None
            and prev_tcol[0] == curr_tcol[0]
            and prev_tcol[1] != curr_tcol[1]
        )
        same_table_col = bool(
            prev_tcol is not None
            and curr_tcol is not None
            and prev_tcol[0] == curr_tcol[0]
            and prev_tcol[1] == curr_tcol[1]
        )
        if same_table_col and prev_col == curr_col:
            max_collinear_gap = max(max_collinear_gap, 28.0)

        is_sans_annotation_next_to_mono = (
            is_diagram_or_table_sz
            and {prev_cat, curr_cat} == {"sans", "mono"}
            and gap_x > 1.2
        )
        is_inline_serif_mono_mix = (
            {prev_cat, curr_cat} == {"serif", "mono"}
            and max(prev_sz, curr_sz) >= 9.4
            and min(prev_sz, curr_sz) >= 8.0
            and abs(cy1 - py1) <= 2.5
        )
        if is_inline_serif_mono_mix:
            max_collinear_gap = max(max_collinear_gap, 14.0)
        max_sz_diff = 1.8 if is_inline_serif_mono_mix else 1.1

        if (
            not is_rot
            and not diff_table_cols
            and not is_sans_annotation_next_to_mono
            and abs(curr_sz - prev_sz) < max_sz_diff
            and (is_caption_prefix or is_inline_toc_page_num or is_inline_toc_bullet_cont or is_inline_serif_mono_mix or not is_diagram_or_table_sz or prev_col == curr_col or is_inline_delimiter or gap_x <= 1.5)
            and abs(cy1 - py1) <= (3.5 if is_diagram_or_table_sz else 6.5)
            and abs(cy0 - py0) <= (3.0 if is_diagram_or_table_sz else 4.5)
            and -2.0 <= gap_x <= max_collinear_gap
        ):
            spans = list(prev.get("spans", []))
            if gap_x > 1.5 and spans and not spans[-1].get("text", "").endswith((" ", "\u2002", "\u2003")):
                spans[-1] = dict(spans[-1])
                sep_ch = "\u2003" if (is_inline_toc_page_num and gap_x >= 6.0) else ("\u2002" if is_inline_toc_bullet_cont else " ")
                spans[-1]["text"] = spans[-1].get("text", "").rstrip() + sep_ch
            spans.extend(curr.get("spans", []))
            new_bbox = [
                min(prev["bbox"][0], curr["bbox"][0]),
                min(py0, cy0),
                max(prev["bbox"][2], curr["bbox"][2]),
                max(py1, cy1),
            ]
            merged[-1] = {"bbox": new_bbox, "spans": spans}
        else:
            merged.append(curr)

    return merged
