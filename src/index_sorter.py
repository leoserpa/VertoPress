"""Reordenador Alfabético A–Z em Português do Brasil (PT-BR) para páginas de Índice Remissivo de 2 colunas."""
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pymupdf

from .config import WORK_DIR
from .font_manager import get_pillow_font_path

_INDEX_HEADER_RE = re.compile(r"^(?:índice|indice|index|índice\s+remissivo)$", re.IGNORECASE)
_SINGLE_LETTER_RE = re.compile(r"^[A-Z]$")
_STRIP_HTML_RE = re.compile(r"<[^>]+>")


def pt_br_sort_key(text: str) -> str:
    """Chave alfabética normalizada em PT-BR (remove tags HTML, acentos e pontuação inicial)."""
    plain = _STRIP_HTML_RE.sub("", text or "").strip()
    plain = re.sub(r"^[\s\"'“”‘’(\[{\-]+", "", plain)
    nfkd = unicodedata.normalize("NFKD", plain)
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return no_accents.lower()


def pt_br_bucket_letter(text: str) -> str:
    """Retorna a letra de agrupamento A–Z (ou '#' para números/símbolos) de uma entrada do índice em PT-BR."""
    key = pt_br_sort_key(text)
    for ch in key:
        if "a" <= ch <= "z":
            return ch.upper()
        if ch.isdigit():
            return "#"
    return "#"


def detect_index_pages(blocks: List[Dict[str, Any]]) -> List[int]:
    """
    Detecta automaticamente a sequência de páginas de Índice Remissivo (2 colunas) no final do livro.
    Procura páginas com cabeçalho 'índice'/'index' (título >= 15pt ou running header <= 44pt)
    e layout denso de 2 colunas no trecho final do livro, ignorando entradas de Sumário ('index 337').
    """
    by_page: Dict[int, List[Dict[str, Any]]] = {}
    for b in blocks:
        by_page.setdefault(int(b.get("page", 1)), []).append(b)

    if not by_page:
        return []

    max_page = max(by_page.keys())
    min_allowed_page = int(max_page * 0.70) if (max_page > 20 and len(by_page) > 10) else 1

    candidate_pages: List[int] = []
    for pnum in sorted(by_page.keys()):
        if pnum < min_allowed_page:
            continue
        pblocks = by_page[pnum]
        has_idx_hdr = any(
            _INDEX_HEADER_RE.match(_STRIP_HTML_RE.sub("", str(b.get("translated_text") or b.get("source_text") or "")).strip())
            and (
                float(b["bbox"][1]) <= 44.0
                or (float(b["bbox"][1]) <= 260.0 and float(b.get("font_size", 18.0)) >= 15.0)
            )
            for b in pblocks
        )
        left_cnt = sum(1 for b in pblocks if float(b["bbox"][0]) < 210.0 and float(b["bbox"][1]) > 45.0)
        right_cnt = sum(1 for b in pblocks if float(b["bbox"][0]) >= 220.0 and float(b["bbox"][1]) > 45.0)
        has_two_cols = (left_cnt >= 6 and right_cnt >= 4) or (has_idx_hdr and (left_cnt + right_cnt) >= 4)
        if has_idx_hdr and has_two_cols:
            candidate_pages.append(pnum)

    if len(candidate_pages) <= 1:
        return candidate_pages

    # Agrupa candidatos em sequências contíguas (lacuna <= 2 páginas) e mantém todas as sequências
    # com >= 2 páginas (ou a página final do livro), descartando apenas falsos positivos isolados no início/meio
    runs: List[List[int]] = [[candidate_pages[0]]]
    for pnum in candidate_pages[1:]:
        if pnum - runs[-1][-1] <= 2:
            runs[-1].append(pnum)
        else:
            runs.append([pnum])

    multi_page_runs = [r for p_idx, r in enumerate(runs) if len(r) >= 2 or (p_idx == len(runs) - 1 and r[-1] >= max_page - 2)]
    if multi_page_runs:
        return [p for r in multi_page_runs for p in r]
    return runs[-1]


def _parse_two_column_index_entries(
    blocks_by_page: Dict[int, List[Dict[str, Any]]],
    index_pages: List[int],
    page_rects: Optional[Dict[int, Tuple[float, float]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    """
    Analisa as páginas de índice (1 ou 2 colunas) em ordem estrita de leitura,
    reconstruindo entradas principais, continuações de linha e subentradas hierárquicas,
    além de extrair o gabarito geométrico real (dimensões da página, margens, y_start, y_end).
    """
    page_templates: Dict[int, Dict[str, Any]] = {}
    entries: List[Dict[str, Any]] = []
    curr_main: Optional[Dict[str, Any]] = None
    last_target: Optional[Dict[str, Any]] = None  # último alvo (entrada principal ou subentrada) para continuações

    # Pré-varredura global para detectar se o índice do livro tem 1 coluna ou 2 colunas
    parsed_pages: List[Tuple[int, List[Dict[str, Any]], List[Dict[str, Any]], float, float]] = []
    total_left_cnt = 0
    total_right_cnt = 0
    for pnum in sorted(index_pages):
        pblocks = blocks_by_page.get(pnum, [])
        pw, ph = page_rects.get(pnum, (504.0, 660.0)) if page_rects else (504.0, 660.0)
        mid_x = max(220.0, pw * 0.43)
        headers_footers: List[Dict[str, Any]] = []
        body: List[Dict[str, Any]] = []

        for b in pblocks:
            trn = str(b.get("translated_text") or b.get("source_text") or "").strip()
            if trn in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
                continue
            bx0, by0, bx1, by1 = [float(v) for v in b["bbox"]]
            fsize = float(b.get("font_size", 9.0))
            plain = _STRIP_HTML_RE.sub("", trn).strip()
            is_running_hdr_or_title = (
                by0 < 44.0
                or (by0 > (ph - 70.0) and plain.isdigit() and (pw * 0.35) <= bx0 <= (pw * 0.65))
                or (fsize >= 16.0 and _INDEX_HEADER_RE.match(plain))
            )
            if is_running_hdr_or_title:
                headers_footers.append(b)
            else:
                body.append(b)
                if bx0 < mid_x:
                    total_left_cnt += 1
                else:
                    total_right_cnt += 1
        parsed_pages.append((pnum, headers_footers, body, pw, ph))

    min_right_col_blocks = (
        max(2, int(total_left_cnt * 0.35))
        if (total_left_cnt + total_right_cnt) < 12
        else max(4, int(total_left_cnt * 0.12))
    )
    is_single_col = (total_right_cnt == 0) or (total_right_cnt < min_right_col_blocks)
    num_cols = 1 if is_single_col else 2

    for pnum, headers_footers, body, pw, ph in parsed_pages:
        default_y_end = max(582.0, ph - 58.0) if page_rects else 580.0
        default_y_max = max(585.0, ph - 44.0) if page_rects else 585.0
        default_x_max = max(475.0, pw - 36.0) if page_rects else 475.0

        if not body:
            lx0 = 77.0 if is_single_col else (57.0 if pnum % 2 == 0 else 66.0)
            cw = max(360.0, pw - lx0 - 50.0) if is_single_col else 195.0
            page_templates[pnum] = {
                "headers_footers": headers_footers,
                "num_cols": num_cols,
                "left_x0": lx0,
                "right_x0": 270.0 if pnum % 2 == 0 else 279.0,
                "col_width": cw,
                "y_start": 72.0 if is_single_col else 51.5,
                "y_end": default_y_end,
                "body_y0_min": 50.0,
                "body_y1_max": default_y_max,
                "body_x0_min": min(55.0, lx0 - 12.0),
                "body_x1_max": default_x_max,
            }
            continue

        xs0 = [float(b["bbox"][0]) for b in body]
        real_max_x1 = max(float(b["bbox"][2]) for b in body)
        real_max_y1 = max(float(b["bbox"][3]) for b in body)
        y_start = min(float(b["bbox"][1]) for b in body)

        if is_single_col:
            left_raw = list(body)
            right_raw: List[Dict[str, Any]] = []
            left_x0 = min(xs0)
            right_x0 = left_x0
            col_width = max(360.0, min(pw - left_x0 - 40.0, real_max_x1 - left_x0 + 18.0))
            y_end = max(real_max_y1 + 6.0, ph - 58.0) if page_rects else max(real_max_y1 + 6.0, 582.0)
            body_x1_max = max(real_max_x1 + 14.0, pw - 36.0) if page_rects else (real_max_x1 + 14.0)
            body_y1_max = max(real_max_y1 + 16.0, ph - 44.0) if page_rects else (real_max_y1 + 16.0)
        else:
            mid_x = max(220.0, pw * 0.43)
            left_raw = [b for b in body if float(b["bbox"][0]) < mid_x]
            right_raw = [b for b in body if float(b["bbox"][0]) >= mid_x]

            left_x0 = min((float(b["bbox"][0]) for b in left_raw), default=(57.0 if pnum % 2 == 0 else 66.0))
            right_x0 = min((float(b["bbox"][0]) for b in right_raw), default=(left_x0 + 213.0))
            col_width = max(165.0, min(202.0, (right_x0 - left_x0) - 14.0))
            if page_rects and ph > 670.0:
                y_end = max(real_max_y1 + 6.0, ph - 58.0)
                body_x1_max = max(real_max_x1 + 12.0, right_x0 + col_width + 12.0, pw - 36.0)
                body_y1_max = max(real_max_y1 + 14.0, ph - 44.0)
            else:
                raw_y_end = max(596.0 if pnum > min(index_pages) else 578.0, real_max_y1)
                y_end = min(604.0 if pnum > min(index_pages) else 582.0, raw_y_end)
                body_x1_max = max(real_max_x1, right_x0 + col_width) + 12.0
                body_y1_max = max(608.0 if pnum > min(index_pages) else 585.0, real_max_y1 + 6.0)

        page_templates[pnum] = {
            "headers_footers": headers_footers,
            "num_cols": num_cols,
            "left_x0": round(left_x0, 2),
            "right_x0": round(right_x0, 2),
            "col_width": round(col_width, 2),
            "y_start": round(y_start, 2),
            "y_end": round(y_end, 2),
            "body_x0_min": round(min(xs0) - 4.0, 2),
            "body_y0_min": round(y_start - 4.0, 2),
            "body_x1_max": round(body_x1_max, 2),
            "body_y1_max": round(body_y1_max, 2),
        }

        col_pairs = ((left_x0, left_raw),) if is_single_col else ((left_x0, left_raw), (right_x0, right_raw))
        for col_base_x0, col_blocks in col_pairs:
            col_blocks.sort(key=lambda b: (float(b["bbox"][1]), float(b["bbox"][0])))
            for b in col_blocks:
                trn = str(b.get("translated_text") or b.get("source_text") or "").strip()
                src = str(b.get("source_text") or "").strip()
                plain = _STRIP_HTML_RE.sub("", trn).strip()
                if not plain:
                    continue
                bx0 = float(b["bbox"][0])
                fsize = float(b.get("font_size", 9.0))
                indent = bx0 - col_base_x0

                # Pula cabeçalhos de letra única ('A'..'Z' ou 'Símbolos'/'Symbols') — serão regerados em PT-BR
                if (
                    (_SINGLE_LETTER_RE.match(plain) and fsize >= 9.5)
                    or plain.lower() in ("símbolos", "symbols", "números", "numbers")
                ):
                    continue

                if is_single_col:
                    # Em layout de 1 coluna (ex: O'Reilly), subentradas possuem recuo ~20-40pt
                    if indent >= 46.0 and last_target is not None:
                        last_target["text"] = f"{last_target['text']} {trn}".strip()
                        last_target["source_text"] = f"{last_target['source_text']} {src}".strip()
                    elif indent >= 10.0 and curr_main is not None:
                        sub_obj = {"text": trn, "source_text": src}
                        curr_main["subs"].append(sub_obj)
                        last_target = sub_obj
                    else:
                        curr_main = {"text": trn, "source_text": src, "subs": []}
                        entries.append(curr_main)
                        last_target = curr_main
                else:
                    if indent >= 19.0 and last_target is not None:
                        # Linha de continuação (wrapped line) do item imediatamente anterior
                        last_target["text"] = f"{last_target['text']} {trn}".strip()
                        last_target["source_text"] = f"{last_target['source_text']} {src}".strip()
                    elif indent >= 5.0 and curr_main is not None:
                        # Subentrada hierárquica da entrada principal atual
                        sub_obj = {"text": trn, "source_text": src}
                        curr_main["subs"].append(sub_obj)
                        last_target = sub_obj
                    else:
                        # Nova entrada principal
                        curr_main = {"text": trn, "source_text": src, "subs": []}
                        entries.append(curr_main)
                        last_target = curr_main

    return entries, page_templates


def sort_index_entries_pt_br(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ordena entradas principais e subentradas alfabeticamente de A a Z em Português do Brasil."""
    sorted_entries: List[Dict[str, Any]] = []
    for ent in entries:
        ent_copy = {
            "text": ent["text"],
            "source_text": ent.get("source_text", ent["text"]),
            "bucket": pt_br_bucket_letter(ent["text"]),
            "subs": sorted(
                list(ent.get("subs", [])),
                key=lambda s: pt_br_sort_key(s["text"]),
            ),
        }
        sorted_entries.append(ent_copy)

    sorted_entries.sort(
        key=lambda e: (
            0 if e["bucket"] == "#" else 1,
            e["bucket"],
            pt_br_sort_key(e["text"]),
        )
    )
    return sorted_entries


def reflow_sorted_index_into_blocks(
    sorted_entries: List[Dict[str, Any]],
    page_templates: Dict[int, Dict[str, Any]],
    index_pages: List[int],
    font_size: float = 8.8,
) -> Tuple[Dict[int, List[Dict[str, Any]]], int]:
    """
    Redistribui as entradas ordenadas de A–Z nas 2 colunas das páginas originais de índice,
    gerando cabeçalhos de letra ('A', 'B', 'C', ...) e um bloco `[REDACT_ONLY]` por página para
    apagar integralmente o texto em inglês das colunas antigas sem deixar resíduos.
    """
    serif_ttf = get_pillow_font_path(category="serif", bold=False, condensed=False)
    font_obj = pymupdf.Font(fontfile=serif_ttf)

    def _estimate_lines(text_html: str, avail_w: float) -> int:
        plain = _STRIP_HTML_RE.sub("", text_html).strip()
        if not plain:
            return 1
        words = plain.split()
        lines = 1
        curr_w = 0.0
        space_w = font_obj.text_length(" ", fontsize=font_size)
        for w in words:
            ww = font_obj.text_length(w, fontsize=font_size)
            if curr_w > 0 and (curr_w + space_w + ww) > avail_w:
                lines += 1
                curr_w = ww
            else:
                curr_w = ww if curr_w == 0 else (curr_w + space_w + ww)
        return max(1, lines)

    # Monta lista sequencial de itens visuais (cabeçalho de letra, entrada principal, subentrada)
    visual_items: List[Dict[str, Any]] = []
    last_bucket: Optional[str] = None
    for ent in sorted_entries:
        bkt = ent["bucket"]
        if bkt != last_bucket:
            visual_items.append({
                "kind": "letter_header",
                "text": "Símbolos" if bkt == "#" else bkt,
                "source_text": "Symbols" if bkt == "#" else bkt,
            })
            last_bucket = bkt
        visual_items.append({
            "kind": "main",
            "text": ent["text"],
            "source_text": ent.get("source_text", ent["text"]),
        })
        for sub in ent.get("subs", []):
            visual_items.append({
                "kind": "sub",
                "text": sub["text"],
                "source_text": sub.get("source_text", sub["text"]),
            })

    # Constrói lista de slots de coluna (page_num, col_idx) em ordem de leitura
    if not index_pages or not page_templates:
        return {}, 0
    sorted_pnums = [p for p in sorted(index_pages) if p in page_templates]
    if not sorted_pnums:
        return {}, 0
    is_single_col = all(int(page_templates[p].get("num_cols", 2)) == 1 for p in sorted_pnums)
    slots: List[Tuple[int, int]] = []
    for pnum in sorted_pnums:
        slots.append((pnum, 0))
        if int(page_templates[pnum].get("num_cols", 2)) > 1:
            slots.append((pnum, 1))

    # Tenta ajustar line_step caso haja muitas linhas para caber exatamente nas páginas disponíveis
    def _try_layout(cur_fsize: float, line_step: float) -> Tuple[Dict[int, List[Dict[str, Any]]], int]:
        nonlocal font_size
        font_size = cur_fsize
        out_by_page: Dict[int, List[Dict[str, Any]]] = {}
        seq_by_page: Dict[int, int] = {}

        for pnum in sorted_pnums:
            tpl = page_templates[pnum]
            p_list = list(tpl["headers_footers"])
            # Bloco de redação total cobrindo toda a altura real do corpo do índice na página
            w_y1 = float(tpl["body_y1_max"])
            if not is_single_col and float(tpl["y_end"]) <= 604.0:
                w_y1 = min(592.0, w_y1)
            p_list.append({
                "id": f"p{pnum:03d}_idx_wipe",
                "page": pnum,
                "type": "PROSE",
                "source_text": "[INDEX_WIPE]",
                "translated_text": "[REDACT_ONLY]",
                "erase_vector_drawings": True,
                "erase_rect": [tpl["body_x0_min"], tpl["body_y0_min"], tpl["body_x1_max"], w_y1],
                "orig_line_count": 1,
                "source_char_count": 0,
                "target_char_budget": 0,
                "bbox": [tpl["body_x0_min"], tpl["body_y0_min"], tpl["body_x1_max"], w_y1],
                "redact_bbox": [tpl["body_x0_min"], tpl["body_y0_min"], tpl["body_x1_max"], w_y1],
                "font_category": "serif",
                "font_size": cur_fsize,
                "bold": False,
                "italic": False,
                "color": "#231f20",
                "align": "left",
                "line_height": 1.15,
                "first_line_indent": 0.0,
                "protected_tokens": {},
            })
            out_by_page[pnum] = p_list
            seq_by_page[pnum] = 1

        slot_idx = 0
        pnum, col_idx = slots[slot_idx]
        tpl = page_templates[pnum]
        curr_y = tpl["y_start"]
        overflow_cnt = 0
        last_page_left_y_end: Optional[float] = None
        sub_indent_val = 22.0 if is_single_col else 9.0

        def _item_h(it: Dict[str, Any], c_w: float, is_col_top: bool = False) -> float:
            k = it["kind"]
            s_ind = sub_indent_val if k == "sub" else 0.0
            av_w = max(120.0, c_w - s_ind)
            if k == "letter_header":
                t_gap = 0.0 if is_col_top else (10.0 if is_single_col else 5.5)
                return t_gap + (16.0 if is_single_col else 14.0)
            nl = _estimate_lines(it["text"], av_w)
            return max(line_step, nl * (cur_fsize * 1.18)) + (7.0 if is_single_col else 0.8)

        for item_idx, item in enumerate(visual_items):
            if not is_single_col and slot_idx == len(slots) - 2 and last_page_left_y_end is None:
                rem_h = sum(
                    _item_h(rem_it, tpl["col_width"], is_col_top=(r_i == 0))
                    for r_i, rem_it in enumerate(visual_items[item_idx:])
                )
                half_h = max(48.0, rem_h * 0.52)
                last_page_left_y_end = min(tpl["y_end"], tpl["y_start"] + half_h)

            kind = item["kind"]
            col_w = tpl["col_width"]
            sub_indent = sub_indent_val if kind == "sub" else 0.0
            avail_w = max(120.0, col_w - sub_indent)

            if kind == "letter_header":
                top_gap = (8.0 if is_single_col else 5.5) if curr_y > tpl["y_start"] + 1.0 else 0.0
                blk_h = 14.0 if is_single_col else 12.0
                needed_h = top_gap + blk_h + line_step  # evita cabeçalho órfão no fim da coluna
            else:
                n_lines = _estimate_lines(item["text"], avail_w)
                top_gap = 0.0
                blk_h = max(line_step, n_lines * (cur_fsize * 1.18))
                needed_h = blk_h

            eff_y_end = (
                last_page_left_y_end
                if (not is_single_col and slot_idx == len(slots) - 2 and last_page_left_y_end is not None)
                else tpl["y_end"]
            )
            if (curr_y + needed_h) > eff_y_end:
                if slot_idx + 1 < len(slots):
                    slot_idx += 1
                    pnum, col_idx = slots[slot_idx]
                    tpl = page_templates[pnum]
                    curr_y = tpl["y_start"]
                    top_gap = 0.0
                    col_w = tpl["col_width"]
                    avail_w = max(120.0, col_w - sub_indent)
                else:
                    overflow_cnt += 1

            curr_y += top_gap
            base_x = tpl["left_x0"] if col_idx == 0 else tpl["right_x0"]
            bx0 = round(base_x + sub_indent, 2)
            bx1 = round(base_x + col_w, 2)
            by0 = round(curr_y, 2)
            by1 = round(curr_y + blk_h, 2)
            plain_t = _STRIP_HTML_RE.sub("", item["text"]).strip()

            s_num = seq_by_page[pnum]
            seq_by_page[pnum] = s_num + 1
            out_by_page[pnum].append({
                "id": f"p{pnum:03d}_idx{s_num:03d}",
                "page": pnum,
                "type": "PROSE",
                "source_text": item["source_text"],
                "translated_text": item["text"],
                "orig_line_count": 1 if kind == "letter_header" else _estimate_lines(item["text"], avail_w),
                "source_char_count": len(plain_t),
                "target_char_budget": len(plain_t) + 12,
                "bbox": [bx0, by0, bx1, by1],
                "redact_bbox": [bx0, by0, bx1, by1],
                "skip_redact": False,
                "disable_hyphenation": True,
                "index_letter_rule": (kind == "letter_header"),
                "font_category": "sans" if kind == "letter_header" else "serif",
                "orig_font_name": "FranklinGothic-Demi" if kind == "letter_header" else "NewBaskervilleStd-Roman",
                "font_size": round(cur_fsize + 1.2, 2) if kind == "letter_header" else cur_fsize,
                "bold": kind == "letter_header",
                "italic": False,
                "color": "#476b85" if kind == "letter_header" else "#231f20",
                "align": "left",
                "line_height": 1.14,
                "first_line_indent": 0.0,
                "protected_tokens": {},
            })
            curr_y += blk_h + ((9.5 if kind == "letter_header" else 7.0) if is_single_col else (2.0 if kind == "letter_header" else 0.8))

        return out_by_page, overflow_cnt

    # Tenta tamanhos progressivamente mais compactos se necessário para caber 100% nas páginas de índice existentes
    best_layout: Dict[int, List[Dict[str, Any]]] = {}
    best_overflow = 999999
    candidates = (
        ((10.8, 17.5), (10.4, 16.2), (10.0, 14.5), (9.5, 13.5), (9.0, 12.5), (8.4, 11.2))
        if is_single_col
        else ((8.8, 11.4), (8.4, 10.7), (8.0, 10.1), (7.6, 9.6))
    )
    for cand_fsize, cand_step in candidates:
        layout, ov = _try_layout(cand_fsize, cand_step)
        best_layout, best_overflow = layout, ov
        if ov == 0:
            break

    return best_layout, best_overflow


def sort_project_index_pt_br(
    book_id: str,
    index_pages: Optional[List[int]] = None,
    skip_if_sorted: bool = False,
) -> Dict[str, Any]:
    """
    Reordena alfabeticamente de A a Z em Português do Brasil todas as páginas de Índice Remissivo
    nos lotes JSON de `work/<book_id>/batches/`.
    Quando `skip_if_sorted=True` (modo automático no `build`), pula silenciosamente caso o índice já tenha
    sido ordenado (`index_letter_rule=True`) ou caso ainda existam entradas de índice sem tradução.
    """
    project_dir = WORK_DIR / book_id
    batches_dir = project_dir / "batches"
    batch_files = sorted(batches_dir.glob("batch_*.json"))

    all_blocks: List[Dict[str, Any]] = []
    batch_payloads: List[Tuple[Path, Dict[str, Any]]] = []
    for bf in batch_files:
        payload = json.loads(bf.read_text(encoding="utf-8"))
        batch_payloads.append((bf, payload))
        all_blocks.extend(payload.get("blocks", []))

    target_pages = sorted(index_pages) if index_pages else detect_index_pages(all_blocks)
    if not target_pages:
        return {"book_id": book_id, "status": "NO_INDEX_PAGES_FOUND", "index_pages": []}

    if skip_if_sorted:
        idx_blocks = [b for b in all_blocks if int(b.get("page", 1)) in set(target_pages)]
        if any(b.get("index_letter_rule") for b in idx_blocks):
            return {"book_id": book_id, "status": "ALREADY_SORTED", "index_pages": target_pages}
        untranslated = sum(
            1 for b in idx_blocks
            if not (b.get("translated_text") and str(b.get("translated_text")).strip())
        )
        if untranslated > 0:
            return {"book_id": book_id, "status": "SKIPPED_UNTRANSLATED", "index_pages": target_pages}

    blocks_by_page: Dict[int, List[Dict[str, Any]]] = {}
    for b in all_blocks:
        blocks_by_page.setdefault(int(b.get("page", 1)), []).append(b)

    page_rects: Optional[Dict[int, Tuple[float, float]]] = None
    manifest_path = project_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            src_pdf_str = manifest_data.get("source_pdf", "")
            if src_pdf_str and Path(src_pdf_str).exists():
                with pymupdf.open(src_pdf_str) as src_doc:
                    page_rects = {}
                    for tp in target_pages:
                        if 1 <= tp <= len(src_doc):
                            r = src_doc[tp - 1].rect
                            page_rects[tp] = (float(r.width), float(r.height))
        except Exception:
            page_rects = None

    entries, page_templates = _parse_two_column_index_entries(blocks_by_page, target_pages, page_rects=page_rects)
    sorted_entries = sort_index_entries_pt_br(entries)
    reflowed_by_page, overflow_cnt = reflow_sorted_index_into_blocks(sorted_entries, page_templates, target_pages)

    # Atualiza os arquivos batch_*.json substituindo os blocos das páginas de índice
    target_set = set(target_pages)
    placed_pages = set()
    for bf, payload in batch_payloads:
        orig_blocks = payload.get("blocks", [])
        pages_here = sorted({int(b.get("page", 1)) for b in orig_blocks} & target_set)
        if not pages_here:
            continue
        new_blocks = [b for b in orig_blocks if int(b.get("page", 1)) not in target_set]
        for p in pages_here:
            if p not in placed_pages:
                new_blocks.extend(reflowed_by_page.get(p, []))
                placed_pages.add(p)
        payload["blocks"] = new_blocks
        bf.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Se alguma página de índice não pertencia a nenhum batch anterior, anexa no último batch
    missing_pages = [p for p in target_pages if p not in placed_pages]
    if missing_pages and batch_payloads:
        last_bf, last_payload = batch_payloads[-1]
        for p in missing_pages:
            last_payload["blocks"].extend(reflowed_by_page.get(p, []))
        last_bf.write_text(json.dumps(last_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    letters = sorted({e["bucket"] for e in sorted_entries})
    return {
        "book_id": book_id,
        "status": "SORTED",
        "index_pages": target_pages,
        "main_entries_sorted": len(sorted_entries),
        "total_subentries": sum(len(e.get("subs", [])) for e in sorted_entries),
        "letters": letters,
        "overflow_items": overflow_cnt,
    }


def audit_project_index_order_pt_br(
    blocks: List[Dict[str, Any]],
    index_pages: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Audita páginas de Índice Remissivo no fim do livro para garantir que:
    1. As entradas principais traduzidas estão em ordem alfabética A-Z do Português do Brasil (e não na ordem do inglês);
    2. Entradas folhas não perderam seus números localizadores de página durante a tradução.
    """
    target_pages = sorted(index_pages) if index_pages else detect_index_pages(blocks)
    if not target_pages:
        return {
            "has_index": False,
            "status": "NO_INDEX",
            "index_pages": [],
            "main_entries_count": 0,
            "out_of_order_count": 0,
            "missing_locators_count": 0,
            "out_of_order_sample": [],
            "missing_locators_sample": [],
        }

    target_set = set(target_pages)
    idx_blocks = [b for b in blocks if int(b.get("page", 1)) in target_set]
    untranslated_cnt = sum(
        1
        for b in idx_blocks
        if not (b.get("translated_text") and str(b.get("translated_text")).strip())
    )
    if untranslated_cnt > 0:
        return {
            "has_index": True,
            "status": "UNTRANSLATED",
            "index_pages": target_pages,
            "untranslated_blocks_count": untranslated_cnt,
            "main_entries_count": 0,
            "out_of_order_count": 0,
            "missing_locators_count": 0,
            "out_of_order_sample": [],
            "missing_locators_sample": [],
        }

    blocks_by_page: Dict[int, List[Dict[str, Any]]] = {}
    for b in idx_blocks:
        blocks_by_page.setdefault(int(b.get("page", 1)), []).append(b)

    entries, _ = _parse_two_column_index_entries(blocks_by_page, target_pages)
    out_of_order: List[Dict[str, Any]] = []
    missing_locators: List[Dict[str, Any]] = []

    max_rank: Optional[Tuple[int, str, str]] = None
    max_text = ""
    for ent in entries:
        plain_trn = _STRIP_HTML_RE.sub("", str(ent.get("text") or "")).strip()
        plain_src = _STRIP_HTML_RE.sub("", str(ent.get("source_text") or "")).strip()
        if not plain_trn:
            continue
        # Remove sufixo de números de página da chave de comparação alfabética do termo principal
        term_only = re.split(r",\s*\d", plain_trn, maxsplit=1)[0].strip()
        bkt = pt_br_bucket_letter(term_only or plain_trn)
        skey = pt_br_sort_key(term_only or plain_trn)
        rank = (0 if bkt == "#" else 1, bkt, skey)
        if max_rank is not None and rank < max_rank:
            out_of_order.append({
                "entry": plain_trn[:80],
                "bucket": bkt,
                "placed_after": max_text[:80],
            })
        else:
            max_rank = rank
            max_text = plain_trn

        if (
            not ent.get("subs")
            and plain_src
            and not re.search(r"\b(?:see|ver|veja)\b", f"{plain_src} {plain_trn}", re.IGNORECASE)
            and re.search(r"\b\d{1,4}\b", plain_src)
            and not re.search(r"\b\d{1,4}\b", plain_trn)
        ):
            missing_locators.append({
                "source_text": plain_src[:80],
                "translated_text": plain_trn[:80],
            })

    if not out_of_order and not missing_locators:
        status = "PASSED"
    elif out_of_order:
        status = "UNSORTED"
    else:
        status = "MISSING_LOCATORS"

    return {
        "has_index": True,
        "status": status,
        "index_pages": target_pages,
        "main_entries_count": len(entries),
        "out_of_order_count": len(out_of_order),
        "missing_locators_count": len(missing_locators),
        "out_of_order_sample": out_of_order[:15],
        "missing_locators_sample": missing_locators[:15],
    }
