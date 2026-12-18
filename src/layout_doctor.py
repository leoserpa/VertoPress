"""
Doutor Estrutural e de Layout Pré-Build (`Structure & Layout Doctor` — `traduz-livro doctor`):
Varre todos os lotes JSON e o PDF original para diagnosticar e autocurar (quando `auto_fix=True`)
as 6 classes de defeitos estruturais e visuais antes ou depois da compilação:
1. Parágrafos de corpo/lista classificados erroneamente como `align: "center"` (última linha centralizada).
2. Marcadores de lista (`■`, `\\uf0a1`, `\\uf0b7`, `•`) fundidos no meio de parágrafos sem `<br>`.
3. Entradas de Sumário (TOC) que perderam o número de página final (`\\u2003<num>`) durante a tradução.
4. Palavras ou sintagmas duplicados na fronteira de parágrafos divididos por código inline (`<c>`/`<m>`).
5. Rótulos vetoriais sobrepostos a capturas de tela rasterizadas (`hybrid_screenshot_callouts`) acima do orçamento.
6. Cobertura de rótulos de gráficos vetoriais sem fonte (`erase_vector_drawings`) e seleção estratificada
   das 5 categorias críticas de páginas para inspeção visual (`stratified_qa_pages`).
"""
import difflib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import pymupdf

from .config import PDF_DICT_TEXT_FLAGS, WORK_DIR

_TOC_HEADER_RE = re.compile(r"^\s*(?:contents|table\s+of\s+contents|sumário|índice\s+geral)\s*$", re.IGNORECASE)
_TOC_TRAILING_PAGE_RE = re.compile(r"(?:\u2003|\u2002|\s{2,}|\s+)(\d{1,4}|[ivxlcdm]{1,6})\s*$")
_MID_BLOCK_SPAN_BULLET_RE = re.compile(
    r'(?<!^)(?<!<br>)\s+(<span\s+style="color:#[0-9a-fA-F]+">\s*[■\uf0a1\uf0b7•]\s*</span>)',
    re.IGNORECASE,
)
_BULLET_LEAD_CHARS = ("•", "◦", "▪", "■", "▸", "‣", "◆", "◇", "○", "●", "□")
_SINGLE_BULLET_GLYPHS = {"•", "◦", "▪", "■", "▸", "‣", "◆", "◇", "○", "●", "□", "¡", "\uf0a1", "\uf0b7"}
_NUMBERED_LIST_MARKER_RE = re.compile(r"^(?:\d{1,2}[.)]|[a-z]\)|\(\d{1,2}\)|\([a-z]\))$")
_NUMBERED_LIST_LEAD_RE = re.compile(r"^(?:\d{1,2}[.)]|[a-z]\)|\(\d{1,2}\)|\([a-z]\))\s+\S")


def _strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def _is_zero_width_only_text(text: str) -> bool:
    plain = _strip_tags(text)
    return bool(
        text
        and text not in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]")
        and re.sub(r"[\s\u200b\u200c\u200d\ufeff\u2060]+", "", plain) == ""
    )


def diagnose_and_heal_project_layout(
    book_id: str,
    auto_fix: bool = False,
    preflight: bool = False,
) -> Dict[str, Any]:
    """
    Executa diagnóstico estrutural completo nos lotes de `work/<book_id>/batches/batch_*.json`
    e aplica autocura in-place quando `auto_fix=True`.
    Quando `preflight=True` (logo após `extract` e antes da tradução), também funde na origem
    parágrafos largos de corpo divididos ao meio por tokens de código/itálico inline.
    Retorna relatório detalhado com contagens, páginas afetadas e a lista estratificada de páginas para QA visual.
    """
    project_dir = WORK_DIR / book_id
    manifest_path = project_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifesto não encontrado para '{book_id}': {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_pdf_path = Path(manifest.get("source_pdf", ""))
    batches_dir = project_dir / "batches"
    batch_files = sorted(batches_dir.glob("batch_*.json"))

    # Mapa opcional de imagens raster parciais e recuos de 1ª linha do PDF original
    partial_raster_rects_by_page: Dict[int, List[pymupdf.Rect]] = {}
    vector_outline_frontmatter_pages: List[int] = []
    src_doc: Optional[pymupdf.Document] = None
    if source_pdf_path.exists():
        try:
            src_doc = pymupdf.open(str(source_pdf_path))
            for p_idx in range(len(src_doc)):
                page = src_doc[p_idx]
                pw, ph = page.rect.width, page.rect.height
                p_rects: List[pymupdf.Rect] = []
                for im in page.get_images(full=True):
                    for ir in page.get_image_rects(im[0]):
                        if (ir.width < pw * 0.92 or ir.height < ph * 0.88) and ir.width >= 75.0 and ir.height >= 50.0:
                            p_rects.append(ir)
                if p_rects:
                    partial_raster_rects_by_page[p_idx + 1] = p_rects
                # Alerta informativo (sem alterar o PDF): detecta folha de rosto (págs. 2..4) com títulos em curvas vetoriais
                if 1 <= p_idx <= 3:
                    outline_bands = 0
                    for d in page.get_drawings() or []:
                        fill = d.get("fill")
                        stroke = d.get("color")
                        n_items = len(d.get("items") or [])
                        if fill is None or stroke is not None or n_items < 200:
                            continue
                        dr = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
                        if 6.0 <= dr.height <= 30.0 and dr.width >= 40.0:
                            clip_txt = (page.get_text("text", clip=dr) or "").strip()
                            if len(clip_txt) < 20:
                                outline_bands += 1
                    if outline_bands >= 2:
                        vector_outline_frontmatter_pages.append(p_idx + 1)
        except Exception:
            if src_doc is not None:
                src_doc.close()
                src_doc = None

    centered_prose_fixes: List[Dict[str, Any]] = []
    bullet_alignment_fixes: List[Dict[str, Any]] = []
    mid_block_bullet_fixes: List[Dict[str, Any]] = []
    toc_page_number_fixes: List[Dict[str, Any]] = []
    duplicate_split_tail_fixes: List[Dict[str, Any]] = []
    preflight_merged_splits: List[Dict[str, Any]] = []
    cross_page_stitch_fixes: List[Dict[str, Any]] = []
    glued_words_fixes: List[Dict[str, Any]] = []
    phantom_bold_fixes: List[Dict[str, Any]] = []
    zero_width_ghost_fixes: List[Dict[str, Any]] = []
    image_center_align_fixes: List[Dict[str, Any]] = []
    hybrid_screenshot_callouts: List[Dict[str, Any]] = []
    affected_pages: Set[int] = set()

    toc_pages: Set[int] = set()
    frontmatter_pages: Set[int] = set()
    vector_chart_pages: Set[int] = set()
    hybrid_screenshot_pages: Set[int] = set()
    dense_diagram_pages: Dict[int, int] = {}
    code_listing_pages: Dict[int, int] = {}
    index_or_appendix_pages: Set[int] = set()

    try:
        # Primeiro passe: identifica páginas de Sumário (TOC), Prefácio, Gráficos Vetoriais e Índice
        all_batches_data: List[Tuple[Path, Dict[str, Any]]] = []
        for bp in batch_files:
            bdata = json.loads(bp.read_text(encoding="utf-8"))
            all_batches_data.append((bp, bdata))
            for b in bdata.get("blocks", []):
                pno = int(b.get("page", 1))
                plain_s = _strip_tags(b.get("source_text", ""))
                plain_t = _strip_tags(b.get("translated_text", ""))
                fsize = float(b.get("font_size", 10.0))
                if fsize >= 16.0 and (_TOC_HEADER_RE.match(plain_s) or _TOC_HEADER_RE.match(plain_t)):
                    toc_pages.add(pno)
                elif b.get("bbox", [0, 100, 0, 100])[1] < 45.0 and (_TOC_HEADER_RE.match(plain_s) or _TOC_HEADER_RE.match(plain_t)):
                    toc_pages.add(pno)
                if fsize >= 18.0 and plain_s.lower() in ("preface", "about this book", "acknowledgments"):
                    frontmatter_pages.add(pno)
                if b.get("erase_vector_drawings") or int(b.get("rotation", 0)) in (90, 270):
                    if not str(b.get("id", "")).endswith("_idx_wipe"):
                        vector_chart_pages.add(pno)
                if str(b.get("id", "")).endswith("_idx_wipe") or (fsize >= 16.0 and plain_s.lower().startswith(("appendix ", "index"))):
                    index_or_appendix_pages.add(pno)
                if b.get("type") == "DIAGRAM_LABEL":
                    dense_diagram_pages[pno] = dense_diagram_pages.get(pno, 0) + 1
                if (
                    b.get("type") in ("CODE", "CODE_BLOCK", "CODE_COMMENT")
                    or b.get("font_category") == "mono"
                    or re.match(r"^(?:listing|listagem)\s+\d+", plain_s, re.IGNORECASE)
                ):
                    code_listing_pages[pno] = code_listing_pages.get(pno, 0) + 1

        # Segundo passe: diagnóstico e autocura por lote
        for bp, bdata in all_batches_data:
            modified = False
            blocks = bdata.get("blocks", [])

            for idx, b in enumerate(blocks):
                bid = b.get("id", "")
                pno = int(b.get("page", 1))
                btype = b.get("type", "PROSE")
                src = str(b.get("source_text") or "")
                trn = str(b.get("translated_text") or "")
                if trn in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]"):
                    continue
                if trn and _is_zero_width_only_text(trn):
                    zero_width_ghost_fixes.append({"id": bid, "page": pno})
                    if auto_fix:
                        b["translated_text"] = "[REDACT_ONLY]"
                        modified = True
                        affected_pages.add(pno)
                    continue

                # 0. Modo Preflight (ou blocos ainda sem tradução): funde parágrafos largos de corpo divididos ao meio na extração
                if (preflight or not trn) and idx + 1 < len(blocks) and pno not in toc_pages and pno not in index_or_appendix_pages:
                    b_next = blocks[idx + 1]
                    nb_trn = str(b_next.get("translated_text") or "")
                    if (
                        int(b_next.get("page", -1)) == pno
                        and btype == "PROSE"
                        and b_next.get("type") == "PROSE"
                        and not nb_trn
                        and bool(b.get("bold", False)) == bool(b_next.get("bold", False))
                        and abs(float(b.get("font_size") or 0.0) - float(b_next.get("font_size") or 0.0)) <= 1.0
                        and (b.get("context_hint") or {}).get("layout_role") != "heading"
                    ):
                        bx0, by0, bx1, by1 = [float(v) for v in b.get("bbox", [0, 0, 0, 0])]
                        nx0, ny0, nx1, ny1 = [float(v) for v in b_next.get("bbox", [0, 0, 0, 0])]
                        v_gap = ny0 - by1
                        s1_plain = _strip_tags(src)
                        s2_raw = str(b_next.get("source_text") or "").strip()
                        s2_plain = _strip_tags(s2_raw)
                        if (
                            abs(bx0 - nx0) < 2.5
                            and bx1 > 420.0
                            and 0.5 <= v_gap <= 5.5
                            and float(b_next.get("first_line_indent", 0.0)) < 3.0
                            and s1_plain
                            and s2_plain
                            and not s1_plain.endswith((".", ":", "?", "!", "”", '"', ")"))
                            and (s2_plain[0].islower() or s2_raw.startswith(("<c ", "<m ")))
                        ):
                            preflight_merged_splits.append({
                                "head_id": bid,
                                "tail_id": b_next.get("id", ""),
                                "page": pno,
                            })
                            if auto_fix:
                                # Renumera tokens protegidos de b_next para não colidir com b
                                p_head = dict(b.get("protected_tokens") or {})
                                p_tail = dict(b_next.get("protected_tokens") or {})
                                next_c = max([int(k[1:]) for k in p_head if k.startswith("c") and k[1:].isdigit()] or [0]) + 1
                                next_m = max([int(k[1:]) for k in p_head if k.startswith("m") and k[1:].isdigit()] or [0]) + 1
                                tail_src = s2_raw
                                for old_k, tval in p_tail.items():
                                    if old_k in p_head and p_head[old_k] != tval:
                                        new_k = f"c{next_c}" if old_k.startswith("c") else f"m{next_m}"
                                        if old_k.startswith("c"):
                                            next_c += 1
                                        else:
                                            next_m += 1
                                        p_head[new_k] = tval
                                        tail_src = tail_src.replace(f'id="{old_k}"', f'id="{new_k}"')
                                    else:
                                        p_head[old_k] = tval
                                b["source_text"] = f"{src.rstrip()} {tail_src.lstrip()}"
                                b["protected_tokens"] = p_head
                                u_bbox = [round(min(bx0, nx0), 2), round(min(by0, ny0), 2), round(max(bx1, nx1), 2), round(max(by1, ny1), 2)]
                                b["bbox"] = u_bbox
                                b["redact_bbox"] = u_bbox
                                b["orig_line_count"] = int(b.get("orig_line_count", 1)) + int(b_next.get("orig_line_count", 1))
                                b["source_char_count"] = int(b.get("source_char_count", len(s1_plain))) + int(b_next.get("source_char_count", len(s2_plain)))
                                b["target_char_budget"] = int(b.get("target_char_budget", len(s1_plain))) + int(b_next.get("target_char_budget", len(s2_plain)))
                                b_next["translated_text"] = "[REDACT_ONLY]"
                                src = b["source_text"]
                                modified = True
                                affected_pages.add(pno)

                if not trn and not preflight:
                    continue

                # 0b. Espaçamento de tags <c>/<m> e palavras coladas ('MuskallaEngenheiro', 'antes<c id="c1">')
                if trn:
                    from .editorial_polisher import fix_glued_words_and_tag_spacing
                    spaced_trn, sp_notes = fix_glued_words_and_tag_spacing(trn)
                    if sp_notes and spaced_trn != trn:
                        glued_words_fixes.append({"id": bid, "page": pno, "notes": sp_notes})
                        if auto_fix:
                            b["translated_text"] = spaced_trn
                            trn = spaced_trn
                            modified = True
                            affected_pages.add(pno)

                # 0c. Autocura de negrito fantasma severo (`<b>...</b>`) quando o original tinha zero negrito (HTML ou Markdown)
                if trn and ("<b" in trn.lower() or "<strong" in trn.lower()) and not bool(b.get("bold", False)):
                    from .verifier_linguistics import check_style_fidelity

                    st_findings = check_style_fidelity(
                        src,
                        trn,
                        block_bold=False,
                        block_italic=bool(b.get("italic", False)),
                    )
                    pb_high = next(
                        (f for f in st_findings if f.get("kind") == "phantom_bold_added" and f.get("severity") == "high"),
                        None,
                    )
                    if pb_high is not None:
                        _b_parts = re.split(
                            r"(<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>)",
                            trn,
                            flags=re.IGNORECASE | re.DOTALL,
                        )
                        for _pi in range(0, len(_b_parts), 2):
                            _b_parts[_pi] = re.sub(r"</?(?:b|strong)\b[^>]*>", "", _b_parts[_pi], flags=re.IGNORECASE)
                        cleaned_bold_trn = "".join(_b_parts)
                        if cleaned_bold_trn != trn:
                            phantom_bold_fixes.append({
                                "id": bid,
                                "page": pno,
                                "bold_words": pb_high.get("bold_words", 0),
                                "bold_ratio": pb_high.get("bold_ratio", 0.0),
                            })
                            if auto_fix:
                                b["translated_text"] = cleaned_bold_trn
                                trn = cleaned_bold_trn
                                modified = True
                                affected_pages.add(pno)

                bbox = b.get("bbox", [0.0, 0.0, 0.0, 0.0])
                x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                bw = x1 - x0
                orig_lines = int(b.get("orig_line_count", 1))
                fsize = float(b.get("font_size", 10.0))

                _plain_trn_lead = _strip_tags(trn).lstrip()
                _is_bullet_item = (
                    pno not in toc_pages
                    and not b.get("toc_entry")
                    and (
                        _plain_trn_lead.startswith(_BULLET_LEAD_CHARS)
                        or (fsize <= 12.5 and bool(_NUMBERED_LIST_LEAD_RE.match(_plain_trn_lead)))
                    )
                )

                # 1. Parágrafos de corpo ou itens ancorados à esquerda classificados como 'center'
                if btype in ("PROSE", "LIST_ITEM") and b.get("align") == "center":
                    page_center = 261.0
                    if src_doc is not None and 1 <= pno <= len(src_doc):
                        page_center = float(src_doc[pno - 1].rect.width) / 2.0
                    block_center = (x0 + x1) / 2.0
                    is_wide_body = bw > 250.0 and orig_lines >= 2 and fsize <= 11.5
                    is_left_anchored = x0 < 140.0 and abs(block_center - page_center) > 25.0
                    if is_wide_body or is_left_anchored or _is_bullet_item:
                        if _is_bullet_item:
                            new_align = "left"
                            measured_indent = 0.0
                            bullet_alignment_fixes.append({
                                "id": bid,
                                "page": pno,
                                "old_align": "center",
                                "new_align": "left",
                                "old_first_line_indent": float(b.get("first_line_indent") or 0.0),
                                "new_first_line_indent": 0.0,
                                "reason": "bullet_center_misclassification",
                            })
                        else:
                            new_align = "justify" if is_wide_body else "left"
                            measured_indent = float(b.get("first_line_indent", 0.0))
                            if is_wide_body and measured_indent < 4.0 and src_doc is not None and 1 <= pno <= len(src_doc):
                                spage = src_doc[pno - 1]
                                td = spage.get_text("dict", clip=pymupdf.Rect(x0 - 2, y0 - 2, x1 + 2, y1 + 2), flags=PDF_DICT_TEXT_FLAGS)
                                line_x0s = [
                                    float(ln["bbox"][0])
                                    for blk in td.get("blocks", []) if blk.get("type") == 0
                                    for ln in blk.get("lines", []) if "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
                                ]
                                if len(line_x0s) >= 2 and (line_x0s[0] - min(line_x0s[1:])) >= 6.0:
                                    measured_indent = round(line_x0s[0] - min(line_x0s[1:]), 1)
                                else:
                                    measured_indent = 0.0
                            centered_prose_fixes.append({
                                "id": bid,
                                "page": pno,
                                "old_align": "center",
                                "new_align": new_align,
                                "first_line_indent": measured_indent,
                            })
                        if auto_fix:
                            b["align"] = new_align
                            b["first_line_indent"] = measured_indent
                            modified = True
                            affected_pages.add(pno)

                # 1b. Autocura de alinhamento, first_line_indent e hanging_indent em itens com marcador (bullets)
                if btype in ("PROSE", "LIST_ITEM") and _is_bullet_item:
                    cur_align = b.get("align", "left")
                    cur_indent = float(b.get("first_line_indent") or 0.0)
                    cur_hang = float(b.get("hanging_indent") or 0.0)
                    want_left = (
                        cur_align == "justify"
                        and (
                            trn.count("<c ") >= 2
                            or src.count("<c ") >= 2
                            or (
                                src_doc is not None
                                and 1 <= pno <= len(src_doc)
                                and (orig_lines <= 2 or x1 < float(src_doc[pno - 1].rect.width) - 86.0)
                            )
                        )
                    )
                    top_row = []
                    rest_rows = []
                    if cur_hang < 6.0 and not b.get("merged_bullet_prose") and src_doc is not None and 1 <= pno <= len(src_doc):
                        spage = src_doc[pno - 1]
                        td = spage.get_text("dict", clip=pymupdf.Rect(x0 - 2, y0 - 2, x1 + 2, y1 + 2), flags=PDF_DICT_TEXT_FLAGS)
                        sp_list = [
                            (float(sp["bbox"][0]), float(sp["bbox"][1]), (sp.get("text") or "").strip())
                            for blk in td.get("blocks", []) if blk.get("type") == 0
                            for ln in blk.get("lines", [])
                            for sp in ln.get("spans", [])
                            if (sp.get("text") or "").strip()
                        ]
                        if sp_list:
                            min_y0 = min(sp[1] for sp in sp_list)
                            y_tol = max(4.5, fsize * 0.45)
                            top_row = sorted([sp for sp in sp_list if abs(sp[1] - min_y0) <= y_tol], key=lambda sp: sp[0])
                            rest_rows = [sp for sp in sp_list if abs(sp[1] - min_y0) > y_tol]

                    _top_tok = top_row[0][2] if top_row else ""
                    _top_is_sym = _top_tok in _SINGLE_BULLET_GLYPHS
                    _top_is_num = (not _top_is_sym) and fsize <= 12.5 and bool(_NUMBERED_LIST_MARKER_RE.match(_top_tok))
                    _top_is_list_marker = _top_is_sym or _top_is_num

                    # Caso especial legado: bloco em que bullet (x0 ~ 87pt) e parágrafo flush-left (x0 ~ 72pt) foram fundidos
                    if top_row and _top_is_list_marker and 6.0 <= (top_row[0][0] - x0) <= 32.0:
                        target_merged_indent = round(top_row[0][0] - x0, 2)
                        if not b.get("merged_bullet_prose") or abs(cur_indent - target_merged_indent) > 0.3 or want_left:
                            bullet_alignment_fixes.append({
                                "id": bid,
                                "page": pno,
                                "old_align": cur_align,
                                "new_align": "left" if want_left else cur_align,
                                "old_first_line_indent": cur_indent,
                                "new_first_line_indent": target_merged_indent,
                                "reason": "legacy_merged_bullet_prose",
                            })
                            if auto_fix:
                                b["merged_bullet_prose"] = True
                                b["first_line_indent"] = target_merged_indent
                                b.pop("hanging_indent", None)
                                if want_left:
                                    b["align"] = "left"
                                modified = True
                                affected_pages.add(pno)
                    else:
                        want_reset_indent = cur_indent > 0.5 and not b.get("merged_bullet_prose")
                        measured_hang: Optional[float] = None
                        if top_row and abs(top_row[0][0] - x0) <= 4.5 and _top_is_list_marker:
                            cand_h = (
                                (top_row[1][0] - x0)
                                if len(top_row) >= 2
                                else (min(sp[0] for sp in rest_rows) - x0 if rest_rows else 0.0)
                            )
                            min_h = 8.0 if _top_is_num else 6.0
                            max_h = 36.0 if _top_is_num else 32.0
                            if min_h <= cand_h <= max_h:
                                measured_hang = round(cand_h, 2)
                        if want_left or want_reset_indent or measured_hang is not None:
                            bullet_alignment_fixes.append({
                                "id": bid,
                                "page": pno,
                                "old_align": cur_align,
                                "new_align": "left" if want_left else cur_align,
                                "old_first_line_indent": cur_indent,
                                "new_first_line_indent": 0.0 if want_reset_indent else cur_indent,
                                "hanging_indent": measured_hang if measured_hang is not None else cur_hang,
                                "reason": "bullet_hanging_indent_heal",
                            })
                            if auto_fix:
                                if want_left:
                                    b["align"] = "left"
                                if want_reset_indent:
                                    b["first_line_indent"] = 0.0
                                if measured_hang is not None:
                                    b["hanging_indent"] = measured_hang
                                modified = True
                                affected_pages.add(pno)

                # 2. Marcadores de lista (<span style="color:...">■</span>, \n• ou • inline) fundidos no meio do bloco sem <br>
                if pno not in toc_pages and btype in ("PROSE", "LIST_ITEM"):
                    _bul_parts = re.split(
                        r"(<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>)",
                        trn,
                        flags=re.IGNORECASE | re.DOTALL,
                    )
                    for _bi in range(0, len(_bul_parts), 2):
                        seg = _bul_parts[_bi]
                        if _MID_BLOCK_SPAN_BULLET_RE.search(seg):
                            seg = _MID_BLOCK_SPAN_BULLET_RE.sub(r"<br>\1", seg)
                        if "\n•" in seg or re.search(r"(?<!^)(?<!<br>)(?<!<br/>)\s+•\s+", seg):
                            seg = seg.replace("\n•", "<br/>•")
                            seg = re.sub(r"(?<!^)(?<!<br>)(?<!<br/>)\s+•\s+", "<br/>• ", seg)
                        _bul_parts[_bi] = seg
                    new_trn = "".join(_bul_parts)
                    if new_trn != trn:
                        mid_block_bullet_fixes.append({"id": bid, "page": pno})
                        if auto_fix:
                            b["translated_text"] = new_trn
                            b["align"] = "left"
                            trn = new_trn
                            modified = True
                            affected_pages.add(pno)

                # 3. Entradas de Sumário (TOC) que perderam o número de página final
                if pno in toc_pages and orig_lines <= 2 and fsize <= 14.0:
                    plain_s = _strip_tags(src)
                    plain_t = _strip_tags(trn)
                    m_src_pg = _TOC_TRAILING_PAGE_RE.search(plain_s)
                    if m_src_pg and len(plain_s) >= 5:
                        expected_pg = m_src_pg.group(1)
                        # Trava de segurança: nunca anexa número se o texto já termina com o número
                        # ou se o título sumiu (ex: '40' sozinho virando '40 40')
                        src_letters = len(re.findall(r"[A-Za-zÀ-ÿ]", plain_s))
                        trn_letters = len(re.findall(r"[A-Za-zÀ-ÿ]", plain_t))
                        already_has_pg = bool(
                            re.search(rf"(?:^|\u2003|\u2002|\s){re.escape(expected_pg)}\s*$", plain_t)
                        )
                        title_missing = src_letters >= 10 and trn_letters < max(3, int(src_letters * 0.25))
                        if not already_has_pg and not title_missing:
                            toc_page_number_fixes.append({
                                "id": bid,
                                "page": pno,
                                "restored_page_number": expected_pg,
                            })
                            if auto_fix:
                                b["translated_text"] = f"{trn.rstrip()}\u2003{expected_pg}"
                                trn = b["translated_text"]
                                modified = True
                                affected_pages.add(pno)

                # 4. Sufixo duplicado em parágrafo largo dividido (b1 termina com as mesmas 2..4 palavras que constituem b2 inteiro)
                if idx + 1 < len(blocks):
                    b_next = blocks[idx + 1]
                    if (
                        int(b_next.get("page", -1)) == pno
                        and pno not in toc_pages
                        and btype == "PROSE"
                        and b_next.get("type") == "PROSE"
                        and bw > 260.0
                        and x1 > 400.0
                        and int(b_next.get("orig_line_count", 1)) == 1
                    ):
                        nb_trn = str(b_next.get("translated_text") or "")
                        if nb_trn and nb_trn not in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]"):
                            p1_words = _strip_tags(trn).lower().strip(".,;:!?\"'“”()").split()
                            p2_words = _strip_tags(nb_trn).lower().strip(".,;:!?\"'“”()").split()
                            if 2 <= len(p2_words) <= 4 and len(p1_words) >= len(p2_words) + 4:
                                if p1_words[-len(p2_words):] == p2_words:
                                    duplicate_split_tail_fixes.append({
                                        "head_id": bid,
                                        "tail_id": b_next.get("id", ""),
                                        "page": pno,
                                        "duplicated_tail": " ".join(p2_words),
                                    })
                                    if auto_fix:
                                        b_next["translated_text"] = "[REDACT_ONLY]"
                                        modified = True
                                        affected_pages.add(pno)

                # 5. Textos sobrepostos a capturas de tela rasterizadas (hybrid_screenshot_callouts)
                p_rasters = partial_raster_rects_by_page.get(pno, [])
                if p_rasters:
                    b_rect = pymupdf.Rect(x0, y0, x1, y1)
                    if any(b_rect.intersects(ir) for ir in p_rasters):
                        hybrid_screenshot_pages.add(pno)
                        plain_t = _strip_tags(trn)
                        budget = int(b.get("target_char_budget") or len(plain_t))
                        if len(plain_t) > budget + 8:
                            hybrid_screenshot_callouts.append({
                                "id": bid,
                                "page": pno,
                                "chars": len(plain_t),
                                "budget": budget,
                                "translated_text": plain_t[:80],
                            })

            if auto_fix and modified:
                bp.write_text(json.dumps(bdata, ensure_ascii=False, indent=2), encoding="utf-8")

        # Terceiro passe: verifica continuidade sintática na virada de página/coluna (cross_page_stitch)
        # e cura fragmentos de célula de tabela contidos dentro da bbox de outro bloco na mesma página
        from .verifier import check_cross_page_stitch_continuity
        all_flat_blocks = [b for _, bd in all_batches_data for b in bd.get("blocks", [])]
        contained_fixes: List[Dict[str, Any]] = []
        blocks_by_page_doc: Dict[int, List[Dict[str, Any]]] = {}
        for blk in all_flat_blocks:
            blocks_by_page_doc.setdefault(int(blk.get("page", 1)), []).append(blk)

        for p_doc, p_blks in blocks_by_page_doc.items():
            if p_doc in toc_pages:
                continue
            active_blks = [
                b for b in p_blks
                if b.get("translated_text") not in (None, "", "[REDACT_ONLY]", "[REMOVE_WATERMARK]")
                and b.get("bbox")
            ]
            for i in range(len(active_blks)):
                ba = active_blks[i]
                ra = pymupdf.Rect(ba["bbox"])
                aa = max(1.0, ra.get_area())
                for j in range(i + 1, len(active_blks)):
                    bb = active_blks[j]
                    if ba.get("translated_text") == "[REDACT_ONLY]" or bb.get("translated_text") == "[REDACT_ONLY]":
                        continue
                    rb = pymupdf.Rect(bb["bbox"])
                    ab = max(1.0, rb.get_area())
                    inter = ra & rb
                    if inter.is_empty:
                        continue
                    min_area = min(aa, ab)
                    if (inter.get_area() / min_area) < 0.55:
                        continue
                    outer, inner = (ba, bb) if aa >= ab else (bb, ba)
                    r_out_box = pymupdf.Rect(outer["bbox"])
                    r_in = pymupdf.Rect(inner["bbox"])
                    in_src_plain = re.sub(r"\s+", " ", _strip_tags(str(inner.get("source_text") or "")).strip())
                    out_src_plain = re.sub(r"\s+", " ", _strip_tags(str(outer.get("source_text") or "")).strip())
                    # Caso crítico: bloco mesclado no preflight cujo `[REDACT_ONLY]` foi sobrescrito na tradução
                    # (o source_text inteiro de inner está literalmente contido dentro do source_text de outer).
                    if len(in_src_plain) >= 20 and in_src_plain in out_src_plain:
                        contained_fixes.append({
                            "outer_id": outer.get("id", ""),
                            "inner_id": inner.get("id", ""),
                            "page": p_doc,
                            "inner_text": in_src_plain[:50],
                        })
                        if auto_fix:
                            r_out = pymupdf.Rect(outer.get("redact_bbox") or outer["bbox"])
                            r_in_red = pymupdf.Rect(inner.get("redact_bbox") or inner["bbox"])
                            merged_red = r_out | r_in_red
                            outer["redact_bbox"] = [round(merged_red.x0, 2), round(merged_red.y0, 2), round(merged_red.x1, 2), round(merged_red.y1, 2)]
                            inner["translated_text"] = "[REDACT_ONLY]"
                            affected_pages.add(p_doc)
                        continue

                    in_alnum = re.sub(r"[^0-9a-zA-ZÀ-ÿ]+", " ", in_src_plain).strip().lower()
                    out_alnum = re.sub(r"[^0-9a-zA-ZÀ-ÿ]+", " ", out_src_plain).strip().lower()
                    in_trn_alnum = re.sub(r"[^0-9a-zA-ZÀ-ÿ]+", " ", _strip_tags(str(inner.get("translated_text") or ""))).strip().lower()
                    out_trn_alnum = re.sub(r"[^0-9a-zA-ZÀ-ÿ]+", " ", _strip_tags(str(outer.get("translated_text") or ""))).strip().lower()
                    is_wide_dup = (inter.get_area() / min_area) >= 0.65 and (
                        (
                            len(in_alnum) >= 18
                            and (
                                in_alnum in out_alnum
                                or difflib.SequenceMatcher(None, in_alnum, out_alnum).ratio() >= 0.86
                            )
                        )
                        or (
                            len(in_trn_alnum) >= 18
                            and (
                                in_trn_alnum in out_trn_alnum
                                or difflib.SequenceMatcher(None, in_trn_alnum, out_trn_alnum).ratio() >= 0.86
                            )
                        )
                    )
                    if is_wide_dup:
                        contained_fixes.append({
                            "outer_id": outer.get("id", ""),
                            "inner_id": inner.get("id", ""),
                            "page": p_doc,
                            "inner_text": in_src_plain[:50],
                        })
                        if auto_fix:
                            r_out = pymupdf.Rect(outer.get("redact_bbox") or outer["bbox"])
                            r_in_red = pymupdf.Rect(inner.get("redact_bbox") or inner["bbox"])
                            merged_red = r_out | r_in_red
                            outer["redact_bbox"] = [round(merged_red.x0, 2), round(merged_red.y0, 2), round(merged_red.x1, 2), round(merged_red.y1, 2)]
                            inner["translated_text"] = "[REDACT_ONLY]"
                            affected_pages.add(p_doc)
                        continue
                    # Nunca funde parágrafos largos de prosa (>235pt com >=3 linhas) com fragmentos de fórmula/citação inline
                    if max(r_out_box.width, r_in.width) >= 235.0 or (
                        r_out_box.width >= 200.0 and int(outer.get("orig_line_count", 1)) >= 3
                    ):
                        continue
                    in_plain = _strip_tags(str(inner.get("translated_text") or "")).strip()
                    out_plain = _strip_tags(str(outer.get("translated_text") or "")).strip()
                    # Ignora subscritos/sobrescritos matemáticos minúsculos (ex: 't', 'i')
                    if r_in.height <= 8.5 and len(in_plain) <= 4 and ("<m " in str(outer.get("source_text") or "") or "<m " in str(outer.get("translated_text") or "")):
                        continue
                    contained_fixes.append({
                        "outer_id": outer.get("id", ""),
                        "inner_id": inner.get("id", ""),
                        "page": p_doc,
                        "inner_text": in_plain[:50],
                    })
                    if auto_fix:
                        # Se o texto de inner não está já contido em outer, anexa de forma limpa
                        in_norm = re.sub(r"\s+", " ", in_plain.lower()).strip(".,;: ")
                        out_norm = re.sub(r"\s+", " ", out_plain.lower())
                        if in_norm and in_norm not in out_norm:
                            inner_trn = str(inner.get("translated_text") or "").strip()
                            outer["translated_text"] = f"{str(outer.get('translated_text') or '').rstrip()} {inner_trn}".strip()
                        r_out = pymupdf.Rect(outer.get("redact_bbox") or outer["bbox"])
                        r_in_red = pymupdf.Rect(inner.get("redact_bbox") or inner["bbox"])
                        merged_red = r_out | r_in_red
                        outer["redact_bbox"] = [round(merged_red.x0, 2), round(merged_red.y0, 2), round(merged_red.x1, 2), round(merged_red.y1, 2)]
                        inner["translated_text"] = "[REDACT_ONLY]"
                        affected_pages.add(p_doc)

        if auto_fix and contained_fixes:
            healed_ids = {f["inner_id"] for f in contained_fixes} | {f["outer_id"] for f in contained_fixes}
            for bp, bdata in all_batches_data:
                if any(b.get("id") in healed_ids for b in bdata.get("blocks", [])):
                    bp.write_text(json.dumps(bdata, ensure_ascii=False, indent=2), encoding="utf-8")

        stitch_issues = check_cross_page_stitch_continuity(all_flat_blocks, auto_fix=auto_fix)
        if stitch_issues:
            cross_page_stitch_fixes.extend(stitch_issues)
            if auto_fix:
                tail_ids = {w.get("tail_id") for w in stitch_issues if w.get("tail_id")}
                for bp, bdata in all_batches_data:
                    if any(b.get("id") in tail_ids for b in bdata.get("blocks", [])):
                        for b in bdata.get("blocks", []):
                            if b.get("id") in tail_ids:
                                affected_pages.add(int(b.get("page", 1)))
                        bp.write_text(json.dumps(bdata, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        if src_doc is not None:
            src_doc.close()

    # Monta a seleção estratificada de páginas (6 categorias críticas, incluindo listagens de código) para inspeção visual
    top_dense = [p for p, _ in sorted(dense_diagram_pages.items(), key=lambda kv: (-kv[1], kv[0]))[:4]]
    top_code = [p for p, _ in sorted(code_listing_pages.items(), key=lambda kv: (-kv[1], kv[0]))[:2]]
    stratified_pages: List[int] = []
    for group in (
        sorted(toc_pages)[:4],
        sorted(frontmatter_pages)[:2],
        top_code,
        sorted(vector_chart_pages)[:4],
        sorted(hybrid_screenshot_pages)[:3],
        top_dense,
        sorted(index_or_appendix_pages)[:3],
    ):
        for p in group:
            if p not in stratified_pages:
                stratified_pages.append(p)

    # Quarto passe: verifica imagens/capa não traduzidas em images_manifest.json
    untranslated_cover = False
    untranslated_img_regs: List[Dict[str, Any]] = []
    images_dir = project_dir / "images"
    im_manifest_path = images_dir / "images_manifest.json"
    if im_manifest_path.exists():
        try:
            from .image_auditor import is_suspicious_center_align

            im_data = json.loads(im_manifest_path.read_text(encoding="utf-8"))
            im_modified = False
            for img_entry in im_data.get("images", []):
                if not img_entry.get("has_translatable_text"):
                    continue
                img_pages = [int(p) for p in (img_entry.get("pages") or [])]
                img_w = int(img_entry.get("width", 0) or 0)
                for reg in img_entry.get("regions", []):
                    if not reg.get("container_box") and is_suspicious_center_align(reg, img_w):
                        image_center_align_fixes.append({
                            "xref": img_entry.get("xref"),
                            "region_id": reg.get("region_id"),
                            "pages": img_pages[:5],
                        })
                        if auto_fix:
                            reg["align"] = "left"
                            im_modified = True
                            if len(img_pages) <= 5:
                                affected_pages.update(img_pages)
                t_file = img_entry.get("translated_file")
                missing_rendered = not t_file or not (images_dir / str(t_file)).exists()
                pending_regs = [
                    r for r in img_entry.get("regions", [])
                    if not r.get("skip") and not str(r.get("translated_text") or "").strip()
                ]
                if pending_regs or missing_rendered:
                    if 1 in img_pages or img_entry.get("is_cover_candidate"):
                        untranslated_cover = True
                    untranslated_img_regs.append({
                        "xref": img_entry.get("xref"),
                        "pages": img_pages,
                        "pending_regions": len(pending_regs),
                        "missing_rendered_file": missing_rendered,
                    })
            if auto_fix and im_modified:
                im_manifest_path.write_text(json.dumps(im_data, ensure_ascii=False, indent=2), encoding="utf-8")
            # Capas fatiadas em múltiplos tiles (ex: Manning 2x3) podem não ser lidas pelo OCR por tile:
            # se a página 1 tem >=2 imagens, nenhum tile traduzido e nenhum título >=18pt em texto, sinaliza capa pendente.
            p1_imgs = [im for im in im_data.get("images", []) if 1 in [int(p) for p in (im.get("pages") or [])]]
            p1_has_custom_cover = any(
                im.get("custom_cover_rendered")
                or (im.get("translated_file") and (images_dir / str(im.get("translated_file"))).exists())
                for im in p1_imgs
            )
            p1_has_text_title = any(
                float(b.get("font_size", 0.0) or 0.0) >= 18.0
                for b in blocks_by_page_doc.get(1, [])
                if b.get("translated_text") not in (None, "", "[REDACT_ONLY]", "[REMOVE_WATERMARK]")
            )
            if len(p1_imgs) >= 2 and not p1_has_custom_cover and not p1_has_text_title:
                untranslated_cover = True
        except Exception:
            pass

    total_issues = (
        len(centered_prose_fixes)
        + len(bullet_alignment_fixes)
        + len(mid_block_bullet_fixes)
        + len(toc_page_number_fixes)
        + len(duplicate_split_tail_fixes)
        + len(preflight_merged_splits)
        + len(cross_page_stitch_fixes)
        + len(glued_words_fixes)
        + len(phantom_bold_fixes)
        + len(zero_width_ghost_fixes)
        + len(contained_fixes)
        + len(image_center_align_fixes)
        + len(hybrid_screenshot_callouts)
        + (1 if untranslated_cover else 0)
        + len(untranslated_img_regs)
    )

    from .pt_spellchecker import get_spellchecker_status

    return {
        "book_id": book_id,
        "status": "HEALTHY" if total_issues == 0 else ("HEALED" if auto_fix else "NEEDS_ATTENTION"),
        "auto_fix_applied": auto_fix,
        "preflight_mode": preflight,
        "total_issues_found": total_issues,
        "spellchecker_status": get_spellchecker_status(),
        "affected_pages": sorted(affected_pages),
        "untranslated_cover": untranslated_cover,
        "untranslated_image_regions_count": len(untranslated_img_regs),
        "untranslated_image_regions": untranslated_img_regs,
        "centered_prose_fixes": centered_prose_fixes,
        "bullet_alignment_fixes": bullet_alignment_fixes,
        "mid_block_bullet_fixes": mid_block_bullet_fixes,
        "toc_page_number_fixes": toc_page_number_fixes,
        "duplicate_split_tail_fixes": duplicate_split_tail_fixes,
        "preflight_merged_splits": preflight_merged_splits,
        "cross_page_stitch_fixes": cross_page_stitch_fixes,
        "glued_words_fixes": glued_words_fixes,
        "phantom_bold_fixes": phantom_bold_fixes,
        "zero_width_ghost_fixes": zero_width_ghost_fixes,
        "contained_block_fixes": contained_fixes,
        "image_center_align_fixes": image_center_align_fixes,
        "hybrid_screenshot_callouts_over_budget": hybrid_screenshot_callouts,
        "vector_outline_frontmatter_pages": vector_outline_frontmatter_pages,
        "stratified_qa_categories": {
            "toc_pages": sorted(toc_pages),
            "frontmatter_pages": sorted(frontmatter_pages),
            "code_listing_pages": top_code,
            "vector_chart_pages": sorted(vector_chart_pages),
            "hybrid_screenshot_pages": sorted(hybrid_screenshot_pages),
            "top_dense_diagram_pages": top_dense,
            "index_or_appendix_pages": sorted(index_or_appendix_pages),
        },
        "recommended_stratified_proof_pages": stratified_pages,
    }
