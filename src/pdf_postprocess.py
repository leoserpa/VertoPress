"""Pós-processamento e utilitários de PDF: metadados PT-BR, /PageLabels, links internos/externos, temas de leitura, remoção de sublinhados e edição bilíngue."""
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import pymupdf

from .config import OUTPUT_DIR, PDF_EXTRACT_TEXT_FLAGS


_KNOWN_BOOK_TITLES_PT_BR: Dict[str, str] = {
    "a simple guide to retrieval augmented generation": "Um Guia Simples de Geração Aumentada por Recuperação",
    "ai engineering": "Engenharia de IA — Construindo Aplicações com Modelos de Fundação",
}


def apply_pt_br_pdf_metadata(
    doc: pymupdf.Document,
    manifest: Optional[Dict[str, Any]] = None,
    page_blocks_p1: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """
    Atualiza os metadados internos do PDF (`title`, `subject`) para Português do Brasil
    e grava a tag de idioma/acessibilidade `/Lang (pt-BR)` no catálogo raiz do documento PDF.
    """
    meta = dict(doc.metadata or {})
    orig_title = (meta.get("title") or "").strip()
    manifest = manifest or {}
    book_id = (manifest.get("book_id") or "").lower()

    title_pt = (manifest.get("title_pt_br") or "").strip()
    if not title_pt and orig_title:
        low_orig = orig_title.lower()
        for k_en, v_pt in _KNOWN_BOOK_TITLES_PT_BR.items():
            if k_en in low_orig:
                title_pt = v_pt
                break
    if not title_pt:
        if "rag" in book_id:
            title_pt = _KNOWN_BOOK_TITLES_PT_BR["a simple guide to retrieval augmented generation"]
        elif "ai_eng" in book_id:
            title_pt = _KNOWN_BOOK_TITLES_PT_BR["ai engineering"]
    if not title_pt and page_blocks_p1:
        p1_candidates = [
            b for b in page_blocks_p1
            if (b.get("translated_text") or "").strip()
            and b.get("translated_text") not in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]")
        ]
        if p1_candidates:
            max_sz = max(float(b.get("font_size") or 10.0) for b in p1_candidates)
            # Combina linhas de título principal da capa (font_size >= 35% da maior fonte da capa, no topo y0 < 280pt)
            top_title_blocks = sorted(
                [
                    b for b in p1_candidates
                    if float(b.get("font_size") or 10.0) >= max(18.0, max_sz * 0.35)
                    and float(b.get("bbox", [0, 0, 0, 0])[1]) <= 280.0
                ],
                key=lambda b: float(b.get("bbox", [0, 0, 0, 0])[1]),
            )
            if top_title_blocks:
                parts = [
                    re.sub(r"<[^>]+>", "", str(b["translated_text"])).strip()
                    for b in top_title_blocks
                ]
                title_pt = " ".join(p for p in parts if p)
            else:
                largest_b = max(p1_candidates, key=lambda b: float(b.get("font_size") or 10.0))
                title_pt = re.sub(r"<[^>]+>", "", str(largest_b["translated_text"])).strip()

    if title_pt:
        meta["title"] = title_pt
    meta["subject"] = meta.get("subject") or "Edição Traduzida para Português do Brasil (PT-BR)"
    doc.set_metadata(meta)

    try:
        cat_xref = doc.pdf_catalog()
        if cat_xref > 0:
            doc.xref_set_key(cat_xref, "Lang", "(pt-BR)")
    except Exception:
        pass

    return {"title": meta.get("title", ""), "lang": "pt-BR"}


def detect_printed_page_offset(
    doc: pymupdf.Document,
    blocks_by_page: Optional[Dict[int, List[Dict[str, Any]]]] = None,
) -> int:
    """
    Calcula o deslocamento (`offset = pdf_page_1based - printed_arabic_page`) entre a numeração física do PDF
    e a numeração impressa do livro (ex: em `rag_guide`, a pág. 1 do Cap. 1 é a pág. 21 do PDF -> offset = 20).
    """
    from collections import Counter
    import re

    diffs: Counter = Counter()
    if blocks_by_page:
        for pnum, pblocks in blocks_by_page.items():
            for b in pblocks:
                by0, by1 = b["bbox"][1], b["bbox"][3]
                if by0 <= 45.0 or by1 >= 585.0:
                    plain = re.sub(r"<[^>]+>", "", str(b.get("source_text") or "")).strip()
                    if plain.isdigit():
                        val = int(plain)
                        if 1 <= val <= len(doc) and (pnum - val) >= 0:
                            diffs[pnum - val] += 1
    if not diffs:
        for idx in range(min(len(doc), 60)):
            page = doc[idx]
            for w in page.get_text("words"):
                wy0, wy1, wtxt = w[1], w[3], str(w[4]).strip()
                if (wy0 <= 45.0 or wy1 >= page.rect.height - 55.0) and wtxt.isdigit():
                    val = int(wtxt)
                    if 1 <= val <= len(doc) and ((idx + 1) - val) >= 0:
                        diffs[(idx + 1) - val] += 1
    if not diffs:
        return 0
    best_offset, cnt = diffs.most_common(1)[0]
    return best_offset if cnt >= 2 else 0


def ensure_pdf_page_labels(
    doc: pymupdf.Document,
    blocks_by_page: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    page_offset: Optional[int] = None,
    source_page_labels: Optional[List[Dict[str, Any]]] = None,
) -> int:
    """
    Garante que o PDF possua a tabela nativa `/PageLabels` configurada:
    - Se `source_page_labels` for fornecido e não-vazio, restaura os rótulos originais fielmente
      (impedindo deslocamentos em modo incremental quando `insert_pdf`/`delete_page` é usado).
    - Caso contrário, configura páginas pré-textuais em algarismos romanos (`i, ii, iii...`)
      e conteúdo em arábicos (`1, 2, 3...`).
    Retorna o `page_offset` detectado/aplicado.
    """
    if page_offset is None:
        page_offset = detect_printed_page_offset(doc, blocks_by_page)
    try:
        if source_page_labels:
            doc.set_page_labels(source_page_labels)
            return page_offset
        existing = doc.get_page_labels()
        if not existing:
            if page_offset > 0 and page_offset < len(doc):
                doc.set_page_labels([
                    {"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
                    {"startpage": page_offset, "prefix": "", "style": "D", "firstpagenum": 1},
                ])
            else:
                doc.set_page_labels([
                    {"startpage": 0, "prefix": "", "style": "D", "firstpagenum": 1},
                ])
    except Exception:
        pass
    return page_offset


def activate_internal_book_links(
    doc: pymupdf.Document,
    blocks_by_page: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    page_offset: Optional[int] = None,
    only_pages_set: Optional[set] = None,
) -> Dict[str, int]:
    """
    Ativa hyperlinks internos clicáveis (`LINK_GOTO`) em todo o livro traduzido:
    1. **Índice Remissivo Clicável**: transforma cada número de página citado nas páginas de índice
       (ex: 'Weaviate 53', 'acurácia 91, 218') em um link clicável que salta direto para a página correspondente!
    2. **Referências Cruzadas de Figuras e Tabelas Clicáveis**: mapeia onde cada 'Figura X.Y' e 'Tabela X.Y'
       está definida no livro e torna as menções 'figura X.Y' / 'tabela X.Y' no texto corrido clicáveis!
    """
    import re

    if page_offset is None:
        page_offset = detect_printed_page_offset(doc, blocks_by_page)

    total_pages = len(doc)
    fig_table_targets: Dict[str, int] = {}
    index_pages_set = set()

    _CAPTION_START_RE = re.compile(r"^\s*(figura|tabela)\s+(\d+\.\d+)\b", re.IGNORECASE)
    _XREF_MENTION_RE = re.compile(r"\b(figura|tabela)[\s\u00a0]+(\d+\.\d+)\b", re.IGNORECASE)
    _INDEX_NUM_TOKEN_RE = re.compile(r"^(\d{1,3})(?:[\-–]\d{1,3})?[,;]?$")

    if blocks_by_page:
        for pnum, pblocks in blocks_by_page.items():
            idx_like = 0
            for b in pblocks:
                plain = re.sub(r"<[^>]+>", "", str(b.get("translated_text") or b.get("source_text") or "")).replace("\u00a0", " ").strip()
                m_cap = _CAPTION_START_RE.match(plain)
                if m_cap:
                    key = f"{m_cap.group(1).lower()} {m_cap.group(2)}"
                    fig_table_targets.setdefault(key, pnum)
                if re.search(r"\s\d{1,3}(?:[\-–]\d{1,3})?(?:,\s*\d{1,3})*$", plain) and b["bbox"][2] - b["bbox"][0] < 245.0:
                    idx_like += 1
            if idx_like >= 10:
                index_pages_set.add(pnum)

    index_links_added = 0
    xref_links_added = 0

    target_pnums = sorted(only_pages_set) if only_pages_set else list(range(1, total_pages + 1))
    for pnum in target_pnums:
        if not (1 <= pnum <= total_pages):
            continue
        page = doc[pnum - 1]
        existing_rects = [pymupdf.Rect(lnk["from"]) for lnk in page.get_links() if lnk.get("from")]

        # 1. Se for página de Índice Remissivo, torna cada número de página citado um link clicável!
        is_index_page = (pnum in index_pages_set)
        if not is_index_page and pnum >= max(2, int(total_pages * 0.75)):
            top_txt = page.get_text("text", clip=pymupdf.Rect(0, 0, page.rect.width, 140)).lower()
            if "índice" in top_txt or "index" in top_txt:
                is_index_page = True

        if is_index_page:
            for w in page.get_text("words"):
                wx0, wy0, wx1, wy1, wtxt = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip()
                # Ignora cabeçalho/rodapé da própria página de índice
                if wy0 < 48.0 or wy1 > page.rect.height - 48.0:
                    continue
                m_num = _INDEX_NUM_TOKEN_RE.match(wtxt)
                if not m_num:
                    continue
                printed_target = int(m_num.group(1))
                dest_pdf_pnum = printed_target + page_offset
                if not (1 <= dest_pdf_pnum <= total_pages) or dest_pdf_pnum == pnum:
                    continue
                w_rect = pymupdf.Rect(wx0 - 0.5, wy0 - 0.5, wx1 + 0.5, wy1 + 0.5)
                if any(w_rect.intersects(er) for er in existing_rects):
                    continue
                page.insert_link({
                    "kind": pymupdf.LINK_GOTO,
                    "from": w_rect,
                    "page": dest_pdf_pnum - 1,
                })
                existing_rects.append(w_rect)
                index_links_added += 1

        # 2. Menções 'Figura X.Y' / 'Tabela X.Y' no texto da página
        if fig_table_targets:
            page_txt = page.get_text("text").replace("\u00a0", " ")
            seen_keys = set()
            for m_xr in _XREF_MENTION_RE.finditer(page_txt):
                kind_w = m_xr.group(1).lower()
                num_w = m_xr.group(2)
                key = f"{kind_w} {num_w}"
                if key in seen_keys or key not in fig_table_targets:
                    continue
                seen_keys.add(key)
                dest_pnum = fig_table_targets[key]
                if dest_pnum == pnum or not (1 <= dest_pnum <= total_pages):
                    continue
                for q_str in (f"{m_xr.group(1)} {num_w}", f"{m_xr.group(1)}\u00a0{num_w}"):
                    for hit_r in page.search_for(q_str):
                        if any(hit_r.intersects(er) for er in existing_rects):
                            continue
                        page.insert_link({
                            "kind": pymupdf.LINK_GOTO,
                            "from": hit_r,
                            "page": dest_pnum - 1,
                        })
                        existing_rects.append(hit_r)
                        xref_links_added += 1

    return {
        "page_offset": page_offset,
        "index_links_added": index_links_added,
        "xref_links_added": xref_links_added,
    }


def apply_reading_theme_to_pdf(
    doc: pymupdf.Document,
    theme: str = "sepia",
    only_pages: Optional[set] = None,
) -> int:
    """
    Aplica um tema de conforto visual (ex: 'sepia' -> papel creme editorial #fbf7ef)
    no plano de fundo (`overlay=False`) das páginas internas do PDF, preservando 100% da nitidez
    vetorial do texto e diagramas. Com `only_pages` (números 1-based), aplica apenas nessas páginas.
    """
    if not theme or theme.lower() in ("default", "white", "none"):
        return 0
    fill_rgb = (0.984, 0.969, 0.937) if theme.lower() == "sepia" else (0.96, 0.96, 0.96)
    tinted = 0
    for idx, page in enumerate(doc):
        if only_pages is not None and (idx + 1) not in only_pages:
            continue
        # Preserva capa (idx == 0) e contracapa escura sem filtro de fundo se tiverem imagem/fundo página inteira
        if idx == 0 and len(doc) > 3:
            continue
        page.draw_rect(page.rect, color=None, fill=fill_rgb, overlay=False)
        tinted += 1
    return tinted


def reanchor_page_hyperlinks(page: pymupdf.Page) -> int:
    """
    Reancoragem Cirúrgica de Hyperlinks Clicáveis (Semantic Link Re-Anchoring):
    Após a diagramação em PT-BR, localiza a nova coordenada exata onde cada URL clicável (uri)
    foi renderizada na página (via `page.search_for`) e atualiza `link['from']` para coincidir
    100% com o texto traduzido em vez da coordenada antiga em inglês.
    """
    reanchored = 0
    links = page.get_links()
    if not links:
        return 0

    for lnk in links:
        uri = (lnk.get("uri") or "").strip()
        orig_from_raw = lnk.get("from")
        if not uri or not orig_from_raw:
            continue
        if uri.startswith("mailto:"):
            candidates = [uri[7:].strip()]
        else:
            no_proto = uri.split("://", 1)[-1].rstrip("/")
            candidates = [uri, uri.rstrip("/"), no_proto]
            if no_proto.startswith("www."):
                candidates.append(no_proto[4:])
            # Também tenta prefixo se a URL quebrou no meio da linha
            if len(no_proto) > 20:
                candidates.append(no_proto[:20])

        orig_from = pymupdf.Rect(orig_from_raw)
        best_hit: Optional[pymupdf.Rect] = None
        for cand in candidates:
            if not cand or len(cand) < 6:
                continue
            hits = page.search_for(cand)
            if not hits:
                continue
            # Escolhe a ocorrência mais próxima verticalmente da coordenada original do link (limite 55pt)
            near = [h for h in hits if abs(h.y0 - orig_from.y0) <= 55.0]
            if near:
                best_hit = min(near, key=lambda h: abs(h.y0 - orig_from.y0) + abs(h.x0 - orig_from.x0) * 0.15)
                break

        if best_hit is not None:
            dx = abs(best_hit.x0 - orig_from.x0) + abs(best_hit.x1 - orig_from.x1)
            dy = abs(best_hit.y0 - orig_from.y0) + abs(best_hit.y1 - orig_from.y1)
            if dx > 2.0 or dy > 2.0:
                updated = dict(lnk)
                updated["from"] = best_hit
                try:
                    page.update_link(updated)
                    reanchored += 1
                except Exception:
                    pass

    return reanchored


def resolve_background_fill_rgb(
    rect: pymupdf.Rect,
    light_fills: List[Tuple[pymupdf.Rect, Tuple[float, float, float]]],
) -> Tuple[float, float, float]:
    """
    Amostra a cor de fundo vetorial real sob `rect` (para callouts coloridos, caixas cinzas/azuis/amarelas
    e tabelas zebradas). Retorna o RGB da menor caixa de fundo que cobre >= 75% de `rect`, ou branco `(1, 1, 1)`.
    """
    if rect.is_empty or not light_fills:
        return (1.0, 1.0, 1.0)
    r_area = max(0.1, rect.width * rect.height)
    best_color = (1.0, 1.0, 1.0)
    best_box_area = float("inf")
    for dr, fcol in light_fills:
        inter = dr & rect
        if not inter.is_empty and (inter.width * inter.height) >= r_area * 0.75:
            box_area = dr.width * dr.height
            if box_area < best_box_area:
                best_box_area = box_area
                best_color = (float(fcol[0]), float(fcol[1]), float(fcol[2]))
    return best_color


def _strip_underlines_and_inline_pills(
    page: pymupdf.Page,
    page_blocks: List[Dict[str, Any]],
    pre_redact_span_rects: Optional[List[pymupdf.Rect]] = None,
    pre_redact_link_rects: Optional[List[pymupdf.Rect]] = None,
    protected_math_rects: Optional[List[pymupdf.Rect]] = None,
) -> List[Tuple[pymupdf.Rect, Tuple[float, float, float]]]:
    """
    Remove:
    1. Traços vetoriais de sublinhado de hyperlinks (O'Reilly vermelho, Springer/LaTeX azul) sob blocos traduzidos.
    2. Pílulas de sombreado cinza/azulado claro atrás de palavras/trechos traduzidos (inline code highlight pills),
       registrando a cor exata da pílula em cada bloco (`_block_pill_color` ou `_inline_pill_color`) para que o
       typesetter redesenhe o sombreado perfeitamente ajustado ao novo comprimento do texto em PT-BR!
    Nunca remove células de tabelas zebra (detectadas por células vizinhas coladas na mesma linha Y ou altura > 30pt).
    """
    redacted_zone_rects = [
        pymupdf.Rect(
            b.get("redact_bbox", b["bbox"])[0] - 2.0,
            b.get("redact_bbox", b["bbox"])[1] - 2.0,
            b.get("redact_bbox", b["bbox"])[2] + 2.0,
            b.get("redact_bbox", b["bbox"])[3] + 6.0,
        )
        for b in page_blocks
    ]
    drawings = page.get_drawings()
    # Coleta todos os retângulos claros preenchidos para detectar se fazem parte de uma grade de tabela
    light_fills: List[Tuple[pymupdf.Rect, Tuple[float, ...]]] = []
    for d in drawings:
        dr = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        fill = d.get("fill")
        stroke = d.get("color")
        if fill and len(fill) >= 3 and stroke is None:
            if 0.80 <= min(fill[:3]) and max(fill[:3]) < 0.995 and 10.0 <= dr.height <= 30.0:
                light_fills.append((dr, tuple(fill[:3])))

    underline_rects: List[pymupdf.Rect] = []
    pill_rects: List[pymupdf.Rect] = []
    inline_math_bar_rects: List[pymupdf.Rect] = []
    block_raw_rects = [pymupdf.Rect(b.get("redact_bbox", b["bbox"])) for b in page_blocks]

    # 1. Sublinhados de links: SOMENTE remove traços vermelhos/azuis se intersectarem um hyperlink real da página
    # (capturado ANTES de apply_redactions via `pre_redact_link_rects`, pois apply_redactions apaga anotações /Link),
    # garantindo que eixos azuis/vermelhos, setas de diagramas e bordas de tabelas JAMAIS sejam apagados!
    raw_link_rects = (
        list(pre_redact_link_rects)
        if pre_redact_link_rects is not None
        else [pymupdf.Rect(lnk["from"]) for lnk in page.get_links() if lnk.get("from")]
    )
    link_rect_pairs = [
        (lr, pymupdf.Rect(lr.x0 - 2.0, lr.y0 - 2.0, lr.x1 + 2.0, lr.y1 + 4.0))
        for lr in raw_link_rects
    ]
    # Segmentos verticais de grade de tabela: um traço horizontal preto cujas extremidades tocam
    # bordas verticais de tabela é uma linha de tabela, nunca um sublinhado de hyperlink!
    vertical_grid_rects = [
        pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        for d in drawings
        if pymupdf.Rect(d.get("rect", (0, 0, 0, 0))).width <= 2.5
        and pymupdf.Rect(d.get("rect", (0, 0, 0, 0))).height >= 14.0
    ]
    for d in drawings:
        dr = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        dcol = d.get("fill") or d.get("color")
        # Retângulos de traços horizontais puros têm height == 0 (y0 == y1), o que faz Rect.intersects() retornar False!
        dr_check = pymupdf.Rect(dr.x0, dr.y0 - 0.5, dr.x1, dr.y1 + 0.5)
        is_dark_stroke = bool(dcol and len(dcol) >= 3 and max(dcol[:3]) < 0.45)
        if dr.height <= 2.8 and dr.width <= 520.0 and dcol and len(dcol) >= 3 and (
            (dcol[0] > 0.55 and dcol[1] < 0.25)
            or (dcol[2] > 0.55 and dcol[0] < 0.25)
            or (is_dark_stroke and dr.width < page.rect.width * 0.50)
        ):
            matched_link = any(
                dr_check.intersects(exp_lr)
                and dr.x0 >= raw_lr.x0 - 8.0
                and dr.x1 <= raw_lr.x1 + 8.0
                and dr.width <= raw_lr.width + 12.0
                for raw_lr, exp_lr in link_rect_pairs
            )
            touches_table_vertical = is_dark_stroke and any(
                (abs(dr.x0 - vr.x0) <= 3.0 or abs(dr.x1 - vr.x0) <= 3.0)
                and (vr.y0 - 3.0) <= dr.y0 <= (vr.y1 + 3.0)
                for vr in vertical_grid_rects
            )
            if (
                matched_link
                and not touches_table_vertical
                and any(dr_check.intersects(rz) for rz in redacted_zone_rects)
            ):
                ux0 = min(dr.x0 + 0.2, (dr.x0 + dr.x1) / 2.0)
                ux1 = max(dr.x1 - 0.2, (dr.x0 + dr.x1) / 2.0)
                underline_rects.append(pymupdf.Rect(ux0, dr.y0 - 0.6, ux1, dr.y1 + 0.6))
                ul_hex = "#{:02x}{:02x}{:02x}".format(
                    int(round(float(dcol[0]) * 255)),
                    int(round(float(dcol[1]) * 255)),
                    int(round(float(dcol[2]) * 255)),
                )
                for b, rz in zip(page_blocks, redacted_zone_rects):
                    if dr_check.intersects(rz) and not b.get("_link_underline_color"):
                        b["_link_underline_color"] = ul_hex

        # 1b. Barras horizontais finas (sublinhados decorativos, tachados/strikethroughs ou barras de fração inline)
        # situadas dentro ou imediatamente abaixo da caixa de texto de um bloco traduzido (ex: Fig. 9.2 pág. 224 e Fig. 9.4 pág. 226)
        if (
            dr.height <= 2.8
            and 4.0 <= dr.width <= 200.0
            and dcol
            and len(dcol) >= 3
        ):
            if any(
                dr.y0 >= rz.y0 - 0.8
                and dr.y1 <= rz.y1 + 2.8
                and dr.x0 >= rz.x0 - 2.5
                and dr.x1 <= rz.x1 + 4.5
                for rz in block_raw_rects
            ):
                # Jamais apaga a barra horizontal de uma fração matemática vetorial preservada!
                if not (protected_math_rects and any(dr_check.intersects(pmr) for pmr in protected_math_rects)):
                    inline_math_bar_rects.append(pymupdf.Rect(dr.x0 - 0.4, dr.y0 - 0.75, dr.x1 + 0.4, dr.y1 + 0.75))

        # 2. Pílulas de sombreado inline (SOMENTE em blocos de PROSA com código inline, jamais caixas de DIAGRAM_LABEL!)
    prose_code_zone_rects = [
        rz
        for b, rz in zip(page_blocks, redacted_zone_rects)
        if b.get("type") == "PROSE"
        and ("<c " in (b.get("source_text") or "") or "<code>" in (b.get("source_text") or "") or "<c " in (b.get("translated_text") or ""))
    ]
    max_inline_pill_w = min(260.0, float(page.rect.width) * 0.55)
    for dr, fcol in light_fills:
        if dr.width > max_inline_pill_w or not prose_code_zone_rects:
            continue
        if not any(dr.intersects(pcz) for pcz in prose_code_zone_rects):
            continue
        is_table_or_stacked_box = any(
            (other_r != dr)
            and (
                (
                    abs(other_r.y0 - dr.y0) <= 1.5
                    and abs(other_r.y1 - dr.y1) <= 1.5
                    and (abs(other_r.x0 - dr.x1) <= 2.5 or abs(dr.x0 - other_r.x1) <= 2.5)
                )
                or (
                    abs(other_r.x0 - dr.x0) <= 1.5
                    and abs(other_r.x1 - dr.x1) <= 1.5
                    and (abs(other_r.y0 - dr.y1) <= 6.0 or abs(dr.y0 - other_r.y1) <= 6.0 or dr.intersects(other_r))
                )
            )
            for other_r, _ in light_fills
        )
        if is_table_or_stacked_box:
            continue

        pill_hex = "#{:02x}{:02x}{:02x}".format(
            int(round(fcol[0] * 255)),
            int(round(fcol[1] * 255)),
            int(round(fcol[2] * 255)),
        )
        hit_any = False
        for b, rz in zip(page_blocks, redacted_zone_rects):
            if dr.intersects(rz):
                hit_any = True
                bx0, by0, bx1, by1 = b["bbox"]
                b_w = max(1.0, bx1 - bx0)
                inter = dr & pymupdf.Rect(bx0, by0, bx1, by1)
                cover_ratio = (inter.width / b_w) if not inter.is_empty else 0.0
                if cover_ratio >= 0.72 and (by1 - by0) <= 65.0:
                    b["_block_pill_color"] = pill_hex
                else:
                    b["_inline_pill_color"] = pill_hex
        if hit_any:
            # Encolhe 1.0pt para dentro e usa REMOVE_IF_TOUCHED garantindo 100% de remoção sem tocar desenhos vizinhos
            px0, py0 = min(dr.x0 + 1.0, (dr.x0 + dr.x1) / 2.0), min(dr.y0 + 1.0, (dr.y0 + dr.y1) / 2.0)
            px1, py1 = max(dr.x1 - 1.0, (dr.x0 + dr.x1) / 2.0), max(dr.y1 - 1.0, (dr.y0 + dr.y1) / 2.0)
            pill_rects.append(pymupdf.Rect(px0, py0, px1, py1))

    touched_rects = underline_rects + pill_rects
    if touched_rects:
        for tr in touched_rects:
            page.add_redact_annot(tr, fill=None)
        page.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_NONE,
            graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
        )

    # 3. Caminhos vetoriais de texto delineado (vector-outlined glyphs, ex.: páginas MEAP da Manning,
    # dígitos de abertura de capítulo '1'/'2' e rótulos 'NOTE'/'TIP' desenhados em curvas Bezier sobre
    # texto selecionável duplicado). Usa REMOVE_IF_COVERED para apagar exclusivamente o contorno do glifo
    # sem tocar caixas de fundo, molduras ou diagramas maiores.
    outlined_glyph_rects: List[pymupdf.Rect] = []
    active_redact_blocks = [
        (
            pymupdf.Rect(b.get("redact_bbox", b["bbox"])),
            str(b.get("color") or "#000000").lstrip("#"),
        )
        for b in page_blocks
        if not b.get("skip_redact") and not b.get("is_image_overlay")
    ]
    if active_redact_blocks:
        # Quando `pre_redact_span_rects` é fornecido, exige que o caminho vetorial sobreponha
        # um span de texto selecionável original (>= 50% da área do desenho), distinguindo com
        # precisão glifos duplicados de ícones vetoriais decorativos (ex.: estrelas) em espaço livre.
        min_items_threshold = 15 if pre_redact_span_rects is not None else 35
        for d in drawings:
            dr = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
            fill = d.get("fill")
            stroke = d.get("color")
            if fill is None or stroke is not None or len(fill) < 3:
                continue
            if len(d.get("items", [])) < min_items_threshold:
                continue
            if min(fill[:3]) >= 0.80:
                continue
            if not (3.0 <= dr.height <= 45.0 and dr.width >= 3.0):
                continue
            dr_area = max(dr.width * dr.height, 1e-6)
            if pre_redact_span_rects is not None:
                if not any(
                    not (dr & sr).is_empty and ((dr & sr).width * (dr & sr).height) / dr_area >= 0.50
                    for sr in pre_redact_span_rects
                ):
                    continue
            fill_lum = 0.299 * float(fill[0]) + 0.587 * float(fill[1]) + 0.114 * float(fill[2])
            for rb, hex_c in active_redact_blocks:
                inter = dr & rb
                if inter.is_empty or ((inter.width * inter.height) / dr_area) < 0.75:
                    continue
                if len(hex_c) == 6:
                    try:
                        blk_lum = (
                            0.299 * int(hex_c[0:2], 16)
                            + 0.587 * int(hex_c[2:4], 16)
                            + 0.114 * int(hex_c[4:6], 16)
                        ) / 255.0
                    except ValueError:
                        blk_lum = 0.0
                else:
                    blk_lum = 0.0
                if abs(blk_lum - fill_lum) < 0.45:
                    outlined_glyph_rects.append(
                        pymupdf.Rect(dr.x0 - 0.8, dr.y0 - 0.8, dr.x1 + 0.8, dr.y1 + 0.8)
                    )
                    break

    if outlined_glyph_rects:
        for ogr in outlined_glyph_rects:
            page.add_redact_annot(ogr, fill=None)
        page.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_NONE,
            graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
            text=pymupdf.PDF_REDACT_TEXT_NONE,
        )

    for mbr in inline_math_bar_rects:
        bg_rgb = resolve_background_fill_rgb(mbr, light_fills)
        page.draw_rect(mbr, color=bg_rgb, fill=bg_rgb, width=0)
    return light_fills



def build_bilingual_study_pdf(
    source_pdf: Path,
    translated_pdf: Path,
    output_path: Optional[Path] = None,
    start_page: int = 1,
) -> Path:
    """
    Gera uma Edição de Estudo Bilíngue Lado a Lado 100% vetorial e selecionável (`--bilingual`):
    - Cada página panorâmica contém a página original em inglês (EN) à esquerda e a página traduzida
      em Português do Brasil (PT-BR) à direita via `show_pdf_page`, mantendo nitidez vetorial infinita
      e o Sumário interativo (TOC).
    """
    if output_path is None:
        output_path = translated_pdf.with_name(f"{translated_pdf.stem}_Bilingue_EN_PT-BR.pdf")

    src_doc = pymupdf.open(str(source_pdf))
    trn_doc = pymupdf.open(str(translated_pdf))
    bi_doc = pymupdf.open()
    gutter = 12.0

    try:
        for t_idx in range(len(trn_doc)):
            s_idx = (start_page - 1 + t_idx) if len(trn_doc) < len(src_doc) else t_idx
            s_idx = min(max(0, s_idx), len(src_doc) - 1)
            spage = src_doc[s_idx]
            tpage = trn_doc[t_idx]
            w, h = tpage.rect.width, tpage.rect.height

            new_p = bi_doc.new_page(width=w * 2.0 + gutter, height=h)
            left_r = pymupdf.Rect(0.0, 0.0, w, h)
            right_r = pymupdf.Rect(w + gutter, 0.0, w * 2.0 + gutter, h)
            mid_x = w + (gutter / 2.0)

            new_p.show_pdf_page(left_r, src_doc, s_idx)
            new_p.show_pdf_page(right_r, trn_doc, t_idx)
            new_p.draw_line((mid_x, 0.0), (mid_x, h), color=(0.75, 0.78, 0.82), width=0.8)

        toc = trn_doc.get_toc(simple=True)
        if toc:
            bi_doc.set_toc(toc)
        save_optimized_pdf(bi_doc, output_path, subset_fonts=True)
    finally:
        bi_doc.close()
        src_doc.close()
        trn_doc.close()

    return output_path


def save_optimized_pdf(
    doc: pymupdf.Document,
    dest_path: Path,
    *,
    subset_fonts: bool = True,
) -> None:
    """
    Salva um `pymupdf.Document` com subsetting de fontes Unicode embarcadas e desduplicação
    completa de streams binários (`garbage=4, deflate=True, deflate_images=True, deflate_fonts=True`),
    eliminando cópias repetidas de `.ttf` geradas pelo `insert_htmlbox` sem perder 1 pixel vetorial.
    """
    if subset_fonts:
        try:
            doc.subset_fonts()
        except Exception:
            pass
    doc.save(
        str(dest_path),
        garbage=4,
        deflate=True,
        deflate_images=True,
        deflate_fonts=True,
    )


def optimize_existing_pdf_file(
    pdf_path: Path,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Compacta sem perda um arquivo PDF já compilado (desduplicando milhares de streams de fontes
    repetidos e aplicando `subset_fonts()` + compressão Flate em fontes e imagens).
    """
    import os

    src = Path(pdf_path)
    if not src.is_file():
        raise FileNotFoundError(f"PDF não encontrado para otimização: {src}")
    target = Path(output_path) if output_path is not None else src
    target.parent.mkdir(parents=True, exist_ok=True)
    before_bytes = int(src.stat().st_size)
    tmp_out = target.with_name(f".{target.stem}_opt_{os.getpid()}.tmp.pdf")
    try:
        with pymupdf.open(str(src)) as doc:
            save_optimized_pdf(doc, tmp_out, subset_fonts=True)
        if target.resolve() == src.resolve() and int(tmp_out.stat().st_size) >= before_bytes:
            tmp_out.unlink()
        else:
            tmp_out.replace(target)
    except Exception:
        if tmp_out.exists():
            tmp_out.unlink()
        raise

    after_bytes = int(target.stat().st_size)
    saved_bytes = max(0, before_bytes - after_bytes)
    saved_pct = round((saved_bytes / float(before_bytes)) * 100.0, 2) if before_bytes > 0 else 0.0
    return {
        "pdf_path": str(target),
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "before_mb": round(before_bytes / 1_000_000.0, 2),
        "after_mb": round(after_bytes / 1_000_000.0, 2),
        "saved_mb": round(saved_bytes / 1_000_000.0, 2),
        "saved_pct": saved_pct,
    }


def splice_pages_into_pdf(
    target_pdf: Path,
    patch_pdf: Path,
    pages: List[int],
) -> Dict[str, Any]:
    """
    Substitui atomicamente as páginas 1-based listadas em `pages` dentro de `target_pdf`
    a partir de `patch_pdf`, preservando 100% do sumário (`TOC`) e dos metadados originais.
    """
    import shutil

    target_pdf = Path(target_pdf)
    patch_pdf = Path(patch_pdf)
    if not target_pdf.exists():
        raise FileNotFoundError(f"PDF destino não encontrado: {target_pdf}")
    if not patch_pdf.exists():
        raise FileNotFoundError(f"PDF patch não encontrado: {patch_pdf}")

    unique_pages = sorted({int(p) for p in pages})
    tmp_merged = target_pdf.with_suffix(".patch_tmp.pdf")
    try:
        with pymupdf.open(str(target_pdf)) as doc, pymupdf.open(str(patch_pdf)) as patch:
            total_pages = len(doc)
            toc = doc.get_toc()
            meta = dict(doc.metadata or {})
            for p in unique_pages:
                idx = p - 1
                if idx < 0 or idx >= total_pages or idx >= len(patch):
                    raise ValueError(f"Página {p} fora do intervalo (target={total_pages}, patch={len(patch)}).")
                doc.delete_page(idx)
                doc.insert_pdf(patch, from_page=idx, to_page=idx, start_at=idx)
            if toc:
                doc.set_toc(toc)
            if meta:
                doc.set_metadata(meta)
            save_optimized_pdf(doc, tmp_merged, subset_fonts=True)
        shutil.move(str(tmp_merged), str(target_pdf))
    except Exception:
        if tmp_merged.exists():
            tmp_merged.unlink()
        raise
    return {
        "target_pdf": str(target_pdf),
        "patched_pages": unique_pages,
        "patched_count": len(unique_pages),
        "toc_entries": len(toc),
    }


