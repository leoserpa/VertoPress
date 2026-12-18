"""Motor de diagramação Rich-Text com Auto-Fit em 3 níveis e simulador tipográfico para PDFs em Português do Brasil."""
import concurrent.futures
import html
import multiprocessing
import os
import re
from typing import Dict, Any, List, Optional, Tuple
import pymupdf

from .font_manager import get_htmlbox_css, get_pillow_font_path
from .pt_hyphenator import insert_pt_br_soft_hyphens_in_html
from .typesetter_geometry import (
    NON_WHITELIST_TAG_RE,
    TAG_C_RE,
    TAG_M_RE,
    compute_smart_target_rect,
    extract_page_vector_obstacles,
    parse_toc_entry_parts,
    prepare_block_html,
    rebalance_toc_leader_dots,
    sync_dropcap_paragraph_scales,
)
from .typesetter_special import (
    _try_typeset_circular_arc_block,
    _try_typeset_rotated_block,
    _try_typeset_toc_dot_leader_block,
    _try_typeset_ultra_condensed_display_block,
)


_HANGING_BULLET_SEG_RE = re.compile(
    r"^\s*(?P<marker>(?:<span\b[^>]*>\s*[•◦▪■▸‣◆◇○●□]\s*</span>|[•◦▪■▸‣◆◇○●□]))(?:[\s\u00a0\u2002\u2003]+)(?P<body>.+)$",
    re.DOTALL | re.IGNORECASE,
)
_HANGING_NUMBERED_SEG_RE = re.compile(
    r"^\s*(?P<marker>(?:<(?P<tag>b|span)\b[^>]*>\s*(?:<span\b[^>]*>\s*)?(?:\d{1,2}[.)]|(?-i:[a-z])\)|\(\d{1,2}\)|\((?-i:[a-z])\))\s*(?:</span>\s*)?</(?P=tag)>|(?:\d{1,2}[.)]|(?-i:[a-z])\)|\(\d{1,2}\)|\((?-i:[a-z])\))))(?:[\s\u00a0\u2002\u2003]+)(?P<body>.+)$",
    re.DOTALL | re.IGNORECASE,
)


def _is_whole_wrapped_tag(text: str, tag: str) -> bool:
    """Retorna True somente se `<tag>...</tag>` envolve todo o conteúdo sem fechar antes do final."""
    open_tok = f"<{tag}>"
    close_tok = f"</{tag}>"
    if not (text.startswith(open_tok) and text.endswith(close_tok)):
        return False
    depth = 0
    for m in re.finditer(rf"</?{tag}>", text, flags=re.IGNORECASE):
        if m.group(0).startswith("</"):
            depth -= 1
            if depth == 0 and m.end() < len(text):
                return False
        else:
            depth += 1
    return depth == 0


def _format_hanging_bullet_html(
    base_html: str,
    hang_pt: float,
    *,
    allow_numbered: bool = False,
) -> Optional[str]:
    """
    Converte `<p>• texto...</p>` (ou listas numeradas/alfabéticas com `hanging_indent`
    medido) em tabela HTML `vp-list` sem bordas para renderizar recuo deslocado verdadeiro
    (`hanging indent`) no PyMuPDF mantendo o marcador na coluna esquerda e todas as linhas
    do texto alinhadas na coluna direita.
    """
    inner = (base_html or "").strip()
    if inner.startswith("<p>") and inner.endswith("</p>"):
        inner = inner[3:-4].strip()
    else:
        return None

    wrap_tags: List[str] = []
    for _ in range(2):
        unwrapped = False
        for tag in ("b", "i"):
            if _is_whole_wrapped_tag(inner, tag):
                inner = inner[len(tag) + 2:-(len(tag) + 3)].strip()
                wrap_tags.append(tag)
                unwrapped = True
                break
        if not unwrapped:
            break

    segments = re.split(r"<br\s*/?>", inner, flags=re.IGNORECASE)
    if not segments:
        return None

    def _match_seg(seg_txt: str) -> Optional[re.Match]:
        m_b = _HANGING_BULLET_SEG_RE.match(seg_txt)
        if m_b is not None:
            return m_b
        if allow_numbered:
            return _HANGING_NUMBERED_SEG_RE.match(seg_txt)
        return None

    first_m = _match_seg(segments[0])
    if not first_m:
        return None

    rows: List[Tuple[str, str]] = [(first_m.group("marker"), first_m.group("body"))]
    for seg in segments[1:]:
        m_sub = _match_seg(seg)
        if m_sub:
            rows.append((m_sub.group("marker"), m_sub.group("body")))
        else:
            prev_bul, prev_body = rows[-1]
            rows[-1] = (prev_bul, f"{prev_body}<br/>{seg}")

    col_w = max(6.0, float(hang_pt))
    html_rows: List[str] = []
    for bul, body in rows:
        for tag in reversed(wrap_tags):
            bul = f"<{tag}>{bul}</{tag}>"
            body = f"<{tag}>{body}</{tag}>"
        html_rows.append(
            f'<tr><td class="vp-bul" style="width:{col_w:.2f}pt">{bul}</td><td class="vp-bbody">{body}</td></tr>'
        )
    return f'<table class="vp-list">{"".join(html_rows)}</table>'


def measure_htmlbox_fit(
    rect: pymupdf.Rect,
    text: str,
    *,
    css: str = "",
    scale_low: float = 0.0,
    archive: Optional[pymupdf.Archive] = None,
    body_margin_px: int = 1,
) -> Tuple[float, float]:
    """Mede `(spare_height, scale)` com a mesma geometria de `Page.insert_htmlbox`, sem criar PDF/XObject."""
    r = pymupdf.Rect(rect)
    temp_rect = pymupdf.Rect(0, 0, r.width, r.height)
    mycss = (
        "body {margin:0px !important;}" + (css or "")
        if body_margin_px == 0
        else f"body {{margin:{int(body_margin_px)}px;}}" + (css or "")
    )
    story = pymupdf.Story(html=text, user_css=mycss, archive=archive)
    rect_scale_max = None if scale_low == 0 else 1.0 / scale_low
    fit = story.fit_scale(
        temp_rect,
        scale_min=1,
        scale_max=rect_scale_max,
        flags=pymupdf.mupdf.FZ_PLACE_STORY_FLAG_NO_OVERFLOW,
    )
    if not fit.big_enough:
        return (-1.0, 1.0 / fit.parameter)
    scale = 1.0 / fit.parameter
    if scale < scale_low:
        raise AssertionError(f"{scale_low=} {scale=}")
    filled = pymupdf.Rect(fit.filled)
    # Guarda contra bug do MuPDF Story.fit_scale onde big_enough=True mas filled excede fit.rect
    # (o que trunca silenciosamente a última linha ou estoura tokens inquebráveis na borda direita!)
    if filled.y1 > fit.rect.y1 + 0.5 or filled.x1 > fit.rect.x1 + 0.5:
        return (-1.0, scale)
    spare_height = max((fit.rect.y1 - filled.y1) * scale, 0.0)
    return (spare_height, scale)


def _parse_hex_rgb_01(color_hex: str) -> Tuple[float, float, float]:
    h = (color_hex or "#000000").lstrip("#")
    if len(h) != 6:
        return (0.0, 0.0, 0.0)
    try:
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
    except ValueError:
        return (0.0, 0.0, 0.0)


def _fallback_zero_drop_direct_text(
    page: pymupdf.Page,
    block: Dict[str, Any],
    html_content: str,
    target_rect: pymupdf.Rect,
    cat: str,
    fsize: float,
    color: str,
    measure_only: bool,
) -> Dict[str, Any]:
    """Renderização direta Zero-Drop via `page.insert_text` quando `insert_htmlbox` não cabe mesmo em micro-escala."""
    plain = html.unescape(re.sub(r"<[^>]+>", "", html_content)).replace("\u00ad", " ").strip()
    plain = re.sub(r"\s+", " ", plain).strip()
    if not plain:
        return {"id": block["id"], "tier": 3, "scale": 1.0, "condensed": False}

    use_cat = "mono" if cat in ("mono", "code") else cat
    use_cond = use_cat in ("serif", "sans")
    is_bold = bool(block.get("bold", False))
    font_file = get_pillow_font_path(category=use_cat, bold=is_bold, condensed=use_cond)
    font_obj = pymupdf.Font(fontfile=font_file)
    rgb = _parse_hex_rgb_01(color)

    avail_w = max(4.0, target_rect.width - 0.4)
    avail_h = max(3.5, target_rect.height - 0.2)
    align = block.get("align", "left")

    chosen_sz = max(2.6, min(fsize, avail_h * 0.88))
    chosen_lines = [plain]
    step = 0.25
    max_try_sz = min(fsize, avail_h * 0.90)
    sz = max_try_sz
    fitted = False
    while sz >= 2.6:
        if font_obj.text_length(plain, fontsize=sz) <= avail_w:
            chosen_sz = sz
            chosen_lines = [plain]
            fitted = True
            break
        words = plain.split()
        if len(words) >= 2 and avail_h >= sz * 2.15:
            lines: List[str] = []
            cur = words[0]
            for w in words[1:]:
                cand = f"{cur} {w}"
                if font_obj.text_length(cand, fontsize=sz) <= avail_w:
                    cur = cand
                else:
                    lines.append(cur)
                    cur = w
            lines.append(cur)
            if len(lines) * (sz * 1.08) <= avail_h and all(
                font_obj.text_length(ln, fontsize=sz) <= avail_w for ln in lines
            ):
                chosen_sz = sz
                chosen_lines = lines
                fitted = True
                break
        sz -= step

    if not fitted:
        w_1pt = max(0.5, font_obj.text_length(plain, fontsize=1.0))
        chosen_sz = max(2.4, min(max_try_sz, avail_w / w_1pt))
        chosen_lines = [plain]

    if not measure_only:
        fname = f"F_ZD_{'B' if is_bold else 'R'}_{use_cat}"
        lh_px = chosen_sz * 1.08
        total_txt_h = len(chosen_lines) * lh_px
        start_y = target_rect.y0 + max(chosen_sz * 0.82, (avail_h - total_txt_h) * 0.5 + chosen_sz * 0.82)
        for idx_l, ln_txt in enumerate(chosen_lines):
            tw = font_obj.text_length(ln_txt, fontsize=chosen_sz)
            if align == "center":
                lx = target_rect.x0 + max(0.0, (target_rect.width - tw) * 0.5)
            elif align == "right":
                lx = target_rect.x1 - tw - 0.2
            else:
                lx = target_rect.x0 + 0.1
            ly = min(target_rect.y1 - 0.3, start_y + idx_l * lh_px)
            page.insert_text(
                pymupdf.Point(lx, ly),
                ln_txt,
                fontsize=chosen_sz,
                fontname=fname,
                fontfile=font_file,
                color=rgb,
            )

    return {
        "id": block["id"],
        "tier": 3,
        "scale": round(min(1.0, chosen_sz / max(fsize, 0.1)), 3),
        "condensed": use_cond,
    }


def typeset_block_on_page(
    page: pymupdf.Page,
    block: Dict[str, Any],
    target_rect: pymupdf.Rect,
    archive: pymupdf.Archive,
    measure_only: bool = False,
) -> Dict[str, Any]:
    """
    Insere o bloco traduzido na página usando Auto-Fit progressivo em 3 níveis:
    - Nível 1: Fonte padrão (Gelasio / Inter / JetBrainsMono) com escala >= 0.95.
    - Nível 2: Fonte SemiCondensed (NotoSerifCond / NotoSansCond) com entrelinha ajustada se o texto expandiu.
    - Nível 3: Auto-scale contínuo (`scale_low=0`) garantindo zero overflow.
    """
    if block.get("skip_redact") and not block.get("erase_vector_drawings"):
        return {"id": block["id"], "tier": 1, "scale": 1.0, "condensed": False}
    trn_raw = str(block.get("translated_text") or "").strip()
    if trn_raw in ("", "[REDACT_ONLY]", "[REMOVE_WATERMARK]") or (
        re.sub(r"[\s\u200b\u200c\u200d\ufeff\u2060]+", "", re.sub(r"<[^>]+>", "", trn_raw)) == ""
    ):
        return {"id": block["id"], "tier": 1, "scale": 1.0, "condensed": False}
    html_content = prepare_block_html(block)
    if not html_content:
        return {"id": block["id"], "tier": 1, "scale": 1.0, "condensed": False}
    cat = block.get("font_category", "serif")
    orig_font_name = block.get("orig_font_name", "")
    fsize = float(block.get("font_size", 10.0))
    color = block.get("color", "#000000")
    align = block.get("align", "left")
    lh = float(block.get("line_height", 1.20))
    indent = float(block.get("first_line_indent", 0.0))
    # Títulos grandes (>=16pt) ou cabeçalhos curtos em negrito (<=3 linhas) jamais devem ser justificados,
    # evitando lacunas exageradas entre palavras ("Baixe    uma    cópia    em    PDF").
    if align == "justify" and (
        fsize >= 16.0 or (bool(block.get("bold")) and int(block.get("orig_line_count", 1)) <= 3)
    ):
        align = "left"

    # Suporte dedicado para entradas de Sumário (TOC) com pontilhados e número alinhado à direita
    toc_res = _try_typeset_toc_dot_leader_block(
        page=page,
        block=block,
        html_content=html_content,
        target_rect=target_rect,
        archive=archive,
        cat=cat,
        fsize=fsize,
        color=color,
        lh=lh,
        orig_font_name=orig_font_name,
    )
    if toc_res is not None:
        return toc_res

    # Renderizadores especializados (Display ultra-condensado, arco circular 360° e texto rotacionado)
    for special_res in (
        _try_typeset_ultra_condensed_display_block(page, block, fsize, color, orig_font_name),
        _try_typeset_circular_arc_block(page, block, fsize, color),
        _try_typeset_rotated_block(page, block, cat, fsize, color, orig_font_name),
    ):
        if special_res is not None:
            return special_res

    # Suporte nativo a equações matemáticas de fração convertidas em curvas vetoriais pelo InDesign/MathTools:
    # Desenha numerador centralizado, barra de fração horizontal vetorial e denominador centralizado (com prefixo LHS opcional).
    vec_frac = block.get("vector_fraction")
    if isinstance(vec_frac, dict):
        lhs = (vec_frac.get("lhs") or "").strip()
        num = (vec_frac.get("numerator") or "").strip()
        den = (vec_frac.get("denominator") or "").strip()
        trn_eq = (block.get("translated_text") or "").strip()
        src_eq = (block.get("source_text") or "").strip()
        if trn_eq and "/" in trn_eq and num and num in src_eq and num not in trn_eq:
            rhs_part = trn_eq
            if "=" in trn_eq and lhs:
                eq_idx = trn_eq.find("=")
                lhs = trn_eq[: eq_idx + 1].strip()
                rhs_part = trn_eq[eq_idx + 1 :].strip()
            slash_idx = rhs_part.find("/")
            if slash_idx > 0:
                num = rhs_part[:slash_idx].strip().strip("()")
                den = rhs_part[slash_idx + 1 :].strip().strip("()")
        eq_fsize = float(vec_frac.get("font_size") or fsize or 9.6)
        bx0, by0, bx1, by1 = block["bbox"]
        cy = (by0 + by1) / 2.0
        page_cx = (bx0 + bx1) / 2.0
        font_ttf = get_pillow_font_path(category="serif", bold=False, condensed=False)
        font_obj = pymupdf.Font(fontfile=font_ttf)
        lhs_w = font_obj.text_length(lhs + "  ", fontsize=eq_fsize) if lhs else 0.0
        num_w = font_obj.text_length(num, fontsize=eq_fsize) if num else 0.0
        den_w = font_obj.text_length(den, fontsize=eq_fsize) if den else 0.0
        frac_w = max(num_w, den_w) + 8.0
        total_w = lhs_w + frac_w
        max_avail_w = max(240.0, (bx1 - bx0) + 36.0)
        if total_w > max_avail_w:
            scale_eq = max(0.82, max_avail_w / total_w)
            eq_fsize *= scale_eq
            lhs_w = font_obj.text_length(lhs + "  ", fontsize=eq_fsize) if lhs else 0.0
            num_w = font_obj.text_length(num, fontsize=eq_fsize) if num else 0.0
            den_w = font_obj.text_length(den, fontsize=eq_fsize) if den else 0.0
            frac_w = max(num_w, den_w) + 8.0
            total_w = lhs_w + frac_w
        else:
            scale_eq = 1.0
        start_x = page_cx - (total_w / 2.0)
        if lhs:
            page.insert_text(
                pymupdf.Point(start_x, cy + eq_fsize * 0.30),
                lhs,
                fontsize=eq_fsize,
                fontname="F_EqSerif",
                fontfile=font_ttf,
                color=(0, 0, 0),
            )
        frac_x0 = start_x + lhs_w
        frac_cx = frac_x0 + (frac_w / 2.0)
        if num:
            page.insert_text(
                pymupdf.Point(frac_cx - (num_w / 2.0), cy - eq_fsize * 0.38),
                num,
                fontsize=eq_fsize,
                fontname="F_EqSerif",
                fontfile=font_ttf,
                color=(0, 0, 0),
            )
        page.draw_line(
            pymupdf.Point(frac_x0, cy),
            pymupdf.Point(frac_x0 + frac_w, cy),
            color=(0, 0, 0),
            width=0.65,
        )
        if den:
            page.insert_text(
                pymupdf.Point(frac_cx - (den_w / 2.0), cy + eq_fsize * 0.98),
                den,
                fontsize=eq_fsize,
                fontname="F_EqSerif",
                fontfile=font_ttf,
                color=(0, 0, 0),
            )
        return {"id": block["id"], "tier": 1, "scale": round(scale_eq, 3), "condensed": False}

    inline_pill = block.get("_inline_pill_color")
    pill_css = (
        f"\ncode, .code-inline {{ background-color: {inline_pill}; padding: 1pt 3pt; }}\n"
        if inline_pill
        else ""
    )

    # Em blocos de 2-3 linhas onde line_height extraído (ex: 1.37 no Sumário) excede a altura estrita da bbox no CSS do insert_htmlbox,
    # ajusta suavemente line_height para 1.15 evitando que o bloco falhe em 2 linhas e encolha para 1 linha!
    orig_lcnt = int(block.get("orig_line_count", 1))
    if orig_lcnt in (2, 3) and lh > 1.16 and target_rect.height < (fsize * lh * orig_lcnt + 2.0):
        lh = 1.15

    raw_html_content = html_content
    is_hanging_bullet = False
    base_hang_pt = float(block.get("hanging_indent") or 0.0)
    allow_numbered_hang = (base_hang_pt >= 6.0 and fsize <= 12.5)
    if (
        block.get("type", "PROSE") in ("PROSE", "LIST_ITEM")
        and not block.get("toc_entry")
        and not block.get("merged_bullet_prose")
        and align in ("left", "justify")
    ):
        eff_base_hang = base_hang_pt if base_hang_pt >= 6.0 else round(max(10.0, min(18.0, fsize * 1.35)), 2)
        table_html = _format_hanging_bullet_html(
            raw_html_content,
            eff_base_hang,
            allow_numbered=allow_numbered_hang,
        )
        if table_html is not None:
            is_hanging_bullet = True
            base_hang_pt = eff_base_hang
            indent = 0.0
            html_content = table_html

    def _compensate_hanging_html(
        rect_use: pymupdf.Rect,
        css_use: str,
        scale_low_use: float,
        base_scale: float,
        margin_px: int = 1,
    ) -> Tuple[str, float, float]:
        """Compensa a redução proporcional (`fit_scale`) para preservar a largura física de `hanging_indent`."""
        cur_html = html_content
        if not is_hanging_bullet or base_scale >= 0.99 or base_scale < 0.40:
            return (cur_html, 0.0, base_scale)
        cur_s = base_scale
        for _ in range(2):
            comp_html = _format_hanging_bullet_html(
                raw_html_content,
                base_hang_pt / cur_s,
                allow_numbered=allow_numbered_hang,
            )
            if not comp_html:
                break
            c_spare, c_scale = measure_htmlbox_fit(
                rect_use,
                comp_html,
                css=css_use,
                archive=archive,
                scale_low=scale_low_use,
                body_margin_px=margin_px,
            )
            if c_spare < 0:
                break
            cur_html = comp_html
            if abs(c_scale - cur_s) < 0.015:
                return (cur_html, c_spare, c_scale)
            cur_s = max(0.40, c_scale)
        return (cur_html, 0.0, cur_s)

    def _safe_place(
        rect_use: pymupdf.Rect,
        css_use: str,
        scale_low_use: float,
    ) -> Tuple[float, float]:
        """Valida via `measure_htmlbox_fit` antes de gravar, evitando o truncamento silencioso do MuPDF."""
        m_spare, m_scale = measure_htmlbox_fit(
            rect_use,
            html_content,
            css=css_use,
            archive=archive,
            scale_low=scale_low_use,
        )
        if m_spare < 0:
            return (m_spare, m_scale)
        place_html = html_content
        if is_hanging_bullet and 0.40 <= m_scale < 0.99:
            place_html, c_spare, c_scale = _compensate_hanging_html(
                rect_use, css_use, scale_low_use, m_scale, margin_px=1
            )
            if c_spare >= 0:
                m_scale = c_scale
        if measure_only:
            return (m_spare, m_scale)
        return page.insert_htmlbox(
            rect_use,
            place_html,
            css=css_use,
            archive=archive,
            scale_low=scale_low_use,
        )

    # Nível 1: Tenta com a fonte principal sem comprimir além de 95%
    css_normal = get_htmlbox_css(
        category=cat,
        font_size=fsize,
        color_hex=color,
        align=align,
        line_height=lh,
        condensed=False,
        first_line_indent=indent,
        orig_font_name=orig_font_name,
    ) + pill_css
    try:
        spare, scale = _safe_place(target_rect, css_normal, 0.95)
    except AssertionError:
        spare, scale = -1.0, 0.95
    if spare >= 0:
        return {"id": block["id"], "tier": 1, "scale": round(scale, 3), "condensed": False}

    # Nível 2: Se não coube em 95% com a fonte normal (e não é código monoespaçado),
    # usa a variante SemiCondensed com entrelinha levemente mais compacta (ganha ~14% de espaço sem diminuir altura!)
    if cat in ("serif", "sans"):
        css_cond = get_htmlbox_css(
            category=cat,
            font_size=fsize,
            color_hex=color,
            align=align,
            line_height=max(1.06, lh - 0.08),
            condensed=True,
            first_line_indent=indent,
        ) + pill_css
        try:
            spare_c, scale_c = _safe_place(target_rect, css_cond, 0.90)
        except AssertionError:
            spare_c, scale_c = -1.0, 0.90
        if spare_c >= 0:
            return {"id": block["id"], "tier": 2, "scale": round(scale_c, 3), "condensed": True}

        # Nível 3 (com SemiCondensed + redução explícita se MuPDF fit_scale não detectar overflow vertical)
        eff_fsize = fsize
        css_fit = css_cond
        spare_f, scale_f = measure_htmlbox_fit(
            target_rect,
            html_content,
            css=css_fit,
            archive=archive,
            scale_low=0.0,
        )
        min_fsize = max(2.8, min(5.5, fsize * 0.50))
        for _ in range(12):
            if spare_f >= 0:
                break
            next_fsize = max(min_fsize, eff_fsize * 0.90)
            if next_fsize >= eff_fsize - 1e-6:
                break
            eff_fsize = next_fsize
            css_fit = get_htmlbox_css(
                category=cat,
                font_size=eff_fsize,
                color_hex=color,
                align=align,
                line_height=max(1.02, lh - 0.10),
                condensed=True,
                first_line_indent=indent,
            ) + pill_css
            spare_f, scale_f = measure_htmlbox_fit(
                target_rect,
                html_content,
                css=css_fit,
                archive=archive,
                scale_low=0.0,
            )
        use_margin_px = 1
        if spare_f < 0:
            spare_z, scale_z = measure_htmlbox_fit(
                target_rect,
                html_content,
                css=css_fit,
                archive=archive,
                scale_low=0.0,
                body_margin_px=0,
            )
            if spare_z >= 0:
                spare_f, scale_f = spare_z, scale_z
                use_margin_px = 0
        if spare_f < 0:
            return _fallback_zero_drop_direct_text(
                page, block, raw_html_content, target_rect, cat, fsize, color, measure_only
            )
        if not measure_only:
            place_css = "body {margin:0px !important;}" + css_fit if use_margin_px == 0 else css_fit
            place_html_3 = html_content
            if is_hanging_bullet and 0.40 <= scale_f < 0.99:
                place_html_3, _, _ = _compensate_hanging_html(
                    target_rect, css_fit, 0.0, scale_f, margin_px=use_margin_px
                )
            page.insert_htmlbox(
                target_rect,
                place_html_3,
                css=place_css,
                archive=archive,
                scale_low=0.0,
            )
        eff_scale = (eff_fsize / max(fsize, 0.1)) * float(scale_f)
        return {"id": block["id"], "tier": 3, "scale": round(eff_scale, 3), "condensed": True}

    # Nível 3 para monoespaçado (comentários de código) — mesma guarda anti-truncamento do MuPDF
    eff_fsize_m = fsize
    css_fit_m = css_normal
    spare_m, scale_m = measure_htmlbox_fit(
        target_rect,
        html_content,
        css=css_fit_m,
        archive=archive,
        scale_low=0.0,
    )
    min_fsize_m = max(2.8, min(5.5, fsize * 0.50))
    for _ in range(12):
        if spare_m >= 0:
            break
        next_fsize_m = max(min_fsize_m, eff_fsize_m * 0.90)
        if next_fsize_m >= eff_fsize_m - 1e-6:
            break
        eff_fsize_m = next_fsize_m
        css_fit_m = get_htmlbox_css(
            category=cat,
            font_size=eff_fsize_m,
            color_hex=color,
            align=align,
            line_height=max(1.02, lh - 0.08),
            condensed=False,
            first_line_indent=indent,
            orig_font_name=orig_font_name,
        ) + pill_css
        spare_m, scale_m = measure_htmlbox_fit(
            target_rect,
            html_content,
            css=css_fit_m,
            archive=archive,
            scale_low=0.0,
        )
    use_margin_px_m = 1
    if spare_m < 0:
        spare_mz, scale_mz = measure_htmlbox_fit(
            target_rect,
            html_content,
            css=css_fit_m,
            archive=archive,
            scale_low=0.0,
            body_margin_px=0,
        )
        if spare_mz >= 0:
            spare_m, scale_m = spare_mz, scale_mz
            use_margin_px_m = 0
    if spare_m < 0:
        return _fallback_zero_drop_direct_text(
            page, block, raw_html_content, target_rect, cat, fsize, color, measure_only
        )
    if not measure_only:
        place_css_m = "body {margin:0px !important;}" + css_fit_m if use_margin_px_m == 0 else css_fit_m
        place_html_m = html_content
        if is_hanging_bullet and 0.40 <= scale_m < 0.99:
            place_html_m, _, _ = _compensate_hanging_html(
                target_rect, css_fit_m, 0.0, scale_m, margin_px=use_margin_px_m
            )
        page.insert_htmlbox(
            target_rect,
            place_html_m,
            css=place_css_m,
            archive=archive,
            scale_low=0.0,
        )
    eff_scale_m = (eff_fsize_m / max(fsize, 0.1)) * float(scale_m)
    return {"id": block["id"], "tier": 3, "scale": round(eff_scale_m, 3), "condensed": False}


def equalize_sibling_box_scales(
    page_blocks: List[Dict[str, Any]],
    all_page_bboxes: List[List[float]],
    page_rect: pymupdf.Rect,
    archive: pymupdf.Archive,
    vector_obstacles: Optional[List[pymupdf.Rect]] = None,
) -> int:
    """
    Equaliza a escala tipográfica:
    1. Entre caixas irmãs alinhadas horizontalmente na mesma linha de um diagrama (`DIAGRAM_LABEL` <= 2 linhas).
    2. Em tabelas inteiras contíguas (`TABLE_CELL`, inclusive células multi-linha 1..12 linhas alinhadas pelo topo `y0`),
       separando cabeçalhos (`bold=True`) de células de corpo (`bold=False`) e aplicando guarda contra outliers (`>= 78%`)
       para que uma única célula verbosa nunca arraste a tabela inteira para micro-fonte.
    """
    def _is_valid_box(b: Dict[str, Any]) -> bool:
        return (
            not b.get("skip_redact")
            and not b.get("circular_arc")
            and not b.get("vector_fraction")
            and not b.get("rotation")
            and (b.get("translated_text") or "").strip() not in ("", "[REMOVE_WATERMARK]", "[REDACT_ONLY]")
        )

    diag_eligible = [
        b for b in page_blocks
        if b.get("type") == "DIAGRAM_LABEL"
        and int(b.get("orig_line_count", 1)) <= 2
        and _is_valid_box(b)
    ]
    table_eligible = [
        b for b in page_blocks
        if (b.get("type") == "TABLE_CELL" or bool(b.get("table_col_bounds")))
        and int(b.get("orig_line_count", 1)) <= 12
        and _is_valid_box(b)
    ]
    display_eligible = [
        b for b in page_blocks
        if b.get("type") in ("PROSE", "HEADING")
        and float(b.get("font_size", 0.0)) >= 18.0
        and int(b.get("orig_line_count", 1)) == 1
        and not b.get("toc_entry")
        and _is_valid_box(b)
    ]
    if len(diag_eligible) < 2 and len(table_eligible) < 2 and len(display_eligible) < 2:
        return 0

    # 1. Agrupa `DIAGRAM_LABEL` irmãos por mesma faixa Y central (±6pt), mesma altura (±6pt), categoria e font_size (±0.4pt)
    used_ids = set()
    sibling_groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    for i, b1 in enumerate(diag_eligible):
        if id(b1) in used_ids:
            continue
        x0_1, y0_1, x1_1, y1_1 = b1["bbox"]
        cy1 = (y0_1 + y1_1) / 2.0
        h1 = y1_1 - y0_1
        fs1 = float(b1.get("font_size", 10.0))
        cat1 = b1.get("font_category", "sans")
        group = [b1]
        used_ids.add(id(b1))
        for b2 in diag_eligible[i + 1:]:
            if id(b2) in used_ids:
                continue
            x0_2, y0_2, x1_2, y1_2 = b2["bbox"]
            cy2 = (y0_2 + y1_2) / 2.0
            h2 = y1_2 - y0_2
            fs2 = float(b2.get("font_size", 10.0))
            cat2 = b2.get("font_category", "sans")
            if (
                abs(cy1 - cy2) <= 6.0
                and abs(h1 - h2) <= 6.0
                and abs(fs1 - fs2) <= 0.4
                and cat1 == cat2
                and (x1_1 < x0_2 - 2.0 or x1_2 < x0_1 - 2.0)
            ):
                group.append(b2)
                used_ids.add(id(b2))
        if len(group) >= 2:
            sibling_groups.append(("diagram", group))

    # 2. Agrupa `TABLE_CELL` contíguas (inclusive multi-linha com mesmo topo `y0` e diferentes alturas) por estilo (fonte/bold/tamanho)
    table_buckets: Dict[Tuple[str, bool, float], List[Dict[str, Any]]] = {}
    for tb in table_eligible:
        key = (
            str(tb.get("font_category", "sans")),
            bool(tb.get("bold", False)),
            round(float(tb.get("font_size", 10.0)) * 2.0) / 2.0,
        )
        table_buckets.setdefault(key, []).append(tb)

    for _key, bucket in table_buckets.items():
        if len(bucket) < 2:
            continue
        ordered = sorted(bucket, key=lambda b: (float(b["bbox"][1]), float(b["bbox"][0])))
        cur_cluster: List[Dict[str, Any]] = [ordered[0]]
        cur_max_y1 = float(ordered[0]["bbox"][3])
        for nxt in ordered[1:]:
            ny0, ny1 = float(nxt["bbox"][1]), float(nxt["bbox"][3])
            if ny0 <= cur_max_y1 + 32.0:
                cur_cluster.append(nxt)
                cur_max_y1 = max(cur_max_y1, ny1)
            else:
                xs = [float(c["bbox"][0]) for c in cur_cluster]
                if len(cur_cluster) >= 2 and (max(xs) - min(xs)) >= 15.0:
                    sibling_groups.append(("table", cur_cluster))
                cur_cluster = [nxt]
                cur_max_y1 = ny1
        xs = [float(c["bbox"][0]) for c in cur_cluster]
        if len(cur_cluster) >= 2 and (max(xs) - min(xs)) >= 15.0:
            sibling_groups.append(("table", cur_cluster))

    # 3. Títulos display empilhados (ex.: capas e aberturas de capítulo com fonte >= 18pt em linhas separadas)
    if len(display_eligible) >= 2:
        ordered_disp = sorted(display_eligible, key=lambda b: (float(b["bbox"][1]), float(b["bbox"][0])))
        cur_stack: List[Dict[str, Any]] = [ordered_disp[0]]
        for nxt in ordered_disp[1:]:
            prev = cur_stack[-1]
            px0, py0, px1, py1 = [float(v) for v in prev["bbox"]]
            nx0, ny0, nx1, ny1 = [float(v) for v in nxt["bbox"]]
            pfs = float(prev.get("font_size", 18.0))
            nfs = float(nxt.get("font_size", 18.0))
            same_style = (
                abs(pfs - nfs) <= 1.2
                and str(prev.get("font_category", "sans")) == str(nxt.get("font_category", "sans"))
                and bool(prev.get("bold", False)) == bool(nxt.get("bold", False))
            )
            anchor_ok = (
                abs(px0 - nx0) <= 8.0
                or abs(px1 - nx1) <= 8.0
                or abs(((px0 + px1) * 0.5) - ((nx0 + nx1) * 0.5)) <= 12.0
            )
            v_gap = ny0 - py1
            step_ok = (
                ny0 > py0 + max(8.0, pfs * 0.45)
                and -max(12.0, pfs * 0.30) <= v_gap <= max(18.0, pfs * 0.65)
            )
            if same_style and anchor_ok and step_ok:
                cur_stack.append(nxt)
            else:
                if len(cur_stack) >= 2:
                    sibling_groups.append(("display_stack", cur_stack))
                cur_stack = [nxt]
        if len(cur_stack) >= 2:
            sibling_groups.append(("display_stack", cur_stack))

    if not sibling_groups:
        return 0

    equalized_groups = 0
    scratch_doc = pymupdf.open()
    try:
        scratch_page = scratch_doc.new_page(width=page_rect.width, height=page_rect.height)
        for g_kind, grp in sibling_groups:
            orig_fs = min(float(b.get("font_size", 10.0)) for b in grp)
            measured_eff: List[float] = []
            for b in grp:
                # Mede em cópia rasa para evitar que compute_smart_target_rect mute type/align do bloco original
                b_probe = dict(b)
                t_rect = compute_smart_target_rect(b_probe, all_page_bboxes, page_rect, vector_obstacles=vector_obstacles)
                res = typeset_block_on_page(scratch_page, b_probe, t_rect, archive, measure_only=True)
                measured_eff.append(float(b_probe.get("font_size", orig_fs)) * float(res.get("scale", 1.0)))

            max_eff = max(measured_eff)
            min_eff = min(measured_eff)
            if g_kind == "table":
                # Guarda contra outlier: nivela a tabela no piso comum limitado a >= 78% do tamanho original
                floor_eff = max(min_eff, orig_fs * 0.78)
                if (max_eff - floor_eff) >= 0.35:
                    common_fs = round(floor_eff, 2)
                    for b in grp:
                        b["font_size"] = common_fs
                        b["_sibling_scale_equalized"] = True
                    equalized_groups += 1
            elif g_kind == "display_stack":
                floor_eff = max(min_eff, orig_fs * 0.62)
                if (max_eff - floor_eff) >= 0.60:
                    common_fs = round(floor_eff, 2)
                    for b in grp:
                        b["font_size"] = common_fs
                        b["_sibling_scale_equalized"] = True
                    equalized_groups += 1
            else:
                if (max_eff - min_eff) >= 0.45 and min_eff >= orig_fs * 0.72:
                    common_fs = round(min_eff, 2)
                    for b in grp:
                        b["font_size"] = common_fs
                        b["_sibling_scale_equalized"] = True
                    equalized_groups += 1
    finally:
        scratch_doc.close()

    return equalized_groups



def _simulate_pages_chunk(
    page_items: List[Tuple[int, List[Dict[str, Any]]]],
    page_width: float,
    page_height: float,
    min_diagram_scale: float,
    min_prose_scale: float,
    source_pdf_str: Optional[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Simula um lote de páginas em modo `measure_only=True` (sem gravar PDF/XObject)."""
    from pathlib import Path
    from .font_manager import get_font_archive

    archive = get_font_archive()
    scratch_doc = pymupdf.open()
    src_doc = pymupdf.open(source_pdf_str) if (source_pdf_str and Path(source_pdf_str).exists()) else None
    stats: Dict[str, Any] = {"tier_1": 0, "tier_2_condensed": 0, "tier_3_scaled": 0, "total_blocks": 0, "min_scale": 1.0}
    over_compressed: List[Dict[str, Any]] = []

    try:
        for pnum, pblocks in page_items:
            pw, ph = page_width, page_height
            vec_obs = None
            if src_doc is not None and 1 <= pnum <= len(src_doc):
                spage = src_doc[pnum - 1]
                pw, ph = spage.rect.width, spage.rect.height
                vec_obs = extract_page_vector_obstacles(spage)
            page = scratch_doc.new_page(width=pw, height=ph)
            geom_blocks = [dict(b) for b in pblocks if b.get("bbox")]
            all_bboxes = [b["bbox"] for b in geom_blocks]
            equalize_sibling_box_scales(geom_blocks, all_bboxes, page.rect, archive, vector_obstacles=vec_obs)
            for b in geom_blocks:
                trn = b.get("translated_text")
                if not trn or not str(trn).strip() or trn in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
                    continue
                target_rect = compute_smart_target_rect(b, all_bboxes, page.rect, vector_obstacles=vec_obs)
                res = typeset_block_on_page(page, b, target_rect, archive, measure_only=True)
                sc = float(res["scale"])
                tier = int(res["tier"])
                stats["total_blocks"] += 1
                stats["min_scale"] = min(stats["min_scale"], sc)
                if tier == 1:
                    stats["tier_1"] += 1
                elif tier == 2:
                    stats["tier_2_condensed"] += 1
                else:
                    stats["tier_3_scaled"] += 1

                b_type = b.get("type", "PROSE")
                thresh = min_diagram_scale if b_type == "DIAGRAM_LABEL" else min_prose_scale
                if tier == 3 and sc < thresh:
                    plain_tr = re.sub(r"<[^>]+>", "", str(trn)).strip()
                    rec_chars = max(4, int(len(plain_tr) * (sc / 0.92)))
                    over_compressed.append({
                        "id": b["id"],
                        "page": pnum,
                        "type": b_type,
                        "scale": sc,
                        "current_chars": len(plain_tr),
                        "recommended_max_chars": rec_chars,
                        "translated_text": plain_tr[:110],
                    })
    finally:
        scratch_doc.close()
        if src_doc is not None:
            src_doc.close()

    return stats, over_compressed


def simulate_project_typesetting(
    blocks: List[Dict[str, Any]],
    page_width: float = 595.0,
    page_height: float = 842.0,
    min_diagram_scale: float = 0.85,
    min_prose_scale: float = 0.88,
    source_pdf: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Simulador Tipográfico no Loop (Typesetting-in-the-Loop):
    Mede em memória (sem reconstruir o PDF nem processar imagens) o nível de ajuste (Tier 1, 2 ou 3)
    e a escala real (`scale`) de cada bloco traduzido, apontando quais blocos ficaram longos demais
    e qual o limite exato de caracteres (`recommended_max_chars`) para voltar a >=90% da fonte original.
    """
    by_page: Dict[int, List[Dict[str, Any]]] = {}
    for b in blocks:
        by_page.setdefault(int(b.get("page", 1)), []).append(b)

    sorted_pages = sorted(by_page.items())
    source_pdf_str = str(source_pdf) if source_pdf else None
    workers = min(4, os.cpu_count() or 1)

    if len(sorted_pages) >= 16 and workers > 1:
        chunk_size = (len(sorted_pages) + workers - 1) // workers
        chunks = [sorted_pages[i : i + chunk_size] for i in range(0, len(sorted_pages), chunk_size)]
        ctx = multiprocessing.get_context("spawn")
        stats: Dict[str, Any] = {"tier_1": 0, "tier_2_condensed": 0, "tier_3_scaled": 0, "total_blocks": 0, "min_scale": 1.0}
        over_compressed: List[Dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx) as ex:
            futs = [
                ex.submit(
                    _simulate_pages_chunk,
                    chunk,
                    page_width,
                    page_height,
                    min_diagram_scale,
                    min_prose_scale,
                    source_pdf_str,
                )
                for chunk in chunks
            ]
            for fut in futs:
                c_stats, c_over = fut.result()
                stats["tier_1"] += c_stats["tier_1"]
                stats["tier_2_condensed"] += c_stats["tier_2_condensed"]
                stats["tier_3_scaled"] += c_stats["tier_3_scaled"]
                stats["total_blocks"] += c_stats["total_blocks"]
                stats["min_scale"] = min(stats["min_scale"], c_stats["min_scale"])
                over_compressed.extend(c_over)
    else:
        stats, over_compressed = _simulate_pages_chunk(
            sorted_pages,
            page_width,
            page_height,
            min_diagram_scale,
            min_prose_scale,
            source_pdf_str,
        )

    return {
        "typeset_stats": stats,
        "over_compressed_count": len(over_compressed),
        "over_compressed_blocks": over_compressed,
    }

