"""Renderizadores especializados do motor tipográfico: Sumários (TOC), Display ultra-condensado, arco circular e textos rotacionados."""
import html
import math
import re
from typing import Any, Dict, Optional, Tuple
import pymupdf

from .config import PILLOW_FONTS
from .font_manager import get_htmlbox_css, get_pillow_font_path
from .typesetter_geometry import parse_toc_entry_parts

_ULTRA_CONDENSED_KEYS = ("bodega", "bebas", "anton", "oswald", "impact", "compressed", "extracond")


def _hex_to_norm_rgb(color: str, fallback: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Tuple[float, float, float]:
    h_hex = (color or "").lstrip("#")
    if len(h_hex) == 6:
        try:
            return (
                int(h_hex[0:2], 16) / 255.0,
                int(h_hex[2:4], 16) / 255.0,
                int(h_hex[4:6], 16) / 255.0,
            )
        except ValueError:
            return fallback
    return fallback


def _try_typeset_toc_dot_leader_block(
    page: pymupdf.Page,
    block: Dict[str, Any],
    html_content: str,
    target_rect: pymupdf.Rect,
    archive: pymupdf.Archive,
    cat: str,
    fsize: float,
    color: str,
    lh: float,
    orig_font_name: str,
) -> Optional[Dict[str, Any]]:
    """
    Renderiza entradas de Sumário (TOC) — com pontilhado alinhado em grade fixa ou com número de página
    cravado na margem direita (`right_x = block["bbox"][2]`) sem pontilhado (padrão O'Reilly):
    1. Renderiza o título em `title_rect` à esquerda até `right_x - num_w - 8pt`.
    2. Mede o `bbox` real da última linha renderizada dentro de `title_rect`.
    3. Quando o original possuía pontilhado (`draw_dots=True`), desenha os pontos `.` em grade fixa (`7.5pt`).
    4. Renderiza o número de página alinhado à direita (`text-align: right`) em `right_x`.
    """
    parsed = parse_toc_entry_parts(block, html_content, target_rect, float(page.rect.width), fsize)
    if parsed is None:
        return None
    title_raw, page_num, draw_dots = parsed

    # Se title_raw abriu alguma tag (ex: <b>) cuja tag de fechamento estava fora, o balanceamento evita erro
    title_html = f"<p>{title_raw}</p>"
    right_x = float(block["bbox"][2])
    num_w = max(18.0, len(page_num) * fsize * 0.62 + 6.0)
    title_right = max(target_rect.x0 + 60.0, right_x - num_w - 8.0)
    title_rect = pymupdf.Rect(target_rect.x0, target_rect.y0, title_right, target_rect.y1)

    is_bold = bool(block.get("bold"))
    css_title = get_htmlbox_css(
        category=cat,
        font_size=fsize,
        color_hex=color,
        align="left",
        line_height=min(lh, 1.18),
        condensed=False,
        first_line_indent=0.0,
        orig_font_name=orig_font_name,
    )
    used_tier = 1
    used_cond = False
    used_css = css_title
    used_scale_low = 0.93
    try:
        spare, scale = page.insert_htmlbox(
            title_rect,
            title_html,
            css=css_title,
            archive=archive,
            scale_low=0.93,
        )
    except AssertionError:
        spare, scale = -1.0, 0.93

    if spare < 0 and cat in ("serif", "sans"):
        css_title_c = get_htmlbox_css(
            category=cat,
            font_size=fsize,
            color_hex=color,
            align="left",
            line_height=min(lh, 1.14),
            condensed=True,
            first_line_indent=0.0,
        )
        try:
            spare_c, scale_c = page.insert_htmlbox(
                title_rect,
                title_html,
                css=css_title_c,
                archive=archive,
                scale_low=0.88,
            )
        except AssertionError:
            spare_c, scale_c = -1.0, 0.88
        if spare_c >= 0:
            spare, scale = spare_c, scale_c
            used_tier, used_cond = 2, True
            used_css, used_scale_low = css_title_c, 0.88
        else:
            spare, scale = page.insert_htmlbox(
                title_rect,
                title_html,
                css=css_title_c,
                archive=archive,
                scale_low=0.0,
            )
            used_tier, used_cond = 3, True
            used_css, used_scale_low = css_title_c, 0.0
    elif spare < 0:
        spare, scale = page.insert_htmlbox(
            title_rect,
            title_html,
            css=css_title,
            archive=archive,
            scale_low=0.0,
        )
        used_tier = 3
        used_scale_low = 0.0

    # Mede a linha final em uma página em branco isolada (zero contaminação por blocos vizinhos)
    last_x1 = None
    last_y0 = target_rect.y0
    last_y1 = target_rect.y0 + fsize * 1.15
    last_baseline_y = target_rect.y0 + fsize * 0.92
    try:
        with pymupdf.open() as tmp_doc:
            tmp_page = tmp_doc.new_page(width=page.rect.width, height=page.rect.height)
            tmp_page.insert_htmlbox(
                title_rect,
                title_html,
                css=used_css,
                archive=archive,
                scale_low=used_scale_low,
            )
            clip_dict = tmp_page.get_text("dict")
        rendered_lines = []
        for blk in clip_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                sp_list = [s for s in ln.get("spans", []) if s.get("text", "").strip()]
                if sp_list:
                    rendered_lines.append((ln["bbox"], sp_list[-1]))
        if rendered_lines:
            rendered_lines.sort(key=lambda item: (item[0][1], item[0][0]))
            last_bbox, last_sp = rendered_lines[-1]
            last_x1 = float(last_bbox[2])
            last_y0 = float(last_bbox[1])
            last_y1 = float(last_bbox[3])
            orig_pt = last_sp.get("origin")
            if orig_pt and len(orig_pt) == 2:
                last_baseline_y = float(orig_pt[1])
            else:
                last_baseline_y = last_y1 - fsize * 0.18
    except Exception:
        last_x1 = None

    if last_x1 is None:
        plain_title = html.unescape(re.sub(r"<[^>]+>", "", title_raw)).strip()
        try:
            ttf_path = get_pillow_font_path(category=cat, bold=is_bold, condensed=used_cond)
            fobj = pymupdf.Font(fontfile=ttf_path)
            last_x1 = min(title_right, target_rect.x0 + fobj.text_length(plain_title, fontsize=fsize * scale))
        except Exception:
            last_x1 = min(title_right, target_rect.x0 + len(plain_title) * fsize * 0.48)

    # Renderiza o número de página cravado na margem direita (right_x)
    num_rect = pymupdf.Rect(right_x - num_w - 4.0, max(0.0, last_y0 - 0.5), right_x + 1.0, last_y1 + 2.5)
    css_num = get_htmlbox_css(
        category=cat,
        font_size=fsize,
        color_hex=color,
        align="right",
        line_height=1.10,
        condensed=False,
        first_line_indent=0.0,
        orig_font_name=orig_font_name,
    )
    num_html = f"<p><b>{html.escape(page_num)}</b></p>" if is_bold else f"<p>{html.escape(page_num)}</p>"
    try:
        page.insert_htmlbox(num_rect, num_html, css=css_num, archive=archive, scale_low=0.0)
    except AssertionError:
        pass

    # Desenha pontos de condução alinhados em grade horizontal fixa (passo 7.5pt) somente se o original tiver pontilhado
    if draw_dots:
        rgb = _hex_to_norm_rgb(color)
        dots_start = last_x1 + 5.0
        dots_end = right_x - num_w - 3.0
        if dots_end - dots_start >= 8.0:
            dot_ttf = get_pillow_font_path(category=cat, bold=False, condensed=False)
            x_dot = math.ceil(dots_start / 7.5) * 7.5
            while x_dot <= dots_end:
                page.insert_text(
                    pymupdf.Point(x_dot, last_baseline_y),
                    ".",
                    fontsize=fsize,
                    fontname=f"F_TocDot_{cat}",
                    fontfile=dot_ttf,
                    color=rgb,
                )
                x_dot += 7.5

    return {"id": block["id"], "tier": used_tier, "scale": round(float(scale), 3), "condensed": used_cond}


def _try_typeset_ultra_condensed_display_block(
    page: pymupdf.Page,
    block: Dict[str, Any],
    fsize: float,
    color: str,
    orig_font_name: str,
) -> Optional[Dict[str, Any]]:
    """Suporte nativo a fontes Display Ultra-Condensadas de capa (ex: BodegaSansManning-Medium / BodegaSans-Light)."""
    b_dir_chk = block.get("dir")
    is_rotated_block = bool(
        (b_dir_chk and len(b_dir_chk) == 2 and (abs(float(b_dir_chk[0]) - 1.0) > 0.05 or abs(float(b_dir_chk[1])) > 0.05))
        or block.get("rotation") in (90, 180, 270, -90)
    )
    clean_orig_font = (orig_font_name or "").lower()
    is_ultra_condensed_display = any(k in clean_orig_font for k in _ULTRA_CONDENSED_KEYS)
    if not (
        is_ultra_condensed_display
        and not is_rotated_block
        and (
            fsize >= 20.0
            or (fsize >= 16.5 and int(block.get("orig_line_count", 1)) == 1)
            or (fsize >= 13.0 and int(block.get("orig_line_count", 1)) == 1 and "light" in clean_orig_font)
        )
    ):
        return None

    raw_tr = block.get("translated_text") or block.get("source_text") or ""
    plain_tr = html.unescape(re.sub(r"<[^>]+>", "", str(raw_tr)).strip())
    if not plain_tr:
        return None

    bx0, by0, bx1, by1 = block["bbox"]
    is_dropcap_char = len(plain_tr) == 1 and fsize >= 30.0
    is_light_weight = (
        "light" in clean_orig_font
        or "thin" in clean_orig_font
        or (not bool(block.get("bold")) and "bold" not in clean_orig_font and "medium" not in clean_orig_font)
    )
    cond_ttf = (
        PILLOW_FONTS["sans"]["ultra_condensed_light"]
        if is_light_weight
        else PILLOW_FONTS["sans"]["ultra_condensed_bold"]
    )
    # Ajusta levemente a altura (0.82x) para acomodar acentos altos (ã, õ) e cedilha (ç) do PT-BR
    # sem colidir verticalmente entre as linhas do título da capa!
    eff_fsize = fsize * (0.86 if is_dropcap_char else 0.82)
    font_obj = pymupdf.Font(fontfile=cond_ttf)
    unscaled_w = font_obj.text_length(plain_tr, fontsize=eff_fsize)
    # BodegaSans tem proporção ultra-condensada (~0.72x da largura da RobotoCondensed)
    base_condense = 0.70 if is_light_weight else 0.73
    block_align = str(block.get("align") or "left").lower()
    block_cx = (bx0 + bx1) / 2.0
    is_full_page_centered = block_align == "center" and abs(block_cx - (page.rect.width / 2.0)) <= 25.0
    if is_dropcap_char:
        max_avail_w = max(24.0, (bx1 - bx0) + 12.0)
        condense_x = min(base_condense, max_avail_w / max(unscaled_w, 1.0))
        anchor_x = bx0
        start_x = bx0
    elif is_full_page_centered:
        max_avail_w = max(200.0, page.rect.width - 64.0)
        condense_x = min(base_condense, max_avail_w / max(unscaled_w, 1.0))
        anchor_x = page.rect.width / 2.0
        start_x = anchor_x - (unscaled_w / 2.0)
    elif block_align == "right":
        max_avail_w = min(max(140.0, (bx1 - bx0) + 16.0), max(24.0, bx1 - 16.0))
        condense_x = min(base_condense, max_avail_w / max(unscaled_w, 1.0))
        anchor_x = bx1
        start_x = bx1 - unscaled_w
    elif block_align == "center":
        half_space = min(block_cx - 16.0, page.rect.width - 16.0 - block_cx)
        max_avail_w = min(max(140.0, (bx1 - bx0) + 16.0), max(24.0, half_space * 2.0))
        condense_x = min(base_condense, max_avail_w / max(unscaled_w, 1.0))
        anchor_x = block_cx
        start_x = anchor_x - (unscaled_w / 2.0)
    else:
        max_avail_w = min(max(140.0, (bx1 - bx0) + 16.0), max(24.0, page.rect.width - bx0 - 16.0))
        condense_x = min(base_condense, max_avail_w / max(unscaled_w, 1.0))
        anchor_x = bx0
        start_x = bx0
    baseline_y = by0 + (by1 - by0) * (0.76 if is_dropcap_char else (0.72 if is_light_weight else 0.78))
    pivot = pymupdf.Point(anchor_x, baseline_y)
    rgb = _hex_to_norm_rgb(color)
    fname_alias = "F_CondLight" if is_light_weight else "F_CondBold"
    page.insert_text(
        pymupdf.Point(start_x, baseline_y),
        plain_tr,
        fontsize=eff_fsize,
        fontname=fname_alias,
        fontfile=cond_ttf,
        color=rgb,
        morph=(pivot, pymupdf.Matrix(condense_x, 0.0, 0.0, 1.0, 0.0, 0.0)),
    )
    return {"id": block["id"], "tier": 1, "scale": round(condense_x, 3), "condensed": True}


def _try_typeset_circular_arc_block(
    page: pymupdf.Page,
    block: Dict[str, Any],
    fsize: float,
    color: str,
) -> Optional[Dict[str, Any]]:
    """Suporte nativo a texto em anel/arco circular de 360° (ex: 'RAG development framework')."""
    circ_arc = block.get("circular_arc")
    if not isinstance(circ_arc, dict):
        return None
    raw_tr = block.get("translated_text") or block.get("source_text") or ""
    plain_tr = html.unescape(re.sub(r"<[^>]+>", "", str(raw_tr)).strip())
    if not plain_tr:
        return None

    cx = float(circ_arc["cx"])
    cy = float(circ_arc["cy"])
    rad = float(circ_arc["radius"])
    start_deg = float(circ_arc.get("start_angle_deg", -108.0))
    span_deg = float(circ_arc.get("span_angle_deg", 332.0))
    arc_fsize = float(circ_arc.get("font_size") or fsize or 14.0)
    bold_ttf = get_pillow_font_path(category="sans", bold=True, condensed=False)
    font_obj = pymupdf.Font(fontfile=bold_ttf)
    rgb = _hex_to_norm_rgb(color, fallback=(0.945, 0.416, 0.294))
    chars = list(plain_tr)
    raw_widths = [font_obj.text_length(c, fontsize=arc_fsize) for c in chars]
    total_arc_len = math.radians(span_deg) * rad
    sum_w = sum(raw_widths)
    scale_c = 1.0
    if sum_w > total_arc_len * 0.86:
        scale_c = (total_arc_len * 0.86) / max(sum_w, 1.0)
        arc_fsize *= scale_c
        raw_widths = [w * scale_c for w in raw_widths]
        sum_w = sum(raw_widths)
    extra_track = max(0.0, (total_arc_len - sum_w) / max(len(chars), 1))
    theta = math.radians(start_deg)
    for ch, cw in zip(chars, raw_widths):
        half_ang = (cw / 2.0) / rad
        mid_theta = theta + half_ang
        if ch.strip():
            tx, ty = -math.sin(mid_theta), math.cos(mid_theta)
            pt = pymupdf.Point(
                cx + rad * math.cos(mid_theta) - tx * (cw / 2.0),
                cy + rad * math.sin(mid_theta) - ty * (cw / 2.0),
            )
            page.insert_text(
                pt,
                ch,
                fontsize=arc_fsize,
                fontname="F_CircArcBold",
                fontfile=bold_ttf,
                color=rgb,
                morph=(pt, pymupdf.Matrix(tx, -ty, ty, tx, 0.0, 0.0)),
            )
        theta += (cw + extra_track) / rad
    return {"id": block["id"], "tier": 1, "scale": round(scale_c, 3), "condensed": False}


def _try_typeset_rotated_block(
    page: pymupdf.Page,
    block: Dict[str, Any],
    cat: str,
    fsize: float,
    color: str,
    orig_font_name: str,
) -> Optional[Dict[str, Any]]:
    """Suporte nativo a textos vetoriais rotacionados/inclinados (90°/270° em eixos de gráficos ou diagonais)."""
    b_dir = block.get("dir")
    rot_deg = block.get("rotation")
    if (not b_dir or (abs(float(b_dir[0]) - 1.0) <= 0.05 and abs(float(b_dir[1])) <= 0.05)) and rot_deg in (90, 180, 270, -90):
        if rot_deg in (90, -270):
            b_dir = [0.0, -1.0]
        elif rot_deg in (270, -90):
            b_dir = [0.0, 1.0]
        elif rot_deg == 180:
            b_dir = [-1.0, 0.0]

    if not (b_dir and len(b_dir) == 2 and (abs(float(b_dir[0]) - 1.0) > 0.05 or abs(float(b_dir[1])) > 0.05)):
        return None

    c_val, s_val = float(b_dir[0]), float(b_dir[1])
    raw_tr = block.get("translated_text") or block.get("source_text") or ""
    plain_tr = html.unescape(re.sub(r"<[^>]+>", "", str(raw_tr)).strip())
    plain_src = html.unescape(re.sub(r"<[^>]+>", "", str(block.get("source_text") or "")).strip())
    if not plain_tr:
        return {"id": block["id"], "tier": 1, "scale": 1.0, "condensed": False}
    ratio = len(plain_src) / max(len(plain_tr), 1)
    scale_rot = min(1.0, max(0.86, ratio * 1.22)) if len(plain_tr) > len(plain_src) + 2 else 1.0
    rot_fsize = max(6.3, fsize * scale_rot)
    rgb = _hex_to_norm_rgb(color)
    orig_pt = block.get("origin")
    if orig_pt and len(orig_pt) == 2:
        pt = pymupdf.Point(float(orig_pt[0]), float(orig_pt[1]))
    else:
        bx0, by0, bx1, by1 = block["bbox"]
        pt = pymupdf.Point(bx0, by1) if s_val <= 0 else pymupdf.Point(bx0, by0)

    clean_orig_font = (orig_font_name or "").lower()
    is_ultra_condensed_display = any(k in clean_orig_font for k in _ULTRA_CONDENSED_KEYS)
    if is_ultra_condensed_display:
        is_light_rot = "light" in clean_orig_font or "thin" in clean_orig_font
        rot_ttf = (
            PILLOW_FONTS["sans"]["ultra_condensed_light"]
            if is_light_rot
            else PILLOW_FONTS["sans"]["ultra_condensed_bold"]
        )
        rot_fontname = "F_RotCondLight" if is_light_rot else "F_RotCondBold"
    else:
        rot_ttf = get_pillow_font_path(category=cat, bold=bool(block.get("bold")), condensed=False)
        rot_fontname = f"F_Rot_{cat}_{int(bool(block.get('bold')))}"
    page.insert_text(
        pt,
        plain_tr,
        fontsize=rot_fsize,
        fontname=rot_fontname,
        fontfile=rot_ttf,
        color=rgb,
        morph=(pt, pymupdf.Matrix(c_val, -s_val, s_val, c_val, 0.0, 0.0)),
    )
    return {"id": block["id"], "tier": 1, "scale": round(scale_rot, 3), "condensed": False}
