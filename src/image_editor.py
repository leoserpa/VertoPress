"""Editor cirúrgico de imagens e capa: recomposição tipográfica PT-BR, barreiras geométricas e renderização paralela."""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import WORK_DIR
from .font_manager import get_pillow_font_path
from .image_inpaint import (
    _ATOMIC_SPAN_TOKEN_RE,
    _INLINE_COLOR_SPAN_RE,
    _contrast_ratio,
    _ensure_contrasting_rgb,
    _heal_floating_ghost_ink,
    _hex_to_rgb,
    _normalize_word_color_spans,
    _parse_colored_segments,
    _parse_styled_segments,
    _rel_luminance,
    _strip_span_tags,
    _surgical_erase_region,
    _try_bilinear_gradient_inpaint,
)
from .image_pipeline import _has_internal_divider_line, compute_structural_border_mask
from .image_text_fit import (
    _compute_barrier_safe_avail_width,
    _compute_barrier_safe_bounds,
    _compute_region_font_fit,
    _measure_multiline,
    _wrap_text_to_pixel_width,
)


def _fit_and_draw_region_text(
    base_img: Image.Image,
    draw: ImageDraw.ImageDraw,
    region: Dict[str, Any],
    structural_mask: Optional[np.ndarray] = None,
    all_regions: Optional[List[Dict[str, Any]]] = None,
    max_font_size: Optional[int] = None,
    erased_img_np: Optional[np.ndarray] = None,
    out_meta: Optional[Dict[str, Any]] = None,
) -> Optional[List[int]]:
    """
    Ajusta automaticamente o tamanho da fonte e quebras de linha para desenhar o texto em PT-BR
    respeitando rigorosamente as barreiras `(safe_x1, safe_x2)` e a ancoragem inteligente (`left`/`right`/`center`).
    Retorna a caixa `[dx1, dy1, dx2, dy2]` efetivamente desenhada para auditoria automática de colisões.
    """
    fit = _compute_region_font_fit(
        draw, base_img.size, region,
        structural_mask=structural_mask,
        all_regions=all_regions,
        max_font_size=max_font_size,
        erased_img_np=erased_img_np,
    )
    if fit is None:
        return None
    best_font, best_lines, avail_w, safe_x1, safe_x2, eff_align = fit
    if out_meta is not None:
        out_meta["font_size"] = int(best_font.size)

    x1, y1, x2, y2 = region["bbox"]
    bg_rgb = _hex_to_rgb(region.get("bg_color", "#ffffff"))
    fg_rgb = _ensure_contrasting_rgb(_hex_to_rgb(region.get("fg_color", "#000000")), bg_rgb)
    bg_std = float(region.get("bg_std", 0.0))
    rotation = int(region.get("rotation", 0))
    angle_deg = float(region.get("angle_deg", 0.0))
    if rotation == 0 and abs(angle_deg) <= 8.0 and int(region.get("line_count", 1)) == 1 and (x2 - x1) <= 65 and (y2 - y1) > max(1, (x2 - x1)) * 1.45:
        rotation = 90

    if rotation != 90 and abs(angle_deg) > 8.0:
        # Renderiza texto inclinado/diagonal no mesmo ângulo exato detectado pelo RapidOCR
        import math
        reg_quad = region.get("quad")
        if reg_quad and len(reg_quad) == 4:
            edge_w = max(16.0, math.hypot(reg_quad[1][0] - reg_quad[0][0], reg_quad[1][1] - reg_quad[0][1]))
            edge_h = max(10.0, math.hypot(reg_quad[3][0] - reg_quad[0][0], reg_quad[3][1] - reg_quad[0][1]))
            cx = int(round(sum(p[0] for p in reg_quad) / 4.0))
            cy = int(round(sum(p[1] for p in reg_quad) / 4.0))
        else:
            edge_w = max(16.0, math.hypot(x2 - x1, y2 - y1))
            edge_h = max(10.0, min(x2 - x1, y2 - y1) * 0.6)
            cx = int((x1 + x2) / 2.0)
            cy = int((y1 + y2) / 2.0)

        plain_full = " ".join(_strip_span_tags(ln) for ln in best_lines).strip()
        is_bold = bool(region.get("bold", False))
        font_cat = str(region.get("font_category", "sans"))
        min_rot_sz = 6 if int(region.get("_tight_fit_retry", 0) or 0) > 0 else 9
        f_sz = max(min_rot_sz, min(int(edge_h * 0.92), best_font.size))
        font_path = get_pillow_font_path(font_cat, bold=is_bold)
        rot_font = ImageFont.truetype(font_path, f_sz)
        while f_sz > max(6, min_rot_sz - 1):
            tb = draw.textbbox((0, 0), plain_full, font=rot_font)
            if (tb[2] - tb[0]) <= edge_w * 1.08:
                break
            f_sz -= 1
            rot_font = ImageFont.truetype(font_path, f_sz)
        if out_meta is not None:
            out_meta["font_size"] = int(rot_font.size)

        tb = draw.textbbox((0, 0), plain_full, font=rot_font)
        tw = max(4, tb[2] - tb[0])
        th = max(4, tb[3] - tb[1])
        cw, ch = tw + 12, th + 10
        txt_canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        tdraw = ImageDraw.Draw(txt_canvas)
        tdraw.text(((cw - tw) / 2.0 - tb[0], (ch - th) / 2.0 - tb[1]), plain_full, font=rot_font, fill=fg_rgb + (255,))
        # PIL rotate() gira no sentido anti-horário; angle_deg cresce no sentido horário (eixo Y para baixo)
        rotated = txt_canvas.rotate(-angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
        px = max(0, min(base_img.width - rotated.width, cx - rotated.width // 2))
        py = max(0, min(base_img.height - rotated.height, cy - rotated.height // 2))
        base_img.paste(rotated, (px, py), rotated)
        return [px, py, px + rotated.width, py + rotated.height]

    if rotation == 90:
        # Renderiza horizontalmente em canvas RGBA transparente e rotaciona 90° anti-horário
        total_w, total_h = _measure_multiline(draw, best_lines, best_font)
        cw = max(total_w + 16, (y2 - y1) + 16)
        ch = max(total_h + 12, (x2 - x1) + 8)
        txt_canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        tdraw = ImageDraw.Draw(txt_canvas)
        curr_y = (ch - total_h) / 2.0
        for ln in best_lines:
            plain_ln = _strip_span_tags(ln)
            tb = tdraw.textbbox((0, 0), plain_ln, font=best_font)
            ln_w = tb[2] - tb[0]
            ln_h = tb[3] - tb[1]
            lx = (cw - ln_w) / 2.0
            tdraw.text((lx, curr_y - tb[1]), plain_ln, font=best_font, fill=fg_rgb + (255,))
            curr_y += ln_h + max(2, int(best_font.size * 0.18))
        rotated = txt_canvas.rotate(90, expand=True)
        cx = int((x1 + x2) / 2.0)
        cy = int((y1 + y2) / 2.0)
        px = max(0, min(base_img.width - rotated.width, cx - rotated.width // 2))
        py = max(0, min(base_img.height - rotated.height, cy - rotated.height // 2))
        base_img.paste(rotated, (px, py), rotated)
        return [px, py, px + rotated.width, py + rotated.height]

    _, total_h = _measure_multiline(draw, best_lines, best_font)
    eff_y2 = float(y2)
    if all_regions and not region.get("ignore_structural_mask"):
        for oreg in all_regions:
            if oreg.get("skip_region") or oreg.get("erase_only"):
                continue
            ob = oreg.get("bbox")
            if not ob or len(ob) != 4 or [int(v) for v in ob] == [int(x1), int(y1), int(x2), int(y2)]:
                continue
            ox1, oy1, ox2, _ = [int(v) for v in ob]
            if (min(x2, ox2) - max(x1, ox1)) > 4 and (y1 + 12) < oy1 < y2:
                eff_y2 = min(eff_y2, float(oy1 - 4))

    container_box = region.get("container_box") if (not region.get("ignore_structural_mask")) else None
    if container_box and len(container_box) == 4:
        cy = (float(container_box[1]) + min(float(container_box[3]), eff_y2)) / 2.0
        cx = (safe_x1 + safe_x2) / 2.0 if eff_align == "center" else (x1 + x2) / 2.0
    else:
        cx = (x1 + x2) / 2.0
        cy = (float(y1) + eff_y2) / 2.0
    curr_y = cy - (total_h / 2.0)
    if eff_y2 < float(y2):
        curr_y = min(curr_y, max(float(y1), eff_y2 - total_h))

    def _aligned_x(line_w_px: float) -> float:
        if eff_align == "left":
            raw_x = float(safe_x1)
        elif eff_align == "right":
            raw_x = float(safe_x2) - line_w_px
        else:
            raw_x = cx - (line_w_px / 2.0)
        # Hard clamp dentro de [safe_x1, safe_x2] para garantir zero invasão de obstáculos ou vizinhos
        if not region.get("ignore_structural_mask") and line_w_px <= (safe_x2 - safe_x1):
            raw_x = max(float(safe_x1), min(float(safe_x2) - line_w_px, raw_x))
        return raw_x

    drawn_min_x, drawn_max_x = float(base_img.width), 0.0
    drawn_min_y, drawn_max_y = curr_y, curr_y + total_h

    # Detecta sequência horizontal de ticks de eixo (ex.: 'JAN FEV MAR ABR MAI JUN JUL AGO SET OUT NOV DEZ'
    # ou 'T1 T2 T3 T4') que o OCR uniu em um único bbox largo, distribuindo cada rótulo uniformemente
    # sobre [x1, x2] para permanecer alinhado exatamente sob cada marcação do eixo X!
    _tick_tokens: Optional[List[str]] = None
    if (
        len(best_lines) == 1
        and "<span" not in best_lines[0]
        and not region.get("rotation")
        and abs(float(region.get("angle_deg") or 0.0)) <= 8.0
    ):
        _raw_toks = _strip_span_tags(best_lines[0]).split()
        _is_tick_seq = (
            len(_raw_toks) >= 4
            and all(1 <= len(tk) <= 5 for tk in _raw_toks)
            and (
                len(_raw_toks) >= 6
                or all(
                    re.fullmatch(
                        r"(?:JAN|FEV|FEB|MAR|ABR|APR|MAI|MAY|JUN|JUL|AGO|AUG|SET|SEP|OUT|OCT|NOV|DEZ|DEC|"
                        r"SEG|TER|QUA|QUI|SEX|SAB|SÁB|DOM|MON|TUE|WED|THU|FRI|SAT|SUN|[QT]\d|\d{2,4})",
                        tk,
                        flags=re.IGNORECASE,
                    )
                    for tk in _raw_toks
                )
            )
        )
        if _is_tick_seq:
            _nat_w = draw.textlength(" ".join(_raw_toks), font=best_font)
            if _nat_w < max(1.0, float(x2 - x1)) * 0.98:
                _tick_tokens = _raw_toks

    # Renderização Subpixel com Supersampling 2x + filtro LANCZOS para nitidez editorial máxima em figuras raster
    use_supersampling = bool(region.get("supersample_2x", True)) and hasattr(best_font, "path") and best_font.path
    if use_supersampling:
        ss = 2
        ss_font = ImageFont.truetype(best_font.path, best_font.size * ss)
        pad_x = max(16, int(avail_w * 0.25))
        pad_y = max(12, int(total_h * 0.35))
        px0 = max(0, int(min(x1, safe_x1, cx - avail_w / 2.0)) - pad_x)
        py0 = max(0, int(curr_y) - pad_y)
        px1 = min(base_img.width, int(max(x2, safe_x2, cx + avail_w / 2.0)) + pad_x)
        py1 = min(base_img.height, int(curr_y + total_h) + pad_y)
        pw = max(8, px1 - px0)
        ph = max(8, py1 - py0)
        ss_canvas = Image.new("RGBA", (pw * ss, ph * ss), (0, 0, 0, 0))
        ss_draw = ImageDraw.Draw(ss_canvas)

        local_y = (curr_y - py0) * ss
        if _tick_tokens:
            bbox_ln = ss_draw.textbbox((0, 0), " ".join(_tick_tokens), font=ss_font)
            tok_ws = [ss_draw.textlength(tk, font=ss_font) / float(ss) for tk in _tick_tokens]
            start_cx = float(x1) + tok_ws[0] / 2.0
            end_cx = float(x2) - tok_ws[-1] / 2.0
            span_cx = max(0.0, end_cx - start_cx)
            n_toks = len(_tick_tokens)
            for idx_tk, (tk, tw) in enumerate(zip(_tick_tokens, tok_ws)):
                tk_cx = start_cx + (span_cx * idx_tk / float(max(1, n_toks - 1)))
                tk_x_abs = tk_cx - (tw / 2.0)
                drawn_min_x = min(drawn_min_x, tk_x_abs)
                drawn_max_x = max(drawn_max_x, tk_x_abs + tw)
                ss_draw.text(((tk_x_abs - px0) * ss, local_y - bbox_ln[1]), tk, font=ss_font, fill=fg_rgb + (255,))
            downscaled = ss_canvas.resize((pw, ph), Image.Resampling.LANCZOS)
            base_img.paste(downscaled, (px0, py0), downscaled)
            return [int(round(drawn_min_x)), int(round(drawn_min_y)), int(round(drawn_max_x)), int(round(drawn_max_y))]

        _font_cat = str(region.get("font_category", "sans"))
        _base_bold = bool(region.get("bold", False))
        ss_bold_font = ImageFont.truetype(get_pillow_font_path(_font_cat, bold=True), best_font.size * ss)
        ss_reg_font = ImageFont.truetype(get_pillow_font_path(_font_cat, bold=False), best_font.size * ss)

        def _stroke_fill_for(rgb_val: Tuple[int, int, int]) -> Tuple[int, int, int]:
            dist = float(np.linalg.norm(np.array(rgb_val, dtype=np.float32) - np.array(bg_rgb, dtype=np.float32)))
            if dist >= 75.0:
                return bg_rgb
            lum = 0.299 * rgb_val[0] + 0.587 * rgb_val[1] + 0.114 * rgb_val[2]
            return (248, 248, 248) if lum < 140.0 else (24, 24, 28)

        for ln in best_lines:
            plain_ln = _strip_span_tags(ln)
            bbox_ln = ss_draw.textbbox((0, 0), plain_ln, font=ss_font)
            ln_w = bbox_ln[2] - bbox_ln[0]
            ln_h = bbox_ln[3] - bbox_ln[1]
            lx_abs = _aligned_x(ln_w / float(ss))
            local_x = (lx_abs - px0) * ss
            drawn_min_x = min(drawn_min_x, lx_abs)
            drawn_max_x = max(drawn_max_x, lx_abs + (ln_w / float(ss)))

            if "<span" in ln or "<b>" in ln or "</b>" in ln:
                curr_x = local_x
                for seg_txt, seg_rgb, seg_bold in _parse_styled_segments(
                    ln, fg_rgb, default_bold=_base_bold, bg_rgb=bg_rgb
                ):
                    seg_font = ss_bold_font if seg_bold else ss_reg_font
                    if bg_std >= 24.0:
                        ss_draw.text(
                            (curr_x, local_y - bbox_ln[1]),
                            seg_txt,
                            font=seg_font,
                            fill=seg_rgb + (255,),
                            stroke_width=ss,
                            stroke_fill=_stroke_fill_for(seg_rgb) + (255,),
                        )
                    else:
                        ss_draw.text((curr_x, local_y - bbox_ln[1]), seg_txt, font=seg_font, fill=seg_rgb + (255,))
                    curr_x += ss_draw.textlength(seg_txt, font=seg_font)
            elif bg_std >= 24.0:
                ss_draw.text(
                    (local_x, local_y - bbox_ln[1]),
                    plain_ln,
                    font=ss_font,
                    fill=fg_rgb + (255,),
                    stroke_width=ss,
                    stroke_fill=_stroke_fill_for(fg_rgb) + (255,),
                )
            else:
                ss_draw.text((local_x, local_y - bbox_ln[1]), plain_ln, font=ss_font, fill=fg_rgb + (255,))
            local_y += ln_h + max(2 * ss, int(ss_font.size * 0.18))

        downscaled = ss_canvas.resize((pw, ph), Image.Resampling.LANCZOS)
        base_img.paste(downscaled, (px0, py0), downscaled)
        return [int(round(drawn_min_x)), int(round(drawn_min_y)), int(round(drawn_max_x)), int(round(drawn_max_y))]

    for ln in best_lines:
        plain_ln = _strip_span_tags(ln)
        bbox_ln = draw.textbbox((0, 0), plain_ln, font=best_font)
        ln_w = bbox_ln[2] - bbox_ln[0]
        ln_h = bbox_ln[3] - bbox_ln[1]
        lx = _aligned_x(float(ln_w))
        drawn_min_x = min(drawn_min_x, lx)
        drawn_max_x = max(drawn_max_x, lx + float(ln_w))

        if "<span" in ln:
            curr_x = lx
            for seg_txt, seg_rgb in _parse_colored_segments(ln, fg_rgb, bg_rgb=bg_rgb):
                draw.text((curr_x, curr_y - bbox_ln[1]), seg_txt, font=best_font, fill=seg_rgb)
                curr_x += draw.textlength(seg_txt, font=best_font)
        elif bg_std >= 24.0:
            # Se o fundo tiver variação artística alta (ex: capa com textura), aplica leve traço/sombra da cor de fundo
            draw.text(
                (lx, curr_y - bbox_ln[1]),
                plain_ln,
                font=best_font,
                fill=fg_rgb,
                stroke_width=1,
                stroke_fill=bg_rgb,
            )
        else:
            draw.text((lx, curr_y - bbox_ln[1]), plain_ln, font=best_font, fill=fg_rgb)
        curr_y += ln_h + max(2, int(best_font.size * 0.18))
    return [int(round(drawn_min_x)), int(round(drawn_min_y)), int(round(drawn_max_x)), int(round(drawn_max_y))]


def _create_side_by_side_proof(orig_pil: Image.Image, trans_pil: Image.Image, out_path: Path) -> None:
    """Gera uma prancha comparativa Lado a Lado (Original EN vs. Traduzido PT-BR) para inspeção visual."""
    w, h = orig_pil.size
    header_h = 34
    gap = 16
    canvas = Image.new("RGB", (w * 2 + gap * 3, h + header_h + gap), (30, 34, 42))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(get_pillow_font_path("sans", bold=True), 14)

    draw.text((gap, 8), "ORIGINAL (EN)", font=font, fill=(220, 225, 235))
    draw.text((w + gap * 2, 8), "TRADUZIDO (PT-BR)", font=font, fill=(110, 231, 183))

    canvas.paste(orig_pil.convert("RGB"), (gap, header_h))
    canvas.paste(trans_pil.convert("RGB"), (w + gap * 2, header_h))
    canvas.save(str(out_path))


def _render_single_image_entry(
    img_entry: Dict[str, Any],
    images_dir: Path,
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Renderiza uma única entrada do manifesto de imagens; retorna `(proof_path, alerts)`."""
    collision_alerts: List[Dict[str, Any]] = []
    if img_entry.get("custom_rendered") or img_entry.get("custom_cover_rendered"):
        tfile = img_entry.get("translated_file") or ""
        tpath = (images_dir / tfile) if tfile else None
        if tpath and tpath.exists():
            pfile = img_entry.get("proof_file")
            orig_file = img_entry.get("original_file")
            if pfile and orig_file and (images_dir / orig_file).exists():
                _create_side_by_side_proof(
                    Image.open(str(images_dir / orig_file)),
                    Image.open(str(tpath)),
                    images_dir / pfile,
                )
                return (str(images_dir / pfile), collision_alerts)
            return (str(tpath), collision_alerts)
    if not img_entry.get("has_translatable_text") or img_entry.get("skip_image"):
        tfile = img_entry.get("translated_file") or ""
        if tfile and (images_dir / tfile).exists():
            (images_dir / tfile).unlink()
        return (None, collision_alerts)
    regions = [
        r for r in img_entry.get("regions", [])
        if not r.get("skip_region") and (
            r.get("erase_only") or (r.get("translated_text") and str(r.get("translated_text")).strip())
        )
    ]
    if len(regions) >= 2:
        drop_indices = set()
        for a_i in range(len(regions)):
            if a_i in drop_indices or regions[a_i].get("ignore_structural_mask"):
                continue
            ax1, ay1, ax2, ay2 = [int(v) for v in regions[a_i]["bbox"]]
            a_area = max(1, (ax2 - ax1) * (ay2 - ay1))
            a_len = len(_strip_span_tags(str(regions[a_i].get("translated_text") or regions[a_i].get("source_text") or "")))
            for b_i in range(a_i + 1, len(regions)):
                if b_i in drop_indices or regions[b_i].get("ignore_structural_mask"):
                    continue
                bx1, by1, bx2, by2 = [int(v) for v in regions[b_i]["bbox"]]
                iw = min(ax2, bx2) - max(ax1, bx1)
                ih = min(ay2, by2) - max(ay1, by1)
                if iw > 0 and ih > 0:
                    b_area = max(1, (bx2 - bx1) * (by2 - by1))
                    inter = iw * ih
                    if inter / float(min(a_area, b_area)) >= 0.45:
                        b_len = len(_strip_span_tags(str(regions[b_i].get("translated_text") or regions[b_i].get("source_text") or "")))
                        if (b_len, b_area) > (a_len, a_area):
                            drop_indices.add(a_i)
                            break
                        else:
                            drop_indices.add(b_i)
        if drop_indices:
            regions = [r for idx_r, r in enumerate(regions) if idx_r not in drop_indices]

    if not regions:
        tfile = img_entry.get("translated_file") or ""
        if tfile and (images_dir / tfile).exists():
            (images_dir / tfile).unlink()
        return (None, collision_alerts)

    orig_path = images_dir / img_entry["original_file"]
    if not orig_path.exists():
        return (None, collision_alerts)

    orig_pil = Image.open(orig_path).convert("RGB")
    orig_np = np.array(orig_pil)
    img_np = orig_np.copy()
    structural_mask, _ = compute_structural_border_mask(img_np)
    if structural_mask is not None and float(structural_mask.mean()) > 0.45:
        structural_mask = None

    skipped_regions = [
        r for r in img_entry.get("regions", [])
        if r.get("skip_region") and r.get("bbox") and len(r["bbox"]) == 4
    ]
    all_layout_regions = regions + skipped_regions

    for reg in regions:
        erase_reg = reg
        if skipped_regions and reg.get("bbox") and len(reg["bbox"]) == 4:
            ex1, ey1, ex2, ey2 = [int(v) for v in reg["bbox"]]
            clamped = False
            for sreg in skipped_regions:
                sx1, sy1, sx2, sy2 = [int(v) for v in sreg["bbox"]]
                # Se a região skip_region estiver contida (>=60%) dentro de reg, é um fragmento OCR duplicado e NÃO deve bloquear o apagamento!
                ix = max(0, min(ex2, sx2) - max(ex1, sx1))
                iy = max(0, min(ey2, sy2) - max(ey1, sy1))
                s_area = max(1, (sx2 - sx1) * (sy2 - sy1))
                if (ix * iy) / float(s_area) >= 0.60:
                    continue
                if ix > 4:
                    # Evita que o apagamento de uma região (ex.: 'Crawl', considerando pad_e=3 de _surgical_erase_region)
                    # fatie um vizinho skip_region logo abaixo ('Feed') ou acima
                    if ey1 < sy1 <= ey2 + 4:
                        new_ey2 = max(ey1 + 6, sy1 - 4)
                        if new_ey2 < ey2:
                            ey2 = new_ey2
                            clamped = True
                    elif ey1 - 4 <= sy2 < ey2:
                        new_ey1 = min(ey2 - 6, sy2 + 4)
                        if new_ey1 > ey1:
                            ey1 = new_ey1
                            clamped = True
            if clamped:
                erase_reg = dict(reg, bbox=[ex1, ey1, ex2, ey2])
        _surgical_erase_region(img_np, erase_reg, structural_mask=structural_mask)

    erased_img_np = img_np.copy()

    trans_pil = Image.fromarray(img_np)
    draw = ImageDraw.Draw(trans_pil)
    natural_sizes: Dict[int, int] = {}
    for idx_r, reg in enumerate(regions):
        fit = _compute_region_font_fit(
            draw, trans_pil.size, reg,
            structural_mask=structural_mask,
            all_regions=all_layout_regions,
            erased_img_np=erased_img_np,
        )
        if fit is not None:
            natural_sizes[idx_r] = fit[0].size

    harmonized_max: Dict[int, int] = {}
    for idx_r, reg in enumerate(regions):
        if int(reg.get("rotation", 0)) != 0 or idx_r not in natural_sizes:
            continue
        rx1, ry1, rx2, ry2 = reg["bbox"]
        rcy = (ry1 + ry2) / 2.0
        rlines = max(1, int(reg.get("line_count", 1) or 1))
        rh = max(1.0, float(ry2 - ry1) / rlines)
        r_nsz = natural_sizes[idx_r]
        row_peers = []
        col_peers = []
        for j, oreg in enumerate(regions):
            if int(oreg.get("rotation", 0)) != 0 or j not in natural_sizes:
                continue
            ox1, oy1, ox2, oy2 = oreg["bbox"]
            ocy = (oy1 + oy2) / 2.0
            olines = max(1, int(oreg.get("line_count", 1) or 1))
            oh = max(1.0, float(oy2 - oy1) / olines)
            h_ratio = min(rh, oh) / max(rh, oh)
            o_nsz = natural_sizes[j]
            sz_ratio = min(r_nsz, o_nsz) / max(1, max(r_nsz, o_nsz))
            if sz_ratio < 0.72:
                continue
            if abs(ocy - rcy) <= 28 and h_ratio >= 0.65:
                row_peers.append(j)
            if (abs(ox1 - rx1) <= 18 or abs(ox2 - rx2) <= 18) and h_ratio >= 0.68:
                col_peers.append(j)
        for grp, min_cnt in ((row_peers, 2), (col_peers, 3)):
            if len(grp) >= min_cnt:
                min_sz = min(natural_sizes[p] for p in grp)
                bold_votes = sum(1 for p in grp if regions[p].get("bold"))
                group_bold = bold_votes > (len(grp) / 2.0)
                for p in grp:
                    regions[p]["bold"] = group_bold
                    prev_cap = harmonized_max.get(p)
                    cap = min_sz + 1
                    harmonized_max[p] = cap if prev_cap is None else min(prev_cap, cap)

    # Harmoniza peso (`bold` vs regular) entre títulos pares de eixo Y (rotacionado 90° à esquerda)
    # e eixo X (horizontal na base do gráfico), eliminando falsos positivos de espessura de traço em um único eixo.
    y_axis_peers: List[Tuple[int, float]] = []
    x_axis_peers: List[Tuple[int, float]] = []
    for idx_r, reg in enumerate(regions):
        rx1, ry1, rx2, ry2 = reg["bbox"]
        rot = int(reg.get("rotation", 0) or 0)
        rlines = max(1, int(reg.get("line_count", 1) or 1))
        if rot == 0 and rlines == 1 and (rx2 - rx1) <= 65 and (ry2 - ry1) > max(1, (rx2 - rx1)) * 1.45:
            rot = 90
        if rot == 90 and rx1 <= trans_pil.width * 0.22 and (ry2 - ry1) >= 40:
            y_axis_peers.append((idx_r, max(1.0, float(rx2 - rx1) / rlines)))
        elif rot == 0 and ry1 >= trans_pil.height * 0.76 and rlines <= 2 and (rx2 - rx1) >= 40:
            x_axis_peers.append((idx_r, max(1.0, float(ry2 - ry1) / rlines)))
    if y_axis_peers and x_axis_peers:
        matched_axis_idxs: set[int] = set()
        for yi, y_th in y_axis_peers:
            for xi, x_th in x_axis_peers:
                if min(y_th, x_th) / max(y_th, x_th) >= 0.65:
                    matched_axis_idxs.add(yi)
                    matched_axis_idxs.add(xi)
        if len(matched_axis_idxs) >= 2:
            axis_bold_votes = sum(1 for p in matched_axis_idxs if regions[p].get("bold"))
            axis_bold = axis_bold_votes > (len(matched_axis_idxs) / 2.0)
            for p in matched_axis_idxs:
                regions[p]["bold"] = axis_bold

    h_img, w_img = erased_img_np.shape[:2]
    for reg in regions:
        if reg.get("ignore_structural_mask") or reg.get("erase_only"):
            continue
        rx1, ry1, rx2, ry2 = [int(v) for v in reg["bbox"]]
        rid_r = str(reg.get("region_id", "?"))
        if (ry2 - ry1) >= 48 and _has_internal_divider_line(
            orig_np, structural_mask, rx1 + 4, ry1 + 4, rx2 - 4, ry2 - 4, axis="horizontal"
        ):
            collision_alerts.append({
                "xref": img_entry.get("xref"),
                "pages": img_entry.get("pages", []),
                "type": "table_divider_collapse",
                "region": rid_r,
            })
        bg_r = np.array(_hex_to_rgb(reg.get("bg_color", "#ffffff")), dtype=np.float32)
        if float(np.mean(bg_r)) > 200.0 and float(reg.get("bg_std", 0.0)) < 24.0:
            bx1, by1 = max(0, rx1), max(0, ry1)
            bx2, by2 = min(w_img, rx2), min(h_img, ry2)
            if (bx2 - bx1) >= 24 and (by2 - by1) >= 10:
                orig_roi = orig_np[by1:by2, bx1:bx2]
                erased_roi = erased_img_np[by1:by2, bx1:bx2]
                sat_orig = np.max(orig_roi, axis=2).astype(np.int16) - np.min(orig_roi, axis=2).astype(np.int16)
                bar_fg = ((sat_orig >= 35) & (np.linalg.norm(orig_roi.astype(np.float32) - bg_r, axis=2) > 45.0)).astype(np.uint8)
                n_bc, bc_lbl, bc_st, _ = cv2.connectedComponentsWithStats(bar_fg, connectivity=8)
                for bi in range(1, n_bc):
                    _, _, bcw, bch, barea = [int(v) for v in bc_st[bi]]
                    if bcw >= 24 and bch >= 10 and barea >= 220 and (barea / float(bcw * bch)) >= 0.62:
                        bm = (bc_lbl == bi)
                        erased_frac = float((np.linalg.norm(erased_roi[bm].astype(np.float32) - bg_r, axis=1) < 25.0).mean())
                        if erased_frac > 0.45:
                            collision_alerts.append({
                                "xref": img_entry.get("xref"),
                                "pages": img_entry.get("pages", []),
                                "type": "bar_erasure",
                                "region": rid_r,
                                "erased_frac": round(erased_frac, 2),
                            })
                            break

    # Loop fechado de autocura geométrica (até 4 passes em memória sobre cópia limpa `erased_img_np`):
    # se qualquer região colidir com vizinha (`region_overlap`) ou com traço/barra (`obstacle_collision`),
    # aperta seletivamente apenas as regiões envolvidas (-2px de fonte + retração de expansão) e redesenha.
    cur_max_font: Dict[int, int] = dict(harmonized_max)
    retry_levels: Dict[int, int] = {}
    pass_collision_alerts: List[Dict[str, Any]] = []

    for _attempt in range(4):
        if _attempt > 0:
            trans_pil = Image.fromarray(erased_img_np.copy())
            draw = ImageDraw.Draw(trans_pil)

        drawn_boxes: List[Tuple[int, str, List[int], List[int], Tuple[int, int, int], float]] = []
        used_sizes: Dict[int, int] = {}
        for idx_r, reg in enumerate(regions):
            rlvl = retry_levels.get(idx_r, 0)
            reg_draw = {**reg, "_tight_fit_retry": rlvl} if rlvl > 0 else reg
            fmeta: Dict[str, Any] = {}
            dbox = _fit_and_draw_region_text(
                trans_pil, draw, reg_draw,
                structural_mask=structural_mask,
                all_regions=all_layout_regions,
                max_font_size=cur_max_font.get(idx_r),
                erased_img_np=erased_img_np,
                out_meta=fmeta,
            )
            if "font_size" in fmeta:
                used_sizes[idx_r] = int(fmeta["font_size"])
            if dbox is not None and not reg.get("ignore_structural_mask"):
                drawn_boxes.append((
                    idx_r,
                    str(reg.get("region_id", f"r{idx_r+1:02d}")),
                    dbox,
                    [int(v) for v in reg["bbox"]],
                    _hex_to_rgb(reg.get("bg_color", "#ffffff")),
                    float(reg.get("bg_std", 0.0)),
                ))

        pass_collision_alerts = []
        colliding_idxs: set[int] = set()
        for i in range(len(drawn_boxes)):
            idx_i, rid_i, di, orig_i, bg_i, bstd_i = drawn_boxes[i]
            for j in range(i + 1, len(drawn_boxes)):
                idx_j, rid_j, dj, _, _, _ = drawn_boxes[j]
                iw = min(di[2], dj[2]) - max(di[0], dj[0])
                ih = min(di[3], dj[3]) - max(di[1], dj[1])
                if iw >= 3 and ih >= 3:
                    colliding_idxs.add(idx_i)
                    colliding_idxs.add(idx_j)
                    pass_collision_alerts.append({
                        "xref": img_entry.get("xref"),
                        "pages": img_entry.get("pages", []),
                        "type": "region_overlap",
                        "regions": [rid_i, rid_j],
                        "overlap_px": [iw, ih],
                    })
            if bstd_i < 24.0:
                dx1, dy1, dx2, dy2 = max(0, di[0]), max(0, di[1]), min(w_img, di[2]), min(h_img, di[3])
                if dx2 > dx1 and dy2 > dy1:
                    roi = erased_img_np[dy1:dy2, dx1:dx2].astype(np.float32)
                    obs_mask = np.linalg.norm(roi - np.array(bg_i, dtype=np.float32), axis=2) > 32.0
                    ox1, oy1, ox2, oy2 = orig_i
                    ix1 = max(0, ox1 - dx1)
                    iy1 = max(0, oy1 - dy1)
                    ix2 = min(dx2 - dx1, ox2 - dx1)
                    iy2 = min(dy2 - dy1, oy2 - dy1)
                    if ix2 > ix1 and iy2 > iy1:
                        obs_mask[iy1:iy2, ix1:ix2] = False
                    hit_px = int(obs_mask.sum())
                    if hit_px >= 18:
                        colliding_idxs.add(idx_i)
                        pass_collision_alerts.append({
                            "xref": img_entry.get("xref"),
                            "pages": img_entry.get("pages", []),
                            "type": "obstacle_collision",
                            "region": rid_i,
                            "obstacle_px": hit_px,
                        })

        if not colliding_idxs or _attempt == 3:
            break
        can_tighten = any(
            used_sizes.get(ci, 10) > 6 or retry_levels.get(ci, 0) < 2
            for ci in colliding_idxs
        )
        if not can_tighten:
            break
        for ci in colliding_idxs:
            prev_sz = used_sizes.get(ci, cur_max_font.get(ci, natural_sizes.get(ci, 12)))
            cur_max_font[ci] = max(6, int(prev_sz) - 2)
            retry_levels[ci] = retry_levels.get(ci, 0) + 1

    collision_alerts.extend(pass_collision_alerts)

    trans_path = images_dir / img_entry["translated_file"]
    trans_pil.save(str(trans_path), format="PNG", optimize=True)

    proof_path = images_dir / img_entry["proof_file"]
    _create_side_by_side_proof(orig_pil, trans_pil, proof_path)
    return (str(proof_path), collision_alerts)


def render_translated_images(
    book_id: str,
    only_pages: Optional[List[int]] = None,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Processa todas as imagens de `work/<book_id>/images/images_manifest.json` que possuem
    regiões traduzidas (ou apenas as das páginas em `only_pages`), usando `ThreadPoolExecutor`
    com `OMP_THREAD_LIMIT=1` para acelerar livros com dezenas/centenas de figuras sem deadlock OpenMP.
    """
    images_dir = WORK_DIR / book_id / "images"
    manifest_path = images_dir / "images_manifest.json"
    if not manifest_path.exists():
        return {"rendered_count": 0, "proof_files": []}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    only_pages_set = {int(p) for p in only_pages} if only_pages else None

    target_entries: List[Dict[str, Any]] = []
    for img_entry in manifest.get("images", []):
        if only_pages_set is not None:
            img_pages = {int(p) for p in (img_entry.get("pages") or [])}
            if not (img_pages & only_pages_set):
                continue
        target_entries.append(img_entry)

    workers = max(1, int(max_workers)) if max_workers is not None else min(4, max(1, os.cpu_count() or 2))
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")

    if workers > 1 and len(target_entries) >= 4:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda entry: _render_single_image_entry(entry, images_dir), target_entries))
    else:
        results = [_render_single_image_entry(entry, images_dir) for entry in target_entries]

    proof_files: List[str] = []
    collision_alerts: List[Dict[str, Any]] = []
    for pfile, alerts in results:
        if pfile:
            proof_files.append(pfile)
        if alerts:
            collision_alerts.extend(alerts)

    return {
        "rendered_count": len(proof_files),
        "collision_alerts_count": len(collision_alerts),
        "collision_alerts": collision_alerts,
        "proof_files": proof_files,
    }
