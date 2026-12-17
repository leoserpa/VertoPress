"""Cálculo de limites geométricos, quebra de linha e ajuste de fonte para recomposição de texto em imagens."""
import re
import textwrap
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import ImageDraw, ImageFont

from .font_manager import get_pillow_font_path
from .image_inpaint import (
    _ATOMIC_SPAN_TOKEN_RE,
    _hex_to_rgb,
    _normalize_word_color_spans,
    _strip_span_tags,
)

# Normaliza símbolos Dingbat e pontuação CJK fullwidth (emitida pelo RapidOCR, como '（', '）', '，')
# ausentes nas fontes Pillow (Inter/NotoSans/LiberationSans), evitando retângulos tofu '▯'.
_PILLOW_SAFE_TRANS_TABLE = str.maketrans({
    "✕": "×", "✖": "×", "✘": "×", "✗": "×", "✔": "✓",
    "（": "(", "）": ")", "，": ",", "：": ":", "；": ";",
    "！": "!", "？": "?", "【": "[", "】": "]", "｛": "{", "｝": "}",
    "＂": '"', "＇": "'", "＝": "=", "＋": "+", "－": "-", "／": "/", "\u3000": " ",
})


def _compute_barrier_safe_bounds(
    bbox: List[int],
    img_size: Tuple[int, int],
    structural_mask: Optional[np.ndarray],
    all_regions: Optional[List[Dict[str, Any]]] = None,
    erased_img_np: Optional[np.ndarray] = None,
    bg_rgb: Optional[Tuple[int, int, int]] = None,
    explicit_align: str = "center",
    bg_std: float = 0.0,
    container_box: Optional[List[int]] = None,
) -> Tuple[int, int, str]:
    """
    Calcula os limites horizontais seguros `(safe_x1, safe_x2, eff_align)` para uma região em um diagrama:
    1. Quando `container_box` (contorno interior real da caixa fechada) está presente, limita a expansão
       ao miolo livre da caixa respeitando obstáculos residuais pós-apagamento e centralização real.
    2. Divide o espaço livre ao MEIO (`midpoint`) entre regiões vizinhas na mesma faixa vertical,
       impedindo que dois rótulos adjacentes reivindiquem o mesmo vão.
    3. Escaneia `structural_mask` E os pixels reais remanescentes em `erased_img_np` (após apagar o inglês),
       parando com folga antes de qualquer ícone, quadrado de legenda `[■]`, círculo `①`/`②`, seta ou caixa.
    4. Aplica ancoragem inteligente (`left` quando há obstáculo colado à esquerda; `right` quando colado à direita; `center` caso contrário).
    """
    w_img, h_img = img_size
    x1, y1, x2, y2 = [int(v) for v in bbox]
    box_w = max(10, x2 - x1)
    if structural_mask is None and erased_img_np is None and not container_box:
        return (max(4, x1), min(w_img - 4, x2), explicit_align)

    max_step = max(55, int(min(w_img, h_img) * 0.12))
    ry1, ry2 = max(0, y1 + 2), min(h_img, y2 - 2)
    if ry2 <= ry1:
        ry1, ry2 = max(0, y1), min(h_img, y2)

    # 1. Limites por ponto médio (midpoint) entre regiões vizinhas na mesma faixa vertical
    left_region_limit = 4
    right_region_limit = w_img - 4
    if all_regions:
        for oreg in all_regions:
            ox1, oy1, ox2, oy2 = [int(v) for v in oreg["bbox"]]
            if [ox1, oy1, ox2, oy2] == [x1, y1, x2, y2]:
                continue
            if min(y2, oy2) - max(y1, oy1) > 2:
                if ox2 <= x1:
                    mid_l = int((ox2 + x1) / 2.0) + 4
                    left_region_limit = max(left_region_limit, min(x1, mid_l))
                elif ox1 >= x2:
                    mid_r = int((x2 + ox1) / 2.0) - 4
                    right_region_limit = min(right_region_limit, max(x2, mid_r))

    use_pixel_scan = erased_img_np is not None and bg_rgb is not None and bg_std < 24.0
    bg_arr = np.array(bg_rgb, dtype=np.float32) if use_pixel_scan else None

    def _has_obstacle_col(cx: int) -> bool:
        if structural_mask is not None and np.any(structural_mask[ry1:ry2, cx]):
            return True
        if use_pixel_scan and bg_arr is not None:
            col_px = erased_img_np[ry1:ry2, cx].astype(np.float32)
            if np.any(np.linalg.norm(col_px - bg_arr, axis=1) > 26.0):
                return True
        return False

    # Recuo automático de margem interna diante de ícone/widget/barra preservado nas laterais da própria bbox
    if use_pixel_scan and bg_arr is not None and (x2 - x1) >= 80 and ry2 > ry1:
        side_band = max(12, int((x2 - x1) * 0.28))
        sub_px_l = erased_img_np[ry1:ry2, x1 : min(x2, x1 + side_band)].astype(np.float32)
        obs_cols_l = (np.linalg.norm(sub_px_l - bg_arr, axis=2) > 30.0).sum(axis=0) >= 4
        left_hits = np.where(obs_cols_l)[0]
        if left_hits.size > 0:
            last_l_abs = x1 + int(left_hits[-1])
            clean_after_hi = min(x2, last_l_abs + 46)
            if clean_after_hi > last_l_abs + 1:
                sub_after = erased_img_np[ry1:ry2, last_l_abs + 1 : clean_after_hi].astype(np.float32)
                clean_after = int(np.sum((np.linalg.norm(sub_after - bg_arr, axis=2) > 30.0).sum(axis=0) < 4))
                if clean_after >= 40 and (x2 - (last_l_abs + 6)) >= 30:
                    x1 = last_l_abs + 6
                    if explicit_align == "center" and not container_box:
                        explicit_align = "left"

        right_start_abs = max(x1 + 40, x2 - max(12, int((x2 - x1) * 0.28)))
        if right_start_abs < x2:
            sub_px_r = erased_img_np[ry1:ry2, right_start_abs:x2].astype(np.float32)
            obs_cols_r = (np.linalg.norm(sub_px_r - bg_arr, axis=2) > 30.0).sum(axis=0) >= 4
            right_hits = np.where(obs_cols_r)[0]
            if right_hits.size > 0:
                first_r_abs = right_start_abs + int(right_hits[0])
                pre_lo = max(x1, first_r_abs - 45)
                if first_r_abs > pre_lo:
                    sub_pre = erased_img_np[ry1:ry2, pre_lo:first_r_abs].astype(np.float32)
                    clean_pre = int(np.sum((np.linalg.norm(sub_pre - bg_arr, axis=2) > 30.0).sum(axis=0) < 4))
                    if clean_pre >= 40 and (first_r_abs - 6 - x1) >= 30:
                        x2 = first_r_abs - 6
        box_w = max(10, x2 - x1)

    # Modo ancorado pelo contorno real da caixa fechada (`container_box`)
    if container_box and len(container_box) == 4:
        cbx1, cby1, cbx2, cby2 = [int(v) for v in container_box]
        cb_left = max(4, left_region_limit, cbx1)
        cb_right = min(w_img - 4, right_region_limit, cbx2)
        if cb_right - cb_left >= 12:
            # Escaneia do texto até as paredes da container_box para respeitar qualquer obstáculo interno remanescente
            safe_l = cb_left
            for cx in range(max(cb_left, x1 - 1), cb_left - 1, -1):
                if _has_obstacle_col(cx):
                    safe_l = min(x1, cx + 4)
                    break
            safe_r = cb_right
            for cx in range(min(cb_right - 1, x2 + 1), cb_right):
                if _has_obstacle_col(cx):
                    safe_r = max(x2, cx - 4)
                    break
            if safe_r - safe_l >= 12:
                return (safe_l, safe_r, explicit_align or "center")

    # 2. Escaneia para a esquerda até atingir obstáculo real ou limite do ponto médio
    free_left = 0
    for step in range(1, max_step + 1):
        cx = x1 - step
        if cx < left_region_limit:
            break
        if _has_obstacle_col(cx):
            free_left = max(0, step - 6)
            break
        free_left = step

    # 3. Escaneia para a direita até atingir obstáculo real ou limite do ponto médio
    free_right = 0
    for step in range(1, max_step + 1):
        cx = x2 + step
        if cx > right_region_limit:
            break
        if _has_obstacle_col(cx):
            free_right = max(0, step - 6)
            break
        free_right = step

    # 4. Ancoragem inteligente sensível a obstáculos adjacentes
    if explicit_align == "left":
        return (x1, min(w_img - 4, x2 + free_right), "left")
    if explicit_align == "right":
        return (max(4, x1 - free_left), x2, "right")

    # Se houver obstáculo colado à esquerda (ex: círculo ① ou quadrado de legenda [■]) e espaço livre à direita -> ancora à esquerda
    if free_left <= 6 and free_right >= 12:
        return (x1, min(w_img - 4, x2 + free_right), "left")
    # Se houver obstáculo colado à direita (ex: caixa [1,394] ou barra de gráfico à direita de rótulo) e espaço livre à esquerda -> ancora à direita
    if free_right <= 6 and free_left >= 12:
        return (max(4, x1 - free_left), x2, "right")

    safe_x1 = max(4, x1 - free_left)
    safe_x2 = min(w_img - 4, x2 + free_right)
    if safe_x2 - safe_x1 < box_w:
        safe_x1, safe_x2 = max(4, x1), min(w_img - 4, x2)
    return (safe_x1, safe_x2, "center")


def _compute_barrier_safe_avail_width(
    bbox: List[int],
    img_size: Tuple[int, int],
    structural_mask: Optional[np.ndarray],
    all_regions: Optional[List[Dict[str, Any]]] = None,
) -> int:
    """Wrapper compatível que retorna a largura horizontal segura disponível para uma região."""
    sx1, sx2, _ = _compute_barrier_safe_bounds(bbox, img_size, structural_mask, all_regions)
    return max(10, sx2 - sx1)


def _wrap_text_to_pixel_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    preferred_lines: int,
) -> List[str]:
    norm_text = _normalize_word_color_spans(text)
    if "\n" in norm_text:
        # Preserva quebras explícitas (\n), mas quebra automaticamente cada parágrafo que exceder max_width!
        wrapped_all: List[str] = []
        for para in norm_text.splitlines():
            p_clean = para.strip()
            if not p_clean:
                continue
            wrapped_all.extend(_wrap_text_to_pixel_width(draw, p_clean, font, max_width, preferred_lines=1))
        return wrapped_all or [""]
    words = _ATOMIC_SPAN_TOKEN_RE.findall(norm_text) if "<span" in norm_text else norm_text.split()
    words = [w for w in words if w]
    if not words:
        return [""]
    if len(words) == 1:
        return [norm_text]

    lines: List[str] = []
    curr = words[0]
    for w in words[1:]:
        test = f"{curr} {w}"
        tb = draw.textbbox((0, 0), _strip_span_tags(test), font=font)
        if (tb[2] - tb[0]) <= max_width:
            curr = test
        else:
            lines.append(curr)
            curr = w
    lines.append(curr)

    # Se quebrou em apenas 1 linha mas o original tinha 2+ linhas e a largura ficou desproporcional
    if len(lines) == 1 and preferred_lines >= 2 and len(words) >= 3 and "<span" not in norm_text:
        avg_chars = max(8, int(len(text) / preferred_lines))
        wrapped = textwrap.wrap(text, width=avg_chars)
        if len(wrapped) <= preferred_lines + 1:
            return wrapped
    return lines


def _measure_multiline(
    draw: ImageDraw.ImageDraw,
    lines: List[str],
    font: ImageFont.FreeTypeFont,
) -> Tuple[int, int]:
    max_w = 0
    total_h = 0
    gap = max(2, int(font.size * 0.18))
    for idx, ln in enumerate(lines):
        tb = draw.textbbox((0, 0), _strip_span_tags(ln), font=font)
        max_w = max(max_w, tb[2] - tb[0])
        total_h += (tb[3] - tb[1])
        if idx < len(lines) - 1:
            total_h += gap
    return (max_w, total_h)


def _compute_region_font_fit(
    draw: ImageDraw.ImageDraw,
    img_size: Tuple[int, int],
    region: Dict[str, Any],
    structural_mask: Optional[np.ndarray] = None,
    all_regions: Optional[List[Dict[str, Any]]] = None,
    max_font_size: Optional[int] = None,
    erased_img_np: Optional[np.ndarray] = None,
) -> Optional[Tuple[ImageFont.FreeTypeFont, List[str], int, int, int, str]]:
    """
    Calcula o melhor `(font, lines, avail_w, safe_x1, safe_x2, eff_align)` para uma região.
    Suporta rotação de 90° (eixos Y verticais de gráficos) quando `region.get("rotation") == 90`.
    """
    if region.get("erase_only"):
        return None
    text = (region.get("translated_text") or region.get("source_text") or "").strip()
    if not text:
        return None
    text = text.translate(_PILLOW_SAFE_TRANS_TABLE)
    if region.get("all_caps", False):
        # Preserva tags HTML (<span style="color:#HEX">, <b>) em minúsculas ao converter o texto para maiúsculas
        text = re.sub(r"(<[^>]+>)|([^<]+)", lambda m: m.group(1) if m.group(1) else m.group(2).upper(), text)

    w_img, h_img = img_size
    x1, y1, x2, y2 = region["bbox"]
    rotation = int(region.get("rotation", 0))
    if rotation == 0 and int(region.get("line_count", 1)) == 1 and (x2 - x1) <= 65 and (y2 - y1) > max(1, (x2 - x1)) * 1.45:
        rotation = 90

    explicit_align = region.get("align", "center")
    # Listas multi-linha com marcadores (•, ✓, ×, -) em caixas de comparação devem ficar alinhadas à esquerda
    if explicit_align == "center" and "\n" in text:
        non_empty_lns = [ln.strip() for ln in text.splitlines() if ln.strip()]
        bullet_lns = sum(1 for ln in non_empty_lns if ln.startswith(("•", "-", "✓", "×", "* ")))
        if len(non_empty_lns) >= 2 and bullet_lns >= 2:
            explicit_align = "left"
    bg_rgb = _hex_to_rgb(region.get("bg_color", "#ffffff"))
    bg_std = float(region.get("bg_std", 0.0))

    container_box = region.get("container_box") if (rotation == 0 and not region.get("ignore_structural_mask")) else None
    # Rótulos horizontais >= 5 palavras ancorados à margem esquerda (< 15%) sem caixa fechada (`container_box`)
    # e com grande sobra assimétrica à direita são notas/legendas alinhadas à esquerda, não títulos centralizados.
    if explicit_align == "center" and not container_box and rotation == 0 and w_img > 0:
        left_m = float(x1) / float(w_img)
        right_m = float(w_img - x2) / float(w_img)
        if left_m < 0.15 and (right_m - left_m) > 0.10 and len(_strip_span_tags(text).split()) >= 5:
            explicit_align = "left"

    if rotation == 90:
        # Para texto vertical (lido de baixo para cima), a largura disponível para o texto é a altura da bbox!
        box_w = max(10, y2 - y1)
        box_h = max(10, x2 - x1)
        avail_w = min(h_img - 8, int(box_w * 1.15))
        safe_x1, safe_x2, eff_align = x1, x2, explicit_align
    else:
        box_w = max(10, x2 - x1)
        box_h = max(10, y2 - y1)
        if not region.get("ignore_structural_mask"):
            safe_x1, safe_x2, eff_align = _compute_barrier_safe_bounds(
                [x1, y1, x2, y2],
                img_size,
                structural_mask,
                all_regions,
                erased_img_np=erased_img_np,
                bg_rgb=bg_rgb,
                explicit_align=explicit_align,
                bg_std=bg_std,
                container_box=container_box,
            )
            avail_w = max(10, min(w_img - 8, safe_x2 - safe_x1))
        else:
            safe_x1, safe_x2, eff_align = max(0, x1), min(w_img, x2), explicit_align
            avail_w = min(w_img - 8, box_w)

    tight_retry = int(region.get("_tight_fit_retry", 0) or 0)
    if rotation != 90 and tight_retry > 0 and not region.get("ignore_structural_mask"):
        # Retrai apenas a expansão externa além da bbox original; nunca desfaz o recuo interno
        # calculado diante de ícones, barras ou bordas preservados dentro da própria bbox.
        prev_sx1, prev_sx2 = safe_x1, safe_x2
        if tight_retry == 1:
            safe_x1 = max(safe_x1, int((safe_x1 + x1) / 2.0))
            safe_x2 = min(safe_x2, int((safe_x2 + x2) / 2.0))
        else:
            safe_x1 = max(safe_x1, int(x1))
            safe_x2 = min(safe_x2, int(x2))
        if safe_x2 - safe_x1 < 10:
            safe_x1, safe_x2 = prev_sx1, prev_sx2
        avail_w = max(10, min(w_img - 8, safe_x2 - safe_x1))

    cat = region.get("font_category", "sans")
    bold = bool(region.get("bold", False))
    target_lines = max(1, len(text.splitlines()) if "\n" in text else int(region.get("line_count", 1)))
    # Fator 0.90 evita que rótulos PT-BR fiquem visualmente maiores que o inglês original em bboxes com margem folgada
    start_font_size = max(9, int((box_h / target_lines) * (0.98 if region.get("ignore_structural_mask") else 0.90)))
    if max_font_size is not None:
        min_cap = 6 if tight_retry > 0 else 8
        start_font_size = min(start_font_size, max(min_cap, max_font_size))

    has_vertical_sibling = False
    eff_box_h = box_h
    if rotation == 0 and all_regions:
        for oreg in all_regions:
            if oreg.get("skip_region") or oreg.get("erase_only"):
                continue
            ob = oreg.get("bbox")
            if not ob or len(ob) != 4 or [int(v) for v in ob] == [int(x1), int(y1), int(x2), int(y2)]:
                continue
            ox1, oy1, ox2, oy2 = [int(v) for v in ob]
            if (min(x2, ox2) - max(x1, ox1)) > 4:
                if (y1 + 12) < oy1 <= (y2 + 10):
                    has_vertical_sibling = True
                    if oy1 < y2:
                        eff_box_h = min(eff_box_h, max(14, oy1 - y1 - 4))
                elif (y1 - 10) <= oy2 <= (y1 + 4):
                    has_vertical_sibling = True

    max_fit_h = eff_box_h if has_vertical_sibling else int(eff_box_h * 1.18)
    if container_box and len(container_box) == 4 and not has_vertical_sibling and tight_retry == 0:
        max_fit_h = max(max_fit_h, int((int(container_box[3]) - int(container_box[1])) * 0.96))
    if tight_retry >= 1:
        max_fit_h = min(max_fit_h, max(10, box_h - (1 if tight_retry == 1 else 2)))

    best_font = None
    best_lines = [text]

    force_condensed = bool(region.get("condensed", False))
    if "✓" in text and cat == "sans":
        # Inter possui o glifo '✓' (U+2713), enquanto NotoSans-SemiCondensed não possui
        condensed_choices = (False,)
    else:
        condensed_choices = (True,) if force_condensed else (False, True)
    prefer_single_line = (target_lines == 1 and "\n" not in text)
    min_single_fsize = max(9, int(start_font_size * 0.55))

    for condensed in condensed_choices:
        font_path = get_pillow_font_path(category=cat, bold=bold, condensed=condensed)
        if prefer_single_line:
            for fsize in range(start_font_size, min_single_fsize - 1, -1):
                font = ImageFont.truetype(font_path, fsize)
                total_w, total_h = _measure_multiline(draw, [text], font)
                if total_w <= avail_w and total_h <= max_fit_h:
                    best_font = font
                    best_lines = [text]
                    break
            if best_font is not None:
                break
        for fsize in range(start_font_size, 5, -1):
            font = ImageFont.truetype(font_path, fsize)
            lines = _wrap_text_to_pixel_width(draw, text, font, avail_w, target_lines)
            total_w, total_h = _measure_multiline(draw, lines, font)
            if total_w <= avail_w and total_h <= max_fit_h:
                best_font = font
                best_lines = lines
                break
        if best_font is not None:
            break

    if best_font is None:
        fallback_condensed = not ("✓" in text and cat == "sans")
        font_path = get_pillow_font_path(category=cat, bold=bold, condensed=fallback_condensed)
        best_font = ImageFont.truetype(font_path, 6)
        best_lines = _wrap_text_to_pixel_width(draw, text, best_font, avail_w, target_lines)

    return (best_font, best_lines, avail_w, safe_x1, safe_x2, eff_align)
