"""Inpainting cirúrgico, reconstrução bilinear de degradês, cura de tinta fantasma e utilitários de cor/contraste de regiões."""
import re
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


_INLINE_COLOR_SPAN_RE = re.compile(
    r'<span\s+style=["\'][^"\']*color\s*:\s*(#[0-9A-Fa-f]{6})[^"\']*["\']\s*>(.*?)</span>',
    re.DOTALL,
)
_ATOMIC_SPAN_TOKEN_RE = re.compile(
    r'<span\s+style=["\'][^"\']*["\']>[^<]*?</span>|\S+'
)


def _strip_span_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


def _rel_luminance(rgb: Tuple[int, int, int]) -> float:
    def _chan(v: int) -> float:
        x = v / 255.0
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def _contrast_ratio(c1: Tuple[int, int, int], c2: Tuple[int, int, int]) -> float:
    l1, l2 = _rel_luminance(c1), _rel_luminance(c2)
    if l1 < l2:
        l1, l2 = l2, l1
    return (l1 + 0.05) / (l2 + 0.05)


def _ensure_contrasting_rgb(
    fg_rgb: Tuple[int, int, int],
    bg_rgb: Tuple[int, int, int],
    min_ratio: float = 3.0,
) -> Tuple[int, int, int]:
    """Garante contraste legível entre texto e fundo em diagramas raster, preservando cores cromáticas de destaque."""
    ratio = _contrast_ratio(fg_rgb, bg_rgb)
    if ratio >= min_ratio:
        return fg_rgb
    # Preserva cores cromáticas intencionais de títulos/legendas (ex.: turquesa #22bdbe, azul #3898d8, verde #44a548)
    sat = max(fg_rgb) - min(fg_rgb)
    if sat >= 35:
        if ratio >= 1.85:
            return fg_rgb
        # Escurece/clareia mantendo o mesmo matiz até atingir contraste mínimo legível
        bg_light = _rel_luminance(bg_rgb) > 0.35
        r, g, b = fg_rgb
        for step in range(1, 9):
            factor = 1.0 - step * 0.10
            cand = (
                (int(r * factor), int(g * factor), int(b * factor))
                if bg_light
                else (
                    min(255, int(r + (255 - r) * step * 0.10)),
                    min(255, int(g + (255 - g) * step * 0.10)),
                    min(255, int(b + (255 - b) * step * 0.10)),
                )
            )
            if _contrast_ratio(cand, bg_rgb) >= 2.2:
                return cand
    return (20, 20, 20) if _rel_luminance(bg_rgb) > 0.35 else (245, 245, 245)


def _normalize_word_color_spans(text: str) -> str:
    """Converte `<span style="color:#HEX">w1 w2</span>` em spans atômicos por palavra preservando quebras de linha.
    Remove eventuais aninhamentos acidentais `<span...><span...>x</span></span>` mantendo a cor mais interna."""
    if "<span" not in text:
        return text
    # Achata eventuais <span> aninhados antes de tokenizar
    flat = re.sub(
        r'<span\s+style=["\'][^"\']*["\']\s*>\s*(<span\s+style=["\'][^"\']*["\']\s*>[^<]*?</span>)\s*</span>',
        r"\1",
        text,
    )

    def _repl(m: re.Match) -> str:
        col = m.group(1)
        inner = _strip_span_tags(m.group(2))
        tokens = re.split(r"(\s+)", inner)
        out: List[str] = []
        for tok in tokens:
            if not tok:
                continue
            if tok.isspace():
                out.append(tok)
            else:
                out.append(f'<span style="color:{col}">{tok}</span>')
        return "".join(out)

    return _INLINE_COLOR_SPAN_RE.sub(_repl, flat)


def _parse_colored_segments(
    line_str: str,
    default_rgb: Tuple[int, int, int],
    bg_rgb: Optional[Tuple[int, int, int]] = None,
) -> List[Tuple[str, Tuple[int, int, int]]]:
    """Divide uma linha com tags `<span style="color:#HEX">...</span>` opcionais em segmentos `(texto, rgb)`."""
    return [(t, c) for t, c, _ in _parse_styled_segments(line_str, default_rgb, default_bold=False, bg_rgb=bg_rgb)]


_STYLE_TOKEN_RE = re.compile(
    r'(<span\s+style="color:\s*(#[0-9a-fA-F]{6})"\s*>|</span>|<b>|</b>)',
    flags=re.IGNORECASE,
)


def _parse_styled_segments(
    line_str: str,
    default_rgb: Tuple[int, int, int],
    default_bold: bool = False,
    bg_rgb: Optional[Tuple[int, int, int]] = None,
) -> List[Tuple[str, Tuple[int, int, int], bool]]:
    """
    Divide uma linha com tags `<span style="color:#HEX">...</span>` e/ou `<b>...</b>`
    (inclusive aninhadas) em segmentos `(texto, rgb, is_bold)`.
    """
    eff_default = _ensure_contrasting_rgb(default_rgb, bg_rgb) if bg_rgb is not None else default_rgb
    if "<span" not in line_str and "<b>" not in line_str and "</b>" not in line_str:
        return [(_strip_span_tags(line_str), eff_default, default_bold)]

    segments: List[Tuple[str, Tuple[int, int, int], bool]] = []
    color_stack: List[Tuple[int, int, int]] = [eff_default]
    bold_depth = 1 if default_bold else 0
    last_idx = 0
    for m in _STYLE_TOKEN_RE.finditer(line_str):
        if m.start() > last_idx:
            chunk = _strip_span_tags(line_str[last_idx : m.start()])
            if chunk:
                segments.append((chunk, color_stack[-1], bold_depth > 0))
        tok = m.group(1).lower()
        if tok.startswith("<span"):
            seg_rgb = _hex_to_rgb(m.group(2))
            if bg_rgb is not None:
                seg_rgb = _ensure_contrasting_rgb(seg_rgb, bg_rgb)
            color_stack.append(seg_rgb)
        elif tok == "</span>":
            if len(color_stack) > 1:
                color_stack.pop()
        elif tok == "<b>":
            bold_depth += 1
        elif tok == "</b>":
            bold_depth = max(0, bold_depth - 1)
        last_idx = m.end()
    if last_idx < len(line_str):
        tail = _strip_span_tags(line_str[last_idx:])
        if tail:
            segments.append((tail, color_stack[-1], bold_depth > 0))
    return segments or [(_strip_span_tags(line_str), eff_default, default_bold)]


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0, 0, 0)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _try_bilinear_gradient_inpaint(
    img_rgb: np.ndarray,
    rx1: int,
    ry1: int,
    rx2: int,
    ry2: int,
    mask_u8: np.ndarray,
) -> bool:
    """
    Reconstrutor de fundo em degradê contínuo via superfície bilinear Coons-patch (100% NumPy, < 2 ms).
    Se as 4 bordas externas do `bbox` variarem suavemente (gradiente linear/bilinear, sem textura ruidosa),
    reconstrói os pixels mascarados sem os borrões típicos de `cv2.inpaint`.
    Retorna `True` se aplicou o preenchimento bilinear, ou `False` para delegar ao `cv2.inpaint(INPAINT_NS)`.
    """
    h, w, _ = img_rgb.shape
    rh, rw = ry2 - ry1, rx2 - rx1
    # Exige amostras externas genuínas nas 4 bordas (nunca usa pixels internos da borda da imagem como fundo)
    if rh < 6 or rw < 6 or ry1 < 2 or ry2 > h - 2 or rx1 < 2 or rx2 > w - 2 or not np.any(mask_u8):
        return False

    ty = ry1 - 2
    by = ry2 + 1
    lx = rx1 - 2
    rx = rx2 + 1

    top = img_rgb[ty, rx1:rx2].astype(np.float32)
    bot = img_rgb[by, rx1:rx2].astype(np.float32)
    left = img_rgb[ry1:ry2, lx].astype(np.float32)
    right = img_rgb[ry1:ry2, rx].astype(np.float32)

    # Verifica suavidade do gradiente nas 4 bordas (baixa variação pixel-a-pixel)
    steps: List[np.ndarray] = []
    for strip in (top, bot, left, right):
        if len(strip) >= 4:
            steps.append(np.linalg.norm(np.diff(strip, axis=0), axis=1))
    if not steps:
        return False
    all_steps = np.concatenate(steps)
    if float(np.percentile(all_steps, 90)) > 9.5 or float(np.median(all_steps)) > 4.5:
        return False

    # Suavização leve nas bordas para eliminar eventuais 1-2px de ruído
    def _smooth_1d(arr: np.ndarray) -> np.ndarray:
        if len(arr) < 5:
            return arr
        out = arr.copy()
        for c in range(3):
            out[:, c] = np.convolve(np.pad(arr[:, c], (2, 2), mode="edge"), np.ones(5, dtype=np.float32) / 5.0, mode="valid")
        return out

    top_s = _smooth_1d(top)
    bot_s = _smooth_1d(bot)
    left_s = _smooth_1d(left)
    right_s = _smooth_1d(right)

    u = np.linspace(0.0, 1.0, rw, dtype=np.float32)[None, :, None]
    v = np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None, None]

    c00 = 0.5 * (top_s[0] + left_s[0])
    c10 = 0.5 * (top_s[-1] + right_s[0])
    c01 = 0.5 * (bot_s[0] + left_s[-1])
    c11 = 0.5 * (bot_s[-1] + right_s[-1])

    bilinear_corners = (
        (1.0 - u) * (1.0 - v) * c00
        + u * (1.0 - v) * c10
        + (1.0 - u) * v * c01
        + u * v * c11
    )
    coons = (
        (1.0 - v) * top_s[None, :, :]
        + v * bot_s[None, :, :]
        + (1.0 - u) * left_s[:, None, :]
        + u * right_s[:, None, :]
        - bilinear_corners
    )
    surface = np.clip(np.rint(coons), 0, 255).astype(np.uint8)
    roi = img_rgb[ry1:ry2, rx1:rx2]
    m_bool = mask_u8 > 0
    roi[m_bool] = surface[m_bool]
    return True


def _heal_floating_ghost_ink(roi: np.ndarray, bg_rgb: np.ndarray) -> int:
    """
    Inspeciona o miolo da ROI logo após `_surgical_erase_region` (antes de desenhar o texto em PT-BR).
    Se restarem componentes escuros/contrastantes de baixa saturação (letras originais em inglês que escaparam
    da máscara de apagamento) totalmente desconectados das bordas externas da ROI, preenche-os com `bg_rgb`.
    Retorna a quantidade de pixels limpos.
    """
    h_r, w_r = roi.shape[:2]
    if h_r < 6 or w_r < 6:
        return 0
    roi_f = roi.astype(np.float32)
    bg_f = bg_rgb.astype(np.float32)
    diffs = np.linalg.norm(roi_f - bg_f, axis=2)
    sat = np.max(roi, axis=2).astype(np.int16) - np.min(roi, axis=2).astype(np.int16)
    # Apenas pixels com forte contraste contra o fundo e baixa saturação (tinta de texto, jamais ícones/botões coloridos)
    residual = ((diffs > 55.0) & (sat < 32)).astype(np.uint8)
    if int(residual.sum()) < 8:
        return 0

    n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(residual, connectivity=8)
    heal_mask = np.zeros((h_r, w_r), dtype=bool)
    for ci in range(1, n_cc):
        cx, cy, cw, ch, area = [int(v) for v in cc_stats[ci]]
        touches_edge = (cx <= 1) or (cy <= 1) or (cx + cw >= w_r - 1) or (cy + ch >= h_r - 1)
        if not touches_edge and area >= 4:
            heal_mask |= (cc_lbls == ci)

    healed_px = int(heal_mask.sum())
    if healed_px > 0:
        kernel = np.ones((3, 3), np.uint8)
        heal_dil = cv2.dilate(heal_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
        # Não invade a faixa de 1px da borda externa da ROI
        heal_dil[0, :] = False
        heal_dil[-1, :] = False
        heal_dil[:, 0] = False
        heal_dil[:, -1] = False
        roi[heal_dil] = bg_rgb.astype(np.uint8)
    return healed_px


def _compute_outside_white_bg_mask(roi: np.ndarray, bg_rgb: np.ndarray) -> Optional[np.ndarray]:
    """
    Para regiões cujo fundo dominante (`bg_rgb`) é colorido/não-branco (ex.: círculos, badges e pills sobre página branca),
    identifica apenas o fundo branco externo conectado às bordas da ROI — nunca letras brancas internas.
    Retorna máscara booleana dilatada em 2px para proteger a borda externa da forma colorida contra erosão/mordidas.
    """
    if float(np.linalg.norm(bg_rgb - 255.0)) <= 25.0 or float(bg_rgb.min()) >= 225.0:
        return None
    near_white = (roi[:, :, 0] >= 232) & (roi[:, :, 1] >= 232) & (roi[:, :, 2] >= 232)
    if not np.any(near_white):
        return None
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(near_white.astype(np.uint8), connectivity=8)
    rh, rw = near_white.shape
    outside = np.zeros_like(near_white, dtype=np.uint8)
    for idx in range(1, n_cc):
        cx, cy, cw, ch, _ = [int(v) for v in stats[idx]]
        if cx == 0 or cy == 0 or (cx + cw) >= rw or (cy + ch) >= rh:
            outside[labels == idx] = 1
    if not np.any(outside):
        return None
    return cv2.dilate(outside, np.ones((5, 5), np.uint8), iterations=1).astype(bool)


def _surgical_erase_region(
    img_rgb: np.ndarray,
    region: Dict[str, Any],
    structural_mask: Optional[np.ndarray] = None,
) -> None:
    """
    Remove apenas o texto original em inglês dentro de region['bbox'],
    preservando 100% das bordas de caixas, linhas tracejadas, setas e arte ao redor.
    Modifica img_rgb in-place.
    """
    if region.get("draw_only"):
        return
    h, w, _ = img_rgb.shape
    x1, y1, x2, y2 = region["bbox"]
    pad_e = 3 if (structural_mask is not None and not region.get("ignore_structural_mask") and float(region.get("bg_std", 0.0)) < 18.0) else 2
    rx1, ry1 = max(0, x1 - pad_e), max(0, y1 - pad_e)
    rx2, ry2 = min(w, x2 + pad_e), min(h, y2 + pad_e)
    if rx2 <= rx1 or ry2 <= ry1:
        return

    roi = img_rgb[ry1:ry2, rx1:rx2]
    bg_rgb = np.array(_hex_to_rgb(region.get("bg_color", "#ffffff")), dtype=np.float32)
    bg_std = float(region.get("bg_std", 0.0))

    if region.get("erase_fg_color"):
        fg_rgb = np.array(_hex_to_rgb(region["erase_fg_color"]), dtype=np.float32)
        tol = float(region.get("erase_fg_tolerance", 90.0))
        char_mask = np.linalg.norm(roi.astype(np.float32) - fg_rgb, axis=2) <= tol
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(char_mask.astype(np.uint8), kernel, iterations=2).astype(bool)
        if structural_mask is not None and not region.get("ignore_structural_mask"):
            sm_roi = structural_mask[ry1:ry2, rx1:rx2]
            if float(sm_roi.mean()) <= 0.55:
                dilated = dilated & (~sm_roi)
        if region.get("bg_type") == "complex_art":
            pad = 8
            px1, py1 = max(0, rx1 - pad), max(0, ry1 - pad)
            px2, py2 = min(w, rx2 + pad), min(h, ry2 + pad)
            patch = img_rgb[py1:py2, px1:px2].copy()
            mask = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
            mask[(ry1 - py1):(ry2 - py1), (rx1 - px1):(rx2 - px1)] = (dilated.astype(np.uint8) * 255)
            lama_out = None
            if (px2 - px1) * (py2 - py1) >= 1200:
                from .image_inpaint_lama import inpaint_patch_lama_onnx
                lama_out = inpaint_patch_lama_onnx(patch, mask)
            if lama_out is not None:
                img_rgb[py1:py2, px1:px2] = lama_out
            else:
                patch_bgr = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
                inpainted_bgr = cv2.inpaint(patch_bgr, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
                img_rgb[py1:py2, px1:px2] = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
        else:
            roi[dilated] = bg_rgb.astype(np.uint8)
        return

    diffs = np.linalg.norm(roi.astype(np.float32) - bg_rgb, axis=2)

    # Para textos inclinados/diagonais em gráficos, restringe o apagamento ao polígono exato do texto
    # (quad dilatado em 2px) para jamais apagar curvas, setas ou barras adjacentes ao retângulo axis-aligned.
    quad_mask: Optional[np.ndarray] = None
    reg_quad = region.get("quad")
    if reg_quad and len(reg_quad) == 4 and abs(float(region.get("angle_deg", 0.0))) > 8.0:
        qm = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
        pts = np.array([[int(p[0]) - rx1, int(p[1]) - ry1] for p in reg_quad], dtype=np.int32)
        cv2.fillConvexPoly(qm, pts, 255)
        qm = cv2.dilate(qm, np.ones((5, 5), np.uint8), iterations=1)
        quad_mask = qm > 0

    if bg_std < 26.0 or region.get("bg_type") == "solid":
        char_mask = diffs > 10.0
        outside_white = _compute_outside_white_bg_mask(roi, bg_rgb)
        if outside_white is not None:
            char_mask = char_mask & (~outside_white)
        if quad_mask is not None:
            char_mask = char_mask & quad_mask
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(char_mask.astype(np.uint8), kernel, iterations=2).astype(bool)
        if outside_white is not None:
            dilated = dilated & (~outside_white)
        if structural_mask is not None and not region.get("ignore_structural_mask"):
            sm_roi = structural_mask[ry1:ry2, rx1:rx2]
            # Bordas finas de caixas/setas ocupam fração pequena da ROI; se >55%, é bloco sólido colorido (não borda)
            if float(sm_roi.mean()) <= 0.55 and np.any(sm_roi):
                # Só protege componentes estruturais que tocam alguma borda externa da ROI (linhas/setas/bordas reais)
                # ou quadrados coloridos saturados de legenda ([■]). Jamais protege blobs escuros flutuando no interior
                # da caixa de texto (que seriam letras grossas remanescentes)!
                n_sm, sm_lbls, sm_stats, _ = cv2.connectedComponentsWithStats(sm_roi.astype(np.uint8), connectivity=8)
                sh_roi, sw_roi = sm_roi.shape
                safe_protect = np.zeros_like(sm_roi, dtype=bool)
                fg_vec = np.array(_hex_to_rgb(region.get("fg_color", "#000000")), dtype=np.float32)
                for si in range(1, n_sm):
                    scx, scy, scw, sch, _ = [int(v) for v in sm_stats[si]]
                    touches_edge = (scx <= 1) or (scy <= 1) or (scx + scw >= sw_roi - 1) or (scy + sch >= sh_roi - 1)
                    cm = (sm_lbls == si)
                    if touches_edge:
                        safe_protect |= cm
                    else:
                        cpx = roi[cm]
                        if len(cpx):
                            med_sat = float(np.median(np.max(cpx, axis=1) - np.min(cpx, axis=1)))
                            med_rgb = np.median(cpx.astype(np.float32), axis=0)
                            # Só protege quadrados/ícones coloridos de legenda cuja cor difere da cor do próprio texto
                            # (evita proteger hastes grossas de letras coloridas como 'I'/'l' em fontes roxas/azuis!)
                            if med_sat >= 32.0 and float(np.linalg.norm(med_rgb - fg_vec)) > 55.0:
                                safe_protect |= cm
                dilated = dilated & (~safe_protect)
        # Escudo rígido contra apagamento de barras gráficas coloridas sólidas em fundos claros
        # Exige preenchimento retangular sólido (fill >= 0.80, core_fill >= 0.85), cor saturada (>= 38)
        # e interior uniforme (std < 32), garantindo que NUNCA proteja letras coloridas/negrito encostadas ('ocu', 'me', 'em', '#68')!
        if not region.get("ignore_structural_mask") and float(np.mean(bg_rgb)) > 200.0:
            solid_fg = (diffs > 35.0).astype(np.uint8)
            n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(solid_fg, connectivity=8)
            protected_bars = np.zeros_like(dilated, dtype=bool)
            for c_i in range(1, n_cc):
                cx, cy, cw, ch, area = [int(v) for v in cc_stats[c_i]]
                fill_r = area / float(max(1, cw * ch))
                is_solid_bar = (cw >= 24 and ch >= 10 and area >= 220 and fill_r >= 0.80)
                aspect_c = cw / float(max(1, ch))
                is_legend_dot = (
                    12 <= cw <= 42
                    and 12 <= ch <= 42
                    and 0.72 <= aspect_c <= 1.38
                    and area >= 100
                    and fill_r >= 0.62
                )
                if is_solid_bar or is_legend_dot:
                    cm = (cc_lbls == c_i)
                    core_cm = cm[cy + ch // 4 : cy + max(ch // 4 + 1, (3 * ch) // 4), cx + cw // 4 : cx + max(cw // 4 + 1, (3 * cw) // 4)]
                    core_fill = float(core_cm.mean()) if core_cm.size else 0.0
                    if core_fill < 0.85:
                        continue
                    core_roi = roi[cy + ch // 4 : cy + max(ch // 4 + 1, (3 * ch) // 4), cx + cw // 4 : cx + max(cw // 4 + 1, (3 * cw) // 4)]
                    core_std = float(np.mean(np.std(core_roi.astype(np.float32), axis=(0, 1)))) if core_roi.size else 99.0
                    cpx = roi[cm]
                    med_sat = float(np.median(np.max(cpx, axis=1) - np.min(cpx, axis=1))) if len(cpx) else 0.0
                    med_rgb = np.median(cpx.astype(np.float32), axis=0) if len(cpx) else bg_rgb
                    fg_vec_bar = np.array(_hex_to_rgb(region.get("fg_color", "#000000")), dtype=np.float32)
                    is_wide_horiz_bar = (cw >= 45 and cw > ch * 1.5)
                    if med_sat >= 38.0 and core_std < 35.0 and (is_wide_horiz_bar or float(np.linalg.norm(med_rgb - fg_vec_bar)) > 55.0):
                        protected_bars |= cm
            if np.any(protected_bars):
                prot_dil = cv2.dilate(protected_bars.astype(np.uint8), kernel, iterations=2).astype(bool)
                dilated = dilated & (~prot_dil)
        roi[dilated] = bg_rgb.astype(np.uint8)
        # Guarda pós-apagamento contra "letras fantasma": limpa qualquer componente escuro flutuante
        # (baixa saturação, sem contato com a borda externa da ROI) que ainda tenha sobrevivido no miolo de `bbox`.
        _heal_floating_ghost_ink(roi, bg_rgb)
    else:
        pad = 8
        px1, py1 = max(0, rx1 - pad), max(0, ry1 - pad)
        px2, py2 = min(w, rx2 + pad), min(h, ry2 + pad)
        patch = img_rgb[py1:py2, px1:px2].copy()

        mask = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        raw_inner = diffs > max(20.0, bg_std * 0.85)
        fg_hex = region.get("fg_color")
        if fg_hex:
            fg_vec_c = np.array(_hex_to_rgb(fg_hex), dtype=np.float32)
            if float(np.linalg.norm(fg_vec_c - bg_rgb)) >= 65.0:
                fg_near = np.linalg.norm(roi.astype(np.float32) - fg_vec_c, axis=2) <= 115.0
                if int(np.count_nonzero(raw_inner & fg_near)) >= 12:
                    raw_inner = raw_inner & fg_near
        outside_white_c = _compute_outside_white_bg_mask(roi, bg_rgb)
        if outside_white_c is not None:
            raw_inner = raw_inner & (~outside_white_c)
        if quad_mask is not None:
            raw_inner = raw_inner & quad_mask
        inner_mask = raw_inner.astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        inner_mask = cv2.dilate(inner_mask, kernel, iterations=2)
        if outside_white_c is not None:
            inner_mask[outside_white_c] = 0
        if structural_mask is not None:
            inner_mask[structural_mask[ry1:ry2, rx1:rx2]] = 0

        # Tenta reconstrução exata por superfície bilinear (Coons-patch) em fundos com degradê suave antes de recorrer ao INPAINT_NS
        if _try_bilinear_gradient_inpaint(img_rgb, rx1, ry1, rx2, ry2, inner_mask):
            return

        mask[(ry1 - py1):(ry2 - py1), (rx1 - px1):(rx2 - px1)] = inner_mask

        lama_out = None
        if region.get("bg_type") == "complex_art" and (px2 - px1) * (py2 - py1) >= 1200:
            from .image_inpaint_lama import inpaint_patch_lama_onnx
            lama_out = inpaint_patch_lama_onnx(patch, mask)
        if lama_out is not None:
            img_rgb[py1:py2, px1:px2] = lama_out
        else:
            patch_bgr = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
            inpainted_bgr = cv2.inpaint(patch_bgr, mask, inpaintRadius=4, flags=cv2.INPAINT_NS)
            img_rgb[py1:py2, px1:px2] = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

