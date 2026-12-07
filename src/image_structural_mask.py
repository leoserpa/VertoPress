"""Máscara estrutural de bordas/setas, amostragem de cores com polaridade segura e classificação de tipo de imagem."""
import re
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def _hex_to_rgb_arr(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32)


def compute_structural_border_mask(img_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separa elementos estruturais de diagramas (bordas de caixas sólidas, setas longas e pontilhados de caixas tracejadas)
    dos glifos de texto usando análise morfológica de componentes conectados.
    Retorna:
    - `structural_mask` (bool HxW): True nos pixels que pertencem a bordas de caixas ou setas (intocáveis!).
    - `ocr_clean_rgb` (uint8 HxWx3): Cópia da imagem com bordas e pontilhados removidos para OCR 100% limpo.
    """
    h, w, _ = img_rgb.shape
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Detecta fundo predominante (claro vs escuro)
    bg_median = np.median(img_rgb.reshape(-1, 3), axis=0)
    bg_lum = 0.299 * bg_median[0] + 0.587 * bg_median[1] + 0.114 * bg_median[2]

    if bg_lum < 110:
        # Imagem de fundo escuro (ex: capa artística escura): não remove componentes para não apagar letras grandes
        return (np.zeros((h, w), dtype=bool), img_rgb.copy())

    # Em diagramas técnicos de fundo claro, destaca tudo que não é fundo branco
    diffs = np.linalg.norm(img_rgb.astype(np.float32) - bg_median, axis=2)
    binary = (diffs > 28.0).astype(np.uint8) * 255

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    structural_mask = np.zeros((h, w), dtype=bool)
    dash_noise_mask = np.zeros((h, w), dtype=bool)

    # Limite de tamanho de letra vs linha estrutural de diagrama
    # Em capas (h > 1000 e poucas caixas), letras de título podem ter até 120px de altura.
    # Em diagramas internos, caixas e setas têm > 95px de largura ou > 75px de altura.
    max_char_w = max(85, int(w * 0.12))
    max_char_h = max(72, int(h * 0.11))

    h_dashes: List[Tuple[int, int, int, int, int]] = []
    v_dashes: List[Tuple[int, int, int, int, int]] = []
    # Núcleo 5x5: qualquer borda/seta fina (1-3px) desaparece na erosão e permanece em `structural_mask`,
    # enquanto o miolo de caixas preenchidas coloridas (mesmo conectadas por setas ou com halos JPEG!) fica livre!
    close_kernel = np.ones((7, 7), np.uint8)
    border_kernel = np.ones((5, 5), np.uint8)
    for lbl in range(1, num_labels):
        cx, cy, cw, ch, area = stats[lbl]
        fill_ratio = area / max(cw * ch, 1)
        # 1. Bordas de caixas retangulares, caixas preenchidas coloridas, linhas divisórias ou setas longas
        if cw > max_char_w or ch > max_char_h:
            comp_mask = (labels == lbl)
            if fill_ratio < 0.48 or cw > w * 0.14 or ch > h * 0.14:
                comp_u8 = comp_mask.astype(np.uint8)
                # Fecha micro-buracos de artefato JPEG ao redor de letras dentro de caixas pastel antes de erodir!
                comp_closed = cv2.morphologyEx(comp_u8, cv2.MORPH_CLOSE, close_kernel)
                eroded = cv2.erode(comp_closed, border_kernel, iterations=1)
                # Mantém apenas bordas, setas e traços finos; libera o miolo sólido das caixas coloridas!
                structural_mask[comp_mask & (eroded == 0)] = True
        # 2. Quadradinhos de legenda coloridos ([■]) ou círculos numerados isolados (①, ②):
        # componentes compactos quase quadrados (10..34px) com alto preenchimento e núcleo sólido.
        # Para selos circulares escuros (①/②), exige circularidade geométrica (>=0.78), solidez (>=0.90)
        # e isolamento horizontal (jamais captura letras negrito como 'a', 'e', 'n', 'd', 'o' em screenshots!).
        elif 10 <= cw <= 34 and 10 <= ch <= 34 and 0.72 <= (cw / max(ch, 1)) <= 1.38 and fill_ratio >= 0.68:
            comp_mask = (labels == lbl)
            comp_pixels = img_rgb[comp_mask]
            sat = float(np.median(np.max(comp_pixels, axis=1) - np.min(comp_pixels, axis=1))) if len(comp_pixels) else 0.0
            mean_lum = float(np.mean(comp_pixels)) if len(comp_pixels) else 255.0
            core_slice = comp_mask[cy + ch // 4 : cy + max(ch // 4 + 1, (3 * ch) // 4), cx + cw // 4 : cx + max(cw // 4 + 1, (3 * cw) // 4)]
            core_fill = float(core_slice.mean()) if core_slice.size else 0.0
            is_colored_legend_sq = sat >= 22.0 and fill_ratio >= 0.80 and core_fill >= 0.82
            is_dark_circle_badge = False
            if (
                not is_colored_legend_sq
                and cw >= 15
                and ch >= 15
                and abs(cw - ch) <= 3
                and mean_lum < 125.0
                and fill_ratio >= 0.72
            ):
                # Verifica circularidade real + solidez do contorno (exclui letras 'a', 'e', 'd', 'n', 'm')
                crop_u8 = comp_mask[cy : cy + ch, cx : cx + cw].astype(np.uint8) * 255
                cnts, _ = cv2.findContours(crop_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    c_main = max(cnts, key=cv2.contourArea)
                    c_area = float(cv2.contourArea(c_main))
                    c_peri = float(cv2.arcLength(c_main, True))
                    hull = cv2.convexHull(c_main)
                    h_area = float(cv2.contourArea(hull)) if hull is not None else 0.0
                    circularity = (4.0 * np.pi * c_area / (c_peri * c_peri)) if c_peri > 0 else 0.0
                    solidity = (c_area / h_area) if h_area > 0 else 0.0
                    if circularity >= 0.78 and solidity >= 0.90:
                        # Verifica isolamento horizontal: se houver >= 2 vizinhos de altura similar na mesma linha,
                        # trata-se de letra no meio de uma palavra (ex: 'o' em 'Model'), nunca selo circular ①/②!
                        cy_mid = cy + ch * 0.5
                        line_neighbors = 0
                        for olbl in range(1, num_labels):
                            if olbl == lbl:
                                continue
                            ox, oy, ow, oh, _ = stats[olbl]
                            if oh < ch * 0.55 or oh > ch * 1.65 or ow > ch * 2.5:
                                continue
                            oy_mid = oy + oh * 0.5
                            if abs(oy_mid - cy_mid) <= max(6.0, ch * 0.38):
                                h_dist = max(0, max(ox - (cx + cw), cx - (ox + ow)))
                                if h_dist <= max(ch * 1.8, 28):
                                    line_neighbors += 1
                                    if line_neighbors >= 2:
                                        break
                        if line_neighbors < 2:
                            is_dark_circle_badge = True
            if is_colored_legend_sq or is_dark_circle_badge:
                structural_mask[comp_mask] = True
        # 3. Candidatos estritos a segmentos de linha tracejada/pontilhada:
        #    - Traço horizontal fino (ch <= 4, cw 2..16px) ou ponto minúsculo (<= 4x4px)
        #    - Traço vertical fino (cw <= 4, ch 2..14px)
        #    Jamais captura letras minúsculas reais ('c', 'u', 'n', 't', 'e', 'm' de 6..9 x 7..10px)!
        elif area <= 48 and fill_ratio >= 0.50:
            if ch <= 4 and 2 <= cw <= 16:
                h_dashes.append((lbl, cx, cy, cw, ch))
            if cw <= 4 and 2 <= ch <= 14:
                v_dashes.append((lbl, cx, cy, cw, ch))

    # Só classifica um segmento como linha tracejada estrutural se houver >= 5 traços compatíveis
    # alinhados na mesma linha horizontal (cy ± 2) ou na mesma coluna vertical (cx ± 2)
    for lbl, cx, cy, cw, ch in h_dashes:
        same_row = sum(1 for _, ox, oy, _, _ in h_dashes if abs(oy - cy) <= 2 and abs(ox - cx) < 180)
        if same_row >= 5:
            structural_mask[labels == lbl] = True
    for lbl, cx, cy, cw, ch in v_dashes:
        same_col = sum(1 for _, ox, oy, _, _ in v_dashes if abs(ox - cx) <= 2 and abs(oy - cy) < 180)
        if same_col >= 5:
            structural_mask[labels == lbl] = True

    ocr_clean = img_rgb.copy()
    bg_uint8 = bg_median.astype(np.uint8)
    ocr_clean[structural_mask] = bg_uint8

    # Remove apenas tracejados que formam linhas horizontais/verticais alinhadas
    return (structural_mask, ocr_clean)


def _sample_region_colors(img_rgb: np.ndarray, bbox: List[int], structural_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Amostra o anel externo da caixa de texto (ignorando pixels de bordas estruturais) para descobrir a cor de fundo,
    e os pixels internos de maior contraste para descobrir a cor exata da fonte original.
    """
    h, w, _ = img_rgb.shape
    x1, y1, x2, y2 = bbox
    pad = 4
    ox1, oy1 = max(0, x1 - pad), max(0, y1 - pad)
    ox2, oy2 = min(w, x2 + pad), min(h, y2 + pad)

    crop = img_rgb[oy1:oy2, ox1:ox2]
    if crop.size == 0:
        return {"bg_color": "#ffffff", "fg_color": "#000000", "bg_std": 0.0, "bg_type": "solid"}

    mask_ring = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
    ix1, iy1 = x1 - ox1, y1 - oy1
    ix2, iy2 = ix1 + (x2 - x1), iy1 + (y2 - y1)
    if ix2 > ix1 and iy2 > iy1:
        mask_ring[iy1:iy2, ix1:ix2] = False

    if structural_mask is not None:
        struct_crop = structural_mask[oy1:oy2, ox1:ox2]
        mask_ring = mask_ring & (~struct_crop)

    ring_pixels = crop[mask_ring]
    if len(ring_pixels) == 0:
        ring_pixels = crop.reshape(-1, 3)

    bg_median = np.median(ring_pixels, axis=0)
    # Usa Desvio Absoluto Mediano (MAD) para ser imune a outliers (ex: se o anel tocar um canto de seta)
    bg_std = float(np.mean(np.median(np.abs(ring_pixels.astype(np.float32) - bg_median), axis=0))) * 1.4826

    # Proteção contra bordas pretas/externas contaminando o anel externo em células estreitas (ex: 'Precision @ 3' em #e6e6e6):
    # analisa o modo dominante do interior da bbox (65-85% dos pixels internos de uma caixa sólida são fundo puro!).
    inner_raw = img_rgb[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if inner_raw.size > 0:
        if structural_mask is not None:
            inner_sm = structural_mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            inner_valid = inner_raw[~inner_sm]
            inner_flat = inner_valid.reshape(-1, 3) if inner_valid.size >= 18 else inner_raw.reshape(-1, 3)
        else:
            inner_flat = inner_raw.reshape(-1, 3)

        # Quantiza em bins de 12 para localizar a cor de fundo sólida predominante no interior da célula
        q_bins = (inner_flat // 12).astype(np.int32)
        keys = q_bins[:, 0] * 10000 + q_bins[:, 1] * 100 + q_bins[:, 2]
        uniq_k, counts = np.unique(keys, return_counts=True)
        top_idx = int(np.argmax(counts))
        mode_mask = (keys == uniq_k[top_idx])
        mode_frac = float(counts[top_idx]) / float(max(1, len(keys)))
        mode_px = inner_flat[mode_mask].astype(np.float32)
        mode_color = np.median(mode_px, axis=0)
        mode_std = float(np.mean(np.std(mode_px, axis=0))) if len(mode_px) else 99.0

        bg_lum_ring = 0.299 * bg_median[0] + 0.587 * bg_median[1] + 0.114 * bg_median[2]
        mode_lum = 0.299 * mode_color[0] + 0.587 * mode_color[1] + 0.114 * mode_color[2]
        ring_vs_mode = float(np.linalg.norm(bg_median.astype(np.float32) - mode_color))

        # Nunca substitui um anel externo claro e uniforme (ex: fundo branco puro) por modo escuro de tinta preta,
        # nem substitui um anel externo escuro e uniforme (ex: banner verde-petróleo/azul-marinho com texto branco)
        # pela cor clara das próprias letras brancas (mesmo em recortes justos onde a tinta branca domina o interior).
        is_dark_ink_on_uniform_light = (bg_std < 12.0 and bg_lum_ring >= 160.0 and mode_lum < 110.0)
        inner_ring_dists = np.linalg.norm(inner_flat.astype(np.float32) - bg_median.astype(np.float32), axis=1)
        ring_match_frac = float((inner_ring_dists <= 30.0).mean()) if len(inner_ring_dists) else 0.0
        is_light_ink_on_uniform_dark = (
            bg_std < 12.0
            and bg_lum_ring < 125.0
            and ((mode_lum < 135.0 and ring_vs_mode < 35.0) or ring_match_frac >= 0.20)
        )
        if not is_dark_ink_on_uniform_light and not is_light_ink_on_uniform_dark and mode_frac >= 0.48 and mode_std < 14.0 and (
            bg_std >= 18.0
            or (bg_lum_ring < 130.0 and mode_lum > 165.0)
            or (ring_vs_mode > 35.0 and mode_frac >= 0.55)
        ):
            bg_median = mode_color
            bg_std = mode_std
        elif not is_light_ink_on_uniform_dark:
            p75_inner = np.percentile(inner_raw.reshape(-1, 3), 75, axis=0)
            p75_lum = 0.299 * p75_inner[0] + 0.587 * p75_inner[1] + 0.114 * p75_inner[2]
            if bg_lum_ring < 105.0 and p75_lum > 165.0:
                bg_median = p75_inner

    inner = inner_raw
    if inner.size > 0:
        if structural_mask is not None:
            inner_struct = structural_mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            valid_inner = inner[~inner_struct]
            flat_inner = valid_inner.reshape(-1, 3).astype(np.float32) if valid_inner.size > 0 else inner.reshape(-1, 3).astype(np.float32)
        else:
            flat_inner = inner.reshape(-1, 3).astype(np.float32)

        dists = np.linalg.norm(flat_inner - bg_median, axis=1)
        thresh = np.percentile(dists, 82)
        fg_candidates = flat_inner[dists >= max(thresh, 25.0)]
        if len(fg_candidates) > 0:
            fg_median = np.median(fg_candidates, axis=0)
        else:
            lum = 0.299 * bg_median[0] + 0.587 * bg_median[1] + 0.114 * bg_median[2]
            fg_median = np.array([20, 20, 20]) if lum > 128 else np.array([245, 245, 245])
        # Garante contraste legível mínimo entre fg_median e bg_median
        if float(np.linalg.norm(fg_median - bg_median)) < 55.0:
            lum = 0.299 * bg_median[0] + 0.587 * bg_median[1] + 0.114 * bg_median[2]
            fg_median = np.array([20, 20, 20]) if lum > 128 else np.array([245, 245, 245])
    else:
        fg_median = np.array([0, 0, 0])

    bg_type = "solid" if bg_std < 12.0 else ("gradient" if bg_std < 28.0 else "complex_art")
    return {
        "bg_color": _rgb_to_hex(tuple(int(round(x)) for x in bg_median)),
        "fg_color": _rgb_to_hex(tuple(int(round(x)) for x in fg_median)),
        "bg_std": round(bg_std, 2),
        "bg_type": bg_type,
    }


def _crosses_structural_barrier(
    structural_mask: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    direction: str = "both",
) -> bool:
    """Verifica se há uma parede estrutural real entre duas palavras/linhas.
    - direction='vertical': procura parede vertical (col_hits) entre palavras na mesma linha horizontal.
    - direction='horizontal': procura linha divisória horizontal (row_hits) entre linhas empilhadas verticalmente.
    """
    h, w = structural_mask.shape
    rx1, ry1 = max(0, min(x1, x2)), max(0, min(y1, y2))
    rx2, ry2 = min(w, max(x1, x2)), min(h, max(y1, y2))
    if rx2 <= rx1 or ry2 <= ry1:
        return False
    sub = structural_mask[ry1:ry2, rx1:rx2]
    if direction == "vertical":
        return bool(np.any(np.mean(sub, axis=0) > 0.45))
    if direction == "horizontal":
        return bool(np.any(np.mean(sub, axis=1) > 0.45))
    col_hits = np.mean(sub, axis=0)
    row_hits = np.mean(sub, axis=1)
    return bool(np.any(col_hits > 0.35) or np.any(row_hits > 0.45))


def _has_internal_divider_line(
    img_rgb: np.ndarray,
    structural_mask: Optional[np.ndarray],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    axis: str = "horizontal",
) -> bool:
    """
    Detecta se existe uma linha divisória de tabela (horizontal ou vertical) cruzando a faixa `[x1, y1, x2, y2]`,
    seja via `structural_mask` (>= 50% de cobertura) ou via traço escuro contínuo nos pixels reais (>= 70% escuro em fundo claro).
    Impede colapsar linhas de tabela (`Text / Document #1 / Document #2 / Document #3`) em uma única região.
    """
    h, w, _ = img_rgb.shape
    rx1, ry1 = max(0, min(x1, x2)), max(0, min(y1, y2))
    rx2, ry2 = min(w, max(x1, x2)), min(h, max(y1, y2))
    if rx2 <= rx1 or ry2 <= ry1:
        return False
    if axis == "horizontal":
        if (rx2 - rx1) < 12:
            return False
        if structural_mask is not None and bool(np.any(np.mean(structural_mask[ry1:ry2, rx1:rx2], axis=1) >= 0.50)):
            return True
        if (rx2 - rx1) >= 18:
            sub = img_rgb[ry1:ry2, rx1:rx2].astype(np.float32)
            gray = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
            if float(np.median(gray)) > 180.0 and bool(np.any(np.mean(gray < 155.0, axis=1) >= 0.70)):
                return True
        return False
    else:
        if (ry2 - ry1) < 12:
            return False
        if structural_mask is not None and bool(np.any(np.mean(structural_mask[ry1:ry2, rx1:rx2], axis=0) >= 0.50)):
            return True
        if (ry2 - ry1) >= 18:
            sub = img_rgb[ry1:ry2, rx1:rx2].astype(np.float32)
            gray = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
            if float(np.median(gray)) > 180.0 and bool(np.any(np.mean(gray < 155.0, axis=0) >= 0.70)):
                return True
        return False


def _trim_graphic_bar_from_word_bbox(
    img_rgb: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    txt: str,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Protege barras gráficas coloridas e blocos vetoriais sólidos (ex: barras azuis ao lado de 'Results 2'
    ou blocos de embedding/atenção) de serem engolidos pelo bbox de uma palavra do Tesseract.
    Retorna o bbox aparado contendo apenas o texto, ou `None` se o token era apenas ruído/dígito colado à barra.
    """
    bw, bh = x2 - x1, y2 - y1
    if bw < 26 or bh < 10:
        return (x1, y1, x2, y2)
    h_img, w_img, _ = img_rgb.shape
    ox1, oy1 = max(0, x1 - 8), max(0, y1 - 8)
    ox2, oy2 = min(w_img, x2 + 8), min(h_img, y2 + 8)
    outer = img_rgb[oy1:oy2, ox1:ox2]
    if outer.size == 0:
        return (x1, y1, x2, y2)
    ring = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
    ring[(y1 - oy1):(y2 - oy1), (x1 - ox1):(x2 - ox1)] = False
    ring_px = outer[ring] if np.any(ring) else outer.reshape(-1, 3)
    bg = np.median(ring_px, axis=0).astype(np.float32)
    if float(np.mean(bg)) <= 200.0:
        return (x1, y1, x2, y2)

    roi = img_rgb[y1:y2, x1:x2]
    non_bg = np.linalg.norm(roi.astype(np.float32) - bg, axis=2) > 38.0
    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(non_bg.astype(np.uint8), connectivity=8)
    bar_mask = np.zeros((bh, bw), dtype=bool)
    has_bar = False
    for lbl in range(1, num_lbl):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        fill_ratio = area / float(max(1, cw * ch))
        if cw >= 24 and ch >= 10 and area >= 220 and fill_ratio >= 0.80:
            comp_m = (lbls == lbl)
            core_cm = comp_m[cy + ch // 4 : cy + max(ch // 4 + 1, (3 * ch) // 4), cx + cw // 4 : cx + max(cw // 4 + 1, (3 * cw) // 4)]
            core_fill = float(core_cm.mean()) if core_cm.size else 0.0
            if core_fill < 0.85:
                continue
            core_roi = roi[cy + ch // 4 : cy + max(ch // 4 + 1, (3 * ch) // 4), cx + cw // 4 : cx + max(cw // 4 + 1, (3 * cw) // 4)]
            core_std = float(np.mean(np.std(core_roi.astype(np.float32), axis=(0, 1)))) if core_roi.size else 99.0
            comp_px = roi[comp_m]
            med_sat = float(np.median(np.max(comp_px, axis=1) - np.min(comp_px, axis=1))) if len(comp_px) else 0.0
            if med_sat >= 38.0 and core_std < 32.0:
                bar_mask |= comp_m
                has_bar = True

    if not has_bar:
        return (x1, y1, x2, y2)

    bar_width_frac = float(np.any(bar_mask, axis=0).mean())
    if len(txt) <= 2 and not re.search(r"[A-Za-z]{2,}", txt) and bar_width_frac >= 0.40:
        return None

    dil_bar = cv2.dilate(bar_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    text_mask = non_bg & (~dil_bar)
    if int(text_mask.sum()) < 12:
        return None
    ys, xs = np.where(text_mask)
    nx1, nx2 = x1 + int(xs.min()), x1 + int(xs.max()) + 1
    ny1, ny2 = y1 + int(ys.min()), y1 + int(ys.max()) + 1
    if (nx2 - nx1) < 6 or (ny2 - ny1) < 7:
        return None
    if len(txt) >= 4 and (nx2 - nx1) < int(len(txt) * 3.2):
        return None
    return (nx1, ny1, nx2, ny2)


def classify_diagram_image_kind(
    img_rgb: np.ndarray,
    regions: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Classifica uma imagem rasterizada em `'ui_screenshot'`, `'chart_plot'` ou `'architecture_diagram'`
    com heurísticas geométricas leves (OpenCV/NumPy, <5ms) para calibrar o nível de fusão de caixas OCR.
    """
    h, w = img_rgb.shape[:2]
    if h < 80 or w < 120:
        return "architecture_diagram"

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    white_frac = float((gray >= 242).mean())
    light_gray_frac = float(((gray >= 225) & (gray < 242)).mean())

    # Detecta eixos longos perpendiculares típicos de gráficos/plots (eixo X horizontal + eixo Y vertical)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=80, minLineLength=int(min(w, h) * 0.45), maxLineGap=8)
    has_long_h = False
    has_long_v = False
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            if abs(y2 - y1) <= 3 and abs(x2 - x1) >= int(w * 0.50):
                has_long_h = True
            elif abs(x2 - x1) <= 3 and abs(y2 - y1) >= int(h * 0.45):
                has_long_v = True

    reg_list = regions or []
    has_rotated_axis = any(int(r.get("rotation", 0)) in (90, 270) for r in reg_list)
    if has_long_h and has_long_v and len(reg_list) <= 25 and white_frac >= 0.55:
        return "chart_plot"

    # Capturas de UI web têm canvas largo (>=680px), fundo muito claro (>=72% branco/cinza-claro)
    # e alta densidade de rótulos horizontais curtos; avalia UI antes de rotação isolada.
    short_h_regions = sum(
        1 for r in reg_list
        if int(r.get("rotation", 0)) == 0
        and len(str(r.get("source_text", "")).strip()) >= 2
        and (int(r["bbox"][3]) - int(r["bbox"][1])) <= max(36, int(h * 0.06))
    )
    if w >= 680 and (white_frac + light_gray_frac) >= 0.72 and short_h_regions >= 12:
        return "ui_screenshot"
    if has_rotated_axis and (has_long_h or has_long_v or len(reg_list) <= 15):
        return "chart_plot"
    return "architecture_diagram"


