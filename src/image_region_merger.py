"""Agrupamento geométrico de regiões OCR em caixas fechadas, ancoragem de container_box e recorte híbrido."""
import re
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import pymupdf

from .config import PDF_EXTRACT_TEXT_FLAGS
from .image_structural_mask import (
    _has_internal_divider_line,
    _hex_to_rgb_arr,
    _rgb_to_hex,
    _sample_region_colors,
    compute_structural_border_mask,
)


def _find_leaf_closed_boxes(
    img_rgb: np.ndarray,
    structural_mask: Optional[np.ndarray],
) -> List[Tuple[int, int, int, int]]:
    """Extrai os retângulos-folha fechados de `structural_mask` (excluindo contornos externos que contêm subcaixas)."""
    if structural_mask is None:
        return []
    h_img, w_img, _ = img_rgb.shape
    mask_u8 = (structural_mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    closed_boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        # bh >= 18 detecta células individuais de tabela (22-28px) para que o contorno externo da tabela não vire leaf_box!
        if bw < 65 or bh < 18 or bw > int(w_img * 0.88) or bh > int(h_img * 0.72):
            continue
        c_area = cv2.contourArea(cnt)
        rect_area = float(bw * bh)
        if rect_area > 0 and (c_area / rect_area) >= 0.72:
            closed_boxes.append((bx, by, bx + bw, by + bh))

    leaf_boxes: List[Tuple[int, int, int, int]] = []
    for b1 in closed_boxes:
        has_smaller_inside = False
        for b2 in closed_boxes:
            if b1 == b2:
                continue
            if b2[0] >= b1[0] - 4 and b2[1] >= b1[1] - 4 and b2[2] <= b1[2] + 4 and b2[3] <= b1[3] + 4:
                if (b2[2] - b2[0]) * (b2[3] - b2[1]) < (b1[2] - b1[0]) * (b1[3] - b1[1]) * 0.85:
                    has_smaller_inside = True
                    break
        if not has_smaller_inside:
            if not any(abs(b1[0] - lb[0]) < 12 and abs(b1[1] - lb[1]) < 12 and abs(b1[2] - lb[2]) < 12 for lb in leaf_boxes):
                leaf_boxes.append(b1)
    return leaf_boxes


def attach_container_boxes_to_regions(
    img_rgb: np.ndarray,
    regions: List[Dict[str, Any]],
    structural_mask: Optional[np.ndarray] = None,
) -> int:
    """
    Ancoragem por Contorno Real da Caixa Fechada (`container_box`):
    Para cada região horizontal que ocupa sozinha uma célula-folha fechada de `structural_mask`
    (sem divisórias internas), calcula o retângulo interior livre `[ux1, uy1, ux2, uy2]`
    descontando bordas e eventuais ícones internos (como lupa à esquerda de 'Query'),
    permitindo centralização exata horizontal e vertical durante a renderização PT-BR.
    """
    h_img, w_img, _ = img_rgb.shape
    if structural_mask is None:
        structural_mask, _ = compute_structural_border_mask(img_rgb)
    leaf_boxes = _find_leaf_closed_boxes(img_rgb, structural_mask)
    if not leaf_boxes:
        return 0

    attached = 0
    for bx1, by1, bx2, by2 in sorted(leaf_boxes, key=lambda b: (b[1], b[0])):
        inside_idxs: List[int] = []
        for idx, reg in enumerate(regions):
            if int(reg.get("rotation", 0)) != 0:
                continue
            rx1, ry1, rx2, ry2 = reg["bbox"]
            rcx, rcy = (rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0
            if (bx1 + 3) <= rcx <= (bx2 - 3) and (by1 + 3) <= rcy <= (by2 - 3):
                inside_idxs.append(idx)

        # Só ancora `container_box` quando a região é a única ocupante da célula-folha
        if len(inside_idxs) != 1:
            continue
        if (
            _has_internal_divider_line(img_rgb, structural_mask, bx1 + 6, by1 + 5, bx2 - 6, by2 - 5, axis="horizontal")
            or _has_internal_divider_line(img_rgb, structural_mask, bx1 + 5, by1 + 6, bx2 - 5, by2 - 6, axis="vertical")
        ):
            continue

        reg = regions[inside_idxs[0]]
        rx1, ry1, rx2, ry2 = [int(v) for v in reg["bbox"]]
        h_bg = (reg.get("bg_color") or "#ffffff").lstrip("#")
        bg_vec = np.array([int(h_bg[0:2], 16), int(h_bg[2:4], 16), int(h_bg[4:6], 16)], dtype=np.float32) if len(h_bg) == 6 else np.array([255.0, 255.0, 255.0], dtype=np.float32)

        ix1, iy1 = max(0, bx1 + 5), max(0, by1 + 4)
        ix2, iy2 = min(w_img, bx2 - 5), min(h_img, by2 - 4)
        if ix2 <= ix1 + 8 or iy2 <= iy1 + 8:
            continue

        # Varre para esquerda/direita a partir do texto para aparar ícones internos (ex: lupa em [ 🔍 Query ])
        band_y1 = max(iy1, ry1)
        band_y2 = min(iy2, ry2)
        if band_y2 <= band_y1:
            band_y1, band_y2 = iy1, iy2

        ux1 = ix1
        for cx in range(max(ix1, rx1 - 3), ix1 - 1, -1):
            col_px = img_rgb[band_y1:band_y2, cx].astype(np.float32)
            has_obs = bool(
                (structural_mask is not None and np.any(structural_mask[band_y1:band_y2, cx]))
                or np.any(np.linalg.norm(col_px - bg_vec, axis=1) > 30.0)
            )
            if has_obs:
                ux1 = min(rx1, cx + 5)
                break

        ux2 = ix2
        for cx in range(min(ix2 - 1, rx2 + 3), ix2):
            col_px = img_rgb[band_y1:band_y2, cx].astype(np.float32)
            has_obs = bool(
                (structural_mask is not None and np.any(structural_mask[band_y1:band_y2, cx]))
                or np.any(np.linalg.norm(col_px - bg_vec, axis=1) > 30.0)
            )
            if has_obs:
                ux2 = max(rx2, cx - 5)
                break

        # Varre para cima/baixo para evitar ícones acima ou abaixo do rótulo
        uy1 = iy1
        for cy in range(max(iy1, ry1 - 3), iy1 - 1, -1):
            row_px = img_rgb[cy, ux1:ux2].astype(np.float32)
            has_obs = bool(
                (structural_mask is not None and np.any(structural_mask[cy, ux1:ux2]))
                or (row_px.size > 0 and np.any(np.linalg.norm(row_px - bg_vec, axis=1) > 30.0))
            )
            if has_obs:
                uy1 = min(ry1, cy + 4)
                break

        uy2 = iy2
        for cy in range(min(iy2 - 1, ry2 + 3), iy2):
            row_px = img_rgb[cy, ux1:ux2].astype(np.float32)
            has_obs = bool(
                (structural_mask is not None and np.any(structural_mask[cy, ux1:ux2]))
                or (row_px.size > 0 and np.any(np.linalg.norm(row_px - bg_vec, axis=1) > 30.0))
            )
            if has_obs:
                uy2 = max(ry2, cy - 4)
                break

        if (ux2 - ux1) >= max(12, rx2 - rx1) and (uy2 - uy1) >= max(10, ry2 - ry1):
            reg["container_box"] = [int(ux1), int(uy1), int(ux2), int(uy2)]
            attached += 1

    return attached


def merge_ocr_regions_inside_closed_boxes(
    img_rgb: np.ndarray,
    regions: List[Dict[str, Any]],
    structural_mask: Optional[np.ndarray] = None,
    image_kind: str = "architecture_diagram",
) -> List[Dict[str, Any]]:
    """
    Agrupador de Caixas Fechadas no OCR de Diagramas (Contour-Guided Box Merger):
    Quando o OCR fragmenta frases dentro de retângulos ou balões fechados (ex: caixas de pergunta ou
    documentos externos) em palavras isoladas, usa os contornos fechados de `structural_mask` via OpenCV
    para fundir todas as regiões dentro da mesma caixa em uma única região multi-linha traduzível.
    Em `image_kind == 'ui_screenshot'`, aplica modo conservador para nunca colapsar cartões ou formulários.
    """
    if image_kind == "ui_screenshot":
        return regions
    h_img, w_img, _ = img_rgb.shape
    if structural_mask is None:
        structural_mask, _ = compute_structural_border_mask(img_rgb)
    if structural_mask is None:
        return regions

    leaf_boxes = _find_leaf_closed_boxes(img_rgb, structural_mask)
    if not leaf_boxes:
        return regions

    consumed_indices = set()
    new_box_regions: List[Dict[str, Any]] = []

    # Proteção neural opcional via YOLO11n (~2,9 MB ONNX INT8): detecta ícones/símbolos uma única vez por imagem
    yolo_icon_boxes: List[List[int]] = []
    try:
        from .diagram_yolo_onnx import detect_protected_icon_boxes, is_diagram_yolo_available

        if is_diagram_yolo_available():
            yolo_icon_boxes = detect_protected_icon_boxes(img_rgb, conf_thresh=0.35)
    except Exception:
        yolo_icon_boxes = []

    for bx1, by1, bx2, by2 in sorted(leaf_boxes, key=lambda b: (b[1], b[0])):
        inside_idxs: List[int] = []
        for idx, reg in enumerate(regions):
            if idx in consumed_indices or int(reg.get("rotation", 0)) != 0:
                continue
            rx1, ry1, rx2, ry2 = reg["bbox"]
            rcx, rcy = (rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0
            if (bx1 + 3) <= rcx <= (bx2 - 3) and (by1 + 3) <= rcy <= (by2 - 3):
                inside_idxs.append(idx)

        # Só funde se houver 3+ fragmentos dentro da caixa fechada
        if len(inside_idxs) < 3:
            continue

        box_regs = [regions[i] for i in inside_idxs]
        # Proteção contra colapso de cartões de UI (título + parágrafo + botão azul 'Build' + ícones):
        # 1. Nunca funde regiões com cores de fundo diferentes (ex: cartão branco #ffffff + botão azul #2464a4)
        bg_vecs = [_hex_to_rgb_arr(r.get("bg_color", "#ffffff")) for r in box_regs]
        max_bg_diff = max(
            float(np.linalg.norm(bg_vecs[a] - bg_vecs[b]))
            for a in range(len(bg_vecs))
            for b in range(a + 1, len(bg_vecs))
        )
        if max_bg_diff > 35.0:
            continue
        # 2. Nunca funde regiões cuja altura média por linha diverge fortemente (título vs corpo vs botão)
        per_line_hs = [
            max(1.0, (r["bbox"][3] - r["bbox"][1]) / float(max(1, int(r.get("line_count", 1)))))
            for r in box_regs
        ]
        if max(per_line_hs) / max(1.0, min(per_line_hs)) > 1.38:
            continue
        # 3. Nunca funde se já houver região multi-linha combinada com outros elementos desalinhados (botões à direita / título deslocado por ícone)
        has_multiline = any(int(r.get("line_count", 1)) >= 2 for r in box_regs)
        if has_multiline:
            min_rx1 = min(r["bbox"][0] for r in box_regs)
            max_rx1 = max(r["bbox"][0] for r in box_regs)
            if (max_rx1 - min_rx1) > max(float(np.median(per_line_hs)) * 2.2, 42.0):
                continue
        ux1_chk = min(r["bbox"][0] for r in box_regs)
        uy1_chk = min(r["bbox"][1] for r in box_regs)
        ux2_chk = max(r["bbox"][2] for r in box_regs)
        uy2_chk = max(r["bbox"][3] for r in box_regs)
        # 4. Nunca funde se o retângulo união englobar botões preenchidos ou widgets coloridos (saturação alta)
        #    fora das bboxes de texto individuais!
        union_crop = img_rgb[max(0, uy1_chk):min(h_img, uy2_chk), max(0, ux1_chk):min(w_img, ux2_chk)]
        if union_crop.size > 0:
            sat_map = (np.max(union_crop, axis=2).astype(np.int16) - np.min(union_crop, axis=2).astype(np.int16)) >= 38
            if int(sat_map.sum()) >= 450:
                # Verifica se há um componente colorido sólido (>= 350px) dentro do cartão (ex: botão azul 'Build')
                n_sc, _, sc_stats, _ = cv2.connectedComponentsWithStats(sat_map.astype(np.uint8), connectivity=8)
                has_colored_widget = any(
                    int(sc_stats[ci][4]) >= 350 and int(sc_stats[ci][2]) >= 22 and int(sc_stats[ci][3]) >= 14
                    for ci in range(1, n_sc)
                )
                if has_colored_widget:
                    continue
            # 5. Nunca funde se o retângulo união englobar ícones/desenhos P&B ou cinza (ex.: laptop, celular,
            #    cilindro de DB, nuvem) FORA das bboxes individuais de texto!
            bg_ref = np.median(np.array(bg_vecs, dtype=np.float32), axis=0)
            dark_diff = np.linalg.norm(union_crop.astype(np.float32) - bg_ref, axis=2) > 48.0
            outside_text = np.ones(dark_diff.shape, dtype=bool)
            for r in box_regs:
                rx1_l = max(0, int(r["bbox"][0]) - ux1_chk - 2)
                ry1_l = max(0, int(r["bbox"][1]) - uy1_chk - 2)
                rx2_l = min(outside_text.shape[1], int(r["bbox"][2]) - ux1_chk + 2)
                ry2_l = min(outside_text.shape[0], int(r["bbox"][3]) - uy1_chk + 2)
                outside_text[ry1_l:ry2_l, rx1_l:rx2_l] = False
            icon_ink = (dark_diff & outside_text).astype(np.uint8)
            if int(icon_ink.sum()) >= 40:
                n_ic, _, ic_stats, _ = cv2.connectedComponentsWithStats(icon_ink, connectivity=8)
                has_bw_icon = any(
                    int(ic_stats[ci][4]) >= 40 and int(ic_stats[ci][2]) >= 8 and int(ic_stats[ci][3]) >= 8
                    for ci in range(1, n_ic)
                )
                if has_bw_icon:
                    continue
            # 6. Proteção neural YOLO11n: nunca funde se houver um `icon_or_symbol` detectado dentro do retângulo união!
            if yolo_icon_boxes:
                has_yolo_icon = any(
                    ux1_chk <= ((ib[0] + ib[2]) / 2.0) <= ux2_chk
                    and uy1_chk <= ((ib[1] + ib[3]) / 2.0) <= uy2_chk
                    for ib in yolo_icon_boxes
                )
                if has_yolo_icon:
                    continue
        # Jamais colapsa uma caixa que contém divisórias internas de tabela (horizontais ou verticais)!
        if (
            _has_internal_divider_line(img_rgb, structural_mask, bx1 + 6, by1 + 5, bx2 - 6, by2 - 5, axis="horizontal")
            or _has_internal_divider_line(img_rgb, structural_mask, bx1 + 5, by1 + 6, bx2 - 5, by2 - 6, axis="vertical")
            or _has_internal_divider_line(img_rgb, structural_mask, ux1_chk, uy1_chk + 3, ux2_chk, uy2_chk - 3, axis="horizontal")
        ):
            continue
        # Agrupa os fragmentos em linhas horizontais pela coordenada Y central
        avg_h = max(10.0, float(np.median([r["bbox"][3] - r["bbox"][1] for r in box_regs])))
        box_regs.sort(key=lambda r: ((r["bbox"][1] + r["bbox"][3]) / 2.0, r["bbox"][0]))
        lines: List[List[Dict[str, Any]]] = []
        for r in box_regs:
            rcy = (r["bbox"][1] + r["bbox"][3]) / 2.0
            if not lines:
                lines.append([r])
            else:
                prev_cy = float(np.mean([(x["bbox"][1] + x["bbox"][3]) / 2.0 for x in lines[-1]]))
                if abs(rcy - prev_cy) <= avg_h * 0.65:
                    lines[-1].append(r)
                else:
                    lines.append([r])

        # Se houver um vão vertical grande (>= max(avg_h * 1.8, 28px)) entre linhas dentro da caixa
        # (ex: título acima e rótulos abaixo de matrizes/ícones internos como 'Attention head #1' + grades 3x3 + 'Queries Keys Values'),
        # jamais funde em uma única região que apagaria os gráficos centrais!
        has_large_graphic_gap = False
        for li in range(len(lines) - 1):
            prev_bot = max(r["bbox"][3] for r in lines[li])
            next_top = min(r["bbox"][1] for r in lines[li + 1])
            if (next_top - prev_bot) >= max(avg_h * 1.8, 28.0):
                has_large_graphic_gap = True
                break
        if has_large_graphic_gap:
            continue

        # Amostra a cor mediana do fundo da caixa próximo às bordas internas
        corner_patch = img_rgb[max(0, by1 + 5):min(h_img, by1 + 15), max(0, bx1 + 8):min(w_img, bx1 + 28)]
        if corner_patch.size > 0:
            med_bg = np.median(corner_patch.reshape(-1, 3), axis=0).astype(int)
            bg_hex = "#{:02x}{:02x}{:02x}".format(int(med_bg[0]), int(med_bg[1]), int(med_bg[2]))
        else:
            bg_hex = box_regs[0].get("bg_color", "#ffffff")
            h_bg = bg_hex.lstrip("#")
            med_bg = np.array([int(h_bg[0:2], 16), int(h_bg[2:4], 16), int(h_bg[4:6], 16)], dtype=int) if len(h_bg) == 6 else np.array([255, 255, 255], dtype=int)

        # Auto-Color Word Clustering: calcula a cor de texto dominante da caixa e preserva palavras com destaque cromático
        def _parse_hex_rgb(hx: str) -> np.ndarray:
            s = (hx or "#141414").lstrip("#")
            if len(s) != 6:
                return np.array([20, 20, 20], dtype=float)
            return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=float)

        fg_samples = [_parse_hex_rgb(r.get("fg_color", "#141414")) for r in box_regs]
        dom_fg = np.median(np.vstack(fg_samples), axis=0)
        dom_fg_hex = "#{:02x}{:02x}{:02x}".format(int(round(dom_fg[0])), int(round(dom_fg[1])), int(round(dom_fg[2])))

        line_strs: List[str] = []
        for ln in lines:
            ln.sort(key=lambda r: r["bbox"][0])
            # Agrupa palavras consecutivas com a mesma cor de destaque em um único <span style="color:#HEX">...</span>
            styled_parts: List[str] = []
            curr_accent_hex: Optional[str] = None
            curr_accent_rgb: Optional[np.ndarray] = None
            curr_accent_words: List[str] = []

            def _flush_accent() -> None:
                nonlocal curr_accent_hex, curr_accent_rgb, curr_accent_words
                if curr_accent_words and curr_accent_hex:
                    styled_parts.append(f'<span style="color:{curr_accent_hex}">{" ".join(curr_accent_words)}</span>')
                curr_accent_hex = None
                curr_accent_rgb = None
                curr_accent_words = []

            for r in ln:
                w_txt = (r.get("source_text") or "").strip()
                if not w_txt:
                    continue
                # Nunca envolve uma região que já possui <span style="color:..."> inline em um segundo <span> aninhado
                if "<span" in w_txt:
                    _flush_accent()
                    styled_parts.append(w_txt)
                    continue
                w_hex = r.get("fg_color") or dom_fg_hex
                w_rgb = _parse_hex_rgb(w_hex)
                dist_dom = float(np.linalg.norm(w_rgb - dom_fg))
                dist_bg = float(np.linalg.norm(w_rgb - med_bg.astype(float)))
                is_accent = dist_dom >= 55.0 and dist_bg >= 45.0
                if is_accent:
                    if curr_accent_rgb is not None and float(np.linalg.norm(w_rgb - curr_accent_rgb)) <= 40.0:
                        curr_accent_words.append(w_txt)
                    else:
                        _flush_accent()
                        curr_accent_hex = w_hex
                        curr_accent_rgb = w_rgb
                        curr_accent_words = [w_txt]
                else:
                    _flush_accent()
                    styled_parts.append(w_txt)
            _flush_accent()
            if styled_parts:
                line_strs.append(" ".join(styled_parts))

        full_text = " ".join(s for s in line_strs if s).strip()
        if not full_text:
            continue

        ux1 = min(r["bbox"][0] for r in box_regs)
        uy1 = min(r["bbox"][1] for r in box_regs)
        ux2 = max(r["bbox"][2] for r in box_regs)
        uy2 = max(r["bbox"][3] for r in box_regs)

        box_align = "center"
        if len(lines) >= 2:
            lx1s = [min(float(r["bbox"][0]) for r in ln) for ln in lines]
            lx2s = [max(float(r["bbox"][2]) for r in ln) for ln in lines]
            lcxs = [(a + b) / 2.0 for a, b in zip(lx1s, lx2s)]
            l_spread = max(lx1s) - min(lx1s)
            c_spread = max(lcxs) - min(lcxs)
            if l_spread <= 18.0 and (c_spread > l_spread + 6.0 or len(full_text) >= 45):
                box_align = "left"

        consumed_indices.update(inside_idxs)
        new_box_regions.append({
            "region_id": box_regs[0]["region_id"],
            "source_text": full_text,
            "translated_text": None,
            "bbox": [int(ux1), int(uy1), int(ux2), int(uy2)],
            "line_count": max(1, len(lines)),
            "rotation": 0,
            "all_caps": re.sub(r"<[^>]+>", "", full_text).isupper() and len(re.sub(r"<[^>]+>", "", full_text)) >= 4,
            "bold": False,
            "font_category": box_regs[0].get("font_category", "sans"),
            "align": box_align,
            "bg_color": bg_hex,
            "fg_color": dom_fg_hex,
            "bg_std": 0.0,
            "bg_type": "solid",
            "skip_region": False,
        })

    if not new_box_regions:
        return regions

    final_regions = [r for idx, r in enumerate(regions) if idx not in consumed_indices] + new_box_regions
    final_regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
    for idx, r in enumerate(final_regions, start=1):
        r["region_id"] = f"r{idx:02d}"
    return final_regions


def trim_regions_against_yolo_icons(
    regions: List[Dict[str, Any]],
    img_rgb: np.ndarray,
    yolo_icon_boxes: Optional[List[List[int]]] = None,
) -> int:
    """
    Recorta a borda esquerda (`x1`) de regiões de texto de 1 linha que tenham engolido
    um ícone detectado pelo `YOLO11n` (`icon_or_symbol`), evitando que o texto traduzido
    apague ou sobrescreva ícones adjacentes (ex.: ícones de documento/notícia/engrenagem).
    Retorna a quantidade de regiões ajustadas.
    """
    if not regions:
        return 0

    icons = yolo_icon_boxes
    if icons is None:
        try:
            from .diagram_yolo_onnx import detect_protected_icon_boxes, is_diagram_yolo_available

            if is_diagram_yolo_available():
                icons = detect_protected_icon_boxes(img_rgb, conf_thresh=0.35)
            else:
                icons = []
        except Exception:
            icons = []

    if not icons:
        return 0

    trimmed = 0
    for reg in regions:
        if int(reg.get("rotation") or 0) != 0:
            continue
        if int(reg.get("line_count") or 1) != 1:
            continue
        if reg.get("align") == "right":
            continue
        rx1, ry1, rx2, ry2 = [int(v) for v in reg["bbox"]]
        reg_w = rx2 - rx1
        if reg_w < 40:
            continue
        new_x1 = rx1
        for ib in icons:
            ix1, iy1, ix2, iy2 = [int(v) for v in ib]
            icon_h = max(1, iy2 - iy1)
            v_inter = max(0, min(ry2, iy2) - max(ry1, iy1))
            if (v_inter / float(icon_h)) < 0.45:
                continue
            if new_x1 <= (ix2 + 2) and ix1 >= (new_x1 - 6) and ix2 < (new_x1 + reg_w * 0.45):
                cand_x1 = ix2 + 3
                if (rx2 - cand_x1) >= 24 and cand_x1 > new_x1:
                    new_x1 = cand_x1
        if new_x1 > rx1:
            reg["bbox"] = [int(new_x1), ry1, rx2, ry2]
            trimmed += 1
    return trimmed


def mark_hybrid_vector_overlapped_regions(
    regions: List[Dict[str, Any]],
    img_size: Tuple[int, int],
    page_img_rect: pymupdf.Rect,
    page_text_rects: List[pymupdf.Rect],
) -> int:
    """
    Resolvedor Automático de Sobreposição Híbrida (Imagem + Texto Vetorial do PDF):
    Converte a bbox em pixels de cada região da imagem para coordenadas em pontos (pt) da página do PDF.
    Se a região da imagem colidir com um bloco de texto vetorial do próprio PDF (ex: títulos e rótulos 'RAG'
    da Figura 5.11 na página 132), marca automaticamente `erase_only = True` e `ignore_structural_mask = True`
    para apagar o inglês do fundo da imagem e deixar apenas o texto vetorial traduzido do PDF por cima.
    Retorna a quantidade de regiões marcadas como `erase_only`.
    """
    w_img, h_img = img_size
    if w_img <= 0 or h_img <= 0 or page_img_rect.is_empty or not page_text_rects:
        return 0

    marked = 0
    ix0, iy0, ix1, iy1 = page_img_rect.x0, page_img_rect.y0, page_img_rect.x1, page_img_rect.y1
    pw, ph = ix1 - ix0, iy1 - iy0

    for reg in regions:
        rx1, ry1, rx2, ry2 = reg["bbox"]
        px0 = ix0 + (rx1 / float(w_img)) * pw
        py0 = iy0 + (ry1 / float(h_img)) * ph
        px1 = ix0 + (rx2 / float(w_img)) * pw
        py1 = iy0 + (ry2 / float(h_img)) * ph
        reg_pdf_r = pymupdf.Rect(px0, py0, px1, py1)
        reg_area = max(1.0, reg_pdf_r.width * reg_pdf_r.height)

        for tr in page_text_rects:
            if not reg_pdf_r.intersects(tr):
                continue
            inter = reg_pdf_r & tr
            if inter.is_empty:
                continue
            inter_area = inter.width * inter.height
            tr_area = max(1.0, tr.width * tr.height)
            v_ov = inter.height / max(1.0, min(reg_pdf_r.height, tr.height))
            h_ov = inter.width / max(1.0, min(reg_pdf_r.width, tr.width))
            if (inter_area / min(reg_area, tr_area)) >= 0.42 or (v_ov >= 0.55 and h_ov >= 0.35):
                reg["erase_only"] = True
                reg["ignore_structural_mask"] = True
                reg["skip_region"] = False
                marked += 1
                break

    return marked


def _finalize_segment(words: List[Dict[str, Any]]) -> Dict[str, Any]:
    # Preserva destaque cromático genuíno (ex: palavra roxa/vermelha/azul dentro de frase cinza/preta)
    # usando <span style="color:#HEX"> sem fragmentar a frase em múltiplas caixas.
    rgbs = [_hex_to_rgb_arr(w["fg_color"]) for w in words]
    dom_rgb = np.median(np.vstack(rgbs), axis=0)
    dom_hex = _rgb_to_hex(tuple(int(round(v)) for v in dom_rgb))
    bg_rgb = np.median(np.vstack([_hex_to_rgb_arr(w["bg_color"]) for w in words]), axis=0)

    def _is_chromatic(rgb: np.ndarray) -> bool:
        return float(np.max(rgb) - np.min(rgb)) >= 45.0

    styled_parts: List[str] = []
    curr_col: Optional[str] = None
    curr_rgb: Optional[np.ndarray] = None
    curr_words: List[str] = []

    def _flush() -> None:
        nonlocal curr_col, curr_rgb, curr_words
        if curr_words and curr_col:
            styled_parts.append(f'<span style="color:{curr_col}">{" ".join(curr_words)}</span>')
        curr_col = None
        curr_rgb = None
        curr_words = []

    for w, rgb in zip(words, rgbs):
        dist_dom = float(np.linalg.norm(rgb - dom_rgb))
        dist_bg = float(np.linalg.norm(rgb - bg_rgb))
        # Só gera span inline se a cor diferir claramente da dominante (>= 80) ou for destaque cromático forte (>= 60)
        is_accent = dist_bg >= 55.0 and (dist_dom >= 85.0 or (dist_dom >= 60.0 and (_is_chromatic(rgb) != _is_chromatic(dom_rgb))))
        if is_accent:
            if curr_rgb is not None and float(np.linalg.norm(rgb - curr_rgb)) <= 42.0:
                curr_words.append(w["text"])
            else:
                _flush()
                curr_col = w["fg_color"]
                curr_rgb = rgb
                curr_words = [w["text"]]
        else:
            _flush()
            styled_parts.append(w["text"])
    _flush()

    return {
        "text": " ".join(styled_parts),
        "x1": min(w["x1"] for w in words),
        "y1": min(w["y1"] for w in words),
        "x2": max(w["x2"] for w in words),
        "y2": max(w["y2"] for w in words),
        "fg_color": dom_hex,
        "bg_color": _rgb_to_hex(tuple(int(round(v)) for v in bg_rgb)),
    }

