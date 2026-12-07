"""
Auditor Visual Automático de Livro Inteiro (Pixel-Diff / Layout Guard — Custo Zero de IA):
Varre 100% das páginas do PDF traduzido comparando-as em memória com o PDF original em inglês via PyMuPDF + NumPy:
1. Detector de Figuras/Gráficos Intocados (`untouched_figure_pages`):
   Identifica páginas que possuem legenda `Figura X.Y` / `Figure X.Y` cuja região gráfica associada
   (imagem raster ou cluster de desenhos vetoriais) ficou >= 99.9% idêntica em pixels ao original em inglês
   e não possui blocos traduzidos sobrepostos — flagrando na hora qualquer gráfico Matplotlib ou figura esquecida em inglês!
2. Detector de Colisão de Texto Traduzido com Linhas/Setas Vetoriais (`stroke_collision_pages`):
   Compara os novos pixels escuros gerados pelo texto traduzido na margem expandida de rótulos de diagrama
   contra os traços vetoriais originais (setas, bordas de caixa) fora da caixa de texto original.
"""
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pymupdf

from .config import OUTPUT_DIR, WORK_DIR
from .pdf_builder import load_all_project_blocks

_FIG_CAPTION_RE = re.compile(r"^\s*(?:Figure|Fig\.|Figura)\s+[A-Z0-9]+(?:[.\-]\d+)?\b", re.IGNORECASE)


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def _page_to_gray_array(page: pymupdf.Page, dpi: int = 72) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    return arr


def _rect_to_px(rect: pymupdf.Rect, scale: float, w: int, h: int) -> Tuple[int, int, int, int]:
    x0 = max(0, min(w - 1, int(rect.x0 * scale)))
    y0 = max(0, min(h - 1, int(rect.y0 * scale)))
    x1 = max(x0 + 1, min(w, int(rect.x1 * scale)))
    y1 = max(y0 + 1, min(h, int(rect.y1 * scale)))
    return (x0, y0, x1, y1)


def _find_figure_regions_on_page(
    orig_page: pymupdf.Page,
    caption_rects: List[pymupdf.Rect],
) -> List[pymupdf.Rect]:
    """
    Identifica regiões candidatas de figuras (imagens raster parciais ou clusters de desenhos vetoriais)
    associadas a legendas `Figure X.Y` / `Figura X.Y` na página.
    """
    pw, ph = orig_page.rect.width, orig_page.rect.height
    regions: List[pymupdf.Rect] = []

    # 1. Imagens raster parciais significativas
    for im in orig_page.get_images(full=True):
        for ir in orig_page.get_image_rects(im[0]):
            if ir.width >= 90.0 and ir.height >= 60.0 and not (ir.width > pw * 0.94 and ir.height > ph * 0.90):
                regions.append(ir)

    # 2. Clusters de desenhos vetoriais (ex: gráficos Matplotlib) próximos a legendas de figura
    if caption_rects:
        draw_rects: List[pymupdf.Rect] = []
        try:
            for d in orig_page.get_drawings():
                r = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
                if r.width > pw * 0.90 and r.height > ph * 0.85:
                    continue
                if r.width >= 4.0 or r.height >= 4.0:
                    # Expande linhas horizontais/verticais puras (width==0 ou height==0) em 0.5pt para interseção válida
                    draw_rects.append(pymupdf.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5))
        except Exception:
            draw_rects = []

        for cap_r in caption_rects:
            # Região típica de figura: imediatamente acima ou à esquerda da legenda (até 260pt acima)
            search_band = pymupdf.Rect(
                max(0.0, orig_page.rect.x0 + 20.0),
                max(42.0, cap_r.y0 - 260.0),
                min(pw, orig_page.rect.x1 - 20.0),
                min(ph, cap_r.y1 + 20.0),
            )
            band_draws = [
                r for r in draw_rects
                if r.intersects(search_band) and not r.intersects(cap_r)
            ]
            if len(band_draws) >= 8:
                ux0 = min(r.x0 for r in band_draws)
                uy0 = min(r.y0 for r in band_draws)
                ux1 = max(r.x1 for r in band_draws)
                uy1 = max(r.y1 for r in band_draws)
                union_r = pymupdf.Rect(ux0, uy0, ux1, uy1)
                if union_r.width >= 100.0 and union_r.height >= 70.0:
                    if not any((union_r & ex).get_area() > 0.5 * union_r.get_area() for ex in regions):
                        regions.append(union_r)

    return regions


def run_full_book_visual_diff_audit(
    book_id: str,
    translated_pdf_path: Optional[Path] = None,
    pages: Optional[List[int]] = None,
    dpi: int = 72,
) -> Dict[str, Any]:
    """
    Executa varredura visual pixel-a-pixel em 100% das páginas (ou nas páginas especificadas)
    comparando o PDF original em inglês com o PDF traduzido em PT-BR.
    Custo zero de IA (~4–10s para um livro de 370 páginas a 72 DPI).
    """
    project_dir = WORK_DIR / book_id
    manifest_path = project_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifesto não encontrado para '{book_id}': {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_pdf = Path(manifest["source_pdf"])
    if not source_pdf.exists():
        raise FileNotFoundError(f"PDF original não encontrado: {source_pdf}")

    if translated_pdf_path is None:
        brep_path = project_dir / "build_report.json"
        if brep_path.exists():
            cand = Path(json.loads(brep_path.read_text(encoding="utf-8")).get("output_pdf", ""))
            if cand.exists():
                translated_pdf_path = cand
        if translated_pdf_path is None:
            translated_pdf_path = OUTPUT_DIR / f"{source_pdf.stem}_PT-BR.pdf"
    if not translated_pdf_path.exists():
        raise FileNotFoundError(f"PDF traduzido não encontrado: {translated_pdf_path}")

    all_blocks = load_all_project_blocks(book_id)
    blocks_by_page: Dict[int, List[Dict[str, Any]]] = {}
    for b in all_blocks:
        blocks_by_page.setdefault(int(b.get("page", 1)), []).append(b)

    scale = dpi / 72.0

    untouched_figure_pages: List[Dict[str, Any]] = []
    stroke_collision_alerts: List[Dict[str, Any]] = []
    pages_scanned = 0

    with pymupdf.open(str(source_pdf)) as src_doc, pymupdf.open(str(translated_pdf_path)) as trn_doc:
        start_p, end_p = manifest.get("extracted_page_range", [1, len(src_doc)])
        target_pages = pages if pages else list(range(int(start_p), min(int(end_p), len(src_doc)) + 1))

        for pnum in target_pages:
            t_idx = (pnum - int(start_p)) if len(trn_doc) < len(src_doc) else (pnum - 1)
            if not (1 <= pnum <= len(src_doc)) or not (0 <= t_idx < len(trn_doc)):
                continue

            pages_scanned += 1
            p_blocks = blocks_by_page.get(pnum, [])
            caption_blocks = [
                b for b in p_blocks
                if _FIG_CAPTION_RE.match(_strip_html(b.get("source_text", "")))
                or _FIG_CAPTION_RE.match(_strip_html(b.get("translated_text", "")))
            ]
            orig_page = src_doc[pnum - 1]
            if not caption_blocks:
                # Fallback: detecta legendas "Figure X.Y" / "Figura X.Y" diretamente no PDF original
                for tb in orig_page.get_text("blocks"):
                    txt = str(tb[4] or "").strip()
                    if _FIG_CAPTION_RE.match(txt):
                        caption_blocks.append({
                            "bbox": [float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3])],
                            "source_text": txt,
                            "translated_text": "",
                        })
            diag_blocks = [
                b for b in p_blocks
                if b.get("type") == "DIAGRAM_LABEL"
                and b.get("translated_text") not in (None, "", "[REDACT_ONLY]", "[REMOVE_WATERMARK]")
                and not b.get("skip_redact")
            ]

            # Só renderiza a página em NumPy se ela tiver figuras ou rótulos de diagrama (acelera muito livros de 500+ págs)
            if not caption_blocks and not diag_blocks:
                continue

            trn_page = trn_doc[t_idx]
            orig_gray = _page_to_gray_array(orig_page, dpi=dpi)
            trn_gray = _page_to_gray_array(trn_page, dpi=dpi)

            h = min(orig_gray.shape[0], trn_gray.shape[0])
            w = min(orig_gray.shape[1], trn_gray.shape[1])
            orig_gray = orig_gray[:h, :w]
            trn_gray = trn_gray[:h, :w]

            # 1. Verifica figuras/gráficos possivelmente intocados (pixel-idênticos ao inglês)
            if caption_blocks:
                cap_rects = [pymupdf.Rect(b["bbox"]) for b in caption_blocks]
                fig_regions = _find_figure_regions_on_page(orig_page, cap_rects)
                translated_rects = [
                    pymupdf.Rect(b["bbox"]) for b in p_blocks
                    if b.get("translated_text") not in (None, "", "[REDACT_ONLY]", "[REMOVE_WATERMARK]")
                    and b not in caption_blocks
                ]
                for fr in fig_regions:
                    # Se já existem blocos traduzidos dentro da figura, não está intocada
                    if any(fr.intersects(tr) for tr in translated_rects):
                        continue
                    px0, py0, px1, py1 = _rect_to_px(fr, scale, w, h)
                    crop_o = orig_gray[py0:py1, px0:px1]
                    crop_t = trn_gray[py0:py1, px0:px1]
                    area_px = max(1, crop_o.size)
                    dark_ratio = float(np.mean(crop_o < 180))
                    diff_ratio = float(np.mean(np.abs(crop_o.astype(np.int16) - crop_t.astype(np.int16)) > 18))
                    if dark_ratio >= 0.015 and diff_ratio < 0.0008:
                        untouched_figure_pages.append({
                            "page": pnum,
                            "figure_bbox": [round(fr.x0, 1), round(fr.y0, 1), round(fr.x1, 1), round(fr.y1, 1)],
                            "pixel_diff_ratio": round(diff_ratio, 6),
                            "caption_preview": _strip_html(caption_blocks[0].get("translated_text") or caption_blocks[0].get("source_text") or "")[:90],
                        })

            # 2. Verifica invasão de novos pixels escuros de texto sobre traços vetoriais originais (setas/bordas)
            if diag_blocks:
                # Máscara de tinta original fora das caixas de texto originais
                orig_ink = orig_gray < 110
                trn_ink = trn_gray < 110
                new_text_ink = trn_ink & (~orig_ink)

                for db in diag_blocks:
                    r = pymupdf.Rect(db["bbox"])
                    # Faixa lateral imediata (2pt..14pt à direita da caixa original) onde um rótulo expandido poderia cruzar uma seta/borda
                    probe_r = pymupdf.Rect(r.x1 + 2.0, max(0.0, r.y0 + 1.0), min(orig_page.rect.width, r.x1 + 14.0), min(orig_page.rect.height, r.y1 - 1.0))
                    if probe_r.width < 3.0 or probe_r.height < 4.0:
                        continue
                    px0, py0, px1, py1 = _rect_to_px(probe_r, scale, w, h)
                    sub_orig_ink = orig_ink[py0:py1, px0:px1]
                    sub_new_ink = new_text_ink[py0:py1, px0:px1]
                    if sub_orig_ink.size == 0:
                        continue
                    # Se existem traços vetoriais originais naquela faixa E novos pixels de texto imediatamente adjacentes/colidindo
                    orig_stroke_px = int(np.sum(sub_orig_ink))
                    new_txt_px = int(np.sum(sub_new_ink))
                    if orig_stroke_px >= 6 and new_txt_px >= 8:
                        # Verifica se há pixels novos de texto encostados (distância <= 1px) nos traços originais
                        dilated_orig = sub_orig_ink.copy()
                        if dilated_orig.shape[1] > 2:
                            dilated_orig[:, 1:] |= sub_orig_ink[:, :-1]
                            dilated_orig[:, :-1] |= sub_orig_ink[:, 1:]
                        touch_px = int(np.sum(sub_new_ink & dilated_orig))
                        if touch_px >= 6:
                            stroke_collision_alerts.append({
                                "page": pnum,
                                "block_id": db.get("id", ""),
                                "touch_pixels": touch_px,
                                "translated_text": _strip_html(db.get("translated_text", ""))[:70],
                            })

    return {
        "book_id": book_id,
        "translated_pdf": str(translated_pdf_path),
        "pages_scanned": pages_scanned,
        "dpi": dpi,
        "untouched_figure_count": len(untouched_figure_pages),
        "untouched_figure_pages": untouched_figure_pages,
        "stroke_collision_count": len(stroke_collision_alerts),
        "stroke_collision_alerts": stroke_collision_alerts[:40],
    }
