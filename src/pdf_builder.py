"""Reconstrutor de PDF: remove texto original preservando gráficos, substitui imagens e aplica tipografia PT-BR."""
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Dict, Any, List, Optional, Tuple
import pymupdf

from .config import OUTPUT_DIR, PDF_EXTRACT_TEXT_FLAGS, WORK_DIR
from .font_manager import get_font_archive
from .math_protector import (
    collect_protected_inline_math_clusters,
    should_preserve_math_cluster,
    subtract_protected_rects,
)
from .pdf_typesetter import (
    compute_smart_target_rect,
    equalize_sibling_box_scales,
    extract_page_vector_obstacles,
    sync_dropcap_paragraph_scales,
    typeset_block_on_page,
)


def load_all_project_blocks(book_id: str) -> List[Dict[str, Any]]:
    """Carrega todos os blocos de todos os lotes JSON de `work/<book_id>/batches/`, deduplicando por `id`."""
    batches_dir = WORK_DIR / book_id / "batches"
    blocks: List[Dict[str, Any]] = []
    seen_ids = set()
    for batch_path in sorted(batches_dir.glob("batch_*.json")):
        data = json.loads(batch_path.read_text(encoding="utf-8"))
        for b in data.get("blocks", []):
            bid = b.get("id")
            if bid and bid in seen_ids:
                continue
            if bid:
                seen_ids.add(bid)
            blocks.append(b)
    return blocks


from .tm_store import (
    is_synthetic_test_stem as _is_synthetic_test_stem,
    sync_global_tm_cache,
    update_tm_cache,
)

from .pdf_postprocess import (
    _KNOWN_BOOK_TITLES_PT_BR,
    _strip_underlines_and_inline_pills,
    activate_internal_book_links,
    apply_pt_br_pdf_metadata,
    apply_reading_theme_to_pdf,
    build_bilingual_study_pdf,
    detect_printed_page_offset,
    ensure_pdf_page_labels,
    reanchor_page_hyperlinks,
    resolve_background_fill_rgb,
    save_optimized_pdf,
)


_FINGERPRINT_BLOCK_KEYS: Tuple[str, ...] = (
    "id",
    "type",
    "bbox",
    "redact_bbox",
    "source_text",
    "translated_text",
    "font_size",
    "font_category",
    "bold",
    "italic",
    "color",
    "align",
    "line_height",
    "first_line_indent",
    "hanging_indent",
    "merged_bullet_prose",
    "dir",
    "origin",
    "skip_redact",
    "erase_vector_drawings",
    "erase_rect",
    "index_letter_rule",
    "table_col_bounds",
    "circular_arc",
    "vector_fraction",
    "rotation",
    "protected_tokens",
    "is_scanned_ocr_block",
    "scanned_bg_color",
)


def _paint_scanned_ocr_paper_fills(page: pymupdf.Page, page_blocks: List[Dict[str, Any]]) -> int:
    """
    Para páginas escaneadas vetorizadas via OCR fallback, cobre o inglês raster original com a cor do papel
    (inclusive blocos `[REDACT_ONLY]` / `[REMOVE_WATERMARK]`, pois `apply_redactions` não altera pixels da imagem).
    Blocos ainda sem tradução nunca são cobertos. Retorna a quantidade de retângulos pintados.
    """
    painted = 0
    for sc_b in page_blocks:
        if not sc_b.get("is_scanned_ocr_block") or sc_b.get("skip_redact"):
            continue
        if not str(sc_b.get("translated_text") or "").strip():
            continue
        raw_sc_hex = str(sc_b.get("scanned_bg_color") or "#ffffff").lstrip("#")
        sc_bg = (1.0, 1.0, 1.0)
        if len(raw_sc_hex) == 6:
            try:
                sc_bg = (
                    int(raw_sc_hex[0:2], 16) / 255.0,
                    int(raw_sc_hex[2:4], 16) / 255.0,
                    int(raw_sc_hex[4:6], 16) / 255.0,
                )
            except ValueError:
                sc_bg = (1.0, 1.0, 1.0)
        sc_rect = (pymupdf.Rect(sc_b.get("redact_bbox") or sc_b["bbox"]) + (-1.5, -1.5, 1.5, 1.5)) & page.rect
        if not sc_rect.is_empty:
            page.draw_rect(sc_rect, color=sc_bg, fill=sc_bg)
            painted += 1
    return painted


def _compute_project_page_fingerprints(
    project_dir: Path,
    source_pdf: Path,
    total_pages: int,
    all_blocks: List[Dict[str, Any]],
    theme: Optional[str] = None,
) -> Tuple[str, str, Dict[str, str]]:
    """
    Calcula o hash SHA-256 determinístico de cada página (`1..total_pages`) combinando todos os blocos
    traduzidos daquela página e o SHA-256 real dos arquivos PNG renderizados em `images_manifest.json`.
    Retorna `(source_theme_sig, toc_sig, page_fingerprints)`.
    """
    theme_norm = (theme or "default").strip().lower()
    src_stat = source_pdf.stat()
    source_theme_sig = f"{src_stat.st_size}:{src_stat.st_mtime_ns}:{theme_norm}"

    toc_path = project_dir / "toc.json"
    toc_sig = hashlib.sha256(toc_path.read_bytes()).hexdigest()[:24] if toc_path.is_file() else ""

    images_dir = project_dir / "images"
    im_path = images_dir / "images_manifest.json"
    imgs_by_page: Dict[int, List[Any]] = {}
    img_hash_cache: Dict[str, str] = {}
    if im_path.is_file():
        try:
            im_data = json.loads(im_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            im_data = {}
        for entry in im_data.get("images", []):
            if not entry.get("has_translatable_text"):
                continue
            tfile = str(entry.get("translated_file") or "")
            file_digest = ""
            if tfile:
                if tfile not in img_hash_cache:
                    tpath = images_dir / tfile
                    img_hash_cache[tfile] = (
                        hashlib.sha256(tpath.read_bytes()).hexdigest()[:20]
                        if tpath.is_file()
                        else "missing"
                    )
                file_digest = img_hash_cache[tfile]
            rec = [int(entry.get("xref", 0)), tfile, file_digest]
            for p_raw in entry.get("pages") or []:
                imgs_by_page.setdefault(int(p_raw), []).append(rec)

    by_page: Dict[int, List[Dict[str, Any]]] = {}
    for blk in all_blocks:
        by_page.setdefault(int(blk.get("page", 1)), []).append(blk)

    page_fps: Dict[str, str] = {}
    for pnum in range(1, max(1, int(total_pages)) + 1):
        p_blks = [
            {k: b.get(k) for k in _FINGERPRINT_BLOCK_KEYS if k in b}
            for b in by_page.get(pnum, [])
        ]
        payload = {"blocks": p_blks, "images": sorted(imgs_by_page.get(pnum, []))}
        raw_bytes = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        page_fps[str(pnum)] = hashlib.sha256(raw_bytes).hexdigest()[:24]

    return source_theme_sig, toc_sig, page_fps


def build_translated_pdf(
    book_id: str,
    output_path: Optional[Path] = None,
    only_pages: Optional[List[int]] = None,
    bilingual: bool = False,
    theme: Optional[str] = None,
    write_build_report: bool = True,
    auto_incremental: bool = False,
) -> Dict[str, Any]:
    """
    Reconstrói o PDF completo traduzido para Português do Brasil (ou reconstrói incrementalmente apenas
    `only_pages` em <3 segundos se `output_path` já existir com a mesma contagem de páginas do PDF fonte!):
    1. Substitui todas as imagens rasterizadas traduzidas (capa, fluxogramas, figuras) via `xref`.
    2. Remove apenas os glifos em inglês das regiões traduzidas sem apagar fundos coloridos nem desenhos vetoriais.
    3. Diagrama todos os parágrafos, títulos, rótulos de diagramas e comentários de código com Auto-Fit em 3 níveis.
    4. Atualiza o Sumário interativo (Bookmarks/TOC) em Português do Brasil.
    """
    project_dir = WORK_DIR / book_id
    manifest_path = project_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifesto não encontrado para '{book_id}': {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_pdf = Path(manifest["source_pdf"])
    if not source_pdf.exists():
        raise FileNotFoundError(f"PDF original não encontrado: {source_pdf}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start_p, end_p = manifest.get("extracted_page_range", [1, manifest.get("total_pages", 1)])
    is_partial = (start_p != 1 or end_p != manifest.get("total_pages", end_p))
    if output_path is None:
        if is_partial:
            output_path = OUTPUT_DIR / f"{source_pdf.stem}_Paginas_{start_p}-{end_p}_PT-BR.pdf"
        else:
            output_path = OUTPUT_DIR / f"{source_pdf.stem}_PT-BR.pdf"

    only_pages_set = set(only_pages) if only_pages else None
    incremental_mode = False
    auto_inc_triggered = False
    src_doc_for_incremental = None
    orig_page_labels: List[Dict[str, Any]] = []

    preloaded_blocks: Optional[List[Dict[str, Any]]] = None
    precomputed_sigs: Optional[Tuple[str, str, Dict[str, str]]] = None
    total_src_pages = int(manifest.get("total_pages", end_p) or end_p)
    prev_report: Optional[Dict[str, Any]] = None
    brep_file = project_dir / "build_report.json"
    if (auto_incremental or write_build_report) and brep_file.is_file():
        try:
            prev_report = json.loads(brep_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev_report = None

    if (
        auto_incremental
        and only_pages_set is None
        and not is_partial
        and output_path.is_file()
        and output_path.stat().st_size > 0
        and isinstance(prev_report, dict)
    ):
        preloaded_blocks = load_all_project_blocks(book_id)
        precomputed_sigs = _compute_project_page_fingerprints(
            project_dir, source_pdf, total_src_pages, preloaded_blocks, theme=theme
        )
        source_theme_sig, toc_sig, current_page_fps = precomputed_sigs
        prev_out_raw = str(prev_report.get("output_pdf") or "")
        prev_fps = prev_report.get("page_fingerprints")
        same_target = bool(prev_out_raw and Path(prev_out_raw).resolve() == output_path.resolve())
        same_size = int(prev_report.get("output_pdf_size", -1)) == int(output_path.stat().st_size)
        same_sig = prev_report.get("source_theme_sig") == source_theme_sig
        if same_target and same_size and same_sig and isinstance(prev_fps, dict) and len(prev_fps) == len(current_page_fps):
            dirty_pages = sorted(
                int(p_str)
                for p_str, fp in current_page_fps.items()
                if prev_fps.get(p_str) != fp
            )
            bilingual_ok = (not bilingual) or bool(
                prev_report.get("bilingual_pdf") and Path(str(prev_report["bilingual_pdf"])).is_file()
            )
            if not dirty_pages and prev_report.get("toc_sig") == toc_sig:
                tm_total_entries = update_tm_cache(preloaded_blocks, pdf_stem=source_pdf.stem)
                noop_bilingual = prev_report.get("bilingual_pdf")
                if not bilingual_ok:
                    # Nada mudou no livro: gera apenas a Edição Bilíngue a partir do PDF já compilado
                    bi_out_noop = output_path.with_name(f"{output_path.stem}_Bilingue_EN_PT-BR.pdf")
                    build_bilingual_study_pdf(source_pdf, output_path, output_path=bi_out_noop, start_page=start_p)
                    noop_bilingual = str(bi_out_noop)
                noop_report = {
                    **prev_report,
                    "book_id": book_id,
                    "output_pdf": str(output_path),
                    "bilingual_pdf": noop_bilingual,
                    "incremental": True,
                    "auto_incremental": True,
                    "auto_incremental_noop": True,
                    "only_pages": [],
                    "replaced_images_count": 0,
                    "tm_cache_entries": tm_total_entries,
                }
                if write_build_report:
                    brep_file.write_text(json.dumps(noop_report, indent=2, ensure_ascii=False), encoding="utf-8")
                return noop_report
            if not dirty_pages and prev_report.get("toc_sig") != toc_sig:
                only_pages_set = {1}
                auto_inc_triggered = True
            elif 1 <= len(dirty_pages) <= max(1, int(len(current_page_fps) * 0.75)):
                only_pages_set = set(dirty_pages)
                auto_inc_triggered = True

    if only_pages_set and not is_partial:
        if not output_path.exists() or output_path.stat().st_size == 0:
            # Modo incremental imediato mesmo antes de existir um build completo (útil para --pages, patch-pages e canary)
            doc = pymupdf.open(str(source_pdf))
            incremental_mode = True
            try:
                orig_page_labels = doc.get_page_labels() or []
            except Exception:
                orig_page_labels = []
        else:
            src_probe = pymupdf.open(str(source_pdf))
            out_probe = None
            try:
                out_probe = pymupdf.open(str(output_path))
                try:
                    orig_page_labels = src_probe.get_page_labels() or []
                except Exception:
                    orig_page_labels = []
                if len(src_probe) == len(out_probe):
                    incremental_mode = True
                    src_doc_for_incremental = src_probe
                    doc = out_probe
                    # Restaura as páginas solicitadas a partir do PDF original limpo
                    for p_restore in sorted(only_pages_set):
                        if 1 <= p_restore <= len(doc):
                            doc.insert_pdf(src_doc_for_incremental, from_page=p_restore - 1, to_page=p_restore - 1, start_at=p_restore - 1)
                            doc.delete_page(p_restore)
                else:
                    src_probe.close()
                    out_probe.close()
                    doc = pymupdf.open(str(source_pdf))
                    incremental_mode = True
                    try:
                        orig_page_labels = doc.get_page_labels() or []
                    except Exception:
                        orig_page_labels = []
            except Exception:
                src_probe.close()
                if out_probe is not None:
                    out_probe.close()
                doc = pymupdf.open(str(source_pdf))
                incremental_mode = True
                try:
                    orig_page_labels = doc.get_page_labels() or []
                except Exception:
                    orig_page_labels = []
    else:
        doc = pymupdf.open(str(source_pdf))
        try:
            orig_page_labels = doc.get_page_labels() or []
        except Exception:
            orig_page_labels = []

    try:
        archive = get_font_archive()

        # 1. Substitui imagens rasterizadas traduzidas (capa, diagramas, figuras)
        images_dir = project_dir / "images"
        images_manifest_path = images_dir / "images_manifest.json"
        replaced_images_count = 0

        if images_manifest_path.exists():
            img_manifest = json.loads(images_manifest_path.read_text(encoding="utf-8"))
            replaced_xrefs: set[int] = set()
            for img_entry in img_manifest.get("images", []):
                if not img_entry.get("has_translatable_text"):
                    continue
                if incremental_mode and only_pages_set and not any(p in only_pages_set for p in img_entry.get("pages", [])):
                    continue
                trans_file = img_entry.get("translated_file")
                if not trans_file:
                    continue
                trans_path = images_dir / trans_file
                img_pages = [int(p) for p in (img_entry.get("pages") or [])]
                if trans_path.exists() and img_pages:
                    xref = int(img_entry["xref"])
                    if xref in replaced_xrefs:
                        continue
                    pages_to_update = (
                        [p for p in img_pages if p in only_pages_set]
                        if (incremental_mode and only_pages_set)
                        else [img_pages[0]]
                    )
                    replaced_this_img = False
                    for target_pnum in pages_to_update:
                        if not (1 <= target_pnum <= len(doc)):
                            continue
                        page_obj = doc[target_pnum - 1]
                        # Em modo incremental, doc.insert_pdf() reatribui o xref da imagem na página recém-copiada;
                        # resolve o xref real caso o xref original não exista na página.
                        page_xrefs = [im[0] for im in page_obj.get_images(full=True)]
                        target_xref = xref
                        if target_xref not in page_xrefs and len(page_xrefs) == 1:
                            target_xref = page_xrefs[0]
                        elif target_xref not in page_xrefs and src_doc_for_incremental is not None:
                            # Compara dimensões/bbox com a página original para identificar o xref correspondente
                            orig_page = src_doc_for_incremental[target_pnum - 1]
                            orig_rects = orig_page.get_image_rects(xref)
                            if orig_rects:
                                o_r = orig_rects[0]
                                for cand_xref in page_xrefs:
                                    c_rects = page_obj.get_image_rects(cand_xref)
                                    if c_rects and abs(c_rects[0].x0 - o_r.x0) < 2.0 and abs(c_rects[0].y0 - o_r.y0) < 2.0:
                                        target_xref = cand_xref
                                        break
                        if target_xref in replaced_xrefs:
                            replaced_this_img = True
                            continue
                        try:
                            page_obj.replace_image(target_xref, filename=str(trans_path))
                            replaced_this_img = True
                            replaced_xrefs.add(target_xref)
                            if target_xref == xref:
                                # XObject compartilhado no documento: uma única substituição atualiza todas as páginas
                                break
                        except Exception:
                            pass
                    if replaced_this_img:
                        replaced_images_count += 1
                        if replaced_images_count % 25 == 0:
                            pymupdf.TOOLS.store_shrink(100)

        # 2. Agrupa blocos de texto por página e atualiza o cache de Memória de Tradução deste livro
        all_blocks = preloaded_blocks if preloaded_blocks is not None else load_all_project_blocks(book_id)
        tm_total_entries = update_tm_cache(all_blocks, pdf_stem=source_pdf.stem)
        blocks_by_page: Dict[int, List[Dict[str, Any]]] = {}
        for b in all_blocks:
            p_b = int(b["page"])
            if incremental_mode and only_pages_set and p_b not in only_pages_set:
                continue
            blocks_by_page.setdefault(p_b, []).append(b)

        typeset_stats = {"tier_1": 0, "tier_2_condensed": 0, "tier_3_scaled": 0, "total_blocks": 0, "min_scale": 1.0}

        for page_num, page_blocks in sorted(blocks_by_page.items()):
            page = doc[page_num - 1]

            # Coleta todas as bboxes de texto existentes na página (incluindo blocos travados como código/matemática
            # e spans SKIP não traduzidos como números de página inline no Sumário), EXCLUINDO blocos marcados como
            # [REDACT_ONLY] ou [REMOVE_WATERMARK] para que caixas apagadas/mescladas jamais travem blocos vizinhos!
            raw_dict = page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
            redacted_only_rects = [
                pymupdf.Rect(pb["bbox"])
                for pb in page_blocks
                if pb.get("translated_text") in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]")
            ]
            pb_rects = [pymupdf.Rect(pb["bbox"]) for pb in page_blocks]
            all_page_bboxes: List[List[float]] = []
            for rb in raw_dict.get("blocks", []):
                if rb.get("type") != 0:
                    continue
                rb_r = pymupdf.Rect(rb["bbox"])
                if not any(rb_r.intersects(rr) for rr in redacted_only_rects) and not any(rb_r.intersects(pr) for pr in pb_rects):
                    all_page_bboxes.append(list(rb["bbox"]))
                for r_ln in rb.get("lines", []):
                    for r_sp in r_ln.get("spans", []):
                        if not (r_sp.get("text") or "").strip() or not r_sp.get("bbox"):
                            continue
                        sp_r = pymupdf.Rect(r_sp["bbox"])
                        if any(sp_r.intersects(rr) for rr in redacted_only_rects):
                            continue
                        # Se um span isolado (ex: número de página '1', '17', '128' no Sumário) não está dentro de nenhum
                        # bloco traduzido, adiciona sua bbox exata para que o texto traduzido trave antes dele!
                        if not any(sp_r.intersects(pr) for pr in pb_rects):
                            all_page_bboxes.append([float(v) for v in r_sp["bbox"]])
            for pb in page_blocks:
                if pb.get("translated_text") in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]"):
                    continue
                if pb["bbox"] not in all_page_bboxes:
                    all_page_bboxes.append(pb["bbox"])

            # 2a. Preserva números gigantes decorativos de abertura de capítulo (ex: '1', '2' em cinza claro sz >= 70pt)
            # que ficam atrás do título do capítulo e seriam apagados pela redaction da bbox do título!
            bg_watermark_glyphs: List[Dict[str, Any]] = []
            redact_rects_for_page = [
                pymupdf.Rect(b.get("redact_bbox", b["bbox"]))
                for b in page_blocks
                if b.get("translated_text") != "[REMOVE_WATERMARK]"
            ]
            if page_num > 1:
                for rb in raw_dict.get("blocks", []):
                    if rb.get("type") != 0:
                        continue
                    for ln in rb.get("lines", []):
                        for sp in ln.get("spans", []):
                            sp_sz = float(sp.get("size", 0.0))
                            sp_txt = sp.get("text", "").strip()
                            if sp_sz >= 70.0 and sp_txt and len(sp_txt) <= 3:
                                sp_r = pymupdf.Rect(sp.get("bbox", (0, 0, 0, 0)))
                                if any(sp_r.intersects(rr) for rr in redact_rects_for_page):
                                    c_int = int(sp.get("color", 0))
                                    rgb = (
                                        ((c_int >> 16) & 255) / 255.0,
                                        ((c_int >> 8) & 255) / 255.0,
                                        (c_int & 255) / 255.0,
                                    )
                                    bg_watermark_glyphs.append({
                                        "origin": sp.get("origin", (sp_r.x0, sp_r.y1 - sp_sz * 0.15)),
                                        "bbox": sp_r,
                                        "text": sp_txt,
                                        "fontsize": sp_sz,
                                        "color": rgb,
                                    })

            # Coleta clusters matemáticos vetoriais inline (operadores grandes ∑/∫/∏/√ com limites,
            # símbolos de fontes matemáticas puras como ∂/∇/∞ e frações empilhadas com barra vetorial)
            # para impedir que redactions retangulares de parágrafos vizinhos apaguem glifos matemáticos!
            protected_math_clusters = collect_protected_inline_math_clusters(page, raw_dict)
            protected_math_rects_used: List[pymupdf.Rect] = []

            # Adiciona anotações de redaction sem preenchimento (fill=None) apenas nos blocos que serão substituídos
            watermark_rects: List[pymupdf.Rect] = []
            for b in page_blocks:
                src_plain = (b.get("source_text") or "").strip()
                trn_plain = (b.get("translated_text") or "").strip()
                # Na capa e folhas de rosto (páginas 1..5), se o texto traduzido é idêntico ao original
                # (ex: 'grokking', 'Machine', 'Learning', 'Luis G. Serrano', 'M A N N I N G'), preserva
                # os glifos originais da fonte display embutida — desde que nenhum outro bloco traduzido
                # da mesma página tenha redact_bbox colado a <2.0pt (o que apagaria seus glifos).
                if page_num <= 5 and src_plain and trn_plain == src_plain and "<" not in src_plain:
                    if page_num == 1:
                        b["skip_redact"] = True
                    else:
                        br = pymupdf.Rect(b["bbox"])
                        near_other = False
                        for ob in page_blocks:
                            if ob is b or ob.get("skip_redact"):
                                continue
                            osrc = (ob.get("source_text") or "").strip()
                            otrn = (ob.get("translated_text") or "").strip()
                            if osrc and otrn == osrc and "<" not in osrc:
                                continue
                            or_rect = pymupdf.Rect(ob.get("redact_bbox", ob["bbox"]))
                            if pymupdf.Rect(or_rect.x0 - 2.0, or_rect.y0 - 2.0, or_rect.x1 + 2.0, or_rect.y1 + 2.0).intersects(br):
                                near_other = True
                                break
                        if not near_other:
                            b["skip_redact"] = True
                if b.get("skip_redact"):
                    continue
                rx0, ry0, rx1, ry1 = b.get("redact_bbox", b["bbox"])
                if b.get("translated_text") == "[REMOVE_WATERMARK]":
                    w_rect = pymupdf.Rect(rx0 - 2.0, ry0 - 2.0, rx1 + 2.0, ry1 + 4.0)
                    watermark_rects.append(w_rect)
                    page.add_redact_annot(w_rect, fill=(1, 1, 1))
                elif b.get("translated_text") == "[REDACT_ONLY]":
                    page.add_redact_annot(pymupdf.Rect(rx0, ry0, rx1, ry1), fill=None)
                else:
                    # Encolhe verticalmente 1.2pt quando a caixa tem altura normal (>5pt) para que a redaction
                    # de uma linha jamais apague glifos de uma linha vizinha colada acima ou abaixo!
                    v_inset = 1.2 if (ry1 - ry0) > 5.0 else 0.0
                    r_rect = pymupdf.Rect(rx0 - 0.3, ry0 + v_inset, rx1 + 0.3, ry1 - v_inset)
                    # Nunca apaga operadores/símbolos matemáticos vetoriais inline (∑, ∫, ∏, √, ∂, ∇, ∞, frações)
                    # que não constam no texto traduzido do bloco — exceto se for apenas um micro-glifo no interior
                    # de prosa multilinha já reescrito em PT-BR (onde deixar o furo no meio causaria sobreposição visual).
                    prot_vals = " ".join(str(v) for v in (b.get("protected_tokens") or {}).values())
                    trn_for_math_chk = f"{trn_plain} {prot_vals}"
                    is_multiline_wide_prose = (
                        b.get("type", "PROSE") == "PROSE"
                        and int(b.get("orig_line_count", 1)) >= 2
                        and r_rect.height >= 20.0
                        and r_rect.width >= 120.0
                    )
                    interior_core = (
                        pymupdf.Rect(r_rect.x0 + 10.0, r_rect.y0 + 3.5, r_rect.x1 - 10.0, r_rect.y1 - 3.5)
                        if is_multiline_wide_prose
                        else None
                    )
                    block_holes = [
                        hr
                        for hr, hsyms in protected_math_clusters
                        if r_rect.intersects(hr)
                        and should_preserve_math_cluster(hsyms, trn_for_math_chk)
                        and not (
                            interior_core is not None
                            and hr.width <= 36.0
                            and hr.height <= 24.0
                            and interior_core.contains(hr)
                        )
                    ]
                    if block_holes:
                        protected_math_rects_used.extend(block_holes)
                        sub_rects = subtract_protected_rects(r_rect, block_holes)
                        if not sub_rects:
                            # Bloco 100% coberto por cluster matemático protegido: não redige nem redesenha por cima
                            b["skip_redact"] = True
                        else:
                            for sub_r in sub_rects:
                                page.add_redact_annot(sub_r, fill=None)
                    else:
                        page.add_redact_annot(r_rect, fill=None)

            # Aplica a remoção APENAS do texto, preservando 100% de imagens e gráficos vetoriais de fundo
            # Captura links ANTES de apply_redactions(), pois o PyMuPDF remove anotações /Link sobre texto redigido!
            pre_redact_links = [
                dict(lnk) for lnk in page.get_links() if lnk.get("from")
            ]
            pre_redact_link_rects = [pymupdf.Rect(lnk["from"]) for lnk in pre_redact_links]
            pre_redact_span_rects = [
                pymupdf.Rect(sp["bbox"])
                for rb in raw_dict.get("blocks", [])
                if rb.get("type") == 0
                for ln in rb.get("lines", [])
                for sp in ln.get("spans", [])
                if (sp.get("text") or "").strip() and sp.get("bbox")
            ]
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
            )
            page_light_fills = _strip_underlines_and_inline_pills(
                page,
                page_blocks,
                pre_redact_span_rects=pre_redact_span_rects,
                pre_redact_link_rects=pre_redact_link_rects,
                protected_math_rects=protected_math_rects_used,
            )

            # Cobre mini-ícones raster inline (<=24x24pt, ex.: ícone de engrenagem no meio de uma frase)
            # completamente embutidos no redact_bbox de um parágrafo PROSE traduzido, evitando que o ícone
            # na coordenada X original em inglês fique sobreposto às palavras traduzidas em PT-BR.
            prose_redact_rects = [
                pymupdf.Rect(b.get("redact_bbox", b["bbox"]))
                for b in page_blocks
                if b.get("type") == "PROSE"
                and not b.get("skip_redact")
                and not b.get("is_image_overlay")
                and b.get("translated_text") not in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]")
            ]
            if prose_redact_rects:
                for img_info in page.get_images(full=True):
                    ixref = img_info[0]
                    for ir in page.get_image_rects(ixref):
                        if ir.is_empty or ir.width > 24.0 or ir.height > 24.0:
                            continue
                        if any(pr.contains(ir) for pr in prose_redact_rects):
                            icon_bg = resolve_background_fill_rgb(ir, page_light_fills)
                            pad_ir = pymupdf.Rect(ir.x0 - 0.5, ir.y0 - 0.5, ir.x1 + 0.5, ir.y1 + 0.5)
                            page.draw_rect(pad_ir, color=icon_bg, fill=icon_bg)

            # Restaura números gigantes decorativos de capítulo no fundo (100% vetoriais na fonte original!)
            if bg_watermark_glyphs:
                with pymupdf.open(str(source_pdf)) as orig_wm_doc:
                    for bg_g in bg_watermark_glyphs:
                        bg_bbox = bg_g.get("bbox")
                        restored_vec = False
                        if bg_bbox is not None:
                            bg_r = pymupdf.Rect(bg_bbox) & page.rect
                            # Recorta abaixo do topo da primeira caixa redigida que intersecta o glifo gigante
                            # (descendentes vazios de fontes display >=70pt não devem copiar texto original abaixo!)
                            hit_rrs = [rr for rr in redact_rects_for_page if bg_r.intersects(rr)]
                            if hit_rrs:
                                min_rr_y0 = min(rr.y0 for rr in hit_rrs)
                                if min_rr_y0 > bg_r.y0 + 30.0:
                                    bg_r = pymupdf.Rect(bg_r.x0, bg_r.y0, bg_r.x1, min(bg_r.y1, min_rr_y0 - 1.5))
                            vis_rects = subtract_protected_rects(bg_r, redact_rects_for_page)
                            if vis_rects:
                                for vr in vis_rects:
                                    if vr.width >= 4.0 and vr.height >= 4.0:
                                        page.show_pdf_page(vr, orig_wm_doc, page_num - 1, clip=vr)
                                restored_vec = True
                        if not restored_vec:
                            page.insert_text(
                                bg_g["origin"],
                                bg_g["text"],
                                fontsize=bg_g["fontsize"],
                                fontname="tibo",
                                color=bg_g["color"],
                            )

            # Se houver marcas d'água removidas, cobre também o sublinhado vetorial e remove o hyperlink da marca d'água
            for w_rect in watermark_rects:
                w_bg = resolve_background_fill_rgb(w_rect, page_light_fills)
                page.draw_rect(w_rect, color=w_bg, fill=w_bg)
                for lnk in page.get_links():
                    if pymupdf.Rect(lnk.get("from", (0, 0, 0, 0))).intersects(w_rect):
                        page.delete_link(lnk)

            # 2b. Diagrama cada bloco traduzido em Português do Brasil guiado pelas barreiras vetoriais reais da página
            sync_dropcap_paragraph_scales(page_blocks)
            try:
                page_drawings = page.get_drawings()
            except Exception:
                page_drawings = []
            vec_obstacles = extract_page_vector_obstacles(page, drawings=page_drawings)
            partial_img_rects = [
                ir
                for im in page.get_images(full=True)
                for ir in page.get_image_rects(im[0])
                if ir.width < page.rect.width * 0.92 or ir.height < page.rect.height * 0.88
            ]
            all_page_fills: List[Tuple[pymupdf.Rect, Tuple[float, float, float]]] = list(page_light_fills)
            for d in page_drawings:
                dr = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
                fill = d.get("fill")
                if fill and len(fill) >= 3 and dr.width >= 10.0 and dr.height >= 8.0 and not (dr.width > page.rect.width * 0.92 and dr.height > page.rect.height * 0.88):
                    all_page_fills.append((dr, (float(fill[0]), float(fill[1]), float(fill[2]))))
            for pb in page_blocks:
                pb_r = pymupdf.Rect(pb["bbox"])
                if partial_img_rects and any(pb_r.intersects(ir) for ir in partial_img_rects):
                    pb["_in_raster_image"] = True
            equalize_sibling_box_scales(page_blocks, all_page_bboxes, page.rect, archive, vector_obstacles=vec_obstacles)
            # Páginas escaneadas: pinta o papel depois da extração de obstáculos vetoriais (não cria falsas paredes)
            # e antes de desenhar o PT-BR.
            _paint_scanned_ocr_paper_fills(page, page_blocks)
            for b in page_blocks:
                if b.get("erase_vector_drawings"):
                    er = b.get("erase_rect") or [b["bbox"][0] - 6.0, b["bbox"][1] - 4.0, b["bbox"][2] + 6.0, b["bbox"][3] + 4.0]
                    er_rect = pymupdf.Rect(er[0], er[1], er[2], er[3])
                    er_bg = resolve_background_fill_rgb(er_rect, all_page_fills)
                    page.draw_rect(
                        er_rect,
                        color=er_bg,
                        fill=er_bg,
                    )
                target_rect = compute_smart_target_rect(b, all_page_bboxes, page.rect, vector_obstacles=vec_obstacles)
                res = typeset_block_on_page(page, b, target_rect, archive)
                if b.get("index_letter_rule"):
                    bx0, by0, bx1, by1 = b["bbox"]
                    page.draw_line(
                        pymupdf.Point(bx0, by1 + 0.5),
                        pymupdf.Point(bx1, by1 + 0.5),
                        color=(0.76, 0.78, 0.80),
                        width=0.55,
                    )
                typeset_stats["total_blocks"] += 1
                typeset_stats["min_scale"] = min(typeset_stats["min_scale"], res["scale"])
                if res["tier"] == 1:
                    typeset_stats["tier_1"] += 1
                elif res["tier"] == 2:
                    typeset_stats["tier_2_condensed"] += 1
                else:
                    typeset_stats["tier_3_scaled"] += 1

            # 2c. Restaura hyperlinks externos (LINK_URI) removidos por apply_redactions (exceto marcas d'água)
            # e reancora todos sobre as novas coordenadas exatas em PT-BR
            def _link_key(uri_val: str, r_obj: pymupdf.Rect) -> Tuple[str, float, float, float, float]:
                return (uri_val, round(r_obj.x0, 1), round(r_obj.y0, 1), round(r_obj.x1, 1), round(r_obj.y1, 1))

            existing_uris = {
                _link_key(str(lnk.get("uri") or ""), pymupdf.Rect(lnk["from"]))
                for lnk in page.get_links()
                if lnk.get("kind") == pymupdf.LINK_URI and lnk.get("from")
            }
            for plnk in pre_redact_links:
                if plnk.get("kind") != pymupdf.LINK_URI or not plnk.get("uri"):
                    continue
                p_rect = pymupdf.Rect(plnk["from"])
                if any(p_rect.intersects(wr) for wr in watermark_rects):
                    continue
                key = _link_key(str(plnk.get("uri")), p_rect)
                if key not in existing_uris:
                    try:
                        page.insert_link({"kind": pymupdf.LINK_URI, "from": p_rect, "uri": str(plnk["uri"])})
                        existing_uris.add(key)
                    except Exception:
                        pass
            reanchor_page_hyperlinks(page)
            if page_num % 25 == 0:
                pymupdf.TOOLS.store_shrink(100)

        if is_partial:
            doc.select(list(range(start_p - 1, end_p)))

        # 3. Atualiza o Sumário / Bookmarks interativos (TOC) para Português do Brasil
        toc_path = project_dir / "toc.json"
        updated_toc_count = 0
        if toc_path.exists():
            toc_items = json.loads(toc_path.read_text(encoding="utf-8"))
            if toc_items:
                new_toc = []
                for item in toc_items:
                    p_item = int(item["page"])
                    if is_partial and not (start_p <= p_item <= end_p):
                        continue
                    mapped_page = (p_item - start_p + 1) if is_partial else p_item
                    title_pt = (item.get("title_pt_br") or item.get("title_en") or "").strip()
                    new_toc.append([int(item["level"]), title_pt, mapped_page])
                    if item.get("title_pt_br"):
                        updated_toc_count += 1
                if new_toc:
                    # Normaliza níveis de hierarquia do TOC (o PDF exige que o item 0 tenha nível 1 e que cada item suba no máximo +1)
                    min_lvl = new_toc[0][0]
                    if min_lvl > 1:
                        shift = min_lvl - 1
                        for entry in new_toc:
                            entry[0] = max(1, entry[0] - shift)
                    new_toc[0][0] = 1
                    for idx in range(1, len(new_toc)):
                        if new_toc[idx][0] > new_toc[idx - 1][0] + 1:
                            new_toc[idx][0] = new_toc[idx - 1][0] + 1
                    doc.set_toc(new_toc)

        # 4. Atualiza metadados XMP/Info com título em PT-BR, /Lang (pt-BR), /PageLabels e hyperlinks internos clicáveis!
        apply_pt_br_pdf_metadata(doc, manifest=manifest, page_blocks_p1=blocks_by_page.get(1))
        page_offset = (
            ensure_pdf_page_labels(doc, blocks_by_page=blocks_by_page, source_page_labels=orig_page_labels)
            if not is_partial
            else 0
        )
        internal_links_stats = activate_internal_book_links(
            doc,
            blocks_by_page=blocks_by_page,
            page_offset=page_offset,
            only_pages_set=only_pages_set,
        )
        if theme and theme.lower() not in ("default", "white", "none"):
            # Em build incremental sobre o PDF já compilado, só as páginas restauradas do original precisam do tema
            # (as demais já o receberam no build anterior; reaplicar empilharia retângulos duplicados).
            theme_scope = (
                set(only_pages_set)
                if (incremental_mode and src_doc_for_incremental is not None and only_pages_set)
                else None
            )
            apply_reading_theme_to_pdf(doc, theme=theme, only_pages=theme_scope)

        pymupdf.TOOLS.store_shrink(100)
        tmp_out = output_path.with_name(f".{output_path.stem}_{os.getpid()}.tmp.pdf")
        try:
            save_optimized_pdf(doc, tmp_out, subset_fonts=True)
        except Exception:
            if tmp_out.exists():
                tmp_out.unlink()
            raise
    finally:
        doc.close()
        if src_doc_for_incremental is not None:
            src_doc_for_incremental.close()
    tmp_out.replace(output_path)

    bilingual_pdf_path: Optional[str] = None
    if bilingual:
        bi_out = output_path.with_name(f"{output_path.stem}_Bilingue_EN_PT-BR.pdf")
        build_bilingual_study_pdf(source_pdf, output_path, output_path=bi_out, start_page=start_p)
        bilingual_pdf_path = str(bi_out)

    source_theme_sig = ""
    toc_sig = ""
    saved_fps: Dict[str, str] = {}
    if write_build_report:
        source_theme_sig, toc_sig, current_page_fps = (
            precomputed_sigs
            if precomputed_sigs is not None
            else _compute_project_page_fingerprints(
                project_dir, source_pdf, total_src_pages, all_blocks, theme=theme
            )
        )
        saved_fps = dict(current_page_fps)
        if (
            incremental_mode
            and only_pages_set
            and isinstance(prev_report, dict)
            and isinstance(prev_report.get("page_fingerprints"), dict)
            and prev_report.get("source_theme_sig") == source_theme_sig
        ):
            merged_fps = dict(prev_report["page_fingerprints"])
            for p_upd in only_pages_set:
                p_key = str(p_upd)
                if p_key in current_page_fps:
                    merged_fps[p_key] = current_page_fps[p_key]
            saved_fps = merged_fps

    build_report: Dict[str, Any] = {
        "book_id": book_id,
        "output_pdf": str(output_path),
        "output_pdf_size": int(output_path.stat().st_size) if output_path.is_file() else 0,
        "bilingual_pdf": bilingual_pdf_path,
        "incremental": incremental_mode,
        "auto_incremental": auto_inc_triggered,
        "only_pages": sorted(only_pages_set) if only_pages_set else None,
        "replaced_images_count": replaced_images_count,
        "updated_toc_entries": updated_toc_count,
        "tm_cache_entries": tm_total_entries,
        "typeset_stats": typeset_stats,
        "source_theme_sig": source_theme_sig,
        "toc_sig": toc_sig,
        "page_fingerprints": saved_fps,
    }
    if write_build_report:
        (project_dir / "build_report.json").write_text(
            json.dumps(build_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return build_report


def merge_projects_into_book(
    book_ids: List[str],
    output_path: Optional[Path] = None,
    only_translated_pages: bool = True,
) -> Dict[str, Any]:
    """
    Combina múltiplos projetos traduzidos (ex: capa/início, capítulos ou páginas avulsas do mesmo PDF original)
    em um único PDF consolidado em Português do Brasil!
    """
    if not book_ids:
        raise ValueError("Informe ao menos um book_id para combinar.")

    first_manifest = json.loads((WORK_DIR / book_ids[0] / "manifest.json").read_text(encoding="utf-8"))
    source_pdf = Path(first_manifest["source_pdf"])
    archive = get_font_archive()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = OUTPUT_DIR / f"{source_pdf.stem}_Consolidado_PT-BR.pdf"

    replaced_images = 0
    blocks_by_page: Dict[int, List[Dict[str, Any]]] = {}
    translated_pages_set = set()
    tmp_out = output_path.with_name(f".{output_path.stem}_{os.getpid()}.tmp.pdf")

    with pymupdf.open(str(source_pdf)) as doc:
        for bid in book_ids:
            pdir = WORK_DIR / bid
            m_data = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
            sp, ep = m_data.get("extracted_page_range", [1, 1])
            for pno in range(sp, ep + 1):
                translated_pages_set.add(pno)

            # Imagens traduzidas deste subprojeto
            img_man_path = pdir / "images" / "images_manifest.json"
            if img_man_path.exists():
                im_data = json.loads(img_man_path.read_text(encoding="utf-8"))
                for img_entry in im_data.get("images", []):
                    if not img_entry.get("has_translatable_text"):
                        continue
                    tfile = img_entry.get("translated_file")
                    img_pages = [int(p) for p in (img_entry.get("pages") or [])]
                    if tfile and img_pages and (pdir / "images" / tfile).exists():
                        xref = int(img_entry["xref"])
                        first_p = img_pages[0]
                        if 1 <= first_p <= len(doc):
                            try:
                                doc[first_p - 1].replace_image(xref, filename=str(pdir / "images" / tfile))
                                replaced_images += 1
                            except Exception:
                                pass

            # Blocos de texto deste subprojeto
            for b in load_all_project_blocks(bid):
                blocks_by_page.setdefault(int(b["page"]), []).append(b)

        for page_num, page_blocks in sorted(blocks_by_page.items()):
            page = doc[page_num - 1]
            raw_dict = page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
            all_page_bboxes: List[List[float]] = [
                list(rb["bbox"]) for rb in raw_dict.get("blocks", []) if rb.get("type") == 0
            ]
            for pb in page_blocks:
                if pb["bbox"] not in all_page_bboxes:
                    all_page_bboxes.append(pb["bbox"])

            watermark_rects: List[pymupdf.Rect] = []
            for b in page_blocks:
                rx0, ry0, rx1, ry1 = b.get("redact_bbox", b["bbox"])
                if b.get("translated_text") == "[REMOVE_WATERMARK]":
                    w_rect = pymupdf.Rect(rx0 - 2.0, ry0 - 2.0, rx1 + 2.0, ry1 + 4.0)
                    watermark_rects.append(w_rect)
                    page.add_redact_annot(w_rect, fill=(1, 1, 1))
                else:
                    r_rect = pymupdf.Rect(rx0 - 0.5, ry0 - 0.5, rx1 + 0.5, ry1 + 0.5)
                    page.add_redact_annot(r_rect, fill=None)

            pre_redact_span_rects = [
                pymupdf.Rect(sp["bbox"])
                for rb in raw_dict.get("blocks", [])
                if rb.get("type") == 0
                for ln in rb.get("lines", [])
                for sp in ln.get("spans", [])
                if (sp.get("text") or "").strip() and sp.get("bbox")
            ]
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
            )
            _strip_underlines_and_inline_pills(
                page, page_blocks, pre_redact_span_rects=pre_redact_span_rects
            )

            for w_rect in watermark_rects:
                page.draw_rect(w_rect, color=(1, 1, 1), fill=(1, 1, 1))
                for lnk in page.get_links():
                    if pymupdf.Rect(lnk.get("from", (0, 0, 0, 0))).intersects(w_rect):
                        page.delete_link(lnk)

            vec_obstacles = extract_page_vector_obstacles(page)
            for b in page_blocks:
                target_rect = compute_smart_target_rect(b, all_page_bboxes, page.rect, vector_obstacles=vec_obstacles)
                typeset_block_on_page(page, b, target_rect, archive)
            reanchor_page_hyperlinks(page)
            if page_num % 25 == 0:
                pymupdf.TOOLS.store_shrink(100)

        sorted_pages = sorted(translated_pages_set)
        if only_translated_pages and len(sorted_pages) < len(doc):
            doc.select([p - 1 for p in sorted_pages])

        # Consolida TOC em PT-BR a partir dos toc.json dos projetos mesclados
        merged_toc_entries: Dict[int, Dict[str, Any]] = {}
        for bid in book_ids:
            toc_p = WORK_DIR / bid / "toc.json"
            if toc_p.exists():
                try:
                    for item in json.loads(toc_p.read_text(encoding="utf-8")):
                        idx = int(item["index"])
                        prev = merged_toc_entries.get(idx)
                        if prev is None or (item.get("title_pt_br") and not prev.get("title_pt_br")):
                            merged_toc_entries[idx] = item
                except Exception:
                    pass
        if merged_toc_entries:
            page_map = {orig_p: new_i + 1 for new_i, orig_p in enumerate(sorted_pages)} if only_translated_pages else None
            new_toc = []
            for idx in sorted(merged_toc_entries.keys()):
                item = merged_toc_entries[idx]
                p_item = int(item["page"])
                if page_map is not None:
                    if p_item not in page_map:
                        continue
                    p_item = page_map[p_item]
                title_pt = (item.get("title_pt_br") or item.get("title_en") or "").strip()
                new_toc.append([int(item["level"]), title_pt, p_item])
            if new_toc:
                new_toc[0][0] = 1
                for i in range(1, len(new_toc)):
                    if new_toc[i][0] > new_toc[i - 1][0] + 1:
                        new_toc[i][0] = new_toc[i - 1][0] + 1
                doc.set_toc(new_toc)

        apply_pt_br_pdf_metadata(doc, manifest=first_manifest, page_blocks_p1=blocks_by_page.get(1))
        try:
            save_optimized_pdf(doc, tmp_out, subset_fonts=True)
        except Exception:
            if tmp_out.exists():
                tmp_out.unlink()
            raise
    tmp_out.replace(output_path)
    return {
        "action": "merge",
        "merged_projects": book_ids,
        "translated_pages_included": sorted_pages,
        "replaced_images": replaced_images,
        "output_pdf": str(output_path),
    }

