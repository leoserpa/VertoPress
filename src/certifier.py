"""
Certificador Editorial em Comando Único (`vertopress certify`):

Executa a cadeia completa de autocura, validação estrita por lote (`check-batch`),
renderização fechada e auditoria de diagramas (`check-images`), compilação PDF,
varredura de blocos residuais extraíveis (`fix-residual`) e auditoria bloqueante
pós-build (`audit --strict`), emitindo o selo `"CERTIFIED"` somente quando 100%
dos portões aprovam com zero defeitos estruturais ou linguísticos.
"""
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from .code_comment_translator import audit_and_fix_code_comments
from .config import OUTPUT_DIR, WORK_DIR
from .image_auditor import audit_project_images
from .image_editor import render_translated_images
from .image_pipeline import sync_duplicate_image_translations
from .index_sorter import sort_project_index_pt_br
from .layout_doctor import diagnose_and_heal_project_layout
from .pdf_builder import build_translated_pdf
from .proof_sheet import generate_editorial_proof_sheet
from .residual_fixer import scan_and_extract_residual_blocks
from .terminology_harmonizer import analyze_terminology_consistency
from .title_synchronizer import audit_toc_bookmarks, synchronize_book_titles
from .tm_store import _atomic_write_json
from .verifier import audit_project_quality, verify_single_batch
from .verifier_linguistics import sync_prose_figure_ui_coherence


def _resolve_existing_compiled_pdf(project_dir: Path, source_pdf: Path) -> Optional[Path]:
    brep_path = project_dir / "build_report.json"
    if brep_path.is_file():
        try:
            raw_out = str(json.loads(brep_path.read_text(encoding="utf-8")).get("output_pdf") or "").strip()
            if raw_out:
                cand = Path(raw_out)
                if cand.is_file():
                    return cand
        except (OSError, json.JSONDecodeError):
            pass
    cand_default = OUTPUT_DIR / f"{source_pdf.stem}_PT-BR.pdf"
    if cand_default.is_file():
        return cand_default
    return None


def certify_project(
    book_id: str,
    *,
    output_path: Optional[Path] = None,
    scan_rendered_images: bool = True,
    allow_residual: bool = False,
    auto_build: bool = True,
    generate_proofs: bool = True,
) -> Dict[str, Any]:
    """
    Executa o pipeline fechado de certificação editorial em 5 estágios sobre `work/<book_id>`
    e persiste `work/<book_id>/certification_report.json` com fila única de reparo (`repair_queue`).
    """
    project_dir = WORK_DIR / book_id
    manifest_path = project_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Projeto não encontrado: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_pdf = Path(str(manifest.get("source_pdf") or ""))

    # Estágio 1: Autocura estrutural, clones de imagem, terminologia, comentários, títulos e índice
    clones_sync = sync_duplicate_image_translations(book_id)
    doctor_res = diagnose_and_heal_project_layout(book_id, auto_fix=True)
    terms_res = analyze_terminology_consistency(book_id, auto_harmonize=True)
    comments_res = audit_and_fix_code_comments(book_id, auto_fix=True)
    titles_res = synchronize_book_titles(book_id, auto_fix=True)
    index_sort_res = sort_project_index_pt_br(book_id, skip_if_sorted=True)
    toc_qa = audit_toc_bookmarks(book_id)
    # As regiões das imagens recebem polimento/glossário primeiro; só então a prosa copia o rótulo canônico final.
    img_preflight_fix = audit_project_images(book_id, scan_rendered=False, auto_fix=True)
    ui_sync_res = sync_prose_figure_ui_coherence(book_id, auto_fix=True)

    # Estágio 2: Portão estrito lote a lote (`check-batch` estrito em 100% dos lotes)
    batches_dir = project_dir / "batches"
    batch_files = sorted(batches_dir.glob("batch_*.json"))
    failed_batches: List[Dict[str, Any]] = []
    all_mqm_items: List[Dict[str, Any]] = []
    total_mqm_items_count = 0
    missing_translations_total = 0

    for bp in batch_files:
        b_rep = verify_single_batch(book_id, bp.name, auto_fix=True, strict=True)
        missing_cnt = len(b_rep.get("missing_translations", []))
        missing_translations_total += missing_cnt
        batch_mqm_list = b_rep.get("mqm_refine_queue", [])
        total_mqm_items_count += int(b_rep.get("mqm_refine_queue_count", len(batch_mqm_list)))
        for mqm_item in batch_mqm_list:
            all_mqm_items.append({"batch": bp.name, **mqm_item})
        if b_rep.get("status") != "PASSED":
            failed_batches.append({
                "batch": bp.name,
                "missing_translations_count": missing_cnt,
                "untranslated_echo_count": b_rep.get("untranslated_echo_warnings_count", 0),
                "residual_english_count": b_rep.get("residual_english_warnings_count", 0),
                "english_step_heading_count": b_rep.get("english_step_heading_warnings_count", 0),
                "math_invariance_count": b_rep.get("math_invariance_warnings_count", 0),
                "phantom_style_count": b_rep.get("phantom_style_warnings_count", 0),
                "omission_count": b_rep.get("omission_warnings_count", 0),
                "acronym_count": b_rep.get("acronym_warnings_count", 0),
                "glossary_compliance_count": b_rep.get("glossary_compliance_warnings_count", 0),
                "toc_corrupted_count": b_rep.get("toc_corrupted_warnings_count", 0),
                "mqm_refine_queue_count": b_rep.get("mqm_refine_queue_count", 0),
            })

    # Estágio 3: Renderização em loop fechado de diagramas + auditoria de imagens (`check-images`)
    render_res = render_translated_images(book_id)
    img_qa = audit_project_images(book_id, scan_rendered=scan_rendered_images)

    # Estágio 4: Compilação PDF (ou validação do PDF existente quando `auto_build=False`) + varredura `fix-residual`
    resolved_out = Path(output_path).resolve() if output_path else None
    reused_existing_pdf = False
    if auto_build:
        build_res = build_translated_pdf(book_id, output_path=resolved_out, auto_incremental=True)
        compiled_pdf = Path(build_res["output_pdf"])
    else:
        existing_pdf = resolved_out if resolved_out is not None else _resolve_existing_compiled_pdf(project_dir, source_pdf)
        if existing_pdf is None or not existing_pdf.is_file():
            raise FileNotFoundError(
                f"PDF compilado não encontrado para certificação com --no-build: {existing_pdf or project_dir}"
            )
        compiled_pdf = existing_pdf
        reused_existing_pdf = True

    residual_scan = scan_and_extract_residual_blocks(
        book_id,
        pdf_path=str(compiled_pdf),
        extract=False,
    )
    extractable_blocks_count = int(residual_scan.get("extractable_blocks_count", 0))

    # Estágio 5: Auditoria bloqueante pós-build (`audit --strict`) apontada para `compiled_pdf`
    audit_res = audit_project_quality(
        book_id,
        strict_compiled_pdf=True,
        scan_rendered_images=False,
        fail_on_mixed_boxes=not allow_residual,
        compiled_pdf_path=compiled_pdf,
    )
    proof_sheet_path: Optional[str] = None
    if generate_proofs and compiled_pdf.is_file():
        proof_res = generate_editorial_proof_sheet(
            book_id,
            translated_pdf_path=compiled_pdf,
            stratified=True,
        )
        proof_sheet_path = proof_res.get("html_proof_sheet")

    cqa = audit_res.get("compiled_pdf_qa", {})
    index_qa = audit_res.get("index_qa", {})
    untranslated_toc_cnt = int(toc_qa.get("untranslated_bookmarks_count", 0))
    blocking_gates: List[str] = []
    if not batch_files:
        blocking_gates.append("no_batches_found")
    if failed_batches:
        blocking_gates.append("batch_verification_failed")
    if img_qa.get("status") != "PASSED" or int(img_qa.get("hard_errors_count", 0)) > 0:
        blocking_gates.append("image_quality_failed")
    if not allow_residual and untranslated_toc_cnt > 0:
        blocking_gates.append("untranslated_toc_bookmarks")
    if index_qa.get("status") in ("UNSORTED", "MISSING_LOCATORS"):
        blocking_gates.append("unsorted_or_corrupted_index")
    if not allow_residual and extractable_blocks_count > 0:
        blocking_gates.append("extractable_residual_english")
    if not cqa.get("checked"):
        blocking_gates.append("compiled_pdf_missing")
    if audit_res.get("status") != "PASSED":
        blocking_gates.append("compiled_pdf_audit_failed")

    status = "CERTIFIED" if not blocking_gates else "FAILED"
    extraction_health = manifest.get("extraction_health", {})

    code_comments_fixed = (
        int(comments_res.get("false_positives_neutralized_count", 0))
        + int(comments_res.get("duplicate_markers_stripped_count", 0))
        + int(comments_res.get("pt_br_fixes_count", 0))
    )
    titles_synchronized = (
        int(titles_res.get("running_header_updates_count", 0))
        + int(titles_res.get("heading_updates_count", 0))
        + int(titles_res.get("prose_xref_updates_count", 0))
        + int(titles_res.get("toc_json_updates_count", 0))
    )

    sim_section = audit_res.get("typesetting_simulation", {})
    sqa_section = audit_res.get("semantic_and_layout_qa", {})
    affected_pages_set: set[int] = set()
    for p in residual_scan.get("extractable_pages", []):
        if isinstance(p, int) or (isinstance(p, str) and p.isdigit()):
            affected_pages_set.add(int(p))
    for p in (cqa.get("residual_english", {}) or {}).get("mixed_box_pages", []):
        if isinstance(p, int) or (isinstance(p, str) and p.isdigit()):
            affected_pages_set.add(int(p))
    for item in (
        img_qa.get("mixed_english", [])
        + img_qa.get("rendered_english", [])
        + img_qa.get("number_mismatches", [])
        + img_qa.get("duplicate_words", [])
        + img_qa.get("span_markup", [])
        + img_qa.get("ui_widget_loss", [])
        + render_res.get("collision_alerts", [])
    ):
        for p in item.get("pages", []) or []:
            if isinstance(p, int):
                affected_pages_set.add(p)
    for key in (
        "glyph_overlaps_sample",
        "vector_text_overlaps_sample",
        "stroke_crossings_sample",
        "margin_overflows_sample",
        "broken_running_headers_sample",
        "untranslated_headings_sample",
        "lost_math_symbols_sample",
        "math_zone_pixel_damages_sample",
        "emptied_colored_boxes_sample",
        "horizontal_alignment_drifts_sample",
    ):
        for item in cqa.get(key, []) or []:
            if isinstance(item, dict) and item.get("page"):
                affected_pages_set.add(int(item["page"]))
    for oc in sim_section.get("sample_over_compressed", []) or []:
        if oc.get("page") and float(oc.get("scale", 1.0)) < 0.72:
            affected_pages_set.add(int(oc["page"]))
    for pf in sqa_section.get("prose_figure_coherence_sample", []) or []:
        if isinstance(pf, dict) and pf.get("page"):
            affected_pages_set.add(int(pf["page"]))
    for mqm in all_mqm_items:
        bid_m = re.match(r"^p(\d+)_", str(mqm.get("block_id") or ""))
        if bid_m:
            affected_pages_set.add(int(bid_m.group(1)))

    affected_pages = sorted(p for p in affected_pages_set if p > 0)
    recommended_commands: List[str] = []
    if extractable_blocks_count > 0:
        recommended_commands.append(f"vertopress fix-residual {book_id} --extract")
    if int(img_qa.get("hard_errors_count", 0)) > 0 or int(render_res.get("collision_alerts_count", 0)) > 0:
        recommended_commands.append(f"vertopress render-images {book_id}")
    if affected_pages:
        pages_csv = ",".join(str(p) for p in affected_pages[:40])
        recommended_commands.append(f"vertopress patch-pages {book_id} --pages {pages_csv}")

    report: Dict[str, Any] = {
        "action": "certify",
        "book_id": book_id,
        "status": status,
        "quality_score": audit_res.get("quality_score", 0.0),
        "output_pdf": str(compiled_pdf),
        "reused_existing_pdf": reused_existing_pdf,
        "html_proof_sheet": proof_sheet_path,
        "blocking_gates": blocking_gates,
        "gates_summary": {
            "extraction_health_status": extraction_health.get("status", "HEALTHY"),
            "unextracted_prose_leaks_count": extraction_health.get("unextracted_prose_leaks_count", 0),
            "batches_total": len(batch_files),
            "batches_passed": len(batch_files) - len(failed_batches),
            "batches_failed": len(failed_batches),
            "missing_translations_count": missing_translations_total,
            "toc_bookmarks_status": toc_qa.get("status", "NO_TOC"),
            "untranslated_toc_bookmarks_count": untranslated_toc_cnt,
            "index_audit_status": index_qa.get("status", "NO_INDEX"),
            "images_rendered": render_res.get("rendered_count", 0),
            "image_collision_alerts_count": render_res.get("collision_alerts_count", 0),
            "image_audit_status": img_qa.get("status", "PASSED"),
            "image_hard_errors_count": int(img_qa.get("hard_errors_count", 0)),
            "extractable_residual_blocks_count": extractable_blocks_count,
            "compiled_pdf_checked": bool(cqa.get("checked")),
            "compiled_pdf_audit_status": audit_res.get("status", "FAILED"),
        },
        "auto_healed_summary": {
            "clones_synced": clones_sync.get("clones_synced", 0),
            "layout_issues_healed": doctor_res.get("total_issues_found", 0),
            "terminology_harmonized_blocks": terms_res.get("harmonized_blocks_count", 0),
            "terminology_harmonized_image_regions": terms_res.get("harmonized_image_regions_count", 0),
            "code_comments_fixed": code_comments_fixed,
            "titles_synchronized": titles_synchronized,
            "ui_terms_synced": ui_sync_res.get("synced_ui_terms_count", 0),
            "image_regions_auto_fixed": img_preflight_fix.get("auto_fixed_regions_count", 0),
            "index_sort_status": index_sort_res.get("status", "NO_INDEX_PAGES_FOUND"),
        },
        "repair_queue": {
            "failed_batches": failed_batches,
            "mqm_refine_queue_count": total_mqm_items_count,
            "mqm_refine_queue": all_mqm_items[:150],
            "over_compressed_count": sim_section.get("over_compressed_count", 0),
            "over_compressed_blocks": sim_section.get("sample_over_compressed", []),
            "untranslated_toc_bookmarks_count": untranslated_toc_cnt,
            "untranslated_toc_bookmarks": toc_qa.get("untranslated_bookmarks", [])[:40],
            "index_qa": index_qa,
            "extractable_residual_blocks_count": extractable_blocks_count,
            "extractable_residual_pages": residual_scan.get("extractable_pages", []),
            "extractable_residual_sample": residual_scan.get("sample_blocks", []),
            "image_hard_errors_count": int(img_qa.get("hard_errors_count", 0)),
            "image_collision_alerts": render_res.get("collision_alerts", [])[:25],
            "image_mixed_english": img_qa.get("mixed_english", [])[:20],
            "image_rendered_english": img_qa.get("rendered_english", [])[:20],
            "image_number_mismatches": img_qa.get("number_mismatches", [])[:20],
            "image_duplicate_words": img_qa.get("duplicate_words", [])[:20],
            "image_span_markup": img_qa.get("span_markup", [])[:20],
            "image_ui_widget_loss": img_qa.get("ui_widget_loss", [])[:20],
            "prose_figure_coherence_warnings": sqa_section.get("prose_figure_coherence_sample", []),
            "cross_chapter_terminology_drifts_count": sqa_section.get("cross_chapter_terminology_drifts_count", 0),
            "cross_chapter_terminology_drifts": sqa_section.get("cross_chapter_terminology_drifts_sample", []),
            "affected_pages": affected_pages,
            "recommended_commands": recommended_commands,
            "compiled_pdf_defects": {
                "glyph_overlaps_count": cqa.get("glyph_overlaps_count", 0),
                "vector_text_overlaps_count": cqa.get("vector_text_overlaps_count", 0),
                "stroke_crossings_count": cqa.get("stroke_crossings_count", 0),
                "margin_overflows_count": cqa.get("margin_overflows_count", 0),
                "horizontal_alignment_drifts_count": cqa.get("horizontal_alignment_drifts_count", 0),
                "broken_running_headers_count": cqa.get("broken_running_headers_count", 0),
                "untranslated_headings_count": cqa.get("untranslated_headings_count", 0),
                "lost_math_symbols_count": cqa.get("lost_math_symbols_count", 0),
                "math_zone_pixel_damages_count": cqa.get("math_zone_pixel_damages_count", 0),
                "emptied_colored_boxes_count": cqa.get("emptied_colored_boxes_count", 0),
                "mixed_box_pages_count": cqa.get("mixed_box_pages_count", 0),
            },
        },
    }

    repair_pack_file = project_dir / "repair_pack.json"
    if status != "CERTIFIED":
        _atomic_write_json(
            repair_pack_file,
            {
                "book_id": book_id,
                "status": status,
                "blocking_gates": blocking_gates,
                "repair_queue": report["repair_queue"],
            },
        )
        report["repair_pack_path"] = str(repair_pack_file)
    else:
        if repair_pack_file.is_file():
            repair_pack_file.unlink()
        report["repair_pack_path"] = None

    report_path = project_dir / "certification_report.json"
    _atomic_write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report
