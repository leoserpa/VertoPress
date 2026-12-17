#!/usr/bin/env python3
"""
CLI Unificada do Tradutor Editorial de Livros Técnicos em PDF (EN -> PT-BR).
Operado 100% pelo Antigravity sem necessidade de chaves de API pagas externas.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import pymupdf

from src.certifier import certify_project
from src.code_comment_translator import audit_and_fix_code_comments
from src.config import WORK_DIR
from src.image_auditor import audit_project_images
from src.image_editor import render_translated_images
from src.image_pipeline import (
    extract_pdf_images,
    inject_glossary_into_images_manifest,
    sync_duplicate_image_translations,
)
from src.index_sorter import sort_project_index_pt_br
from src.layout_doctor import diagnose_and_heal_project_layout
from src.pdf_builder import build_translated_pdf, merge_projects_into_book, sync_global_tm_cache
from src.pdf_extractor import extract_pdf_project
from src.proof_sheet import generate_editorial_proof_sheet
from src.residual_fixer import apply_residual_queue, scan_and_extract_residual_blocks
from src.terminology_harmonizer import analyze_terminology_consistency
from src.title_synchronizer import synchronize_book_titles
from src.verifier import audit_project_quality, verify_project, verify_single_batch
from src.visual_diff_auditor import run_full_book_visual_diff_audit


def _parse_page_list(pages_str: Optional[str]) -> Optional[list]:
    if not pages_str:
        return None
    pages = set()
    for part in pages_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            p1, p2 = part.split("-", 1)
            i1, i2 = int(p1.strip()), int(p2.strip())
            if i1 < 1 or i2 < i1:
                raise ValueError(f"Intervalo de páginas inválido: '{part}' (esperado inicio <= fim e >= 1).")
            for p in range(i1, i2 + 1):
                pages.add(p)
        else:
            ip = int(part)
            if ip < 1:
                raise ValueError(f"Número de página inválido: '{part}' (deve ser >= 1).")
            pages.add(ip)
    return sorted(pages) if pages else None


def _parse_page_range(pages_str: Optional[str]) -> Optional[Tuple[int, int]]:
    if not pages_str:
        return None
    if "-" in pages_str:
        p1, p2 = pages_str.split("-", 1)
        i1, i2 = int(p1.strip()), int(p2.strip())
        if i1 < 1 or i2 < i1:
            raise ValueError(f"Intervalo de páginas inválido: '{pages_str}' (esperado inicio <= fim e >= 1).")
        return (i1, i2)
    p = int(pages_str.strip())
    if p < 1:
        raise ValueError(f"Número de página inválido: '{pages_str}' (deve ser >= 1).")
    return (p, p)


def _resolve_chapter_page_range(pdf_path: Path, chapter_query: str) -> Tuple[int, int, str]:
    """
    Resolve o intervalo de páginas (start_page, end_page) de um capítulo pelo número ou título no TOC do PDF.
    """
    with pymupdf.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        toc = doc.get_toc(simple=True)

    level1 = [(idx, item[1].strip(), int(item[2])) for idx, item in enumerate(toc) if item[0] == 1]
    if not level1:
        raise ValueError("O PDF não possui entradas de nível 1 no Sumário (TOC). Use --pages X-Y.")

    q = chapter_query.strip().lower()
    for i, (_, title, start_p) in enumerate(level1):
        end_p = (level1[i + 1][2] - 1) if (i + 1 < len(level1)) else total_pages
        end_p = max(start_p, end_p)
        # Verifica match por índice ("1", "2"), prefixo ("1.", "chapter 1") ou substring ("preface", "introduction")
        if (
            q == str(i)
            or title.lower().startswith(f"{q}.")
            or title.lower().startswith(f"chapter {q}")
            or q in title.lower()
        ):
            return (start_p, end_p, title)

    raise ValueError(f"Capítulo '{chapter_query}' não encontrado no TOC. Use 'cli.py chapters <pdf>' para listar.")


def cmd_chapters(args: argparse.Namespace) -> None:
    pdf_path = Path(args.pdf_path).resolve()
    with pymupdf.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        toc = doc.get_toc(simple=True)

    level1 = [(idx, item[1].strip(), int(item[2])) for idx, item in enumerate(toc) if item[0] == 1]
    chapters = []
    for i, (_, title, start_p) in enumerate(level1):
        end_p = (level1[i + 1][2] - 1) if (i + 1 < len(level1)) else total_pages
        chapters.append({
            "chapter_index": i,
            "title": title,
            "start_page": start_p,
            "end_page": max(start_p, end_p),
            "page_count": max(1, end_p - start_p + 1),
        })
    print(json.dumps({"pdf": str(pdf_path), "total_pages": total_pages, "chapters": chapters}, indent=2, ensure_ascii=False))


def cmd_extract(args: argparse.Namespace) -> None:
    pdf_path = Path(args.pdf_path).resolve()
    chapter_title = None
    if getattr(args, "chapter", None):
        start_p, end_p, chapter_title = _resolve_chapter_page_range(pdf_path, args.chapter)
        page_range = (start_p, end_p)
    else:
        page_range = _parse_page_range(args.pages)
    use_vision: Optional[bool] = None
    if getattr(args, "vision", False):
        use_vision = True
    elif getattr(args, "no_vision", False):
        use_vision = False
    manifest = extract_pdf_project(pdf_path, book_id=args.book_id, page_range=page_range, use_vision=use_vision)
    book_id = manifest["book_id"]
    img_manifest = extract_pdf_images(pdf_path, book_id=book_id, page_range=page_range)
    preflight_doc = diagnose_and_heal_project_layout(book_id, auto_fix=True, preflight=True)
    glossary_enriched_images = inject_glossary_into_images_manifest(book_id)
    ext_health = manifest.get("extraction_health", {})

    summary = {
        "action": "extract",
        "book_id": book_id,
        "work_dir": str(WORK_DIR / book_id),
        "total_pages": manifest["total_pages"],
        "extracted_page_range": manifest["extracted_page_range"],
        "total_translatable_blocks": manifest["total_translatable_blocks"],
        "total_batches": manifest["total_batches"],
        "toc_entries": manifest["toc_entries"],
        "protected_elements_preserved": manifest["protected_elements_preserved"],
        "total_unique_images": img_manifest["total_unique_images"],
        "translatable_images_count": img_manifest["translatable_images_count"],
        "glossary_enriched_images": glossary_enriched_images,
        "preflight_healed_count": (
            len(preflight_doc.get("preflight_merged_splits", []))
            + len(preflight_doc.get("centered_prose_fixes", []))
            + len(preflight_doc.get("image_center_align_fixes", []))
        ),
        "unextracted_prose_leaks_count": int(ext_health.get("unextracted_prose_leaks_count", 0)),
        "extraction_health": ext_health,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def cmd_status(args: argparse.Namespace) -> None:
    project_dir = WORK_DIR / args.book_id
    if not project_dir.exists():
        print(f"Erro: Projeto '{args.book_id}' não encontrado em {WORK_DIR}", file=sys.stderr)
        sys.exit(1)

    batches_dir = project_dir / "batches"
    total_b = 0
    done_b = 0
    batch_statuses = []

    for bp in sorted(batches_dir.glob("batch_*.json")):
        data = json.loads(bp.read_text(encoding="utf-8"))
        blocks = data.get("blocks", [])
        tr = sum(1 for b in blocks if b.get("translated_text") and str(b["translated_text"]).strip())
        total_b += len(blocks)
        done_b += tr
        batch_statuses.append({
            "file": bp.name,
            "translated": tr,
            "total": len(blocks),
            "complete": tr == len(blocks),
        })

    img_manifest_path = project_dir / "images" / "images_manifest.json"
    total_img_reg = 0
    done_img_reg = 0
    if img_manifest_path.exists():
        idata = json.loads(img_manifest_path.read_text(encoding="utf-8"))
        for img in idata.get("images", []):
            for r in img.get("regions", []):
                total_img_reg += 1
                if r.get("translated_text") and str(r["translated_text"]).strip():
                    done_img_reg += 1

    status = {
        "book_id": args.book_id,
        "text_blocks": {"translated": done_b, "total": total_b, "percent": round(done_b / max(total_b, 1) * 100, 1)},
        "image_regions": {"translated": done_img_reg, "total": total_img_reg},
        "batches": batch_statuses,
    }
    print(json.dumps(status, indent=2, ensure_ascii=False))


def cmd_render_images(args: argparse.Namespace) -> None:
    only_pages = _parse_page_list(getattr(args, "pages", None))
    sync_res = None
    if bool(getattr(args, "sync_clones", False)):
        from src.image_pipeline import sync_duplicate_image_translations

        sync_res = sync_duplicate_image_translations(args.book_id)
    res = render_translated_images(args.book_id, only_pages=only_pages)
    payload = {"action": "render-images", "book_id": args.book_id, **res}
    if sync_res is not None:
        payload["clones_sync"] = sync_res
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def cmd_build(args: argparse.Namespace) -> None:
    from src.verifier import (
        scan_compiled_pdf_for_glyph_overlaps,
        scan_compiled_pdf_for_margin_overflows,
    )
    from src.verifier_pdf_scans import (
        scan_compiled_pdf_for_residual_english,
        scan_compiled_pdf_for_stroke_and_box_crossings,
    )

    only_pages = _parse_page_list(getattr(args, "pages", None))
    bilingual = bool(getattr(args, "bilingual", False))
    theme = getattr(args, "theme", None)
    chunk_size = int(getattr(args, "chunk_size", 0) or 0)
    if chunk_size < 0:
        raise ValueError("--chunk-size deve ser >= 0.")

    if bool(getattr(args, "optimize_existing", False)):
        from src.config import OUTPUT_DIR
        from src.pdf_postprocess import optimize_existing_pdf_file

        project_dir = WORK_DIR / args.book_id
        brep_path = project_dir / "build_report.json"
        target_pdf: Optional[Path] = Path(args.output).resolve() if getattr(args, "output", None) else None
        if target_pdf is None and brep_path.is_file():
            try:
                raw_out = str(json.loads(brep_path.read_text(encoding="utf-8")).get("output_pdf") or "").strip()
                if raw_out:
                    target_pdf = Path(raw_out)
            except (OSError, json.JSONDecodeError):
                target_pdf = None
        if target_pdf is None:
            mdata = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
            src_stem = Path(str(mdata.get("source_pdf") or args.book_id)).stem
            target_pdf = OUTPUT_DIR / f"{src_stem}_PT-BR.pdf"
        opt_res = optimize_existing_pdf_file(target_pdf)
        if brep_path.is_file():
            try:
                brep_data = json.loads(brep_path.read_text(encoding="utf-8"))
                if Path(str(brep_data.get("output_pdf") or "")).resolve() == target_pdf.resolve():
                    brep_data["output_pdf_size"] = opt_res["after_bytes"]
                    brep_path.write_text(json.dumps(brep_data, indent=2, ensure_ascii=False), encoding="utf-8")
            except (OSError, json.JSONDecodeError):
                pass
        print(json.dumps({"action": "build", "mode": "optimize_existing", "book_id": args.book_id, **opt_res}, indent=2, ensure_ascii=False))
        return

    # 1. Propaga traduções de figuras repetidas (`image_sha256`) e, no build completo, aplica autocura estrutural e harmonização terminológica ANTES de renderizar PNGs
    clones_sync = sync_duplicate_image_translations(args.book_id)
    ver_res: Optional[Dict[str, Any]] = None
    if not only_pages:
        diagnose_and_heal_project_layout(args.book_id, auto_fix=True)
        analyze_terminology_consistency(args.book_id, auto_harmonize=True)
        audit_and_fix_code_comments(args.book_id, auto_fix=True)
        synchronize_book_titles(args.book_id, auto_fix=True)
        sort_project_index_pt_br(args.book_id, skip_if_sorted=True)
        ver_res = verify_project(args.book_id, auto_fix_pt_br=True, render_sample_pages=False)

    # 2. Renderiza as imagens traduzidas (já com rótulos harmonizados) antes de montar o PDF
    img_res = render_translated_images(args.book_id, only_pages=only_pages)
    out_path = Path(args.output).resolve() if args.output else None

    if chunk_size > 0 and not only_pages:
        import shutil
        from src.config import OUTPUT_DIR

        project_dir = WORK_DIR / args.book_id
        manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
        source_pdf = Path(manifest["source_pdf"])
        total_pages = int(manifest.get("total_pages", 1))
        start_p, end_p = manifest.get("extracted_page_range", [1, total_pages])
        is_partial = (int(start_p) != 1 or int(end_p) != total_pages)
        if is_partial:
            # Projetos parciais usam saída própria `{stem}_Paginas_X-Y_PT-BR.pdf` e não suportam modo incremental de livro inteiro
            build_res = build_translated_pdf(
                args.book_id,
                output_path=out_path,
                only_pages=None,
                bilingual=bilingual,
                theme=theme,
            )
        else:
            if out_path is None:
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                out_path = OUTPUT_DIR / f"{source_pdf.stem}_PT-BR.pdf"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            # Compila todos os blocos em arquivo temporário irmão; só substitui o PDF final se todos concluírem
            tmp_chunk_pdf = out_path.with_suffix(".chunked.tmp.pdf")
            shutil.copy2(source_pdf, tmp_chunk_pdf)

            total_chunk_img_ops = 0
            agg_stats = {"tier_1": 0, "tier_2_condensed": 0, "tier_3_scaled": 0, "total_blocks": 0, "min_scale": 1.0}
            chunks = 0
            last_res: dict = {}
            try:
                for c_start in range(int(start_p), int(end_p) + 1, chunk_size):
                    c_end = min(int(end_p), c_start + chunk_size - 1)
                    is_last = (c_end == int(end_p))
                    last_res = build_translated_pdf(
                        args.book_id,
                        output_path=tmp_chunk_pdf,
                        only_pages=list(range(c_start, c_end + 1)),
                        bilingual=bilingual and is_last,
                        theme=theme,
                        write_build_report=False,
                    )
                    chunks += 1
                    total_chunk_img_ops += int(last_res.get("replaced_images_count", 0))
                    st = last_res.get("typeset_stats", {})
                    for k in ("tier_1", "tier_2_condensed", "tier_3_scaled", "total_blocks"):
                        agg_stats[k] += int(st.get(k, 0))
                    agg_stats["min_scale"] = min(agg_stats["min_scale"], float(st.get("min_scale", 1.0)))
                tmp_chunk_pdf.replace(out_path)
            except Exception:
                if tmp_chunk_pdf.exists():
                    tmp_chunk_pdf.unlink()
                raise

            build_res = {
                **last_res,
                "output_pdf": str(out_path),
                "incremental": False,
                "only_pages": None,
                "chunks_completed": chunks,
                "chunk_size": chunk_size,
                "replaced_images_chunk_ops": total_chunk_img_ops,
                "typeset_stats": agg_stats,
            }
            (project_dir / "build_report.json").write_text(
                json.dumps(build_res, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    else:
        build_res = build_translated_pdf(
            args.book_id,
            output_path=out_path,
            only_pages=only_pages,
            bilingual=bilingual,
            theme=theme,
            auto_incremental=not bool(getattr(args, "full", False)) and only_pages is None,
        )

    # 4. Portão rápido pós-build em modo compilador (inclusive em builds incrementais `--pages`)
    compiled_pdf = Path(str(build_res.get("output_pdf") or ""))
    post_build_qa: Dict[str, Any] = {
        "status": "PASSED",
        "scoped_pages": only_pages,
        "glyph_overlaps_count": 0,
        "stroke_crossings_count": 0,
        "margin_overflows_count": 0,
        "mixed_box_pages_count": 0,
        "residual_english_pages_count": 0,
        "mixed_box_pages": [],
    }
    if compiled_pdf.is_file():
        manifest_data = json.loads((WORK_DIR / args.book_id / "manifest.json").read_text(encoding="utf-8"))
        src_pdf_cand = Path(str(manifest_data.get("source_pdf") or ""))
        total_src_pages = int(manifest_data.get("total_pages", 1))
        ext_range = manifest_data.get("extracted_page_range", [1, total_src_pages])
        ext_start, ext_end = int(ext_range[0]), int(ext_range[1])
        with pymupdf.open(str(compiled_pdf)) as _cdoc:
            comp_len = len(_cdoc)
        is_sliced = ext_start > 1 and comp_len == (ext_end - ext_start + 1) < total_src_pages
        local_only_pages = (
            [p - ext_start + 1 for p in only_pages if ext_start <= p <= ext_end]
            if (only_pages and is_sliced)
            else only_pages
        )
        gov = scan_compiled_pdf_for_glyph_overlaps(compiled_pdf, pages=local_only_pages)
        sbc = scan_compiled_pdf_for_stroke_and_box_crossings(
            compiled_pdf,
            source_pdf=src_pdf_cand if src_pdf_cand.is_file() else None,
            start_page=ext_start,
            end_page=ext_end,
            pages=only_pages,
        )
        mov = scan_compiled_pdf_for_margin_overflows(compiled_pdf, pages=local_only_pages)
        res_en = scan_compiled_pdf_for_residual_english(
            compiled_pdf,
            start_page=ext_start,
            end_page=ext_end,
            pages=only_pages,
        )
        mixed_pages = list(res_en.get("mixed_box_pages", []))
        qa_defects = len(gov) + len(sbc) + len(mov) + len(mixed_pages)
        post_build_qa = {
            "status": "PASSED" if qa_defects == 0 else "WARNING",
            "scoped_pages": only_pages,
            "glyph_overlaps_count": len(gov),
            "stroke_crossings_count": len(sbc),
            "margin_overflows_count": len(mov),
            "mixed_box_pages_count": len(mixed_pages),
            "residual_english_pages_count": int(res_en.get("pages_count", 0)),
            "mixed_box_pages": mixed_pages[:20],
        }

    payload = {
        "action": "build",
        "images_rendered": img_res["rendered_count"],
        "clones_synced": clones_sync.get("clones_synced", 0),
        **build_res,
        "post_build_qa": post_build_qa,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if bool(getattr(args, "strict", False)):
        verify_failed = ver_res is not None and ver_res.get("status") != "PASSED"
        if post_build_qa["status"] != "PASSED" or verify_failed:
            sys.exit(1)


def cmd_refresh(args: argparse.Namespace) -> None:
    """
    Ciclo rápido de revisão pontual: re-renderiza imagens, recompila apenas `--pages`,
    gera proof-sheet e executa scanners de colisões/margens/cabeçalhos nas páginas afetadas.
    """
    from src.verifier import (
        scan_compiled_pdf_for_glyph_overlaps,
        scan_compiled_pdf_for_heading_and_header_defects,
        scan_compiled_pdf_for_margin_overflows,
    )

    pages = _parse_page_list(args.pages)
    if not pages:
        raise ValueError("Informe ao menos uma página em --pages (ex: --pages 157,223).")

    project_dir = WORK_DIR / args.book_id
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    source_pdf = Path(manifest["source_pdf"])
    total_pages = int(manifest.get("total_pages", 0))
    if total_pages > 0:
        oob = [p for p in pages if p < 1 or p > total_pages]
        if oob:
            raise ValueError(f"Página(s) fora do intervalo do PDF fonte (1..{total_pages}): {oob}")

    out_path = Path(args.output).resolve() if getattr(args, "output", None) else None
    if out_path is None:
        brep_path = project_dir / "build_report.json"
        if brep_path.exists():
            cand = Path(json.loads(brep_path.read_text(encoding="utf-8")).get("output_pdf", ""))
            if cand.exists():
                out_path = cand

    img_res = render_translated_images(args.book_id, only_pages=pages)
    build_res = build_translated_pdf(
        args.book_id,
        output_path=out_path,
        only_pages=pages,
        write_build_report=False,
    )
    compiled_pdf = Path(build_res["output_pdf"])
    gov = scan_compiled_pdf_for_glyph_overlaps(compiled_pdf, pages=pages)
    mov = scan_compiled_pdf_for_margin_overflows(compiled_pdf, pages=pages)
    hh = scan_compiled_pdf_for_heading_and_header_defects(source_pdf, compiled_pdf, pages=pages)
    broken_hdrs = hh["broken_running_headers"]
    untr_hdgs = hh["untranslated_headings"]

    proof_res = generate_editorial_proof_sheet(
        args.book_id,
        translated_pdf_path=compiled_pdf,
        pages=pages,
        max_pages=len(pages),
        stratified=False,
    )
    status = "PASSED" if (not gov and not mov and not broken_hdrs and not untr_hdgs) else "FAILED"
    payload = {
        "action": "refresh",
        "book_id": args.book_id,
        "status": status,
        "pages": pages,
        "output_pdf": str(compiled_pdf),
        "images_rendered": img_res["rendered_count"],
        "replaced_images_count": build_res.get("replaced_images_count", 0),
        "glyph_overlaps_count": len(gov),
        "margin_overflows_count": len(mov),
        "broken_running_headers_count": len(broken_hdrs),
        "untranslated_headings_count": len(untr_hdgs),
        "html_proof_sheet": proof_res.get("html_proof_sheet"),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if bool(getattr(args, "strict", False)) and status != "PASSED":
        sys.exit(1)


def cmd_patch_pages(args: argparse.Namespace) -> None:
    """
    Emenda cirúrgica e atômica de páginas específicas no PDF final já compilado:
    re-renderiza imagens das páginas alvo, compila em arquivo temporário, substitui apenas
    essas páginas preservando 100% do TOC/metadados, mantém `build_report.json` apontando
    para o PDF final e gera `proof-sheet` das páginas emendadas.
    """
    import tempfile
    from src.pdf_postprocess import splice_pages_into_pdf

    pages = _parse_page_list(args.pages)
    if not pages:
        raise ValueError("Informe ao menos uma página em --pages (ex: --pages 153,155,163).")

    project_dir = WORK_DIR / args.book_id
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    total_pages = int(manifest.get("total_pages", 0))
    if total_pages > 0:
        oob = [p for p in pages if p < 1 or p > total_pages]
        if oob:
            raise ValueError(f"Página(s) fora do intervalo do PDF fonte (1..{total_pages}): {oob}")

    brep_path = project_dir / "build_report.json"
    target_pdf = Path(args.pdf).resolve() if getattr(args, "pdf", None) else None
    if target_pdf is None and brep_path.exists():
        raw_out = str(json.loads(brep_path.read_text(encoding="utf-8")).get("output_pdf") or "").strip()
        if raw_out:
            cand = Path(raw_out)
            if cand.is_file():
                target_pdf = cand
    if target_pdf is None or not target_pdf.is_file():
        raise FileNotFoundError(
            "PDF final não encontrado. Informe --pdf ou compile o livro completo antes de usar patch-pages."
        )

    img_res = render_translated_images(args.book_id, only_pages=pages)
    with tempfile.NamedTemporaryFile(suffix=".pdf", prefix="traduz_patch_", delete=False) as tf:
        tmp_patch = Path(tf.name)
    try:
        build_res = build_translated_pdf(
            args.book_id,
            output_path=tmp_patch,
            only_pages=pages,
            write_build_report=False,
        )
        splice_res = splice_pages_into_pdf(target_pdf, tmp_patch, pages)
    finally:
        if tmp_patch.exists():
            tmp_patch.unlink()

    if brep_path.exists():
        br = json.loads(brep_path.read_text(encoding="utf-8"))
        br["output_pdf"] = str(target_pdf)
        brep_path.write_text(json.dumps(br, indent=2, ensure_ascii=False), encoding="utf-8")

    proof_res: Dict[str, Any] = {}
    if not bool(getattr(args, "no_proof", False)):
        proof_res = generate_editorial_proof_sheet(
            args.book_id,
            translated_pdf_path=target_pdf,
            pages=pages,
            max_pages=len(pages),
            stratified=False,
        )

    payload = {
        "action": "patch-pages",
        "book_id": args.book_id,
        "output_pdf": str(target_pdf),
        "patched_pages": splice_res["patched_pages"],
        "patched_count": splice_res["patched_count"],
        "toc_entries": splice_res["toc_entries"],
        "images_rendered": img_res["rendered_count"],
        "replaced_images_count": build_res.get("replaced_images_count", 0),
        "glyph_overlaps_count": proof_res.get("glyph_overlaps_count", 0) if proof_res else None,
        "html_proof_sheet": proof_res.get("html_proof_sheet") if proof_res else None,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def cmd_fix_residual(args: argparse.Namespace) -> None:
    if bool(getattr(args, "apply", False)):
        res = apply_residual_queue(
            args.book_id,
            pdf_path=getattr(args, "pdf", None),
            no_proof=bool(getattr(args, "no_proof", False)),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if res.get("status") in ("PENDING_TRANSLATION", "BATCH_CHECK_FAILED"):
            sys.exit(1)
        return

    pages = _parse_page_list(getattr(args, "pages", None))
    res = scan_and_extract_residual_blocks(
        args.book_id,
        pdf_path=getattr(args, "pdf", None),
        pages=pages,
        extract=bool(getattr(args, "extract", False)),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_verify(args: argparse.Namespace) -> None:
    rep = verify_project(args.book_id, auto_fix_pt_br=True, render_sample_pages=True)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


def cmd_certify(args: argparse.Namespace) -> None:
    out_path = Path(args.output).resolve() if getattr(args, "output", None) else None
    rep = certify_project(
        args.book_id,
        output_path=out_path,
        scan_rendered_images=not bool(getattr(args, "no_ocr_scan", False)),
        allow_residual=bool(getattr(args, "allow_residual", False)),
        auto_build=not bool(getattr(args, "no_build", False)),
        generate_proofs=not bool(getattr(args, "no_proof", False)),
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if not bool(getattr(args, "report_only", False)) and rep.get("status") != "CERTIFIED":
        sys.exit(1)


def cmd_audit(args: argparse.Namespace) -> None:
    fail_mixed = not bool(getattr(args, "allow_residual", False))
    if bool(getattr(args, "strict_residual", False)):
        fail_mixed = True
    rep = audit_project_quality(
        args.book_id,
        strict_compiled_pdf=not bool(getattr(args, "skip_compiled_pdf", False)),
        scan_rendered_images=bool(getattr(args, "scan_images", False)),
        fail_on_mixed_boxes=fail_mixed,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if bool(getattr(args, "strict", False)) and rep.get("status") != "PASSED":
        sys.exit(1)


def cmd_canary(args: argparse.Namespace) -> None:
    """
    Validação Canário pré-escala: seleciona páginas estratificadas (Sumário, tabela, diagrama/UI, código),
    renderiza apenas as imagens dessas páginas, compila um preview rápido e executa os portões de layout/provas.
    """
    from src.proof_sheet import select_high_density_proof_pages
    from src.verifier import (
        scan_compiled_pdf_for_glyph_overlaps,
        scan_compiled_pdf_for_heading_and_header_defects,
        scan_compiled_pdf_for_margin_overflows,
    )

    project_dir = WORK_DIR / args.book_id
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    source_pdf = Path(manifest["source_pdf"])
    max_pages = int(getattr(args, "max_pages", 6))
    explicit_pages = _parse_page_list(getattr(args, "pages", None))
    canary_pages = explicit_pages if explicit_pages else select_high_density_proof_pages(
        args.book_id, max_pages=max_pages, stratified=True
    )

    img_res = render_translated_images(args.book_id, only_pages=canary_pages)
    proofs_dir = project_dir / "proofs"
    proofs_dir.mkdir(parents=True, exist_ok=True)
    canary_pdf = proofs_dir / "canary_preview.pdf"
    if canary_pdf.exists():
        canary_pdf.unlink()

    build_res = build_translated_pdf(
        args.book_id,
        output_path=canary_pdf,
        only_pages=canary_pages,
        write_build_report=False,
    )
    gov = scan_compiled_pdf_for_glyph_overlaps(canary_pdf, pages=canary_pages)
    mov = scan_compiled_pdf_for_margin_overflows(canary_pdf, pages=canary_pages)
    hh = scan_compiled_pdf_for_heading_and_header_defects(source_pdf, canary_pdf, pages=canary_pages)
    broken_hdrs = hh["broken_running_headers"]
    untr_hdgs = hh["untranslated_headings"]

    proof_res = generate_editorial_proof_sheet(
        args.book_id,
        translated_pdf_path=canary_pdf,
        pages=canary_pages,
        max_pages=len(canary_pages),
        stratified=False,
    )
    canary_status = "PASSED" if (not gov and not mov and not broken_hdrs) else "FAILED"
    out = {
        "action": "canary",
        "book_id": args.book_id,
        "status": canary_status,
        "canary_pages": canary_pages,
        "extraction_health": manifest.get("extraction_health", {}),
        "images_rendered": img_res["rendered_count"],
        "canary_pdf": str(canary_pdf),
        "glyph_overlaps_count": len(gov),
        "margin_overflows_count": len(mov),
        "broken_running_headers_count": len(broken_hdrs),
        "untranslated_headings_count": len(untr_hdgs),
        "glyph_overlaps": gov[:10],
        "margin_overflows": mov[:10],
        "broken_running_headers": broken_hdrs[:10],
        "untranslated_headings": untr_hdgs[:10],
        "html_proof_sheet": proof_res.get("html_proof_sheet"),
        "build_summary": {
            "replaced_images": build_res.get("replaced_images_count", 0),
            "typeset_stats": build_res.get("typeset_stats", {}),
        },
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if bool(getattr(args, "strict", False)) and canary_status != "PASSED":
        sys.exit(1)


def cmd_merge(args: argparse.Namespace) -> None:
    out_path = Path(args.output).resolve() if args.output else None
    res = merge_projects_into_book(
        args.book_ids,
        output_path=out_path,
        only_translated_pages=not args.full_book,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_sort_index(args: argparse.Namespace) -> None:
    idx_pages = _parse_page_list(getattr(args, "pages", None))
    res = sort_project_index_pt_br(args.book_id, index_pages=idx_pages)
    print(json.dumps({"action": "sort-index", **res}, indent=2, ensure_ascii=False))


def cmd_sync_tm(args: argparse.Namespace) -> None:
    from src.glossary_enforcer import sync_global_glossary

    total = sync_global_tm_cache()
    gl_stats = sync_global_glossary()
    payload: Dict[str, Any] = {
        "action": "sync-tm",
        "global_tm_entries": total,
        "global_glossary": gl_stats,
    }
    target_book = getattr(args, "book_id", None)
    if target_book:
        from src.tm_store import propagate_book_tm_hints

        payload["book_tm_sync"] = propagate_book_tm_hints(
            str(target_book),
            include_images=not bool(getattr(args, "no_images", False)),
            autofill_exact=bool(getattr(args, "autofill_exact", False)),
        )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def cmd_proof_sheet(args: argparse.Namespace) -> None:
    pages = _parse_page_list(getattr(args, "pages", None))
    out_pdf = Path(args.pdf).resolve() if getattr(args, "pdf", None) else None
    res = generate_editorial_proof_sheet(
        args.book_id,
        translated_pdf_path=out_pdf,
        pages=pages,
        max_pages=int(getattr(args, "max_pages", 12)),
        stratified=bool(getattr(args, "stratified", True)),
    )
    print(json.dumps({"action": "proof-sheet", **res}, indent=2, ensure_ascii=False))


def cmd_harmonize_terms(args: argparse.Namespace) -> None:
    res = analyze_terminology_consistency(args.book_id, auto_harmonize=bool(getattr(args, "apply", False)))
    if bool(getattr(args, "inject_batch_hints", False)):
        from src.glossary_enforcer import inject_batch_glossary_hints

        res["batch_glossary_hints"] = inject_batch_glossary_hints(args.book_id)
    print(json.dumps({"action": "harmonize-terms", **res}, indent=2, ensure_ascii=False))


def cmd_term_fix(args: argparse.Namespace) -> None:
    """Corrige termos inconsistentes em lotes JSON, Sumário e diagramas sem retraduzir o livro."""
    from src.term_fixer import parse_term_fix_rules, run_term_fix

    raw_rules: list = list(getattr(args, "rule", None) or [])
    rules_file = getattr(args, "rules_file", None)
    if rules_file:
        raw_rules.extend(Path(rules_file).read_text(encoding="utf-8").splitlines())
    rules = parse_term_fix_rules(raw_rules)
    res = run_term_fix(
        args.book_id,
        rules,
        apply=bool(getattr(args, "apply", False)),
        include_images=not bool(getattr(args, "no_images", False)),
        include_toc=not bool(getattr(args, "no_toc", False)),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_check_batch(args: argparse.Namespace) -> None:
    if bool(getattr(args, "export_review", False)) or bool(getattr(args, "apply_review", False)):
        import src.quality_lab as quality_lab

        if bool(getattr(args, "export_review", False)):
            res = quality_lab.export_review_queue(args.book_id, args.batch_files)
            print(json.dumps({"action": "check-batch", "mode": "export-review", **res}, indent=2, ensure_ascii=False))
        else:
            res = quality_lab.apply_review_queue(
                args.book_id,
                batch_files=args.batch_files,
                recheck=not bool(getattr(args, "no_fix", False)),
            )
            print(json.dumps({"action": "check-batch", "mode": "apply-review", **res}, indent=2, ensure_ascii=False))
        return
    results = []
    for bf in args.batch_files:
        results.append(
            verify_single_batch(
                args.book_id,
                bf,
                auto_fix=not bool(getattr(args, "no_fix", False)),
                strict=not bool(getattr(args, "lenient", False)),
            )
        )
    overall = "PASSED" if all(r["status"] == "PASSED" for r in results) else "FAILED"
    print(json.dumps({"action": "check-batch", "status": overall, "batches": results}, indent=2, ensure_ascii=False))


def cmd_check_code_comments(args: argparse.Namespace) -> None:
    res = audit_and_fix_code_comments(args.book_id, auto_fix=bool(getattr(args, "apply", False)))
    print(json.dumps({"action": "check-code-comments", **res}, indent=2, ensure_ascii=False))


def cmd_check_images(args: argparse.Namespace) -> None:
    glossary_enriched = 0
    if bool(getattr(args, "inject_glossary", False)):
        glossary_enriched = inject_glossary_into_images_manifest(args.book_id)
    res = audit_project_images(
        args.book_id,
        scan_rendered=not bool(getattr(args, "no_ocr_scan", False)),
        ocr_engine=str(getattr(args, "ocr_engine", "auto")),
    )
    if glossary_enriched:
        res["glossary_enriched_images"] = glossary_enriched
    print(json.dumps({"action": "check-images", **res}, indent=2, ensure_ascii=False))


def cmd_sync_titles(args: argparse.Namespace) -> None:
    res = synchronize_book_titles(args.book_id, auto_fix=bool(getattr(args, "apply", False)))
    print(json.dumps({"action": "sync-titles", **res}, indent=2, ensure_ascii=False))


def cmd_doctor(args: argparse.Namespace) -> None:
    res = diagnose_and_heal_project_layout(
        args.book_id,
        auto_fix=bool(getattr(args, "apply", False)),
        preflight=bool(getattr(args, "preflight", False)),
    )
    print(json.dumps({"action": "doctor", **res}, indent=2, ensure_ascii=False))


def cmd_visual_audit(args: argparse.Namespace) -> None:
    out_pdf = Path(args.pdf).resolve() if getattr(args, "pdf", None) else None
    pages = _parse_page_list(getattr(args, "pages", None))
    res = run_full_book_visual_diff_audit(
        args.book_id,
        translated_pdf_path=out_pdf,
        pages=pages,
        dpi=int(getattr(args, "dpi", 72)),
    )
    print(json.dumps({"action": "visual-audit", **res}, indent=2, ensure_ascii=False))


def cmd_download_models(args: argparse.Namespace) -> None:
    from src.layout_vision import DOCLAYOUT_MODEL_PATH, ensure_doclayout_model
    from src.model_downloader import download_all_vertopress_models

    path = ensure_doclayout_model(download=True)
    ok = path is not None and path.exists()
    payload: Dict[str, Any] = {
        "action": "download-models",
        "status": "READY" if ok else "FAILED",
        "model_path": str(path or DOCLAYOUT_MODEL_PATH),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if ok else 0.0,
    }
    packs_ok = True
    if not getattr(args, "core_only", False):
        packs = download_all_vertopress_models()
        payload["vertopress_onnx_models"] = packs
        packs_ok = all(p.get("status") == "READY" for p in packs)
        if not packs_ok:
            payload["status"] = "PARTIAL" if ok else "FAILED"

    lama_ok = True
    if getattr(args, "with_lama", False):
        from src.image_inpaint_lama import LAMA_MODEL_PATH, ensure_lama_model
        lama_path = ensure_lama_model(download=True)
        lama_ok = lama_path is not None and lama_path.exists()
        payload["lama_status"] = "READY" if lama_ok else "FAILED"
        payload["lama_model_path"] = str(lama_path or LAMA_MODEL_PATH)
        payload["lama_size_mb"] = round(lama_path.stat().st_size / (1024 * 1024), 2) if lama_ok else 0.0
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if not ok or not packs_ok or not lama_ok:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VertoPress — Tradutor Editorial Profissional de Livros Técnicos em PDF (EN -> PT-BR)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ch = sub.add_parser("chapters", help="Lista todos os capítulos do PDF com seus intervalos exatos de páginas")
    p_ch.add_argument("pdf_path", help="Caminho para o arquivo PDF em inglês")
    p_ch.set_defaults(func=cmd_chapters)

    p_ext = sub.add_parser("extract", help="Extrai layout, lotes de texto, comentários de código, TOC e imagens do PDF")
    p_ext.add_argument("pdf_path", help="Caminho para o arquivo PDF em inglês")
    p_ext.add_argument("--book-id", default=None, help="Identificador opcional do livro")
    p_ext.add_argument("--pages", default=None, help="Intervalo opcional de páginas (ex: 1-15)")
    p_ext.add_argument("--chapter", default=None, help="Número ou nome do capítulo no TOC (ex: '1', 'preface', '2')")
    p_ext.add_argument("--vision", action="store_true", help="Ativa/baixa o detector visual DocLayout-YOLO (ONNX CPU) para proteger fórmulas e tabelas")
    p_ext.add_argument("--no-vision", action="store_true", help="Desativa o detector visual DocLayout-YOLO mesmo se o modelo ONNX estiver baixado")
    p_ext.set_defaults(func=cmd_extract)

    p_dlm = sub.add_parser("download-models", help="Baixa os modelos leves ONNX CPU (DocLayout-YOLO + 5 modelos ONNX INT8 do VertoPress e opcionalmente LaMa) para assets/models/")
    p_dlm.add_argument("--core-only", action="store_true", help="Baixa apenas o DocLayout-YOLO (ignora os 5 modelos ONNX INT8 da Release)")
    p_dlm.add_argument("--with-lama", action="store_true", help="Baixa também o modelo opcional LaMa ONNX para inpainting neural em capas/artes complexas")
    p_dlm.set_defaults(func=cmd_download_models)

    p_st = sub.add_parser("status", help="Exibe o progresso de tradução dos lotes e imagens")
    p_st.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_st.set_defaults(func=cmd_status)

    p_img = sub.add_parser("render-images", help="Aplica inpainting e tipografia PT-BR na capa e imagens internas")
    p_img.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_img.add_argument("--pages", default=None, help="Renderiza apenas imagens das páginas indicadas (ex: '55,59,67')")
    p_img.add_argument("--sync-clones", action="store_true", help="Propaga traduções de figuras repetidas idênticas via image_sha256 antes de renderizar")
    p_img.set_defaults(func=cmd_render_images)

    p_bld = sub.add_parser("build", help="Reconstrói o PDF final em Português do Brasil mantendo o layout")
    p_bld.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_bld.add_argument("--output", default=None, help="Caminho opcional para salvar o PDF traduzido")
    p_bld.add_argument("--pages", default=None, help="Reconstrói incrementalmente apenas as páginas indicadas (ex: '80,224,228' ou '80-85')")
    p_bld.add_argument("--chunk-size", type=int, default=0, help="Compila livros longos em blocos seguros de N páginas com salvamento intermediário (ex: 100)")
    p_bld.add_argument("--bilingual", action="store_true", help="Gera também a Edição de Estudo Bilíngue Vetorial Lado a Lado (EN + PT-BR)")
    p_bld.add_argument("--theme", default=None, choices=["default", "sepia"], help="Tema opcional de leitura confortável (ex: 'sepia')")
    p_bld.add_argument("--full", action="store_true", help="Força recompilação completa de todas as páginas, ignorando o cache incremental automático por hash de página")
    p_bld.add_argument("--optimize-existing", action="store_true", help="Compacta sem perda um PDF já compilado (subset_fonts + desduplicação garbage=4 + compressão Flate) sem re-diagramar")
    p_bld.add_argument("--strict", action="store_true", help="Retorna código de saída 1 se o portão pós-build detectar colisões de glifos, invasão de margem ou caixas mistas EN+PT-BR")
    p_bld.set_defaults(func=cmd_build)

    p_ref = sub.add_parser("refresh", help="Ciclo rápido de revisão pontual: render-images + build + proof-sheet + audit apenas em --pages")
    p_ref.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_ref.add_argument("--pages", required=True, help="Lista ou intervalo de páginas a atualizar (ex: '157,223' ou '310-312')")
    p_ref.add_argument("--output", default=None, help="Caminho opcional do PDF compilado")
    p_ref.add_argument("--strict", action="store_true", help="Retorna código de saída 1 se houver colisões ou cabeçalhos quebrados nas páginas atualizadas")
    p_ref.set_defaults(func=cmd_refresh)

    p_ver = sub.add_parser("verify", help="Valida cobertura, tags, Português do Brasil (PT-BR) e gera provas PNG")
    p_ver.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_ver.set_defaults(func=cmd_verify)

    p_aud = sub.add_parser("audit", help="Executa auditoria editorial 10/10 (simulador tipográfico, glossário, PDF compilado, cabeçalhos e colisões)")
    p_aud.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_aud.add_argument("--strict", action="store_true", help="Retorna código de saída 1 quando status != PASSED (portão bloqueante de CI/release)")
    p_aud.add_argument("--strict-residual", action="store_true", help="(Ativo por padrão) Reprova a auditoria se o PDF compilado contiver caixas misturando EN + PT-BR (`mixed_box_pages_count > 0`)")
    p_aud.add_argument("--allow-residual", action="store_true", help="Permite concluir a auditoria sem reprovar por caixas mistas EN + PT-BR (`mixed_box_pages_count > 0`)")
    p_aud.add_argument("--scan-images", action="store_true", help="Inclui varredura OCR nas imagens renderizadas durante a auditoria")
    p_aud.add_argument("--skip-compiled-pdf", action="store_true", help="Pula os scans no PDF final compilado (útil antes do build)")
    p_aud.set_defaults(func=cmd_audit)

    p_can = sub.add_parser(
        "canary",
        help="Validação canário pré-escala em amostra estratificada (compila preview rápido, testa colisões/cabeçalhos e gera proof_sheet.html)",
    )
    p_can.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_can.add_argument("--pages", default=None, help="Lista opcional de páginas canário (ex: '6,18,55,67,223')")
    p_can.add_argument("--max-pages", type=int, default=6, help="Número máximo de páginas estratificadas no canário (padrão: 6)")
    p_can.add_argument("--strict", action="store_true", help="Retorna código de saída 1 se o canário detectar colisões ou cabeçalhos quebrados")
    p_can.set_defaults(func=cmd_canary)

    p_mrg = sub.add_parser("merge", help="Combina múltiplos projetos/capítulos traduzidos em um único PDF consolidado")
    p_mrg.add_argument("book_ids", nargs="+", help="IDs dos projetos em work/ (ex: ai_engineering ai_eng_p38 ai_eng_p59)")
    p_mrg.add_argument("--output", default=None, help="Caminho opcional do PDF consolidado")
    p_mrg.add_argument("--full-book", action="store_true", help="Mantém todas as páginas do livro original (não apenas as traduzidas)")
    p_mrg.set_defaults(func=cmd_merge)

    p_idx = sub.add_parser("sort-index", help="Reordena alfabeticamente de A a Z em PT-BR as páginas de Índice Remissivo")
    p_idx.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_idx.add_argument("--pages", default=None, help="Faixa opcional das páginas de índice (ex: '249-256')")
    p_idx.set_defaults(func=cmd_sort_index)

    p_tm = sub.add_parser(
        "sync-tm",
        help="Consolida work/global_tm_cache.json e, com --book-id, propaga a Memória Viva do livro para lotes pendentes e imagens",
    )
    p_tm.add_argument("--book-id", default=None, help="Propaga book_tm.json do livro informado para lotes ainda pendentes e images_manifest.json")
    p_tm.add_argument("--autofill-exact", action="store_true", help="Com --book-id, pré-preenche cabeçalhos, rótulos e blocos 100%% idênticos já aprovados")
    p_tm.add_argument("--no-images", action="store_true", help="Com --book-id, não propaga sugestões para images_manifest.json")
    p_tm.set_defaults(func=cmd_sync_tm)

    p_prf = sub.add_parser("proof-sheet", help="Gera a Folha de Contato Editorial Estratificada (HTML e Markdown) com as páginas mais críticas do livro")
    p_prf.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_prf.add_argument("--pdf", default=None, help="Caminho opcional para o PDF traduzido")
    p_prf.add_argument("--pages", default=None, help="Lista opcional de páginas (ex: '1,222,226,257,258')")
    p_prf.add_argument("--max-pages", type=int, default=12, help="Número máximo de páginas na folha de contato")
    p_prf.add_argument("--stratified", action="store_true", default=True, help="Seleciona páginas estratificadas (Sumário, Gráficos Vetoriais, Capturas Híbridas, Diagramas e Índice)")
    p_prf.set_defaults(func=cmd_proof_sheet)

    p_hrm = sub.add_parser("harmonize-terms", help="Audita e harmoniza a consistência de termos técnicos recorrentes entre todos os capítulos")
    p_hrm.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_hrm.add_argument("--apply", action="store_true", help="Aplica a harmonização automática nos lotes JSON")
    p_hrm.add_argument("--inject-batch-hints", action="store_true", help="Injeta batch_glossary_hints filtrado por lote em batches/batch_*.json")
    p_hrm.set_defaults(func=cmd_harmonize_terms)

    p_tfx = sub.add_parser(
        "term-fix",
        help="Corrige termos inconsistentes em lotes JSON, Sumário e diagramas (dry-run por padrão; use --apply para gravar)",
    )
    p_tfx.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_tfx.add_argument("--rule", action="append", default=[], help="Regra 'errado1|errado2 -> correto' (pode repetir)")
    p_tfx.add_argument("--rules-file", default=None, help="Arquivo texto com uma regra por linha ('errado -> correto')")
    p_tfx.add_argument("--apply", action="store_true", help="Aplica as correções in-place (sem --apply, apenas faz scan)")
    p_tfx.add_argument("--no-images", action="store_true", help="Ignora images_manifest.json")
    p_tfx.add_argument("--no-toc", action="store_true", help="Ignora toc.json")
    p_tfx.set_defaults(func=cmd_term_fix)

    p_chk = sub.add_parser("check-batch", help="Valida e auto-corrige um ou mais lotes JSON individuais (usado pelos subagentes tradutores)")
    p_chk.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_chk.add_argument("batch_files", nargs="+", help="Nome(s) ou caminho(s) do(s) lote(s) JSON (ex: batch_001.json)")
    p_chk.add_argument("--no-fix", action="store_true", help="Apenas audita sem aplicar auto-correção in-place")
    p_chk.add_argument("--lenient", action="store_true", help="Modo permissivo: mantém inglês residual, matemática e negrito fantasma apenas como avisos")
    p_chk_rev = p_chk.add_mutually_exclusive_group()
    p_chk_rev.add_argument("--export-review", action="store_true", help="Gera work/<book_id>/review_queue.json com os blocos da fila MQM para revisão por um segundo modelo")
    p_chk_rev.add_argument("--apply-review", action="store_true", help="Aplica as sugestões de review_queue.json que passam nos portões objetivos e revalida os lotes")
    p_chk.set_defaults(func=cmd_check_batch)

    p_cc = sub.add_parser("check-code-comments", help="Audita e higieniza comentários de código (CODE_COMMENT) preservando 100%% da sintaxe e flags CLI")
    p_cc.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_cc.add_argument("--apply", action="store_true", help="Aplica a correção in-place nos lotes JSON")
    p_cc.set_defaults(func=cmd_check_code_comments)

    p_ci = sub.add_parser(
        "check-images",
        help="Audita diagramas rasterizados (inglês misturado, palavras duplicadas, números divergentes, spans, skips suspeitos e inglês residual pós-render)",
    )
    p_ci.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_ci.add_argument("--no-ocr-scan", action="store_true", help="Audita apenas o images_manifest.json sem varredura OCR das imagens renderizadas")
    p_ci.add_argument("--inject-glossary", action="store_true", help="Injeta glossary_hints de glossary.json nas entradas de images_manifest.json")
    p_ci.add_argument("--ocr-engine", choices=["auto", "rapidocr", "tesseract"], default="auto", help="Motor OCR para varredura pós-render (padrão: auto -> RapidOCR)")
    p_ci.set_defaults(func=cmd_check_images)

    p_syn = sub.add_parser("sync-titles", help="Sincroniza títulos canônicos entre Sumário (toc.json), aberturas de capítulo e cabeçalhos correntes")
    p_syn.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_syn.add_argument("--apply", action="store_true", help="Unifica os títulos divergentes nos lotes JSON e no toc.json")
    p_syn.set_defaults(func=cmd_sync_titles)

    p_doc = sub.add_parser(
        "doctor",
        help="Audita e autocorrige anomalias estruturais (prosa centralizada, bullets fundidos, números do Sumário, caudas duplicadas e capturas híbridas)",
    )
    p_doc.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_doc.add_argument("--apply", action="store_true", help="Aplica a autocura in-place nos lotes JSON")
    p_doc.add_argument("--preflight", action="store_true", help="Modo pré-tradução: funde parágrafos divididos por código inline antes de traduzir")
    p_doc.set_defaults(func=cmd_doctor)

    p_va = sub.add_parser(
        "visual-audit",
        help="Auditoria visual pixel-diff 100%% offline em todas as páginas (detecta figuras intocadas e colisões com traços vetoriais)",
    )
    p_va.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_va.add_argument("--pdf", default=None, help="Caminho opcional para o PDF traduzido")
    p_va.add_argument("--pages", default=None, help="Lista opcional de páginas (ex: '48,172,221,279')")
    p_va.add_argument("--dpi", type=int, default=72, help="Resolução DPI da varredura pixel-diff (padrão: 72)")
    p_va.set_defaults(func=cmd_visual_audit)

    p_pp = sub.add_parser(
        "patch-pages",
        help="Re-renderiza, recompila e emenda atomicamente páginas específicas no PDF final preservando TOC e metadados",
    )
    p_pp.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_pp.add_argument("--pages", required=True, help="Lista/faixa de páginas a emendar (ex: '153,155,163-166')")
    p_pp.add_argument("--pdf", default=None, help="Caminho opcional do PDF final alvo (padrão: output_pdf do build_report.json)")
    p_pp.add_argument("--no-proof", action="store_true", help="Não gerar proof-sheet das páginas emendadas")
    p_pp.set_defaults(func=cmd_patch_pages)

    p_fr = sub.add_parser(
        "fix-residual",
        help="Varre inglês residual / caixas mistas EN+PT-BR no PDF final, extrai blocos faltantes (--extract) e aplica emenda validada (--apply)",
    )
    p_fr.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_fr.add_argument("--pages", default=None, help="Lista/faixa opcional de páginas (padrão: todas as sinalizadas pelo scanner)")
    p_fr.add_argument("--pdf", default=None, help="Caminho opcional do PDF final alvo")
    p_fr.add_argument("--extract", action="store_true", help="Extrai e injeta os blocos faltantes nos lotes e grava residual_queue.json")
    p_fr.add_argument("--apply", action="store_true", help="Valida check-batch nos lotes da fila, aplica patch-pages atômico e reaudita")
    p_fr.add_argument("--no-proof", action="store_true", help="No modo --apply, não gera proof-sheet")
    p_fr.set_defaults(func=cmd_fix_residual)

    p_crt = sub.add_parser(
        "certify",
        help="Certificador editorial fechado: autocura, check-batch estrito em 100%% dos lotes, diagramas, build, fix-residual e audit --strict",
    )
    p_crt.add_argument("book_id", help="ID do livro em work/<book_id>")
    p_crt.add_argument("--output", default=None, help="Caminho opcional do PDF final compilado")
    p_crt.add_argument("--no-ocr-scan", action="store_true", help="Pula varredura OCR pós-renderização em imagens durante a certificação")
    p_crt.add_argument("--allow-residual", action="store_true", help="Não reprova por caixas mistas EN+PT-BR ou blocos residuais extraíveis")
    p_crt.add_argument("--no-build", action="store_true", help="Reutiliza o PDF final já compilado sem recompilar do zero")
    p_crt.add_argument("--no-proof", action="store_true", help="Não gerar proof-sheet estratificado ao final da certificação")
    p_crt.add_argument("--report-only", action="store_true", help="Grava certification_report.json e retorna código 0 mesmo se reprovado")
    p_crt.set_defaults(func=cmd_certify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
