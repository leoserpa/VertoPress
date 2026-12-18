"""Verificador de qualidade editorial 10/10: fachada de validação por lote, verificação de projeto e auditoria bloqueante pós-build."""
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from PIL import Image
import pymupdf

from .config import OUTPUT_DIR, PDF_EXTRACT_TEXT_FLAGS, WORK_DIR
from .glossary_enforcer import (
    build_or_load_glossary,
    check_active_glossary_compliance,
    enforce_glossary_on_block,
)
from .verifier_linguistics import (
    auto_tighten_over_compressed_text,
    check_acronym_invariance,
    check_and_fix_html_tag_balance,
    check_and_fix_pt_br_text,
    check_cross_page_stitch_continuity,
    check_cross_reference_consistency,
    check_english_word_leaks_in_pt_br,
    check_inline_math_invariance,
    check_negation_invariance,
    check_numeric_invariance,
    check_omission_and_truncation,
    check_prose_figure_ui_coherence,
    check_pt_br_editorial_format,
    check_style_fidelity,
    check_untranslated_echo,
    sanitize_pt_br_typography,
)
from .math_protector import (
    scan_compiled_pdf_for_lost_math_symbols,
    scan_compiled_pdf_for_math_zone_pixel_damage,
)
from .tm_store import record_approved_batch_to_book_tm
from .verifier_pdf_scans import (
    _save_page_comparison,
    _scan_compiled_pdf_for_english_leaks,
    scan_compiled_pdf_for_emptied_colored_boxes,
    scan_compiled_pdf_for_glyph_overlaps,
    scan_compiled_pdf_for_heading_and_header_defects,
    scan_compiled_pdf_for_horizontal_alignment_drift,
    scan_compiled_pdf_for_layout_collisions,
    scan_compiled_pdf_for_margin_overflows,
    scan_compiled_pdf_for_missing_rendered_blocks,
    scan_compiled_pdf_for_residual_english,
    scan_compiled_pdf_for_stroke_and_box_crossings,
    scan_compiled_pdf_for_vector_text_overlaps,
    verify_internal_pdf_links,
)


def verify_project(
    book_id: str,
    auto_fix_pt_br: bool = True,
    render_sample_pages: bool = True,
    max_proof_pages: int = 8,
) -> Dict[str, Any]:
    """
    Executa a bateria completa de verificação de qualidade sobre o projeto traduzido:
    1. Cobertura de tradução (lotes de texto, imagens e TOC).
    2. Validação e auto-correção estrita de Português do Brasil (anti-lusitanismos) + Glossário Editorial.
    3. Balanço de tags HTML inline + verificação de tags protegidas (<c>, <m>).
    4. Invariância numérica e de negação.
    5. Auditoria de colisão geométrica (círculos de chamada ❶ ❷ ❸ e sobreposição de blocos) + vazamento de inglês.
    6. Renderização de páginas lado a lado (PDF Original vs. PDF Traduzido PT-BR) em PNG.
    """
    project_dir = WORK_DIR / book_id
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    batches_dir = project_dir / "batches"
    glossary = build_or_load_glossary(project_dir)

    untranslated_blocks: List[str] = []
    missing_tag_warnings: List[str] = []
    html_balance_warnings: List[Dict[str, Any]] = []
    pt_br_warnings: List[Dict[str, Any]] = []
    glossary_warnings: List[Dict[str, Any]] = []
    numeric_warnings: List[Dict[str, Any]] = []
    negation_warnings: List[Dict[str, Any]] = []
    cross_reference_warnings: List[Dict[str, Any]] = []
    tightened_blocks: List[Dict[str, Any]] = []
    all_blocks_flat: List[Dict[str, Any]] = []
    total_blocks = 0
    translated_blocks = 0

    loaded_batches: List[Tuple[Path, Dict[str, Any]]] = []
    for batch_path in sorted(batches_dir.glob("batch_*.json")):
        b_data = json.loads(batch_path.read_text(encoding="utf-8"))
        loaded_batches.append((batch_path, b_data))
        modified = False
        for blk in b_data.get("blocks", []):
            total_blocks += 1
            all_blocks_flat.append(blk)
            t_text = blk.get("translated_text")
            if not t_text or not str(t_text).strip():
                untranslated_blocks.append(blk["id"])
                continue

            translated_blocks += 1
            if t_text in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
                continue

            s_text = str(blk.get("source_text") or "")
            curr_t = str(t_text)

            # 1. Anti-PT-PT + Polidor Editorial (falsos cognatos e calques)
            curr_t, issues = check_and_fix_pt_br_text(curr_t, auto_fix=auto_fix_pt_br)
            if issues:
                pt_br_warnings.append({"block_id": blk["id"], "issues": issues})
            from .editorial_polisher import polish_editorial_pt_br
            curr_t, pol_notes = polish_editorial_pt_br(
                curr_t,
                source_text=s_text,
                apply_curly_quotes=False,
                prevent_runt_line=False,
            )
            if pol_notes:
                pt_br_warnings.append({"block_id": blk["id"], "issues": pol_notes})

            curr_t, leak_issues = check_english_word_leaks_in_pt_br(s_text, curr_t, auto_fix=auto_fix_pt_br)
            if leak_issues:
                pt_br_warnings.append({"block_id": blk["id"], "issues": leak_issues})

            # 2. Glossário técnico obrigatório
            curr_t, g_issues = enforce_glossary_on_block(s_text, curr_t, glossary, auto_fix=auto_fix_pt_br)
            if g_issues:
                glossary_warnings.append({"block_id": blk["id"], "issues": g_issues})

            # 3. Balanço de tags HTML
            curr_t, tag_issues = check_and_fix_html_tag_balance(curr_t, auto_fix=auto_fix_pt_br)
            if tag_issues:
                html_balance_warnings.append({"block_id": blk["id"], "issues": tag_issues})

            # 3b. Auto-compactação editorial para blocos que excedem target_char_budget
            budget = blk.get("target_char_budget")
            if auto_fix_pt_br and budget and len(re.sub(r"<[^>]+>", "", curr_t).strip()) > int(budget):
                curr_t, t_applied = auto_tighten_over_compressed_text(curr_t, max_chars=int(budget))
                if t_applied:
                    tightened_blocks.append({"block_id": blk["id"], "applied": t_applied})

            if curr_t != t_text:
                blk["translated_text"] = curr_t
                t_text = curr_t
                modified = True

            # 4. Invariância numérica, de negação e de referências cruzadas (Figura/Tabela/Seção)
            num_issues = check_numeric_invariance(s_text, curr_t)
            if num_issues:
                numeric_warnings.append({"block_id": blk["id"], "issues": num_issues})

            neg_issues = check_negation_invariance(s_text, curr_t)
            if neg_issues:
                negation_warnings.append({"block_id": blk["id"], "issues": neg_issues})

            xref_issues = check_cross_reference_consistency(s_text, curr_t)
            if xref_issues:
                cross_reference_warnings.append({"block_id": blk["id"], "issues": xref_issues})

            # 5. Verifica se todas as tags protegidas (<c>, <m>) estão presentes
            for tid in (blk.get("protected_tokens") or {}).keys():
                if f'id="{tid}"' not in str(t_text) and f"id='{tid}'" not in str(t_text):
                    missing_tag_warnings.append(
                        f"Bloco {blk['id']}: tag protegida '{tid}' ausente no texto traduzido (será auto-restaurada pelo typesetter)."
                    )

        if modified:
            batch_path.write_text(json.dumps(b_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verifica imagens
    images_manifest_path = project_dir / "images" / "images_manifest.json"
    untranslated_image_regions: List[str] = []
    if images_manifest_path.exists():
        img_data = json.loads(images_manifest_path.read_text(encoding="utf-8"))
        img_mod = False
        for img in img_data.get("images", []):
            if not img.get("has_translatable_text") or img.get("skip_image"):
                continue
            for reg in img.get("regions", []):
                if reg.get("skip_region") or reg.get("erase_only"):
                    continue
                rt = reg.get("translated_text")
                if not rt or not str(rt).strip():
                    untranslated_image_regions.append(f"xref_{img['xref']}_{reg['region_id']}")
                else:
                    fixed_rt, r_issues = check_and_fix_pt_br_text(str(rt), auto_fix=auto_fix_pt_br)
                    if r_issues:
                        pt_br_warnings.append({"image_region": f"xref_{img['xref']}_{reg['region_id']}", "issues": r_issues})
                        if fixed_rt != rt:
                            reg["translated_text"] = fixed_rt
                            img_mod = True
        if img_mod:
            images_manifest_path.write_text(json.dumps(img_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Renderiza provas visuais Lado a Lado das páginas do PDF final
    proof_pages_files: List[str] = []
    build_report_path = project_dir / "build_report.json"
    source_pdf = Path(manifest["source_pdf"])
    output_pdf: Optional[Path] = None

    if build_report_path.exists():
        build_report = json.loads(build_report_path.read_text(encoding="utf-8"))
        output_pdf = Path(build_report["output_pdf"])

    has_valid_output_pdf = bool(output_pdf and output_pdf.is_file() and output_pdf.stat().st_size > 0)
    if render_sample_pages and has_valid_output_pdf and source_pdf.is_file() and source_pdf.stat().st_size > 0:
        proof_dir = project_dir / "proof_pages"
        proof_dir.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(str(source_pdf)) as orig_doc, pymupdf.open(str(output_pdf)) as trans_doc:
            start_p, end_p = manifest.get("extracted_page_range", [1, len(trans_doc)])
            pages_to_render = list(range(start_p, min(end_p + 1, start_p + max_proof_pages)))

            for pnum in pages_to_render:
                p_orig = orig_doc[pnum - 1].get_pixmap(dpi=150)
                t_idx = (pnum - start_p) if len(trans_doc) < len(orig_doc) else (pnum - 1)
                p_trans = trans_doc[t_idx].get_pixmap(dpi=150)

                pil_o = Image.frombytes("RGB", [p_orig.width, p_orig.height], p_orig.samples)
                pil_t = Image.frombytes("RGB", [p_trans.width, p_trans.height], p_trans.samples)

                out_file = proof_dir / f"page_{pnum:03d}_comparison.png"
                _save_page_comparison(pil_o, pil_t, pnum, out_file)
                proof_pages_files.append(str(out_file))

    # Detector automático de costura entre páginas (com persistência em disco!), consistência terminológica entre capítulos, vazamento de inglês, links internos, colisões geométricas e glifos apagados
    cross_page_stitch_warnings = check_cross_page_stitch_continuity(all_blocks_flat, auto_fix=auto_fix_pt_br)
    if auto_fix_pt_br and cross_page_stitch_warnings:
        dirty_stitch_ids = {
            bid
            for sw in cross_page_stitch_warnings
            if sw.get("auto_fixed")
            for bid in (sw.get("head_id"), sw.get("tail_id"))
            if bid
        }
        if dirty_stitch_ids:
            for bp_stitch, bd_stitch in loaded_batches:
                if any(b.get("id") in dirty_stitch_ids for b in bd_stitch.get("blocks", [])):
                    bp_stitch.write_text(json.dumps(bd_stitch, indent=2, ensure_ascii=False), encoding="utf-8")

    from .terminology_harmonizer import audit_cross_chapter_terminology

    cross_chapter_terminology = audit_cross_chapter_terminology(
        book_id,
        blocks=all_blocks_flat,
        glossary=glossary,
        work_dir=WORK_DIR,
    )
    english_leak_warnings: List[Dict[str, Any]] = []
    layout_collisions = {"callout_badge_collisions": [], "block_bbox_overlaps": []}
    missing_rendered_blocks: List[Dict[str, Any]] = []
    internal_links_check = {"total_internal_links": 0, "broken_internal_links": [], "total_toc_bookmarks": 0, "broken_toc_bookmarks": []}
    if has_valid_output_pdf and output_pdf is not None:
        _start_p = manifest.get("extracted_page_range", [1, 1])[0]
        english_leak_warnings = _scan_compiled_pdf_for_english_leaks(output_pdf, start_page=_start_p)
        layout_collisions = scan_compiled_pdf_for_layout_collisions(
            output_pdf, source_pdf, all_blocks_flat, start_page=_start_p
        )
        missing_rendered_blocks = scan_compiled_pdf_for_missing_rendered_blocks(
            output_pdf, all_blocks_flat, start_page=_start_p
        )
        internal_links_check = verify_internal_pdf_links(output_pdf)

    report = {
        "book_id": book_id,
        "status": "PASSED" if (not untranslated_blocks and not untranslated_image_regions) else "INCOMPLETE",
        "total_blocks": total_blocks,
        "translated_blocks": translated_blocks,
        "untranslated_blocks": untranslated_blocks,
        "untranslated_image_regions": untranslated_image_regions,
        "missing_tag_warnings": missing_tag_warnings,
        "html_balance_warnings": html_balance_warnings,
        "pt_br_linter_warnings": pt_br_warnings,
        "glossary_warnings": glossary_warnings,
        "numeric_invariance_warnings": numeric_warnings,
        "negation_invariance_warnings": negation_warnings,
        "cross_reference_warnings": cross_reference_warnings,
        "cross_page_stitch_warnings": cross_page_stitch_warnings,
        "cross_chapter_terminology": cross_chapter_terminology,
        "tightened_blocks": tightened_blocks,
        "layout_collisions": layout_collisions,
        "missing_rendered_blocks": missing_rendered_blocks,
        "english_leak_warnings": english_leak_warnings,
        "internal_links_check": internal_links_check,
        "proof_page_comparisons": proof_pages_files,
    }
    (project_dir / "verification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report



def verify_single_batch(
    book_id: str,
    batch_file: str,
    auto_fix: bool = True,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Validador rápido (<0.1s) de lote individual (`batch_NNN.json`) para subagentes `batch-translator`:
    - Verifica se há blocos sem tradução (`missing_translations`).
    - Aplica (se `auto_fix=True`) o linter PT-BR (`lint_and_fix_pt_br_text`), o polidor editorial
      (`polish_editorial_pt_br`), o glossário do projeto e o balanceador de tags HTML (`<b>, <i>, <u>, <s>, <span>, <code>`).
    - Verifica preservação de tokens `<c>`/`<m>`, invariância numérica/negação/matemática/referências cruzadas,
      fidelidade de estilo (`<b>`/`<i>`), inglês residual por bloco e por sentença (`lingua`) e estouros de orçamento.
    - Com `strict=True` (padrão), reprova (`FAILED`) o lote diante de eco em inglês, inglês residual, títulos de
      passos em inglês, corrupção matemática ou negrito fantasma extenso.
    """
    from .classifier import CLI_COMMAND_PREFIX_RE
    from .editorial_polisher import polish_editorial_pt_br
    from .lang_detector import (
        detect_mixed_language_prompt_or_box,
        detect_residual_english,
        detect_residual_english_segments,
    )
    from .pt_spellchecker import check_pt_br_spelling, extract_glossary_whitelist
    from .quality_lab import check_correction_regressions, extract_correction_guard_rules

    project_dir = WORK_DIR / book_id
    glossary = build_or_load_glossary(project_dir) if project_dir.exists() else {}
    correction_guards = extract_correction_guard_rules(book_id, work_dir=WORK_DIR, include_global=True)
    spell_whitelist = extract_glossary_whitelist(glossary)
    b_path = Path(batch_file)
    if not b_path.exists():
        b_path = project_dir / "batches" / Path(batch_file).name
    if not b_path.exists():
        raise FileNotFoundError(f"Arquivo de lote não encontrado: {b_path}")

    bdata = json.loads(b_path.read_text(encoding="utf-8"))
    blocks = bdata.get("blocks", [])

    missing_translations: List[str] = []
    pt_br_fixes: List[Dict[str, Any]] = []
    editorial_polish_notes: List[Dict[str, Any]] = []
    html_tag_fixes: List[Dict[str, Any]] = []
    numeric_warnings: List[Dict[str, Any]] = []
    negation_warnings: List[Dict[str, Any]] = []
    math_invariance_warnings: List[Dict[str, Any]] = []
    xref_warnings: List[Dict[str, Any]] = []
    duplicate_word_warnings: List[Dict[str, Any]] = []
    spelling_warnings: List[Dict[str, Any]] = []
    editorial_br_warnings: List[Dict[str, Any]] = []
    untranslated_echo_warnings: List[Dict[str, Any]] = []
    english_step_heading_warnings: List[Dict[str, Any]] = []
    residual_english_warnings: List[Dict[str, Any]] = []
    phantom_style_warnings: List[Dict[str, Any]] = []
    omission_warnings: List[Dict[str, Any]] = []
    acronym_warnings: List[Dict[str, Any]] = []
    glossary_compliance_warnings: List[Dict[str, Any]] = []
    correction_regression_warnings: List[Dict[str, Any]] = []
    toc_corrupted_warnings: List[Dict[str, Any]] = []
    typography_fixes: List[Dict[str, Any]] = []
    over_budget_blocks: List[Dict[str, Any]] = []
    _dup_word_re = re.compile(r"\b([A-Za-zÀ-ÿ]{3,})[ \t]+\1\b", re.IGNORECASE)
    _en_step_verb_re = re.compile(
        r"^(?:Create|Add|Set|Choose|Validate|Deploy|See\s+if|Click|Select|Enter|Check|Save|"
        r"Open|Run|Configure|Update|Delete|Verify|Install|Connect|Enable|Monitor|Test|Build|"
        r"Grant|Revoke|Switch|Load|Define|Write|Read|Stop|Start)\b"
    )
    _en_step_cue_re = re.compile(
        r"\b(?:the|a|an|to|for|in|on|of|with|more|task|tasks|job|file|data|table|bundle|"
        r"pipeline|trigger|details|notifications|configuration|parameters|paths|information|"
        r"resources|source|target|new|post-check|was|if|your)\b",
        re.IGNORECASE,
    )
    _pt_step_follow_re = re.compile(
        r"^(?:Use|Configure|Select|Execute|Combine)\s+(?:o|a|os|as|um|uma|também|seu|sua|para|com|este|esta)\b",
        re.IGNORECASE,
    )
    _toc_dup_num_re = re.compile(r"^\s*(\d{1,4})\s+\1\s*$")
    # Nunca quebrar '• 35' / '• viii' (número de página inline no Sumário de editoras como Packt)
    _inline_bullet_re = re.compile(
        r"(?<!^)(?<!<br>)(?<!<br/>)\s+•\s+(?!(?:\d{1,4}|[ivxlcdm]{1,7})\s*$)",
        re.IGNORECASE,
    )

    modified = False
    for b in blocks:
        bid = b.get("id", "")
        src = (b.get("source_text") or "").strip()
        trn = (b.get("translated_text") or "").strip()
        if not trn:
            missing_translations.append(bid)
            continue
        if trn in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
            continue

        cur = trn
        fixed_pt, pt_issues = check_and_fix_pt_br_text(cur, auto_fix=auto_fix)
        if pt_issues:
            pt_br_fixes.append({"id": bid, "issues": pt_issues})
            if auto_fix and fixed_pt != cur:
                cur = fixed_pt

        pol_txt, pol_notes = polish_editorial_pt_br(
            cur,
            source_text=src,
            apply_curly_quotes=False,
            prevent_runt_line=(b.get("type") == "PROSE" and int(b.get("orig_line_count", 1)) >= 2),
        )
        if pol_notes:
            editorial_polish_notes.append({"id": bid, "notes": pol_notes})
            if auto_fix and pol_txt != cur:
                cur = pol_txt

        leak_txt, leak_issues = check_english_word_leaks_in_pt_br(src, cur, auto_fix=auto_fix)
        if leak_issues:
            editorial_polish_notes.append({"id": bid, "notes": leak_issues})
            if auto_fix and leak_txt != cur:
                cur = leak_txt

        gl_txt, gl_issues = enforce_glossary_on_block(src, cur, glossary, auto_fix=auto_fix)
        if gl_issues:
            editorial_polish_notes.append({"id": bid, "notes": gl_issues})
        if auto_fix and gl_txt != cur:
            cur = gl_txt

        bal_txt, bal_issues = check_and_fix_html_tag_balance(cur, auto_fix=auto_fix)
        if bal_issues:
            html_tag_fixes.append({"id": bid, "issues": bal_issues})
            if auto_fix and bal_txt != cur:
                cur = bal_txt

        # Verifica e auto-restaura tokens protegidos (<c id="..."> e <m id="...">) omitidos na tradução
        prot = b.get("protected_tokens") or {}
        for tid, tval in prot.items():
            if f'id="{tid}"' not in cur and f"id='{tid}'" not in cur:
                tag_name = "c" if tid.startswith("c") else "m"
                html_tag_fixes.append({"id": bid, "issues": [f"Token protegido <{tag_name} id=\"{tid}\"> ausente"]})
                if auto_fix:
                    cur = f'{cur} <{tag_name} id="{tid}">{html.escape(str(tval))}</{tag_name}>'

        if b.get("type") != "CODE_COMMENT":
            typo_txt, typo_issues = sanitize_pt_br_typography(cur, auto_fix=auto_fix)
            if typo_issues:
                typography_fixes.append({"id": bid, "issues": typo_issues})
                if auto_fix and typo_txt != cur:
                    cur = typo_txt

        # Auto-quebra de bullets fundidos (\n• ou • inline sem <br/>) em blocos de prosa (preservando <c>/<m>/<code>).
        # Pula blocos de 1 linha cujo original já usa ' • ' como separador inline (ex.: Sumário Packt 'Título • 35').
        _src_has_single_line_inline_bullet = (
            int(b.get("orig_line_count", 1)) == 1
            and " • " in src
            and "\n" not in src
            and "<br" not in src.lower()
        )
        if b.get("type") == "PROSE" and not _src_has_single_line_inline_bullet and ("\n•" in cur or _inline_bullet_re.search(cur)):
            _parts = re.split(r"(<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>)", cur, flags=re.IGNORECASE | re.DOTALL)
            for _pi in range(0, len(_parts), 2):
                _parts[_pi] = _inline_bullet_re.sub("<br/>• ", _parts[_pi].replace("\n•", "<br/>•"))
            fixed_bul = "".join(_parts)
            if fixed_bul != cur:
                typography_fixes.append({"id": bid, "issues": ["Bullet inline convertido para <br/>•"]})
                if auto_fix:
                    cur = fixed_bul

        budget_tight = b.get("target_char_budget")
        if auto_fix and budget_tight and b.get("type") != "CODE_COMMENT":
            if len(re.sub(r"<[^>]+>", "", cur).strip()) > int(budget_tight):
                tight_cur, t_applied = auto_tighten_over_compressed_text(cur, max_chars=int(budget_tight))
                if t_applied and tight_cur != cur:
                    typography_fixes.append({"id": bid, "issues": t_applied})
                    cur = tight_cur

        if auto_fix and cur != trn:
            b["translated_text"] = cur
            modified = True

        _plain_src_one_line = re.sub(r"<[^>]+>", "", src).strip()
        _is_cli_magic_cmd = (
            "\n" not in _plain_src_one_line
            and bool(CLI_COMMAND_PREFIX_RE.match(_plain_src_one_line))
        )

        if b.get("type") not in ("CODE_COMMENT", "CODE_BLOCK", "MATH_BLOCK", "SKIP") and not _is_cli_magic_cmd:
            echo_w = check_untranslated_echo(src, cur)
            if echo_w:
                untranslated_echo_warnings.append({"id": bid, "warning": echo_w})

        plain_src_chk = re.sub(r"<[^>]+>", "", src).strip()
        plain_cur_chk = re.sub(r"<[^>]+>", "", cur).strip()
        # Trava contra Sumário corrompido (ex.: '40 40' ou título removido)
        if _toc_dup_num_re.match(plain_cur_chk) and len(re.findall(r"[A-Za-zÀ-ÿ]", plain_src_chk)) >= 8:
            toc_corrupted_warnings.append({
                "id": bid,
                "issue": f"Título de Sumário perdido/número duplicado: '{plain_cur_chk}' (original: '{plain_src_chk[:60]}')",
            })
        elif (
            b.get("type") == "PROSE"
            and len(re.findall(r"[A-Za-zÀ-ÿ]", plain_src_chk)) >= 12
            and len(re.findall(r"[A-Za-zÀ-ÿ]", plain_cur_chk)) < 3
            and re.search(r"\d+$", plain_src_chk)
            and re.search(r"\d+$", plain_cur_chk)
        ):
            toc_corrupted_warnings.append({
                "id": bid,
                "issue": f"Possível título de Sumário removido: '{plain_cur_chk}' (original: '{plain_src_chk[:60]}')",
            })

        # Detector de títulos de passos em inglês antes de ':' (regex + lingua-language-detector)
        # Remove blocos protegidos (<c>/<m>/<code>) antes de fatiar em ':' para evitar falsos positivos em código/URLs
        if b.get("type") == "PROSE":
            unprotected_cur = re.sub(
                r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>",
                " ",
                cur,
                flags=re.IGNORECASE | re.DOTALL,
            )
            unprotected_plain = re.sub(r"<[^>]+>", "", unprotected_cur).strip()
            if ":" in unprotected_plain[:100]:
                step_head = unprotected_plain.split(":", 1)[0].strip()
                regex_hit = (
                    _en_step_verb_re.match(step_head)
                    and not _pt_step_follow_re.match(step_head)
                    and len(step_head.split()) >= 2
                    and _en_step_cue_re.search(step_head)
                )
                lingua_hit = (
                    detect_residual_english(step_head, min_confidence=0.90, min_words=2)
                    if not regex_hit and len(step_head.split()) >= 2
                    else None
                )
                if regex_hit or lingua_hit is not None:
                    english_step_heading_warnings.append({
                        "id": bid,
                        "heading": step_head,
                        "en_confidence": lingua_hit["en_confidence"] if lingua_hit else 1.0,
                    })

        # Detector estatístico (lingua) de inglês residual no bloco inteiro, frase por frase e em prompts/caixas mistas
        b_type_cur = b.get("type") or "PROSE"
        if _is_cli_magic_cmd:
            pass
        elif b_type_cur in ("PROSE", "HEADING", "CAPTION", "DIAGRAM_LABEL"):
            res_en = detect_residual_english_segments(cur, min_confidence=0.92, min_words=5)
            if res_en is None:
                res_en = detect_mixed_language_prompt_or_box(cur, require_pt_context=True, min_words=5)
            if res_en is not None:
                residual_english_warnings.append({
                    "id": bid,
                    "en_confidence": res_en["en_confidence"],
                    "excerpt": res_en["excerpt"],
                    "segment_level": bool(res_en.get("segment_level", False)),
                    "mixed_language": bool(res_en.get("mixed_language", False)),
                })
        elif b_type_cur == "CODE_COMMENT":
            clean_cc = re.sub(r"^\s*(?:#+|//+|/\*+|\*+)\s*", "", cur)
            res_en = detect_residual_english_segments(
                clean_cc, min_confidence=0.94, min_words=5, segment_min_confidence=0.95
            )
            if res_en is None:
                res_en = detect_mixed_language_prompt_or_box(clean_cc, require_pt_context=True, min_words=5)
            if res_en is not None:
                residual_english_warnings.append({
                    "id": bid,
                    "en_confidence": res_en["en_confidence"],
                    "excerpt": res_en["excerpt"],
                    "segment_level": bool(res_en.get("segment_level", False)),
                    "mixed_language": bool(res_en.get("mixed_language", False)),
                })
        elif b_type_cur == "CODE_BLOCK" and cur.strip() != src.strip():
            # Código puro intocado nunca é bloqueado; se o bloco começou a ser traduzido (ex.: prompt/saída),
            # exige coerência de idioma (jamais metade PT-BR e metade inglês).
            res_en = detect_mixed_language_prompt_or_box(
                cur,
                require_pt_context=True,
                strip_protected=False,
                min_words=5,
                min_confidence=0.92,
            )
            if res_en is not None:
                residual_english_warnings.append({
                    "id": bid,
                    "en_confidence": res_en["en_confidence"],
                    "excerpt": res_en["excerpt"],
                    "segment_level": True,
                    "mixed_language": True,
                })

        if b_type_cur not in ("CODE_COMMENT", "CODE_BLOCK", "MATH_BLOCK", "SKIP"):
            style_w = check_style_fidelity(
                src,
                cur,
                block_bold=bool(b.get("bold", False)),
                block_italic=bool(b.get("italic", False)),
            )
            if style_w:
                phantom_style_warnings.append({"id": bid, "issues": style_w})
            om_w = check_omission_and_truncation(src, cur)
            if om_w:
                omission_warnings.append({"id": bid, "issues": om_w})
            acr_w = check_acronym_invariance(src, cur)
            if acr_w:
                acronym_warnings.append({"id": bid, "issues": acr_w})
            gl_comp_w = check_active_glossary_compliance(src, cur, glossary)
            if gl_comp_w:
                glossary_compliance_warnings.append({"id": bid, "issues": gl_comp_w})
            corr_reg_w = check_correction_regressions(src, cur, correction_guards)
            if corr_reg_w:
                correction_regression_warnings.append({"id": bid, "issues": corr_reg_w})

        if b_type_cur not in ("CODE_BLOCK", "MATH_BLOCK", "SKIP"):
            num_w = check_numeric_invariance(src, cur)
            if num_w:
                numeric_warnings.append({"id": bid, "type": b_type_cur, "warnings": num_w})
        if b_type_cur not in ("CODE_COMMENT", "CODE_BLOCK", "MATH_BLOCK", "SKIP"):
            neg_w = check_negation_invariance(src, cur)
            if neg_w:
                negation_warnings.append({"id": bid, "warnings": neg_w})
        if b_type_cur not in ("CODE_COMMENT", "CODE_BLOCK", "MATH_BLOCK", "SKIP"):
            math_w = check_inline_math_invariance(src, cur)
            if math_w:
                math_invariance_warnings.append({"id": bid, "warnings": math_w})
        xr_w = check_cross_reference_consistency(src, cur)
        if xr_w:
            xref_warnings.append({"id": bid, "warnings": xr_w})
        if b.get("type") != "CODE_COMMENT":
            ebr_w = check_pt_br_editorial_format(cur)
            if ebr_w:
                editorial_br_warnings.append({"id": bid, "warnings": ebr_w})

        plain_cur = re.sub(r"<[^>]+>", "", cur).strip()
        # Exclui blocos protegidos (<c>, <m>, <code>) da busca de palavras duplicadas
        prose_for_dup = re.sub(r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>", " ", cur, flags=re.IGNORECASE | re.DOTALL)
        prose_for_dup = re.sub(r"<[^>]+>", "", prose_for_dup).strip()
        dup_m = _dup_word_re.search(prose_for_dup)
        if dup_m:
            duplicate_word_warnings.append({
                "id": bid,
                "word": dup_m.group(1),
                "excerpt": prose_for_dup[max(0, dup_m.start() - 20):min(len(prose_for_dup), dup_m.end() + 20)],
            })
        if b.get("type") != "CODE_COMMENT":
            bad_spell = check_pt_br_spelling(cur, source_text=src, extra_whitelist=spell_whitelist)
            if bad_spell:
                spelling_warnings.append({"id": bid, "words": bad_spell})
        budget = int(b.get("target_char_budget") or max(20, int(len(src) * 1.15)))
        if len(plain_cur) > max(budget + 18, int(budget * 1.28)):
            over_budget_blocks.append({
                "id": bid,
                "chars": len(plain_cur),
                "budget": budget,
            })

    stitch_warnings = check_cross_page_stitch_continuity(blocks, auto_fix=auto_fix)
    if auto_fix and any(sw.get("auto_fixed") for sw in stitch_warnings):
        modified = True

    if modified:
        b_path.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

    # Simulador Tipográfico no Loop (PyMuPDF real em memória) por lote:
    # mede Tier 1/2/3 e escala real em pontos (pt) de cada bloco traduzido neste lote.
    from .pdf_typesetter import simulate_project_typesetting

    src_pdf_path: Optional[Path] = None
    manifest_path = project_dir / "manifest.json"
    if manifest_path.exists():
        try:
            mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
            if mdata.get("source_pdf"):
                cand_pdf = Path(mdata["source_pdf"])
                if cand_pdf.exists():
                    src_pdf_path = cand_pdf
        except Exception:
            src_pdf_path = None

    sim = simulate_project_typesetting(
        blocks,
        min_diagram_scale=0.85,
        min_prose_scale=0.88,
        source_pdf=src_pdf_path,
    )
    if auto_fix and sim.get("over_compressed_blocks"):
        oc_map = {
            oc["id"]: int(oc["recommended_max_chars"])
            for oc in sim["over_compressed_blocks"]
            if oc.get("id") and oc.get("recommended_max_chars")
        }
        sim_modified = False
        for blk in blocks:
            bid_oc = blk.get("id")
            if bid_oc not in oc_map or blk.get("type") == "CODE_COMMENT":
                continue
            cur_oc = str(blk.get("translated_text") or "")
            if cur_oc in ("", "[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
                continue
            tight_oc, oc_applied = auto_tighten_over_compressed_text(cur_oc, max_chars=oc_map[bid_oc])
            if oc_applied and tight_oc != cur_oc:
                blk["translated_text"] = tight_oc
                typography_fixes.append({"id": bid_oc, "issues": oc_applied})
                sim_modified = True
        if sim_modified:
            b_path.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")
            sim = simulate_project_typesetting(
                blocks,
                min_diagram_scale=0.85,
                min_prose_scale=0.88,
                source_pdf=src_pdf_path,
            )

    from .semantic_qa import audit_batch_semantics

    semantic_qa_warnings = audit_batch_semantics(blocks)

    high_omissions = [
        w for w in omission_warnings
        if any(iss.get("severity") == "high" for iss in w.get("issues", []))
    ]
    severe_judge_semantic = [
        w for w in semantic_qa_warnings
        if w.get("judge_score") is not None and w.get("severity") == "high"
    ]
    high_phantom_bold = [
        w for w in phantom_style_warnings
        if any(iss.get("kind") == "phantom_bold_added" and iss.get("severity") == "high" for iss in w.get("issues", []))
    ]
    critical_correction_regressions = [
        w for w in correction_regression_warnings
        if any(iss.get("severity") == "critical" for iss in w.get("issues", []))
    ]

    # Fila cirúrgica de refinamento em taxonomia MQM (TEaR NAACL 2024 / GEMBA-MQM):
    # aponta somente os blocos que precisam de correção e a categoria exata do defeito.
    mqm_refine_queue: List[Dict[str, Any]] = []
    for w in untranslated_echo_warnings:
        mqm_refine_queue.append({
            "block_id": w["id"],
            "severity": "critical",
            "mqm_category": "Accuracy/Untranslated",
            "detail": w["warning"],
        })
    for w in residual_english_warnings:
        mqm_refine_queue.append({
            "block_id": w["id"],
            "severity": "critical",
            "mqm_category": "Accuracy/Untranslated",
            "detail": f"Inglês residual detectado (conf={w['en_confidence']}): {w['excerpt']}",
        })
    for w in english_step_heading_warnings:
        mqm_refine_queue.append({
            "block_id": w["id"],
            "severity": "major",
            "mqm_category": "Accuracy/Untranslated",
            "detail": f"Título de passo em inglês antes de ':': {w['heading']}",
        })
    for w in math_invariance_warnings:
        mqm_refine_queue.append({
            "block_id": w["id"],
            "severity": "critical",
            "mqm_category": "Accuracy/Math",
            "detail": "; ".join(w.get("warnings", [])),
        })
    for w in numeric_warnings:
        mqm_refine_queue.append({
            "block_id": w["id"],
            "severity": "critical",
            "mqm_category": "Accuracy/Mistranslation",
            "detail": "; ".join(w.get("warnings", [])),
        })
    for w in negation_warnings:
        mqm_refine_queue.append({
            "block_id": w["id"],
            "severity": "critical",
            "mqm_category": "Accuracy/Mistranslation",
            "detail": "; ".join(w.get("warnings", [])),
        })
    for w in omission_warnings:
        for iss in w.get("issues", []):
            mqm_refine_queue.append({
                "block_id": w["id"],
                "severity": "critical" if iss.get("severity") == "high" else "major",
                "mqm_category": "Accuracy/Omission",
                "detail": iss.get("message", ""),
            })
    for w in semantic_qa_warnings:
        is_crit = w.get("judge_score") is not None and w.get("severity") == "high"
        mqm_refine_queue.append({
            "block_id": w.get("block_id"),
            "severity": "critical" if is_crit else "major",
            "mqm_category": "Accuracy/Mistranslation",
            "detail": f"Divergência semântica ONNX (score={w.get('score')}, judge={w.get('judge_score')}): {w.get('source_preview', '')[:80]}",
        })
    for w in phantom_style_warnings:
        for iss in w.get("issues", []):
            mqm_refine_queue.append({
                "block_id": w["id"],
                "severity": "major" if iss.get("severity") == "high" else "minor",
                "mqm_category": "Style/Formatting",
                "detail": iss.get("message", ""),
            })
    for w in acronym_warnings:
        for iss in w.get("issues", []):
            mqm_refine_queue.append({
                "block_id": w["id"],
                "severity": "minor",
                "mqm_category": "Terminology/Acronym",
                "detail": iss.get("message", ""),
            })
    for w in glossary_compliance_warnings:
        for iss in w.get("issues", []):
            mqm_refine_queue.append({
                "block_id": w["id"],
                "severity": "major",
                "mqm_category": "Terminology/Inconsistency",
                "detail": iss.get("message", ""),
            })
    for w in correction_regression_warnings:
        for iss in w.get("issues", []):
            mqm_refine_queue.append({
                "block_id": w["id"],
                "severity": str(iss.get("severity") or "major"),
                "mqm_category": str(iss.get("mqm_category") or "Terminology/CorrectionRegression"),
                "detail": iss.get("message", ""),
            })
    for oc in sim.get("over_compressed_blocks", []):
        oc_sc = float(oc.get("scale", 1.0))
        if oc_sc < 0.78:
            mqm_refine_queue.append({
                "block_id": oc["id"],
                "severity": "major" if oc_sc < 0.68 else "minor",
                "mqm_category": "Style/OverCompressed",
                "detail": (
                    f"Fonte comprimida para {int(round(oc_sc * 100))}% "
                    f"({oc.get('current_chars')} chars; enxugue para <= {oc.get('recommended_max_chars')} chars)"
                ),
            })
    for sw in stitch_warnings:
        if not sw.get("auto_fixed"):
            mqm_refine_queue.append({
                "block_id": sw.get("tail_id") or sw.get("head_id") or "",
                "severity": "major",
                "mqm_category": "Fluency/CrossPageStitch",
                "detail": sw.get("issue", ""),
            })
    _sev_order = {"critical": 0, "major": 1, "minor": 2}
    mqm_refine_queue.sort(key=lambda item: (_sev_order.get(item["severity"], 9), str(item.get("block_id") or "")))

    blocking_reasons: List[str] = []
    if missing_translations:
        blocking_reasons.append(f"missing_translations={len(missing_translations)}")
    if toc_corrupted_warnings:
        blocking_reasons.append(f"toc_corrupted={len(toc_corrupted_warnings)}")
    if strict:
        if untranslated_echo_warnings:
            blocking_reasons.append(f"untranslated_echo={len(untranslated_echo_warnings)}")
        if residual_english_warnings:
            blocking_reasons.append(f"residual_english={len(residual_english_warnings)}")
        if english_step_heading_warnings:
            blocking_reasons.append(f"english_step_headings={len(english_step_heading_warnings)}")
        if math_invariance_warnings:
            blocking_reasons.append(f"math_invariance={len(math_invariance_warnings)}")
        blocking_numeric = [w for w in numeric_warnings if w.get("type") != "CODE_COMMENT"]
        if blocking_numeric:
            blocking_reasons.append(f"numeric_invariance={len(blocking_numeric)}")
        if negation_warnings:
            blocking_reasons.append(f"negation_invariance={len(negation_warnings)}")
        if high_phantom_bold:
            blocking_reasons.append(f"phantom_bold_high={len(high_phantom_bold)}")
        if high_omissions:
            blocking_reasons.append(f"omission_truncation={len(high_omissions)}")
        if severe_judge_semantic:
            blocking_reasons.append(f"semantic_qa_severe={len(severe_judge_semantic)}")
        if critical_correction_regressions:
            blocking_reasons.append(f"correction_regression={len(critical_correction_regressions)}")

    status = "PASSED" if not blocking_reasons else "FAILED"
    book_tm_entries = 0
    if status == "PASSED" and auto_fix:
        book_tm_entries = record_approved_batch_to_book_tm(book_id, blocks)
    return {
        "book_id": book_id,
        "batch_file": b_path.name,
        "status": status,
        "blocking_reasons": blocking_reasons,
        "book_tm_entries": book_tm_entries,
        "total_blocks": len(blocks),
        "translated_blocks": len(blocks) - len(missing_translations),
        "missing_translations": missing_translations,
        "auto_fixed_in_place": modified,
        "pt_br_fixes_count": len(pt_br_fixes),
        "editorial_polish_count": len(editorial_polish_notes),
        "html_tag_fixes_count": len(html_tag_fixes),
        "numeric_warnings_count": len(numeric_warnings),
        "numeric_warnings": numeric_warnings[:15],
        "negation_warnings_count": len(negation_warnings),
        "negation_warnings": negation_warnings[:15],
        "math_invariance_warnings_count": len(math_invariance_warnings),
        "math_invariance_warnings": math_invariance_warnings[:15],
        "xref_warnings_count": len(xref_warnings),
        "duplicate_word_warnings_count": len(duplicate_word_warnings),
        "duplicate_word_warnings": duplicate_word_warnings[:10],
        "spelling_warnings_count": len(spelling_warnings),
        "spelling_warnings": spelling_warnings[:15],
        "editorial_br_warnings_count": len(editorial_br_warnings),
        "editorial_br_warnings": editorial_br_warnings[:15],
        "typography_fixes_count": len(typography_fixes),
        "untranslated_echo_warnings_count": len(untranslated_echo_warnings),
        "untranslated_echo_warnings": untranslated_echo_warnings[:15],
        "english_step_heading_warnings_count": len(english_step_heading_warnings),
        "english_step_heading_warnings": english_step_heading_warnings[:15],
        "residual_english_warnings_count": len(residual_english_warnings),
        "residual_english_warnings": residual_english_warnings[:15],
        "phantom_style_warnings_count": len(phantom_style_warnings),
        "phantom_style_warnings": phantom_style_warnings[:15],
        "omission_warnings_count": len(omission_warnings),
        "omission_warnings": omission_warnings[:15],
        "acronym_warnings_count": len(acronym_warnings),
        "acronym_warnings": acronym_warnings[:15],
        "glossary_compliance_warnings_count": len(glossary_compliance_warnings),
        "glossary_compliance_warnings": glossary_compliance_warnings[:15],
        "correction_regression_warnings_count": len(correction_regression_warnings),
        "correction_regression_warnings": correction_regression_warnings[:15],
        "cross_page_stitch_warnings_count": len(stitch_warnings),
        "cross_page_stitch_warnings": stitch_warnings[:15],
        "semantic_qa_warnings_count": len(semantic_qa_warnings),
        "semantic_qa_warnings": semantic_qa_warnings[:15],
        "mqm_refine_queue_count": len(mqm_refine_queue),
        "mqm_refine_queue": mqm_refine_queue[:25],
        "toc_corrupted_warnings_count": len(toc_corrupted_warnings),
        "toc_corrupted_warnings": toc_corrupted_warnings[:15],
        "over_budget_blocks_count": len(over_budget_blocks),
        "over_budget_sample": over_budget_blocks[:10],
        "typeset_stats": sim["typeset_stats"],
        "over_compressed_count": sim["over_compressed_count"],
        "over_compressed_blocks": sim["over_compressed_blocks"][:10],
    }



def audit_project_quality(
    book_id: str,
    strict_compiled_pdf: bool = True,
    scan_rendered_images: bool = False,
    fail_on_mixed_boxes: bool = True,
    compiled_pdf_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executa a Auditoria Editorial 10/10 completa combinando:
    - `verify_project` (cobertura, PT-BR, glossário, tags HTML, invariância numérica/negação, colisões geométricas)
    - `audit_project_images` (manifesto de diagramas + integridade visual de widgets de UI + OCR opcional)
    - `simulate_project_typesetting` (Simulador Tipográfico no Loop medindo escala em pt de todos os blocos)
    - Portão pós-build do PDF compilado (quando já existe): colisões de glifos, invasão de margem,
      cabeçalhos correntes mutilados e títulos curtos não traduzidos.
    Calcula um `quality_score` determinístico (0..100).
    """
    from .image_auditor import audit_project_images
    from .index_sorter import audit_project_index_order_pt_br
    from .pdf_builder import load_all_project_blocks
    from .pdf_typesetter import simulate_project_typesetting
    from .title_synchronizer import audit_toc_bookmarks

    project_dir = WORK_DIR / book_id
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    source_pdf = Path(manifest["source_pdf"])

    ver = verify_project(book_id, auto_fix_pt_br=True, render_sample_pages=False)
    img_qa = audit_project_images(book_id, scan_rendered=scan_rendered_images)
    all_blocks = load_all_project_blocks(book_id)
    toc_bookmarks_qa = audit_toc_bookmarks(book_id)
    index_qa = audit_project_index_order_pt_br(all_blocks)
    sim = simulate_project_typesetting(all_blocks, source_pdf=source_pdf)

    # Portão de coerência terminológica Prosa × Figura × Botão de UI
    prose_fig_warnings: List[Dict[str, Any]] = []
    img_manifest_path = project_dir / "images" / "images_manifest.json"
    if img_manifest_path.exists():
        try:
            img_manifest_data = json.loads(img_manifest_path.read_text(encoding="utf-8"))
            prose_fig_warnings = check_prose_figure_ui_coherence(all_blocks, img_manifest_data)
        except Exception:
            prose_fig_warnings = []

    # Localiza o PDF compilado (quando existir) para aplicar o portão pós-build bloqueante
    compiled_pdf: Optional[Path] = None
    if compiled_pdf_path is not None and Path(compiled_pdf_path).is_file():
        compiled_pdf = Path(compiled_pdf_path).resolve()
    brep_path = project_dir / "build_report.json"
    if compiled_pdf is None and brep_path.exists():
        try:
            raw_out = str(json.loads(brep_path.read_text(encoding="utf-8")).get("output_pdf") or "").strip()
            if raw_out and Path(raw_out).is_file():
                compiled_pdf = Path(raw_out)
        except (OSError, json.JSONDecodeError):
            compiled_pdf = None
    if compiled_pdf is None:
        cand2 = OUTPUT_DIR / f"{source_pdf.stem}_PT-BR.pdf"
        if cand2.is_file():
            compiled_pdf = cand2

    compiled_qa: Dict[str, Any] = {
        "checked": False,
        "pdf_path": str(compiled_pdf) if compiled_pdf else None,
        "glyph_overlaps_count": 0,
        "vector_text_overlaps_count": 0,
        "stroke_crossings_count": 0,
        "margin_overflows_count": 0,
        "broken_running_headers_count": 0,
        "untranslated_headings_count": 0,
        "lost_math_symbols_count": 0,
        "math_zone_pixel_damages_count": 0,
        "horizontal_alignment_drifts_count": 0,
        "mixed_box_pages_count": 0,
        "residual_english_pages_count": 0,
        "residual_english_alert": False,
        "recommended_action": None,
        "glyph_overlaps_sample": [],
        "vector_text_overlaps_sample": [],
        "stroke_crossings_sample": [],
        "margin_overflows_sample": [],
        "broken_running_headers_sample": [],
        "untranslated_headings_sample": [],
        "lost_math_symbols_sample": [],
        "math_zone_pixel_damages_sample": [],
        "horizontal_alignment_drifts_sample": [],
    }
    if strict_compiled_pdf and compiled_pdf is not None and compiled_pdf.exists():
        start_p = int(manifest.get("extracted_page_range", [1, 1])[0])
        end_p = int(manifest.get("extracted_page_range", [1, 0])[1]) or None
        gov = scan_compiled_pdf_for_glyph_overlaps(compiled_pdf)
        vov = scan_compiled_pdf_for_vector_text_overlaps(
            compiled_pdf,
            start_page=start_p,
            source_pdf=source_pdf if source_pdf.is_file() else None,
            end_page=end_p,
        )
        sbc = scan_compiled_pdf_for_stroke_and_box_crossings(
            compiled_pdf,
            source_pdf=source_pdf if source_pdf.is_file() else None,
            start_page=start_p,
            end_page=end_p,
        )
        mov = scan_compiled_pdf_for_margin_overflows(compiled_pdf)
        hh = scan_compiled_pdf_for_heading_and_header_defects(source_pdf, compiled_pdf, start_page=start_p) if source_pdf.is_file() else {
            "broken_running_headers_count": 0,
            "broken_running_headers": [],
            "untranslated_headings_count": 0,
            "untranslated_headings": [],
        }
        lm = scan_compiled_pdf_for_lost_math_symbols(source_pdf, compiled_pdf, start_page=start_p, end_page=end_p) if source_pdf.is_file() else []
        mpd = (
            scan_compiled_pdf_for_math_zone_pixel_damage(
                source_pdf,
                compiled_pdf,
                locked_math_zones=manifest.get("locked_math_zones"),
                all_blocks=all_blocks,
                start_page=start_p,
                end_page=end_p,
            )
            if source_pdf.is_file()
            else []
        )
        ecb = scan_compiled_pdf_for_emptied_colored_boxes(source_pdf, compiled_pdf, start_page=start_p, end_page=end_p) if source_pdf.exists() else []
        h_drift = scan_compiled_pdf_for_horizontal_alignment_drift(compiled_pdf, all_blocks, start_page=start_p, end_page=end_p)
        res_en = scan_compiled_pdf_for_residual_english(compiled_pdf, start_page=start_p, end_page=end_p)
        from .visual_qa_onnx import audit_pdf_visual_anomalies

        vqa_pages = list(range(start_p, end_p + 1)) if end_p else None
        visual_qa_onnx = audit_pdf_visual_anomalies(source_pdf, compiled_pdf, pages=vqa_pages, top_k=15) if source_pdf.exists() else {
            "available": False,
            "pages_scanned": 0,
            "flagged_count": 0,
            "top_suspect_pages": [],
        }
        mixed_cnt = len(res_en.get("mixed_box_pages", []))
        res_pages_cnt = int(res_en.get("pages_count", 0))
        compiled_qa = {
            "checked": True,
            "pdf_path": str(compiled_pdf),
            "glyph_overlaps_count": len(gov),
            "vector_text_overlaps_count": len(vov),
            "stroke_crossings_count": len(sbc),
            "margin_overflows_count": len(mov),
            "broken_running_headers_count": hh["broken_running_headers_count"],
            "untranslated_headings_count": hh["untranslated_headings_count"],
            "lost_math_symbols_count": len(lm),
            "math_zone_pixel_damages_count": len(mpd),
            "emptied_colored_boxes_count": len(ecb),
            "horizontal_alignment_drifts_count": len(h_drift),
            "mixed_box_pages_count": mixed_cnt,
            "residual_english_pages_count": res_pages_cnt,
            "residual_english_alert": bool(mixed_cnt > 0),
            "recommended_action": (
                f"vertopress fix-residual {book_id} --extract" if mixed_cnt > 0 else None
            ),
            "residual_english": res_en,
            "visual_qa_onnx": visual_qa_onnx,
            "glyph_overlaps_sample": gov[:15],
            "vector_text_overlaps_sample": vov[:15],
            "stroke_crossings_sample": sbc[:15],
            "margin_overflows_sample": mov[:15],
            "broken_running_headers_sample": hh["broken_running_headers"][:15],
            "untranslated_headings_sample": hh["untranslated_headings"][:15],
            "lost_math_symbols_sample": lm[:15],
            "math_zone_pixel_damages_sample": mpd[:15],
            "emptied_colored_boxes_sample": ecb[:15],
            "horizontal_alignment_drifts_sample": h_drift[:15],
        }

    total_b = max(1, ver["total_blocks"])
    coverage_ratio = ver["translated_blocks"] / total_b
    callout_cols = len(ver["layout_collisions"]["callout_badge_collisions"])
    bbox_overlaps = len(ver["layout_collisions"]["block_bbox_overlaps"])
    missing_rendered_cnt = len(ver.get("missing_rendered_blocks", []))
    untranslated_cnt = len(ver["untranslated_blocks"]) + len(ver["untranslated_image_regions"])

    img_hard_errors = int(img_qa.get("hard_errors_count", 0))
    img_status = str(img_qa.get("status", "PASSED"))

    # Cálculo objetivo da nota (0..100)
    score = 100.0 * coverage_ratio
    score -= min(25.0, callout_cols * 5.0)
    score -= min(15.0, bbox_overlaps * 1.5)
    score -= min(20.0, missing_rendered_cnt * 2.5)
    score -= min(10.0, untranslated_cnt * 2.0)
    severe_compressed_cnt = sum(1 for oc in sim.get("over_compressed_blocks", []) if float(oc.get("scale", 1.0)) < 0.65)
    score -= min(25.0, compiled_qa["glyph_overlaps_count"] * 5.0)
    score -= min(25.0, compiled_qa["vector_text_overlaps_count"] * 5.0)
    score -= min(20.0, compiled_qa.get("stroke_crossings_count", 0) * 4.0)
    score -= min(15.0, compiled_qa["margin_overflows_count"] * 3.0)
    score -= min(25.0, compiled_qa["broken_running_headers_count"] * 5.0)
    score -= min(20.0, compiled_qa["untranslated_headings_count"] * 4.0)
    score -= min(25.0, compiled_qa["lost_math_symbols_count"] * 5.0)
    score -= min(25.0, compiled_qa.get("math_zone_pixel_damages_count", 0) * 5.0)
    score -= min(25.0, compiled_qa.get("emptied_colored_boxes_count", 0) * 10.0)
    score -= min(15.0, compiled_qa.get("horizontal_alignment_drifts_count", 0) * 3.0)
    cross_chap_rep = ver.get("cross_chapter_terminology") or {}
    cross_chap_drifts = list(cross_chap_rep.get("variant_drifts") or []) + list(
        cross_chap_rep.get("keep_in_english_drifts") or []
    )
    cross_chap_cnt = int(cross_chap_rep.get("total_drifts_count", len(cross_chap_drifts)))
    score -= min(10.0, cross_chap_cnt * 2.0)
    score -= min(15.0, severe_compressed_cnt * 2.5)
    if img_hard_errors > 0 or img_status != "PASSED":
        score -= min(25.0, max(5.0, img_hard_errors * 4.0))
    score = round(max(0.0, min(100.0, score)), 1)

    compiled_hard_fail = (
        compiled_qa["glyph_overlaps_count"] > 0
        or compiled_qa["vector_text_overlaps_count"] > 0
        or compiled_qa.get("stroke_crossings_count", 0) > 0
        or compiled_qa["margin_overflows_count"] > 0
        or compiled_qa["broken_running_headers_count"] > 0
        or compiled_qa["untranslated_headings_count"] > 0
        or compiled_qa["lost_math_symbols_count"] > 0
        or compiled_qa.get("math_zone_pixel_damages_count", 0) > 0
        or compiled_qa.get("emptied_colored_boxes_count", 0) > 0
        or compiled_qa.get("horizontal_alignment_drifts_count", 0) > 0
        or (fail_on_mixed_boxes and compiled_qa.get("mixed_box_pages_count", 0) > 0)
    )
    layout_hard_fail = (callout_cols > 0 or bbox_overlaps > 0)
    overall_status = (
        "PASSED"
        if (ver["status"] == "PASSED" and img_status == "PASSED" and not compiled_hard_fail and not layout_hard_fail)
        else "FAILED"
    )

    audit_summary = {
        "book_id": book_id,
        "status": overall_status,
        "quality_score": score,
        "coverage": {
            "translated_blocks": ver["translated_blocks"],
            "total_blocks": ver["total_blocks"],
            "untranslated_blocks_count": len(ver["untranslated_blocks"]),
            "untranslated_image_regions_count": len(ver["untranslated_image_regions"]),
        },
        "compiled_pdf_qa": compiled_qa,
        "typesetting_simulation": {
            "typeset_stats": sim["typeset_stats"],
            "over_compressed_count": sim["over_compressed_count"],
            "sample_over_compressed": sim["over_compressed_blocks"][:15],
        },
        "semantic_and_layout_qa": {
            "callout_badge_collisions_count": callout_cols,
            "block_bbox_overlaps_count": bbox_overlaps,
            "missing_rendered_blocks_count": missing_rendered_cnt,
            "pt_br_auto_fixed_count": len(ver["pt_br_linter_warnings"]),
            "glossary_auto_fixed_count": len(ver["glossary_warnings"]),
            "html_balance_auto_fixed_count": len(ver["html_balance_warnings"]),
            "numeric_warnings_count": len(ver["numeric_invariance_warnings"]),
            "negation_warnings_count": len(ver["negation_invariance_warnings"]),
            "cross_reference_warnings_count": len(ver.get("cross_reference_warnings", [])),
            "prose_figure_coherence_warnings_count": len(prose_fig_warnings),
            "prose_figure_coherence_sample": prose_fig_warnings[:15],
            "cross_chapter_terminology_drifts_count": cross_chap_cnt,
            "cross_chapter_terminology_drifts_sample": cross_chap_drifts[:15],
            "auto_tightened_blocks_count": len(ver.get("tightened_blocks", [])),
        },
        "image_quality_qa": {
            "status": img_qa.get("status", "PASSED"),
            "hard_errors_count": img_qa.get("hard_errors_count", 0),
            "warnings_count": img_qa.get("warnings_count", 0),
            "counts": img_qa.get("counts", {}),
        },
        "toc_bookmarks_qa": toc_bookmarks_qa,
        "index_qa": index_qa,
    }
    project_dir = WORK_DIR / book_id
    (project_dir / "audit_report.json").write_text(
        json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return audit_summary

