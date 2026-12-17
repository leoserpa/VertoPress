# 📖 Technical Reference — `traduz-livro` CLI, JSON Schemas, and HTML Rules

> **Language / Idioma:** **[🇧🇷 Português (PT-BR)](../pt-br/reference.md)** | **🇺🇸 English**  
> **Diátaxis Quadrant:** *Reference (Information-Oriented)* — Technical specification of all **25 CLI subcommands**, arguments, JSON data schemas, publisher profiles, PyMuPDF inline HTML rules, and the **52 modules in `src/`**. For architectural rationale, see the [ADRs in `docs/decisions/`](../decisions/README.md).

---

## 1. CLI Command Reference (`traduz-livro`)

Entrypoint: `.venv/bin/traduz-livro <subcommand> [options]` (or `.venv/bin/python cli.py <subcommand> [options]`).  
All commands output structured **UTF-8 JSON** to `stdout`.

| Subcommand | Syntax & Arguments | Technical Description |
| :--- | :--- | :--- |
| **`chapters`** | `traduz-livro chapters <pdf_path>` | Reads the level-1 PDF Bookmarks/TOC tree and returns every chapter with `chapter_index`, `title`, `start_page`, `end_page`, and `page_count`. |
| **`extract`** | `traduz-livro extract <pdf_path> [--book-id ID] [--pages X-Y] [--chapter Q] [--vision \| --no-vision]` | Disassembles the PDF into `work/<book_id>/`, detects the publisher profile, runs the Zero-Leak prose coverage audit (`scan_source_pdf_for_unextracted_prose`), automatically executes `doctor --preflight --apply`, and injects `glossary_hints` into text batches and `images_manifest.json`. |
| **`download-models`** | `traduz-livro download-models` | Downloads the lightweight `DocLayout-YOLO DocStructBench` model (~40 MB, ONNX CPU) into `assets/models/` for automatic `isolate_formula`, table, and figure zone detection. |
| **`status`** | `traduz-livro status <book_id>` | Reports translation progress counts and percentages for text blocks (`text_blocks`) and raster image regions (`image_regions`) per batch. |
| **`check-batch`** | `traduz-livro check-batch <book_id> <batch_files...> [--no-fix] [--lenient] [--export-review \| --apply-review]` | With `--export-review`, writes `work/<book_id>/review_queue.json` holding the MQM-flagged blocks for a second model to review; with `--apply-review`, applies only suggestions that pass the objective gates, logs each one to `corrections.jsonl`, and re-checks the batches. Without these flags: validates one or more `batch_NNN.json` files. Checks for untranslated blocks, runs the Anti-Lusitanism linter (PT-PT $\rightarrow$ PT-BR), canonical glossary enforcer, and automatic editorial tightening for over-compressed blocks (`Style/OverCompressed` when `scale < 0.78`), flags same-line consecutive duplicate words (`duplicate_word_warnings`), validates `<c>`, `<m>`, and HTML tag balance, and records approved pairs into the live intra-book TM (`work/<book_id>/book_tm.json`). Returns `"status": "PASSED"` or `"FAILED"`. |
| **`check-code-comments`** | `traduz-livro check-code-comments <book_id> [--apply]` | Audits all `CODE_COMMENT` blocks, fixing comment artifacts, protecting technical identifiers, and enforcing horizontal conciseness. |
| **`check-images`** | `traduz-livro check-images <book_id> [--no-ocr-scan] [--inject-glossary] [--ocr-engine {auto,rapidocr,tesseract}]` | Audits raster diagrams in `images_manifest.json` and rendered PNGs: mixed English, consecutive duplicate words, numeric mismatches, unbalanced/nested `<span>` tags, suspicious `skip_region` flags, and residual post-render English via RapidOCR (with Tesseract fallback); `--inject-glossary` populates `glossary_hints` from `glossary.json`. |
| **`sync-titles`** | `traduz-livro sync-titles <book_id> [--apply]` | Synchronizes canonical chapter and section titles across `toc.json` (auto-backfilling empty PDF sidebar bookmarks from translated headings), chapter openers (including headings with inline tags), running headers, and in-prose section cross-references (`seção <i>...</i>` / `“...”`). |
| **`doctor`** | `traduz-livro doctor <book_id> [--apply] [--preflight]` | Pre-Build Structure & Layout Doctor: diagnoses and auto-heals misclassified `center` body paragraphs, merged mid-block `■`/`\uf0a1` bullets, missing TOC page numbers, duplicated tails on split blocks, and overflowing hybrid screenshot callouts; with `--preflight`, merges inline-code-split paragraphs prior to translation. |
| **`visual-audit`** | `traduz-livro visual-audit <book_id> [--pdf PATH] [--pages LIST] [--dpi 72]` | 100% offline Pixel-Diff Visual Auditor: scans all book pages comparing original vs. translated renders to detect untouched vector/raster figures (`untouched_figure_pages`) and new text colliding with vector strokes (`stroke_collision_alerts`). |
| **`harmonize-terms`** | `traduz-livro harmonize-terms <book_id> [--apply] [--inject-batch-hints]` | Scans short recurring technical terms (`1..4` words, $\le 42$ chars) across both vector text batches (`batches/batch_*.json`) and raster diagram regions (`images_manifest.json`), harmonizing variations to the majority canonical translation. |
| **`term-fix`** | `traduz-livro term-fix <book_id> [--rule "wrong -> right"] [--rules-file PATH] [--apply]` | Fixes inconsistent terminology across JSON batches, TOC (`toc.json`), and diagrams (`images_manifest.json`) without retranslating the book. |
| **`render-images`** | `traduz-livro render-images <book_id> [--pages LIST] [--sync-clones]` | Applies adaptive background inpainting and renders PT-BR typography with $2\times$ LANCZOS supersampling and a closed-loop self-healing collision pass against region/obstacle overlaps (up to 4 in-memory passes). |
| **`sort-index`** | `traduz-livro sort-index <book_id> [--pages X-Y]` | Detects (or accepts via `--pages`) trailing 2-column Back-of-Book Index pages, regroups main entries and subentries alphabetically A–Z in PT-BR, and reflows them across mirrored 2-column templates. |
| **`build`** | `traduz-livro build <book_id> [--output PATH] [--pages LIST] [--chunk-size N] [--bilingual] [--theme {default,sepia}] [--full] [--optimize-existing] [--strict]` | Hardened compiler-mode build with automatic per-page SHA-256 incremental rebuild (`page_fingerprints`; `--full` forces a clean full rebuild and `--optimize-existing` losslessly compacts an already compiled PDF via `subset_fonts` + `garbage=4`): syncs duplicate figures (`image_sha256`), auto-runs `doctor`, `harmonize-terms`, `sync-titles`, and `sort-index` prior to PNG rendering, compiles the deduplicated vector PDF, and runs `post_build_qa`; with `--strict`, exits with code `1` on defects. |
| **`patch-pages`** | `traduz-livro patch-pages <book_id> --pages LIST [--pdf PATH] [--no-proof]` | Re-renders, recompiles, and atomically splices only the requested pages into an already compiled target PDF while preserving TOC and metadata. |
| **`refresh`** | `traduz-livro refresh <book_id> --pages LIST [--output PATH] [--strict]` | Fast targeted revision loop: runs `render-images --pages`, `build --pages`, `proof-sheet --pages`, and targeted collision/margin/header checks only on the edited pages. |
| **`fix-residual`** | `traduz-livro fix-residual <book_id> [--pages LIST] [--pdf PATH] [--extract \| --apply] [--no-proof]` | Closed-loop post-build fixer for residual English and mixed EN/PT-BR boxes: scans the compiled PDF (heuristics + `lingua-language-detector`), extracts missing blocks into `batches/batch_*.json` and `residual_queue.json` (`--extract`), validates with `check-batch`, splices updated pages atomically (`--apply`), and re-scans before $\rightarrow$ after. |
| **`certify`** | `traduz-livro certify <book_id> [--output PATH] [--no-ocr-scan] [--allow-residual] [--no-build] [--no-proof] [--report-only]` | Single-command closed-loop editorial certifier: runs full auto-healing, strict `check-batch` across 100% of batches (aggregating `mqm_refine_queue`), `toc.json` sidebar bookmark completeness (`untranslated_toc_bookmarks`) and Back-of-Book A-Z index order (`unsorted_or_corrupted_index`) gates, diagram rendering + `check-images`, `build`, `fix-residual`, and `audit --strict`, writing `work/<book_id>/certification_report.json`. |
| **`verify`** | `traduz-livro verify <book_id>` | Validates translation coverage, protected tokens, and PT-BR rules, saving `work/<book_id>/verification_report.json` and sample PNG proofs. |
| **`audit`** | `traduz-livro audit <book_id> [--strict] [--strict-residual] [--scan-images] [--skip-compiled-pdf]` | Runs the 10/10 Editorial Quality Audit and blocking post-build release gate: in-memory typesetting simulation (`Tier 1/2/3` and severe crushing `< 0.65`), numeric/negation/math invariance, bbox overlaps, UI widget visual integrity (`ui_widget_loss`), and compiled PDF scans (`glyph_overlaps`, `margin_overflows`, `stroke_crossings`, `math_zone_pixel_damages`, broken running headers, untranslated short headings, and mixed EN/PT-BR box alerts). With `--strict`, exits with code `1` on failure. |
| **`canary`** | `traduz-livro canary <book_id> [--pages LIST] [--max-pages 6] [--strict]` | Pre-scale canary validation: selects stratified sample pages, compiles `canary_preview.pdf` in seconds (without overwriting `build_report.json`), runs layout/header gates, and generates `proof_sheet.html` before full-book translation. |
| **`proof-sheet`** | `traduz-livro proof-sheet <book_id> [--pdf PATH] [--pages LIST] [--max-pages N]` | Renders side-by-side comparison PNGs (EN vs. PT-BR) at 150 DPI, audits real glyph collisions (`glyph_overlaps`) and margin bleeds (`margin_bleeds`) on the compiled PDF, and generates `work/<book_id>/proofs/proof_sheet.html` and `.md`. |
| **`merge`** | `traduz-livro merge <book_ids...> [--output PATH] [--full-book]` | Merges multiple subprojects in `work/` into a single consolidated PDF file. |
| **`sync-tm`** | `traduz-livro sync-tm [--book-id ID] [--autofill-exact] [--no-images]` | Without `--book-id`, consolidates all translated pairs from real book projects into `work/global_tm_cache.json` and the shared terminology into `work/global_glossary.json`. With `--book-id`, propagates exact/fuzzy hints, semantic paraphrase matches (`tm_hint` / `tm_examples`), and optional exact autofill (`--autofill-exact`) from the live intra-book TM (`work/<book_id>/book_tm.json`) into pending batches and `images_manifest.json`. |

---

## 2. Work Directory JSON Schemas (`work/<book_id>/`)

### 2.1. Translation Batch (`batches/batch_NNN.json`)

```json
{
  "batch_id": 1,
  "locale": "pt-BR",
  "instructions": "Traduza cada 'source_text' para Português do Brasil (PT-BR)...",
  "blocks": [
    {
      "id": "p025_b006",
      "page": 25,
      "type": "DIAGRAM_LABEL",
      "source_text": "Large language models",
      "translated_text": "Grandes modelos de linguagem",
      "orig_line_count": 1,
      "source_char_count": 21,
      "target_char_budget": 23,
      "bbox": [215.79, 237.21, 294.61, 244.24],
      "redact_bbox": [215.79, 237.21, 294.61, 244.24],
      "font_category": "sans",
      "orig_font_name": "Arial-BoldMT-Bold",
      "font_size": 7.03,
      "bold": true,
      "italic": false,
      "color": "#000000",
      "align": "center",
      "line_height": 1.2,
      "first_line_indent": 0.0,
      "dir": [1.0, 0.0],
      "origin": [215.79, 242.8],
      "protected_tokens": {}
    }
  ]
}
```

#### Special Block Control Fields
- `"type"`: `"PROSE"` | `"DIAGRAM_LABEL"` | `"CODE_COMMENT"` | `"FOOTNOTE"` | `"TABLE_CELL"`.
- `"translated_text"`:
  - Translated PT-BR string;
  - `"[REDACT_ONLY]"`: Redacts original English glyphs inside `"redact_bbox"` without inserting new text (used when a split block has been merged into an adjacent block);
  - `"[REMOVE_WATERMARK]"`: Erases watermark text with a white fill `(1, 1, 1)`.
- `"skip_redact"` (`bool`, optional): When `true`, leaves the original PDF glyphs untouched (used for pure numeric tensor matrices, English dataset sample tokens inside fixed vector boxes, or identical cover text).
- `"erase_vector_drawings"` (`bool`, optional) and `"erase_rect"` (`[x0, y0, x1, y1]`, optional): Covers vector curves in the region before typesetting (used for vector-outlined equations `"vector_fraction"` and clearing old index divider lines).
- `"circular_arc"` (`dict`, optional): Renders text distributed along a $360^\circ$ circular ring (`cx`, `cy`, `radius`, `start_angle_deg`, `span_angle_deg`, `font_size`).

---

## 3. Inline HTML Markup Supported by the Typesetting Engine

`prepare_block_html` converts lightweight inline tags into HTML/CSS for PyMuPDF's `page.insert_htmlbox`:

| Tag | Purpose | Mandatory Rule |
| :--- | :--- | :--- |
| `<c id="c1">...</c>` | Protected inline code token (`monospace`) | Both `id` and inner content are restored from `protected_tokens` and must never be translated. |
| `<m id="m1">...</m>` | Protected inline math token | Both `id` and inner content must remain unchanged. |
| `<b>...</b>` | Inline bold | May wrap `<i>`, `<u>`, `<s>`, or `<span style="color:#HEX">`. |
| `<i>...</i>` | Inline italic | Used for emphasis, book titles, and single-letter math variables. |
| `<u>...</u>` | Inline underline | Automatically detected from short horizontal vector strokes underneath words in the source PDF. |
| `<s>...</s>` | Inline strikethrough | Automatically detected from horizontal vector strokes crossing through words in the source PDF. |
| `<sup>...</sup>` / `<sub>...</sub>` | Superscript and subscript | Geometrically detected from baseline offset (`sp_cy`) and relative font size. |
| `<span style="color:#HEX">...</span>` | Per-span inline color | **MUST always be the innermost tag** when combined with `<b>`, `<i>`, `<u>`, or `<s>` (e.g., `<u><b><span style="color:#0a509c">texto</span></b></u>`). |

---

## 4. Python Modules in `src/`

| File | Primary Responsibility |
| :--- | :--- |
| [src/config.py](../../src/config.py) | Global paths, mapping of the 32 embedded Unicode fonts in `assets/fonts/`, and Anti-Lusitanism dictionary (`PT_BR_REPLACEMENTS`). |
| [src/classifier.py](../../src/classifier.py) | Semantic block classifier (`SKIP`, `MATH_BLOCK`, `CODE_BLOCK`, `DIAGRAM_LABEL`, `PROSE`) and code comment extractor (`extract_code_comment`). |
| [src/pdf_extractor.py](../../src/pdf_extractor.py) | Extraction pipeline orchestrator and backward-compatible facade (`extract_pdf_project`), delegating normalization, geometry, and enrichment to dedicated single-responsibility submodules. |
| [src/extractor_text_norm.py](../../src/extractor_text_norm.py) | Unicode ligature/PUA normalization, automatic inline technical token protection (`<c>`), inline HTML payload builder (`_build_rich_prose_payload`), and code-comment extraction. |
| [src/extractor_geometry.py](../../src/extractor_geometry.py) / [src/extractor_line_merge.py](../../src/extractor_line_merge.py) / [src/extractor_tables.py](../../src/extractor_tables.py) | Geometric page analysis: table detection (including *booktabs*, `colspan`, and horizontal-rule row splitting), vector diagram/bullet detection, collinear line merging (`_merge_collinear_lines`), logical paragraph/TOC segmentation, and 2-column reading order (`sort_page_blocks_column_aware`). |
| [src/extractor_enrichment.py](../../src/extractor_enrichment.py) | Domain glossary extraction (`_extract_candidate_terms`), structural context hints, cross-page/column semantic stitching (`cross_page_stitch`), and cohesive batch partitioning that keeps split page-turn sentences inside the same batch. |
| [src/visual_diff_auditor.py](../../src/visual_diff_auditor.py) | 100% offline full-book pixel-diff visual auditor (`run_full_book_visual_diff_audit`) detecting untouched figures and vector-stroke collisions. |
| [src/pdf_typesetter.py](../../src/pdf_typesetter.py) / [src/typesetter_geometry.py](../../src/typesetter_geometry.py) / [src/typesetter_special.py](../../src/typesetter_special.py) | Vector-barrier and horizontal-rule target rectangle computation (`extract_page_vector_obstacles`, `compute_smart_target_rect`), inline HTML preparation, sibling box and whole-table multi-line scale equalization (`equalize_sibling_box_scales`), specialized renderers (TOC, circular arc, rotated), 3-tier Auto-Fit typesetting (`typeset_block_on_page`), and `spawn` multi-core simulation via `measure_htmlbox_fit`. |
| [src/pdf_builder.py](../../src/pdf_builder.py) / [src/pdf_postprocess.py](../../src/pdf_postprocess.py) | Background-color-aware surgical glyph redaction (`resolve_background_fill_rgb`), automatic per-page SHA-256 incremental rebuild (`page_fingerprints`), lossless font-subsetting & binary stream deduplication (`save_optimized_pdf`, `optimize_existing_pdf_file`), `xref` image replacement, PT-BR metadata, link re-anchoring, `/PageLabels`, clickable internal links, reading themes, and side-by-side bilingual study edition builder. |
| [src/math_protector.py](../../src/math_protector.py) | Surgical inline vector math protection (`∑`/`∫`/`∏`/`√`, math-font symbols, and stacked fractions excluding table grids), Adobe Symbol decoding, truncated UTF-16 `/ToUnicode` surrogate recovery, lost-math-symbol PDF auditing, and visual pixel-diff guardian for locked math zones (`scan_compiled_pdf_for_math_zone_pixel_damage`). |
| [src/pt_hyphenator.py](../../src/pt_hyphenator.py) | PT-BR syllabic hyphenator backed by the official LibreOffice `pyphen` dictionary, closed-prefix orthographic overrides (`sub-li-nhar`, `ab-rup-to`), and pure-Python phonological fallback. |
| [src/pt_spellchecker.py](../../src/pt_spellchecker.py) | 100% offline PT-BR spellchecker (`spylls` + Hunspell `pt_BR`) with cached vocabulary lookup and automatic whitelisting for code (`<c>`, `<m>`), source-preserved technical terms, and `glossary.json`. |
| [src/vector_math_detector.py](../../src/vector_math_detector.py) | Detection of vector-outlined equations without font data (`detect_vector_outlined_equations_on_page`), inline vector underlines/strikethroughs, and $360^\circ$ circular arc text. |
| [src/index_sorter.py](../../src/index_sorter.py) | Trailing Back-of-Book Index page detector (`detect_index_pages`), adaptive alphabetical A–Z PT-BR re-sorter for 1-column and 2-column layouts, and PT-BR alphabetical order & page-locator auditor (`audit_project_index_order_pt_br`). |
| [src/image_pipeline.py](../../src/image_pipeline.py) / [src/image_ocr_rapid.py](../../src/image_ocr_rapid.py) / [src/image_structural_mask.py](../../src/image_structural_mask.py) / [src/image_region_merger.py](../../src/image_region_merger.py) / [src/image_inpaint.py](../../src/image_inpaint.py) / [src/image_text_fit.py](../../src/image_text_fit.py) / [src/image_editor.py](../../src/image_editor.py) | Modular raster figure pipeline: hybrid **RapidOCR** (ONNX CPU, including 90° vertical axes) + Tesseract `--psm 7` spacing rescue, `ui_screenshot`/`chart_plot`/`architecture_diagram` classifier, dark-banner color polarity guard, graphic-bar and colored-legend-dot shields, `container_box` anchoring, bilinear gradient inpainting + ghost-ink healing, Dingbat normalization, and parallel `ThreadPoolExecutor` rendering. |
| [src/image_auditor.py](../../src/image_auditor.py) | Deterministic `check-images` gate (`audit_project_images`) checking mixed English, duplicate words, number mismatches, `<span>` markup, suspicious skips, and post-render residual English via RapidOCR (or parallel Tesseract with `OMP_THREAD_LIMIT=1`). |
| [src/layout_doctor.py](../../src/layout_doctor.py) | Pre-build structural doctor (`doctor --preflight` / `--apply`) auto-healing misclassified `center` prose, merged bullets, missing TOC numbers, duplicated split tails, and hybrid screenshot callouts. |
| [src/layout_vision.py](../../src/layout_vision.py) | Optional `DocLayout-YOLO DocStructBench` ONNX Runtime CPU layout detector (~40 MB) for isolated formulas, tables, and figures. |
| [src/editorial_polisher.py](../../src/editorial_polisher.py) | PT-BR editorial polisher for fluency, calque cleanup, and typographic normalization. |
| [src/font_manager.py](../../src/font_manager.py) | Embedded Unicode font resolver (`Gelasio`, `Inter`, `Noto SemiCondensed`, `JetBrainsMono`, `RobotoCondensed`, `Liberation`, and `DejaVuMathTeXGyre` math fallback) for PyMuPDF and Pillow. |
| [src/glossary_enforcer.py](../../src/glossary_enforcer.py) | Per-book canonical technical glossary enforcement and auditing. |
| [src/publisher_profiles.py](../../src/publisher_profiles.py) | Declarative publisher profile detection and loader for the 9 publisher profiles in `profiles/` (Manning, O'Reilly, Apress, Packt, PragProg, No Starch, Wiley, Springer, Academic). |
| [src/tm_store.py](../../src/tm_store.py) | Persistent storage and sync for the global Translation Memory (`work/global_tm_cache.json`) plus concurrency-safe live intra-book TM (`record_approved_batch_to_book_tm` via `fcntl.flock` and `propagate_book_tm_hints`). |
| [src/code_comment_translator.py](../../src/code_comment_translator.py) | Code comment (`CODE_COMMENT`) auditing and sanitization. |
| [src/title_synchronizer.py](../../src/title_synchronizer.py) | Canonical title synchronization across `toc.json` (including automatic bookmark backfill and `audit_toc_bookmarks`), chapter openers, running headers, and in-prose section cross-references. |
| [src/terminology_harmonizer.py](../../src/terminology_harmonizer.py) | Unified cross-chapter and cross-modal terminology consistency analysis and harmonization across text batches (`batches/batch_*.json`) and raster diagram regions (`images_manifest.json`). |
| [src/verifier.py](../../src/verifier.py) / [src/verifier_linguistics.py](../../src/verifier_linguistics.py) / [src/verifier_pdf_scans.py](../../src/verifier_pdf_scans.py) / [src/proof_sheet.py](../../src/proof_sheet.py) | PT-BR/HTML/invariance linguistic validators, compiled-PDF scanners (glyphs, margins, table-rule and vector-box border crossings `scan_compiled_pdf_for_stroke_and_box_crossings`, headers/headings, links, and `lingua-language-detector` residual-English scan), single-batch validator (`verify_single_batch`), and blocking post-build release gate (`audit_project_quality`). |
| [src/residual_fixer.py](../../src/residual_fixer.py) | Closed-loop `fix-residual` pipeline (`scan_and_extract_residual_blocks`, `apply_residual_queue`) combining residual-English/mixed-box scanning, surgical re-extraction into owning batches, `check-batch` validation, and atomic post-build page splicing. |
| [src/quality_lab.py](../../src/quality_lab.py) | Quality Lab ([ADR-014](../decisions/014-quality-lab-benchmark-and-cross-model-review.md)): correction logging (`corrections.jsonl`) and DPO export, Gold Benchmark scored with chrF++ and objective gates, pre-translation brief (`style_guide.json`), monolingual PT-BR proofreading (`proofread_queue.json`), GEMBA-MQM cross-model review (`mqm_report.json`), and Best-of-N QE+MBR reranking. Usage: `python -m src.quality_lab benchmark-build \| benchmark-score \| export-corrections \| research-brief \| proofread-export \| proofread-apply \| mqm-report \| rerank-candidates`. |
| [src/certifier.py](../../src/certifier.py) | Single-command closed-loop editorial certifier (`certify_project`), chaining auto-healing, strict `check-batch` across 100% of batches, diagram rendering/auditing, build, `fix-residual`, and `audit --strict` into `certification_report.json`. |
