# 🧠 Architecture & Explanation — How the `Traduz_Livro` Engine Works

> **Language / Idioma:** **[🇧🇷 Português (PT-BR)](../pt-br/explanation.md)** | **🇺🇸 English**  
> **Diátaxis Quadrant:** *Explanation (Understanding-Oriented)* — An in-depth discussion of the architectural decisions, geometric algorithms, and quality gates that enable translating technical PDF books while preserving 100% print-grade vector fidelity.

---

## 1. Why Is Translating Technical PDFs So Hard?

A PDF file is **not** a structured document format like HTML, Markdown, or DOCX. A PDF is a canvas of low-level drawing instructions placed at absolute $(x, y)$ coordinates:
- Paragraphs do not exist natively: every line (and often individual words or kerned syllables) is emitted as a separate drawing instruction.
- **Brazilian Portuguese text expands by 15% to 25%** compared to technical English (*"Fine-tuning"* $\rightarrow$ *"Ajuste fino"*, *"Byte pair encoding"* $\rightarrow$ *"Codificação por pares de bytes"*).
- Technical diagrams interleave **vector paths** (rounded rectangles, arrows, callout lines, braces) with **vector text labels** positioned just a few points inside box walls.
- Conventional PDF translation tools make two fatal mistakes:
  1. **They flatten pages into bitmaps** (destroying vector sharpness and text selection), or
  2. **They draw opaque white rectangles** over the page (erasing diagram box borders, shaded zebra-table backgrounds, and adjacent section numbers) and insert text that overflows or shrinks unreadably.

**`Traduz_Livro`** was engineered to solve these root causes through a **100% vector, surgical, and deterministic architecture**.

---

## 2. Vector Pipeline Overview

```mermaid
flowchart TD
    A["Source English PDF"] --> B["1. Geometric Extractor (src/pdf_extractor.py)"]
    A --> C["2. Raster Image OCR Pipeline (src/image_pipeline.py)"]
    B --> D["JSON Batches + TOC + Glossary + Global TM"]
    C --> E["images_manifest.json"]
    D --> F["3. Multi-Agent Editorial Desk + check-batch"]
    E --> G["4. Inpainting & 2x Supersampling (src/image_editor.py)"]
    F --> H["5. Sanitization: sync-titles + harmonize-terms + sort-index"]
    G --> I["6. Vector Builder & 3-Tier Auto-Fit (src/pdf_builder.py + src/pdf_typesetter.py)"]
    H --> I
    I --> J["7. Zero-Defect Gate: audit + proof-sheet (0 glyph overlaps)"]
    J --> K["Final PT-BR PDF + Side-by-Side Bilingual Study Edition"]
```

---

## 3. The Five Architectural Pillars

### 3.1. Collinear Merging, Table-of-Contents Stitching, and 2-Column Reading Order

In [src/pdf_extractor.py](../../src/pdf_extractor.py), extraction passes through four geometric stages before emitting JSON blocks:
1. **Ligature and PUA Glyph Normalization**: Converts typographic ligatures (`ﬁ`, `ﬂ`, `ﬀ`) and *Private Use Area* codes from Symbol/Wingdings fonts (`\uf0a1` $\rightarrow$ `■`, `\uf061` $\rightarrow$ `α`, `\uf077` $\rightarrow$ `ω`) into standard Unicode.
2. **Drop-Cap / Decorative Chapter Number Splitting & Collinear Merging (`_merge_collinear_lines`)**:
   - Automatically separates large decorative chapter numbers and drop-caps (e.g., `27pt` gray chapter numbers next to `13pt` titles in Manning TOCs) into their own untouched `SKIP` block so their tall vertical bounding box never overlaps or redacts row `1.1`, `2.1`, `3.1` immediately below.
   - Merges inline TOC page numbers (`gap <= 16pt`, joined with `\u2003`) and level-3 run-in subsections separated by gold bullets `■` (`\u2002`), ensuring both 1-line and 2-line TOC titles flow naturally with their page numbers.
3. **The Line-Wrap Theorem & Cell Continuation (`_segment_block_into_logical_paragraphs`)**:
   - Reconstructs multi-line paragraphs while distinguishing natural line wraps from structured TOC and Back-of-Book Index entries.
   - Tolerates negative vertical top gaps (`v_gap >= -4.8pt`) caused by inline mathematical superscripts (`x^(2)`, `q^(2)`) when the baseline step (`dy1`) is normal, preventing diagram annotations with math formulas from splitting in half.
4. **Universal 2-Column Detector (`sort_page_blocks_column_aware`)**:
   - When a page exhibits a multi-column layout (academic papers, Springer/MIT Press books, sidebars, or Back-of-Book Indexes), orders blocks strictly by column (Column 1 top $\rightarrow$ bottom, then Column 2 top $\rightarrow$ bottom) and stitches sentences split across columns (`intra_page_column_stitch`) and across pages (`cross_page_stitch`).
5. **Surgical Extraction of Colored Agent Prompts and Markdown Outputs in Code Boxes**:
   - In [src/classifier.py](../../src/classifier.py) and [src/pdf_extractor.py](../../src/pdf_extractor.py), Markdown agent outputs (`### Heading`, `**bold**`) and natural-language multi-line prompt instructions painted with a uniform chromatic string-literal color (e.g., `#50a14f` inside `"""..."""`) are separated from assignments and executable code (`_split_code_box_prompt_groups`, `_is_colored_prompt_prose_block`), with inline tool calls and identifiers automatically wrapped in protected `<c id="cN">` tags (`_protect_prompt_inline_code_tokens`), while keeping JSON (`{...}`), SQL, and real code 100% locked as `CODE_BLOCK`.

---

### 3.2. Surgical Glyph Redaction Without Erasing Vector Art or Colored Backgrounds

In [src/pdf_builder.py](../../src/pdf_builder.py), removing the original English text **never** paints opaque white boxes over vector art:
- Redaction annotations use `fill=None` combined with:
  - `images=pymupdf.PDF_REDACT_IMAGE_NONE` (preserves 100% of underlying raster images);
  - `graphics=pymupdf.PDF_REDACT_LINE_ART_NONE` (preserves 100% of vector boxes, arrows, table borders, and colored callout backgrounds).
- Each redaction rectangle is inset vertically by `v_inset = 1.2pt`, ensuring that redacting a line never clips ascenders or descenders of an adjacent untouched line (`SKIP`, code, or math).

---

### 3.3. Vector-Barrier-Aware Target Rectangle Expansion (`compute_smart_target_rect`)

To allow PT-BR translations (15%–25% longer) to remain at **100% font size** without unnecessary compression:
1. **`extract_page_vector_obstacles(page)`** ([src/pdf_typesetter.py](../../src/pdf_typesetter.py#L166-L239)) inspects `page.get_drawings()` and extracts the true vertical walls of diagram boxes and table dividers while **filtering out**:
   - Open diagonal callout pointer lines (`fill=None` without rectangle primitives `'re'`), which would otherwise create fake vertical walls at their bounding-box corners;
   - Inner borderless patches (`stroke=None`) sharing the exact same fill color as an enclosing outer box.
2. **`compute_smart_target_rect`** measures the true available clearance to the left (`free_left_vec`) and right (`free_right_vec`) vector box walls and to neighboring text blocks (`all_page_bboxes` filtered free of internal raw sub-blocks):
   - 1- to 3-line labels positioned with symmetric margins inside a vector box are automatically centered and expand symmetrically up to `1.5pt` from the box walls;
   - Centered running headers and right-aligned `30pt` display titles expand into the open whitespace of the page, staying at **100% of the original font size**.

---

### 3.4. 3-Tier Auto-Fit Typesetting Engine + PT-BR Phonological Hyphenation

Once the optimal `target_rect` is computed, `typeset_block_on_page` ([src/pdf_typesetter.py](../../src/pdf_typesetter.py#L554-L915)) applies Brazilian Portuguese phonological syllabic hyphenation (`&shy;` via [src/pt_hyphenator.py](../../src/pt_hyphenator.py)) and attempts three progressive tiers:
- **Tier 1 (Primary Font at 95%–100% Scale)**: Uses the primary embedded font families (`Gelasio` for serif, `Inter` for sans-serif, `JetBrainsMono` for code) with `scale_low=0.95`. On full technical books such as *Build a Large Language Model (From Scratch)*, **93.0% of all blocks across the book** render directly in Tier 1.
- **Tier 2 (SemiCondensed Variant at 90%–100% Scale)**: If the translated text expanded beyond the normal font width, switches to `NotoSerif-SemiCondensed` or `NotoSans-SemiCondensed`, gaining ~14% horizontal capacity without reducing glyph height.
- **Tier 3 (Continuous Auto-Scale Guarantee)**: For tightly constrained boxes, smoothly scales the font down (`scale_low=0.0`), guaranteeing **zero text truncation**.

---

### 3.5. The *Zero-Defect Publisher Gate*

No page is ever accepted merely because the build command returned exit code `0`. [src/verifier.py](../../src/verifier.py) and [src/proof_sheet.py](../../src/proof_sheet.py) inspect the **compiled output PDF**:
1. **Compiled-PDF Glyph Geometry Scanner (`audit_compiled_pdf_page_geometry`)**: Extracts the actual rendered glyph bounding boxes from the compiled PDF and verifies zero vertical/horizontal line intersections (`glyph_overlaps == 0`) and zero page-edge violations (`margin_bleeds == 0`).
2. **Ghost-Block Auditor (`scan_compiled_pdf_for_missing_rendered_blocks`)**: Confirms every translated block has rendered glyphs inside its target region in the final PDF.
3. **Side-by-Side Visual Proof Inspection (`page_*_comparison.png`)**: Renders the source English PDF and the translated PT-BR PDF side by side at 150 DPI for visual inspection.

---

### 3.6. Raster Diagram Pipeline and Graphic-Bar Preservation Shield

In [src/image_pipeline.py](../../src/image_pipeline.py), [src/image_editor.py](../../src/image_editor.py), and [src/image_auditor.py](../../src/image_auditor.py) (see [ADR-003](../decisions/003-raster-diagram-ocr-and-graphic-shield.md) and [ADR-007](../decisions/007-rapidocr-neural-diagram-ocr-and-image-gates.md)):
- **Hybrid RapidOCR neural detection (ONNX CPU) and $2\times$ LANCZOS fallback**: interior diagrams, 90° vertical Y-axes, and `check-images` post-render scans use DBNet + SVTR (`rapidocr-onnxruntime`) with Tesseract `--psm 7` spacing rescue on glued English lines, falling back automatically to multi-pass $2\times$ LANCZOS Tesseract on book covers or when the package is absent.
- **Closed-box contour anchoring (`container_box`), inline colors, and table/matrix/bar protection**: `attach_container_boxes_to_regions` anchors single-occupant labels to the true obstacle-trimmed box interior (excluding icons such as magnifying glasses); `_detect_inline_word_colors` wraps bicolor segments in `<span style="color:#HEX">` and `_detect_bold_stroke` measures stroke thickness via 3× `distanceTransform`; `_sample_region_colors` extracts the dominant interior background mode excluding `structural_mask` borders; `_has_internal_divider_line`, `bh >= 18`, and a vertical graphic-gap guard (`>= 28px`) preserve table dividers and 3×3 matrices; `_trim_graphic_bar_from_word_bbox` and `_surgical_erase_region` (safe `pad_e=3`) protect solid saturated bars (`fill >= 0.80`, `core_fill >= 0.85`, `med_sat >= 38`, `core_std < 32`).
- **Diagram glossary injection and `check-images` gate**: `inject_glossary_into_images_manifest` populates `glossary_hints` in `images_manifest.json`, `render_translated_images` reports `region_overlap`, `obstacle_collision`, `table_divider_collapse`, and `bar_erasure`, and `check-images` audits mixed English, duplicate words, numeric mismatches, `<span>` markup, suspicious skips, and post-render residual English.

---

## 4. Architecture Decision Records (ADRs)

Full rationale, rejected alternatives, and trade-offs are recorded in [docs/decisions/](../decisions/README.md):
- [ADR-001: 100% CLI architecture, vector redaction, and 3-tier Auto-Fit](../decisions/001-cli-only-vector-pdf-architecture.md)
- [ADR-002: Modular extractor with `PyMuPDF.find_tables()` and `DocLayout-YOLO` ONNX CPU](../decisions/002-modular-extractor-and-doclayout-vision.md)
- [ADR-003: Raster diagram OCR 2× pipeline and graphic-bar shield](../decisions/003-raster-diagram-ocr-and-graphic-shield.md)
- [ADR-004: Multi-agent editorial desk with deterministic gates and visual QA](../decisions/004-multi-agent-batch-gates-and-visual-qa.md)
- [ADR-005: Adaptive 1-column and 2-column A–Z index sorter](../decisions/005-adaptive-index-sorting-1col-and-2col.md)
- [ADR-006: GNU GPL-3.0 license adoption](../decisions/006-gpl-3-0-license.md)
- [ADR-007: RapidOCR neural diagram OCR (ONNX CPU), interior background sampling, and `check-images` gate](../decisions/007-rapidocr-neural-diagram-ocr-and-image-gates.md)
- [ADR-008: Lightweight CPU editorial suite (`pyphen`, `spylls`, `rapidfuzz`) and NumPy bilinear inpainting](../decisions/008-lightweight-editorial-libraries-and-bilinear-inpaint.md)
- [ADR-009: Ignoring corrupted `/ActualText` in PDF extraction and UI screenshot anti-overlap/anti-collapse guards](../decisions/009-ignore-actualtext-and-ui-screenshot-guards.md)
- [ADR-010: Blocking post-build `audit` gate, booktabs table detection, UI widget integrity, and `canary` workflow](../decisions/010-blocking-release-gates-booktabs-and-canary-workflow.md)
- [ADR-011: Modular image pipeline, dark-banner polarity guard, parallel rendering, and `refresh` CLI](../decisions/011-modular-image-pipeline-parallel-render-and-refresh-cli.md)
- [ADR-012: Full modularization of all six >1,000-line modules with backward-compatible facades](../decisions/012-full-modularization-under-800-lines.md)
- [ADR-013: Surgical inline math protection, `DejaVuMathTeXGyre` fallback, and multi-core `Story.fit_scale` simulator](../decisions/013-inline-math-protection-and-simulator-perf.md)
- [ADR-014: Quality Lab with scored benchmark, cross-model review, and correction logging](../decisions/014-quality-lab-benchmark-and-cross-model-review.md)
