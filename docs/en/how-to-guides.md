# 🛠️ How-To Guides — Editorial Operations & Problem-Solving Recipes

> **Language / Idioma:** **[🇧🇷 Português (PT-BR)](../pt-br/how-to-guides.md)** | **🇺🇸 English**  
> **Diátaxis Quadrant:** *How-To Guides (Problem-Oriented)* — Actionable recipes for solving specific translation, layout, and quality-assurance tasks.

---

## 📑 Recipe Index

1. [How to translate a full book in parallel using the Multi-Agent Editorial Desk](#1-how-to-translate-a-full-book-in-parallel-using-the-multi-agent-editorial-desk)
2. [How to incrementally rebuild specific pages in under 5 seconds](#2-how-to-incrementally-rebuild-specific-pages-in-under-5-seconds)
3. [How to generate a Side-by-Side Bilingual Study Edition (EN + PT-BR) or Sepia Theme](#3-how-to-generate-a-side-by-side-bilingual-study-edition-en--pt-br-or-sepia-theme)
4. [How to synchronize titles and harmonize technical terminology across chapters](#4-how-to-synchronize-titles-and-harmonize-technical-terminology-across-chapters)
5. [How to alphabetically re-sort a 2-column Back-of-Book Index (A–Z in PT-BR)](#5-how-to-alphabetically-re-sort-a-2-column-back-of-book-index-az-in-pt-br)
6. [How to audit and sanitize code comments (`CODE_COMMENT`) without breaking syntax](#6-how-to-audit-and-sanitize-code-comments-code_comment-without-breaking-syntax)
7. [How to fix compressed labels inside vector diagrams or tables](#7-how-to-fix-compressed-labels-inside-vector-diagrams-or-tables)
8. [How to merge multiple separately translated chapters into a single PDF](#8-how-to-merge-multiple-separately-translated-chapters-into-a-single-pdf)
9. [How to measure translation quality and review flagged blocks with a second model](#9-how-to-measure-translation-quality-and-review-flagged-blocks-with-a-second-model)

---

## 1. How to translate a full book in parallel using the Multi-Agent Editorial Desk

When a book has dozens or hundreds of batches (`batch_001.json` .. `batch_176.json`), use the workflow orchestrator [workflows/editorial_workflow.py](../../workflows/editorial_workflow.py) with Antigravity's `run_workflow` tool.

The pipeline runs 4 coordinated phases:
1. **Extraction & Glossary**: Extracts the PDF and pre-populates matches from the Global Translation Memory (`work/global_tm_cache.json`).
2. **Parallel Batch Fan-Out**: Distributes slices of JSON batches across parallel translator subagents, requiring `traduz-livro check-batch <book_id> <batch_NNN.json>` to return `"status": "PASSED"` on every batch.
3. **Diagram & Cover Specialist**: Translates `toc.json` and `images_manifest.json` and renders raster images with $2\times$ LANCZOS supersampling.
4. **Chief Reviewer (Gatekeeper)**: Runs `harmonize-terms --apply`, `sync-titles --apply`, `check-code-comments --apply`, `build`, `audit`, and `proof-sheet`.

---

## 2. How to incrementally rebuild specific pages in under 5 seconds

When fine-tuning a translation or adjusting a bounding box on a large book (370 to 990 pages), you do **not** need to recompile the entire book. If the output PDF already exists in `output/`, pass `--pages`:

```bash
# Rebuilds only pages 10, 11, 25, 30, and 94 in-place inside the existing output PDF
.venv/bin/traduz-livro build build_llm_scratch \
  --output output/Build_a_Large_Language_Model_From_Scratch_PT-BR.pdf \
  --pages 10,11,25,30,94
```

The builder restores only the specified pages from the clean source PDF, applies redactions and 3-tier typesetting exclusively to those pages, and saves the updated full PDF in **2 to 4 seconds**.

> [!NOTE]
> Incremental `--pages` builds skip full-book alphabetical Index sorting (`sort_project_index_pt_br`) and only redraw the listed pages. When changing translated entries in the Back-of-Book Index, run `.venv/bin/traduz-livro sort-index <book_id>` and rebuild all index pages (or run a full `build`) so alphabetical redistribution stays synchronized across every index page.

---

## 3. How to generate a Side-by-Side Bilingual Study Edition (EN + PT-BR) or Sepia Theme

### Vector Side-by-Side Bilingual Study Edition (`--bilingual`)
Simultaneously outputs the standard translated PDF and a panoramic side-by-side PDF (`*_Bilingue_EN_PT-BR.pdf`) with the original English page on the left and the translated Portuguese page on the right, preserving **100% of vector graphics and selectable text**:

```bash
.venv/bin/traduz-livro build build_llm_scratch \
  --output output/Build_a_Large_Language_Model_From_Scratch_PT-BR.pdf \
  --bilingual
```

### Comfortable Sepia Reading Theme (`--theme sepia`)
Applies a warm editorial cream background (`#fbf7ef`, `overlay=False`) to interior pages without altering the cover or vector diagrams:

```bash
.venv/bin/traduz-livro build build_llm_scratch \
  --output output/Build_a_Large_Language_Model_From_Scratch_Sepia_PT-BR.pdf \
  --theme sepia
```

---

## 4. How to synchronize titles and harmonize technical terminology across chapters

When multiple subagents translate different batches in parallel, a recurring section title or short diagram label might receive slight wording variations.

1. **Synchronize Titles Across TOC, Chapter Openers, and Running Headers**:
   ```bash
   # Dry-run audit of title divergences
   .venv/bin/traduz-livro sync-titles build_llm_scratch

   # Apply canonical unification in-place across all batches and toc.json
   .venv/bin/traduz-livro sync-titles build_llm_scratch --apply
   ```
2. **Harmonize Recurring Diagram Labels and Technical Terms**:
   ```bash
   # List English terms with multiple translations across batches
   .venv/bin/traduz-livro harmonize-terms build_llm_scratch

   # Automatically unify to the majority canonical translation (protecting abbreviations and stacked labels)
   .venv/bin/traduz-livro harmonize-terms build_llm_scratch --apply
   ```

---

## 5. How to alphabetically re-sort a 2-column Back-of-Book Index (A–Z in PT-BR)

Back-of-book index entries change their initial letter when translated (e.g., *Attention mechanisms* $\rightarrow$ *Mecanismos de atenção*; *Weights* $\rightarrow$ *Pesos*). The `build` command sorts the index automatically, or you can invoke `sort-index` directly:

```bash
# Auto-detects trailing 2-column index pages and re-sorts A-Z in PT-BR
.venv/bin/traduz-livro sort-index build_llm_scratch

# Or explicitly pass the PDF page range of the index
.venv/bin/traduz-livro sort-index build_llm_scratch --pages 359-365
```

---

## 6. How to audit and sanitize code comments (`CODE_COMMENT`) without breaking syntax

The extractor leaves all executable code lines 100% untouched in the PDF and extracts only inline/trailing comments (`# ...`, `// ...`, `-- ...`) as `CODE_COMMENT` blocks. To verify and sanitize all code comments:

```bash
.venv/bin/traduz-livro check-code-comments build_llm_scratch --apply
```

---

## 7. How to fix compressed labels inside vector diagrams or tables

Run the in-memory typesetting simulator via `audit` to inspect all blocks whose font scale dropped below the target threshold (`over_compressed`):

```bash
.venv/bin/traduz-livro audit build_llm_scratch
```

For each compressed block, the JSON report provides:
- `"scale"`: current font scale factor (e.g., `0.78`);
- `"current_chars"`: current character length of the translation;
- `"recommended_max_chars"`: exact character budget required to bring the block back to $\ge 92\%$ of the original font size.

Tighten the block's `"translated_text"` to fit the recommended budget and incrementally rebuild that page with `build --pages <N>`.

---

## 8. How to merge multiple separately translated chapters into a single PDF

If you extracted and translated chapters into separate projects (`work/ch1`, `work/ch2`, `work/ch3`), merge them into a single consolidated PDF:

```bash
# Generates a PDF containing only the translated pages across the listed projects
.venv/bin/traduz-livro merge ch1 ch2 ch3 --output output/Consolidated_Book_PT-BR.pdf

# Or keeps all pages of the original PDF while applying translations from the listed projects
.venv/bin/traduz-livro merge ch1 ch2 ch3 --full-book --output output/Full_Book_PT-BR.pdf
```

---

## 9. How to measure translation quality and review flagged blocks with a second model

Before switching the model, prompt, or a translation rule, measure the effect with the Gold Benchmark ([ADR-014](../decisions/014-quality-lab-benchmark-and-cross-model-review.md)). The set lives in `work/_benchmarks/` (kept out of Git for copyright reasons):

```bash
# 1. Build the set (already-corrected cases come first; the reference never goes into the batch to translate)
.venv/bin/python -m src.quality_lab benchmark-build --books book_a book_b --max 300

# 2. Translate work/_benchmarks/gold/gold_batch.json with the model under test and save it as candidate.json

# 3. Score it (chrF++, objective gates, and ONNX semantic similarity) against the previous report
.venv/bin/python -m src.quality_lab benchmark-score --candidate candidate.json --label model_x \
    --baseline work/_benchmarks/gold/benchmark_report.json --report work/_benchmarks/model_x.json
```

`benchmark-score` exits with code `1` on regression (chrF++ drop above 1 point, gate pass-rate drop above 2%, or missing segments).

To review only the blocks flagged by `check-batch`, use a model **different** from the translator:

```bash
.venv/bin/vertopress check-batch book_a batch_001.json batch_002.json --export-review
# the reviewer fills suggested_translation and reviewer_note in work/book_a/review_queue.json
.venv/bin/vertopress check-batch book_a batch_001.json batch_002.json --apply-review
```

Every change to an already-approved block is logged to `work/<book_id>/corrections.jsonl`. To export those pairs as preference data (DPO format), run `.venv/bin/python -m src.quality_lab export-corrections`.
