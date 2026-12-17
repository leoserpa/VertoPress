<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/vertopress-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/vertopress-logo-light.svg" />
    <img alt="VertoPress — Vector PDF Translation Engine" src="assets/brand/vertopress-logo-light.svg" width="760" />
  </picture>
</p>

# VertoPress — Editorial CLI Engine for Vector Technical PDF Book Translation (EN → PT-BR)

> *(Formerly `Traduz_Livro` — the legacy `.venv/bin/traduz-livro` entrypoint remains available as a backwards-compatible alias for `.venv/bin/vertopress`.)*

> **Language / Idioma:** **[Português (PT-BR)](README.md)** | **English**  
> **License:** [GNU AGPL-3.0](LICENSE)

A **100% command-line (CLI)** engine for translating technical, scientific, and academic PDF books from English into **Brazilian Portuguese (PT-BR)** while preserving the original vector layout: vector diagrams, mathematical equations, code blocks, multi-column tables, interactive Table of Contents (Bookmarks/TOC), A–Z Back-of-Book Index, interior raster figures, and book covers.

---

## Documentation Map

| Section | English (EN) | Português (PT-BR) | Purpose |
| :--- | :--- | :--- | :--- |
| **1. Tutorial** *(Diátaxis)* | [Step-by-Step Tutorial](docs/en/tutorial.md) | [Tutorial Passo a Passo](docs/pt-br/tutorial.md) | Translate your first PDF chapter or full book from setup to visual audit. |
| **2. How-To Guides** *(Diátaxis)* | [How-To Guides](docs/en/how-to-guides.md) | [Guias Práticos (How-To)](docs/pt-br/how-to-guides.md) | Parallel multi-agent workflows, incremental page builds (`--pages`), bilingual editions, A–Z index sorting, and diagram tuning. |
| **3. Technical Reference** *(Diátaxis)* | [CLI & Schema Reference](docs/en/reference.md) | [Referência da CLI e JSONs](docs/pt-br/reference.md) | Specification of all **25 CLI subcommands**, JSON schemas, PyMuPDF HTML rules, and the **52 modules in `src/`**. |
| **4. Architecture** *(Diátaxis)* | [Architecture & Explanation](docs/en/explanation.md) | [Arquitetura e Explicação](docs/pt-br/explanation.md) | Collinear extraction, surgical vector redaction, barrier expansion, 3-tier Auto-Fit, and raster diagram pipeline. |
| **5. Decisions (ADRs)** | [ADR Index (`ADR-001`–`ADR-014`)](docs/decisions/README.md) | [Índice de ADRs (`ADR-001`–`ADR-014`)](docs/decisions/README.md) | Context, trade-offs, and rejected alternatives behind core architectural decisions. |
| **6. Changelog** | [CHANGELOG.md](CHANGELOG.md) | [CHANGELOG.md](CHANGELOG.md) | Dated record of shipped features, changes, and fixes. |

---

## Quick Start

```bash
# 1. Install system dependencies (Ubuntu/Debian: Tesseract OCR + Hunspell pt_BR dictionary for offline spellcheck)
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-por hunspell-pt-br
# (On macOS/Windows, place pt_BR.dic and pt_BR.aff in assets/dictionaries/ or /usr/share/hunspell/)

# 2. Create virtualenv, install Python dependencies, and register the `traduz-livro` CLI entrypoint
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .

# 3. Download ALL lightweight ONNX INT8 CPU models (DocLayout-YOLO + the 5 Release neural models, zero PyTorch)
.venv/bin/vertopress download-models
# (Or only DocLayout-YOLO: `.venv/bin/vertopress download-models --core-only`)

# 4. List chapters in the source English PDF
.venv/bin/traduz-livro chapters "my_book.pdf"

# 5. Extract the full project (text batches, tables, diagrams, TOC, glossary, and images)
.venv/bin/traduz-livro extract "my_book.pdf" --book-id my_book

# 6. Run structural preflight, validate translated batches, and check progress
.venv/bin/traduz-livro doctor my_book --preflight --apply
.venv/bin/traduz-livro check-batch my_book batch_001.json
.venv/bin/traduz-livro status my_book

# 7. Build the final PT-BR PDF (or incrementally rebuild specific pages)
.venv/bin/traduz-livro build my_book --output output/My_Book_PT-BR.pdf
.venv/bin/traduz-livro build my_book --output output/My_Book_PT-BR.pdf --pages 9,10,11,12,25,30

# 8. Run pre-scale canary check and audit editorial quality, diagrams, pixel-diff, and side-by-side contact proofs
.venv/bin/traduz-livro canary my_book --strict
.venv/bin/traduz-livro check-images my_book
.venv/bin/traduz-livro audit my_book --strict
.venv/bin/traduz-livro visual-audit my_book --pdf output/My_Book_PT-BR.pdf
.venv/bin/traduz-livro proof-sheet my_book --pdf output/My_Book_PT-BR.pdf

# 9. Run the full automated regression test suite
.venv/bin/python -m unittest discover -s tests -q
```

---

## Architecture Overview

```mermaid
flowchart LR
    A["Source PDF (EN)"] --> B["Modular Extractor & 2x OCR"]
    B --> C["JSON Batches + TOC + Glossary"]
    C --> D["Multi-Agent Desk + check-batch + doctor"]
    D --> E["3-Tier Auto-Fit + Diagram Shield"]
    E --> F["audit + visual-audit + proof-sheet"]
    F --> G["PT-BR PDF + Bilingual Edition"]
```

- **3-Tier Auto-Fit vector typesetting** ([src/pdf_typesetter.py](src/pdf_typesetter.py), [src/pt_hyphenator.py](src/pt_hyphenator.py), [ADR-001](docs/decisions/001-cli-only-vector-pdf-architecture.md), [ADR-008](docs/decisions/008-lightweight-editorial-libraries-and-bilinear-inpaint.md), [ADR-013](docs/decisions/013-inline-math-protection-and-simulator-perf.md)): surgical glyph redaction preserving vector art (`fill=None`, `PDF_REDACT_LINE_ART_NONE`), `32` embedded Unicode fonts in [assets/fonts/](assets/fonts/) (including `DejaVuMathTeXGyre.ttf`), `SemiCondensed` fallback with official `pyphen` PT-BR syllabic hyphenation (`&shy;`), vector box-wall awareness, and $360^\circ$ circular-arc or rotated labels.
- **Modular extractor with table isolation and optional vision** ([src/pdf_extractor.py](src/pdf_extractor.py), [src/layout_vision.py](src/layout_vision.py), [src/tm_store.py](src/tm_store.py), [ADR-002](docs/decisions/002-modular-extractor-and-doclayout-vision.md)): facade delegating to `extractor_text_norm.py`, `extractor_geometry.py`, and `extractor_enrichment.py`, using `PyMuPDF.find_tables()`, vector math detection ([src/vector_math_detector.py](src/vector_math_detector.py)), `rapidfuzz` fuzzy Translation Memory hints (`tm_hint`), and optional `DocLayout-YOLO` (ONNX CPU).
- **Collision-free raster diagram pipeline** ([src/image_pipeline.py](src/image_pipeline.py), [src/image_editor.py](src/image_editor.py), [src/image_auditor.py](src/image_auditor.py), [ADR-003](docs/decisions/003-raster-diagram-ocr-and-graphic-shield.md), [ADR-007](docs/decisions/007-rapidocr-neural-diagram-ocr-and-image-gates.md)): hybrid **RapidOCR** (ONNX CPU, including 90° vertical axes and `check-images`) with Tesseract `--psm 7` spacing rescue and multi-pass $2\times$ LANCZOS fallback, closed-box contour anchoring (`container_box`), automatic inline multi-color `<span>` and physical bold detection, interior-box mode background sampling, NumPy Coons-patch bilinear gradient inpainting, table/matrix/graphic-bar shields, and `glossary_hints` injection.
- **Deterministic gates and multi-agent desk** ([src/verifier.py](src/verifier.py), [src/pt_spellchecker.py](src/pt_spellchecker.py), [src/layout_doctor.py](src/layout_doctor.py), [src/visual_diff_auditor.py](src/visual_diff_auditor.py), [ADR-004](docs/decisions/004-multi-agent-batch-gates-and-visual-qa.md), [ADR-008](docs/decisions/008-lightweight-editorial-libraries-and-bilinear-inpaint.md)): `check-batch` with in-memory PyMuPDF simulation, offline PT-BR spellchecking (`spylls` + Hunspell `pt_BR`), and duplicate-word guard, `check-images`, `doctor`, `check-code-comments`, `sync-titles`, `harmonize-terms` (with `rapidfuzz` similar-term clusters), `visual-audit`, `audit`, and 150 DPI side-by-side `proof-sheet` glyph overlap auditing.
- **Adaptive 1-column and 2-column A–Z index sorter** ([src/index_sorter.py](src/index_sorter.py), [ADR-005](docs/decisions/005-adaptive-index-sorting-1col-and-2col.md)): auto-detects trailing 1-column tall-page indexes (e.g. O'Reilly `612×792pt`) and 2-column indexes (e.g. Manning), re-sorting PT-BR entries and subentries while preserving clickable `LINK_GOTO` links and `/PageLabels`.

---

## ONNX INT8 Models (100% CPU, Zero PyTorch)

Trained model weights are excluded from Git history (`.gitignore`), but are distributed via **GitHub Release `v1.1.0-models`** and downloaded automatically with a single command:

```bash
.venv/bin/vertopress download-models
```

This equips any local setup with the exact **5 ONNX INT8 neural models** (running on standard CPU, no GPU and no PyTorch) + `DocLayout-YOLO`:

| Model | Size (INT8) | Module | Role in Pipeline |
| :--- | :---: | :--- | :--- |
| **Bi-Encoder (distilled `e5-small`)** | `113 MB` | [src/semantic_qa.py](src/semantic_qa.py) | Fast EN↔PT-BR semantic scan in `check-batch` and TM paraphrase lookup (`FuzzyTMIndex`). |
| **Cross-Encoder Judge (`mmarco-mMiniLMv2`)** | `113 MB` | [src/semantic_qa.py](src/semantic_qa.py) | Surgical second-stage filter for omissions, meaning drift, and dropped negations. |
| **Visual QA v2 (`MobileNetV3-Small`)** | `1.7 MB` | [src/visual_qa_onnx.py](src/visual_qa_onnx.py) | Post-build "Mechanical Eye" in `audit` to rank pages with visual anomalies. |
| **OCR Word-Style Classifier (`TinyStyleCNN`)** | `170 KB` | [src/ocr_style_onnx.py](src/ocr_style_onnx.py) | Detects **bold** and *italic* word-by-word inside rasterized diagrams/charts. |
| **Diagram Element Detector (`YOLO11n`)** | `2.9 MB` | [src/diagram_yolo_onnx.py](src/diagram_yolo_onnx.py) | Detects `icon_or_symbol`, `arrow_or_connector`, `diagram_box`, and `text_label` to shield icons from merging/erasure. |

> Reproducible Google Colab Pro training notebooks are included in `tools/colab/`. If any model is absent, the engine gracefully falls back to deterministic heuristics (never crashing, though with lower semantic/visual precision).

---

## Tested Scope & Compatibility

> [!NOTE]
> - **Tested AI platform & models**: so far, the multi-agent workflow of `VertoPress` has been tested exclusively on **Google Antigravity** using **Gemini** models (currently **Gemini 4 Hydrogen** and **Gemini 4 Neon**). Other agent orchestrators/IDEs or models may require adjusting the instructions in `AGENTS.md`.
> - **Tested book domain**: so far, the engine has been tested and validated exclusively on **technology books** (software architecture, distributed systems, AI/ML, data engineering, and programming). Other genres (fiction, law, medicine, or pure scanned PDFs without a vector text layer) have not yet been validated.

---

## Repository Structure

```text
VertoPress/
├── cli.py                         # Unified CLI with 25 subcommands (`vertopress` / `traduz-livro`)
├── pyproject.toml                 # PEP 621 packaging and CLI script entrypoint
├── requirements.txt               # Python dependencies (PyMuPDF>=1.25, onnxruntime, Pillow, OpenCV, RapidOCR, pyphen, rapidfuzz, spylls, pytesseract, numpy)
├── LICENSE                        # GNU AGPL-3.0 License
├── CHANGELOG.md                   # Dated change history
├── AGENTS.md                      # Mandatory global rules for editorial agents and subagents
├── README.md                      # Main documentation in Brazilian Portuguese (PT-BR)
├── README.en.md                   # Main documentation in English (EN)
├── docs/
│   ├── decisions/                 # Architecture Decision Records (ADR-001 to ADR-014)
│   ├── pt-br/                     # Diátaxis documentation in Portuguese (tutorial, how-to, reference, explanation)
│   └── en/                        # Diátaxis documentation in English (tutorial, how-to, reference, explanation)
├── workflows/
│   └── editorial_workflow.py      # Multi-agent workflow orchestrator (`run_workflow`)
├── assets/fonts/                  # 32 embedded open Unicode PT-BR & Math fonts
├── profiles/                      # Declarative publisher profiles (Manning, O'Reilly, Apress, Packt, PragProg, No Starch, Wiley, Springer, Academic)
├── src/                           # 52 modules in Python for extraction, typesetting, ONNX CPU QA, and auditing
└── tests/                         # 363 automated regression & Golden Fixture tests (unit and E2E)
```

---

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** ([LICENSE](LICENSE)). See [ADR-006](docs/decisions/006-gpl-3-0-license.md) for earlier license history.
