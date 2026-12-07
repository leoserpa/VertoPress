# 🎓 Tutorial: Translating Your First Technical PDF Book (EN → PT-BR)

> **Language / Idioma:** **[🇧🇷 Português (PT-BR)](../pt-br/tutorial.md)** | **🇺🇸 English**  
> **Diátaxis Quadrant:** *Tutorial (Learning-Oriented)* — A hands-on, step-by-step lesson guiding you from installation to your first translated, audited, and visually verified technical PDF.

---

## 🎯 What You Will Learn

In this tutorial, you will translate a complete chapter of a technical PDF book from English into **Brazilian Portuguese (PT-BR)** while preserving **100% of the original vector layout** (typography, vector diagram boxes, mathematical equations, code blocks, clickable Table of Contents, and raster figures).

By completing this lesson, you will learn how to:
1. Set up the Python virtual environment and the `traduz-livro` CLI tool.
2. Inspect the chapter structure of the source PDF (`chapters`).
3. Extract a structured translation project into JSON batches and OCR image regions (`extract`).
4. Translate and validate text batches and code comments (`check-batch` and `check-code-comments`).
5. Translate and render raster diagrams and book covers (`render-images`).
6. Build the final PT-BR PDF (`build`) and audit its print quality (`audit` and `proof-sheet`).

---

## 🛠️ Prerequisites

- **Operating System:** Linux, macOS, or Windows (WSL2 recommended).
- **Python:** `>= 3.10` with a `.venv` virtual environment.
- **Tesseract OCR** installed on the system (used for automatic text detection inside raster images).

### Step 1: Install and Verify the CLI

From the root of the `Traduz_Livro` repository, create your virtual environment and install the package in editable mode:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
```

Verify that the `traduz-livro` CLI entrypoint is available:

```bash
.venv/bin/traduz-livro --help
```

You will see all **21 subcommands** (`chapters`, `extract`, `download-models`, `status`, `render-images`, `build`, `refresh`, `verify`, `audit`, `canary`, `merge`, `sort-index`, `sync-tm`, `proof-sheet`, `harmonize-terms`, `check-batch`, `check-code-comments`, `check-images`, `sync-titles`, `doctor`, `visual-audit`).

---

## 📖 Step 2: Inspect the Chapters of the Source PDF

Before extracting an entire book, list the top-level chapters detected from the PDF's interactive Bookmarks/TOC tree:

```bash
.venv/bin/traduz-livro chapters "my_book.pdf"
```

**Expected Output (JSON):**
```json
{
  "pdf": "/path/to/my_book.pdf",
  "total_pages": 370,
  "chapters": [
    {
      "chapter_index": 3,
      "title": "1 Understanding large language models",
      "start_page": 23,
      "end_page": 38,
      "page_count": 16
    }
  ]
}
```

---

## 🧩 Step 3: Extract the Translation Project

You can extract the full book at once or start with a single chapter/page range. Let's extract Chapter 1 (`--pages 23-38`) under the identifier `my_book_ch1`:

```bash
.venv/bin/traduz-livro extract "my_book.pdf" --book-id my_book_ch1 --pages 23-38
```

The engine creates `work/my_book_ch1/` with the following structure:

```text
work/my_book_ch1/
├── manifest.json                  # PDF metadata, detected publisher profile (Manning/O'Reilly/Academic), and stats
├── toc.json                       # Interactive Table of Contents (Bookmarks) entries for translation
├── glossary.json                  # Canonical EN -> PT-BR technical glossary for the project
├── batches/
│   ├── batch_001.json             # Prose blocks, vector diagram labels, and code comments
│   └── batch_002.json
└── images/
    └── images_manifest.json       # OCR regions detected inside raster figures (if any)
```

> [!TIP]
> Any block that matches the Global Translation Memory (`work/global_tm_cache.json`) will have its `"translated_text"` pre-populated automatically during extraction.

---

## ✍️ Step 4: Translate JSON Batches and Validate with `check-batch`

Open `work/my_book_ch1/batches/batch_001.json`. Each block looks like this:

```json
{
  "id": "p025_b002",
  "page": 25,
  "type": "PROSE",
  "source_text": "LLMs utilize an architecture called the <i>transformer</i>, as shown in figure 1.1.",
  "translated_text": "Os LLMs utilizam uma arquitetura chamada <i>transformer</i>, como mostra a figura 1.1.",
  "orig_line_count": 3,
  "source_char_count": 78,
  "target_char_budget": 84
}
```

### Golden Rules During Translation
1. **100% Brazilian Portuguese (PT-BR)**: Strictly avoid European Portuguese (PT-PT) terms and English false cognates (*"eventually"* $\rightarrow$ *"com o tempo"*, *"assuming"* $\rightarrow$ *"supondo"*, *"in order to"* $\rightarrow$ *"para"*).
2. **Preserve 100% of Protected Tokens (`<c>` and `<m>`)**: Never alter the `id` or inner content of `<c id="c1">torch.nn.Linear</c>` (inline code) or `<m id="m1">W_q</m>` (inline math).
3. **PyMuPDF Color Span Nesting Order**: When combining a color span (`<span style="color:#HEX">`) with bold (`<b>`), italic (`<i>`), or underline (`<u>`), `<span style="color:#HEX">` **must always be the innermost tag**:
   - Correct: `<b><span style="color:#0a509c">Atenção</span></b>`

### Validating Your Translated Batches

After filling in `"translated_text"` for every batch in `work/my_book_ch1/batches/` (`batch_001.json`, `batch_002.json`, etc.), validate each batch before building:

```bash
.venv/bin/traduz-livro check-batch my_book_ch1 batch_001.json batch_002.json
```

Repeat translation and `check-batch` for all batch files in `batches/` until every batch returns `"status": "PASSED"`. This command checks for untranslated blocks, auto-corrects any residual PT-PT terms, enforces canonical glossary entries, and verifies HTML/code/math tag balance.

---

## 🖼️ Step 5: Translate the Table of Contents (`toc.json`) and Raster Figures

1. Open `work/my_book_ch1/toc.json` and fill in `"title_pt_br"` for each bookmark entry.
2. Check overall progress:
   ```bash
   .venv/bin/traduz-livro status my_book_ch1
   ```
3. If `image_regions.total > 0`, fill in `"translated_text"` inside `work/my_book_ch1/images/images_manifest.json` and render the translated raster images with $2\times$ LANCZOS supersampling:
   ```bash
   .venv/bin/traduz-livro render-images my_book_ch1
   ```

---

## 🏗️ Step 6: Build the PDF and Run Visual Quality Audit

Now compile the translated Brazilian Portuguese PDF:

```bash
.venv/bin/traduz-livro build my_book_ch1 --output output/My_Book_Ch1_PT-BR.pdf
```

During `build`, the engine automatically executes:
- Raster image rendering (`render-images`);
- Code comment sanitization (`check-code-comments`);
- Title synchronization across TOC, chapter headers, and running headers (`sync-titles`);
- Alphabetical A–Z PT-BR Back-of-Book Index sorting (`sort-index`, when present);
- 3-tier Auto-Fit vector typesetting with vector barrier protection.

Next, run the comprehensive quality audit and generate side-by-side visual proof sheets:

```bash
.venv/bin/traduz-livro audit my_book_ch1
.venv/bin/traduz-livro proof-sheet my_book_ch1 --pdf output/My_Book_Ch1_PT-BR.pdf
```

Open the generated images in `work/my_book_ch1/proofs/page_*_comparison.png` to inspect the original English page (left) next to the translated PT-BR page (right).

---

## ➡️ Next Steps

- Need to solve a specific operational problem (like rebuilding 2 pages in 3 seconds or orchestrating parallel subagents)? See the **[How-To Guides](how-to-guides.md)**.
- Looking for exact CLI flags and JSON schemas? Check the **[Technical Reference](reference.md)**.
- Curious how the engine preserves vector graphics and calculates collision-free bounding boxes? Read **[Architecture & Explanation](explanation.md)**.
