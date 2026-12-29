"""
Testes TDD (Onda 21):
1. `scan_compiled_pdf_for_residual_english` não gera falsos positivos em código Python puro
   (`if fin is None or fin.empty:`, `while node is not None:`, `a["title"] for a in articles`)
   nem confunde azul-ciano de keywords (`#0184bb`, ex.: `None`) com verde de strings (`#50a14f`).
2. `pdf_extractor._extract_single_page_blocks` extrai com proteção `<c>`:
   - concatenações de prompt com `+` e escapes iniciais (`prompt + "\\n\\nEvaluate this trajectory.",`);
   - docstrings de 1 linha com intervalos entre colchetes (`\"\"\"UCT score with V in [0, 1]. Unvisited children get +inf.\"\"\"`).
"""
import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import pdf_extractor, verifier_pdf_scans
from src.font_manager import get_pillow_font_path


class Wave21ResidualScannerAndPromptConcatTests(unittest.TestCase):
    def test_01_residual_scanner_ignores_python_control_flow_cyan_keywords_and_comprehensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "pure_python_code.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=540, height=792)
            mono_ttf = get_pillow_font_path("mono")

            box = pymupdf.Rect(72.0, 90.0, 470.0, 220.0)
            page.draw_rect(box, color=None, fill=(0.97, 0.97, 0.97))

            dark = (0.22, 0.23, 0.26)     # #383a42
            purple = (0.65, 0.15, 0.64)   # #a626a4
            cyan = (0.0, 0.52, 0.73)      # #0184bb (None / True / False)
            green = (0.31, 0.63, 0.31)    # #50a14f

            # Linha 1: if fin is None or fin.empty:
            page.insert_text((85.9, 115.0), "if", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=purple)
            page.insert_text((95.0, 115.0), " fin ", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
            page.insert_text((117.0, 115.0), "is", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=purple)
            page.insert_text((126.0, 115.0), " None ", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=cyan)
            page.insert_text((152.0, 115.0), "or", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=purple)
            page.insert_text((161.0, 115.0), " fin.empty:", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)

            # Linha 2: while node is not None:
            page.insert_text((85.9, 132.0), "while", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=purple)
            page.insert_text((108.0, 132.0), " node ", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
            page.insert_text((134.0, 132.0), "is not", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=purple)
            page.insert_text((161.0, 132.0), " None", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=cyan)
            page.insert_text((183.0, 132.0), ":", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)

            # Linha 3: comprehension com string verde curta ("title")
            page.insert_text((95.0, 149.0), "a[", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
            page.insert_text((104.0, 149.0), '"title"', fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=green)
            page.insert_text((135.0, 149.0), "] ", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
            page.insert_text((144.0, 149.0), "for", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=purple)
            page.insert_text((158.0, 149.0), " a ", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
            page.insert_text((171.0, 149.0), "in", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=purple)
            page.insert_text((180.0, 149.0), " articles", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)

            doc.save(str(pdf_path))
            doc.close()

            res = verifier_pdf_scans.scan_compiled_pdf_for_residual_english(pdf_path, start_page=1, end_page=1)
            self.assertEqual(res.get("colored_prompt_pages", []), [], msg=f"Falso positivo detectado: {res}")
            self.assertEqual(res.get("mixed_box_pages", []), [])

    def test_02_extractor_handles_prompt_plus_concatenation_and_single_line_bracket_docstring(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "concat_and_doc.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=540, height=792)
            mono_ttf = get_pillow_font_path("mono")

            box = pymupdf.Rect(72.0, 90.0, 470.0, 220.0)
            page.draw_rect(box, color=None, fill=(0.97, 0.97, 0.97))

            dark = (0.22, 0.23, 0.26)
            green = (0.31, 0.63, 0.31)

            # Docstring de 1 linha com intervalo matemático [0, 1]
            page.insert_text(
                (85.9, 115.0),
                '"""UCT score with V in [0, 1]. Unvisited children get +inf."""',
                fontsize=8.0,
                fontname="fmono",
                fontfile=mono_ttf,
                color=green,
            )
            # Concatenação de prompt com escape \n\n
            page.insert_text((85.9, 140.0), "prompt + ", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
            page.insert_text(
                (125.5, 140.0),
                '"\\n\\nEvaluate this trajectory."',
                fontsize=8.0,
                fontname="fmono",
                fontfile=mono_ttf,
                color=green,
            )
            page.insert_text((275.0, 140.0), ",", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)

            doc.save(str(pdf_path))
            doc.close()

            with pymupdf.open(str(pdf_path)) as rdoc:
                stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
                blocks = pdf_extractor._extract_single_page_blocks(rdoc[0], 1, {}, stats)

            joined = "\n".join(b.get("source_text", "") for b in blocks)
            self.assertIn("UCT score with V in [0, 1].", joined)
            self.assertIn("Evaluate this trajectory.", joined)

            blk_concat = next(b for b in blocks if "Evaluate this trajectory." in b["source_text"])
            prot_vals = "".join(str(v) for v in (blk_concat.get("protected_tokens") or {}).values())
            self.assertIn("prompt +", prot_vals)
            self.assertIn("\\n\\n", prot_vals)
            self.assertIn(",", prot_vals)


if __name__ == "__main__":
    unittest.main()
