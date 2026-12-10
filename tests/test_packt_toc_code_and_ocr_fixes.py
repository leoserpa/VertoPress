"""Testes de regressão para Sumário Packt ('• NN'), prompts monoespaçados, caixas de código e CJK fullwidth no OCR."""
import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.classifier import classify_block, extract_code_comment
from src.image_text_fit import _PILLOW_SAFE_TRANS_TABLE
from src.pdf_extractor import _extract_single_page_blocks
from src.verifier import verify_single_batch


class TestPacktTocCodeAndOcrFixes(unittest.TestCase):
    """Garante que os bugs de Sumário, prompts em Consolas, caixas de código e tofu CJK não regressem."""

    def test_toc_inline_bullet_page_number_is_not_split(self):
        """Entradas de Sumário de 1 linha ('Título • 35') não devem receber '<br/>• 35' no verifier."""
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "fake_book" / "batches"
            bdir.mkdir(parents=True, exist_ok=True)
            bpath = bdir / "batch_001.json"
            payload = {
                "blocks": [
                    {
                        "id": "p009_b004",
                        "page": 9,
                        "type": "PROSE",
                        "orig_line_count": 1,
                        "source_text": "Non-agentic vs. agentic systems • 35",
                        "translated_text": "Sistemas não agênticos vs. sistemas agênticos • 35",
                    },
                    {
                        "id": "p009_b005",
                        "page": 9,
                        "type": "PROSE",
                        "orig_line_count": 1,
                        "source_text": "Preface • xxvii",
                        "translated_text": "Prefácio • xxvii",
                    },
                    {
                        "id": "p010_b001",
                        "page": 10,
                        "type": "PROSE",
                        "orig_line_count": 3,
                        "source_text": "First item\n• Second item",
                        "translated_text": "Primeiro item • Segundo item",
                    },
                ]
            }
            bpath.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            with patch("src.verifier.WORK_DIR", Path(tmp)):
                verify_single_batch("fake_book", "batch_001.json", auto_fix=True)
            out = json.loads(bpath.read_text(encoding="utf-8"))["blocks"]
            self.assertEqual(out[0]["translated_text"], "Sistemas não agênticos vs. sistemas agênticos • 35")
            self.assertEqual(out[1]["translated_text"], "Prefácio • xxvii")
            self.assertIn("<br/>• Segundo item", out[2]["translated_text"])

    def test_financial_prompt_lines_in_monospace_are_prose_not_code(self):
        """Prompts financeiros em Consolas com decimais, rótulos e cálculos simples devem ser PROSE."""
        mono_cases = [
            "Revenue 2021: $1B",
            "Revenue 2022: $1.2B",
            "Revenue in 2023: $2.4B",
            "Step 1:",
            "• Context:",
            "Step 2: Net profit margin increased from 10% to 12.5%",
            "2021 net profit margin = 100M / 1B = 10%",
            "2023 net profit margin = 260M / 2.4B ≈ 10.83%",
        ]
        for txt in mono_cases:
            spans = [{"font": "Consolas", "flags": 0, "size": 9.0, "text": txt}]
            self.assertEqual(
                classify_block(spans, txt),
                "PROSE",
                msg=f"Esperava PROSE para prompt monoespaçado: {txt!r}",
            )

        # Código Python real em Consolas deve continuar CODE_BLOCK
        code_cases = [
            "df.groupby('ticker').mean()",
            "def run_dcf_model(ticker: str):",
            "VALUATION_INSTRUCTIONS = \"\"\"",
        ]
        for txt in code_cases:
            spans = [{"font": "Consolas", "flags": 0, "size": 9.0, "text": txt}]
            self.assertEqual(
                classify_block(spans, txt),
                "CODE_BLOCK",
                msg=f"Esperava CODE_BLOCK para código real: {txt!r}",
            )

    def test_double_dash_in_python_prompt_is_not_sql_comment(self):
        """Travessão ASCII '-- ' no meio de texto/string não deve virar comentário SQL."""
        self.assertIsNone(
            extract_code_comment("  - growth_rate: 0.08 (8%) -- use unless FCF 3-year CAGR differs")
        )
        # Comentário SQL em início de linha e em linha SQL real continua funcionando
        self.assertEqual(
            extract_code_comment("  -- Fetch active portfolio positions"),
            ("  ", "--", "Fetch active portfolio positions"),
        )
        self.assertEqual(
            extract_code_comment("SELECT * FROM trades -- return all trades"),
            ("SELECT * FROM trades ", "--", "return all trades"),
        )

    def test_cjk_fullwidth_punctuation_normalized_for_pillow(self):
        """Pontuação CJK fullwidth do RapidOCR deve ser convertida para ASCII antes da renderização."""
        raw = "{'sentence':'（ADPnews），HEL：RTRKS；USD 64.5 m！'}"
        norm = raw.translate(_PILLOW_SAFE_TRANS_TABLE)
        self.assertEqual(norm, "{'sentence':'(ADPnews),HEL:RTRKS;USD 64.5 m!'}")

    def test_code_listing_gray_box_locks_inner_mono_strings_as_code(self):
        """Parágrafos monoespaçados dentro de caixa cinza com CODE_BLOCK não devem vazar como PROSE."""
        doc = pymupdf.open()
        page = doc.new_page(width=540, height=720)
        # Caixa cinza claro de listagem de código (menor que 92% da página)
        page.draw_rect(pymupdf.Rect(72, 80, 468, 320), fill=(0.97, 0.97, 0.97), color=None)
        page.insert_text((82, 105), "VALUATION_INSTRUCTIONS = \"\"\"", fontname="cour", fontsize=9)
        page.insert_text((82, 145), "Steps to follow:", fontname="cour", fontsize=9)
        page.insert_text((82, 175), "Estimate the intrinsic value of a stock using two methods.", fontname="cour", fontsize=9)
        # Prosa normal fora da caixa de código
        page.insert_text((72, 360), "The following snippet illustrates the agent.", fontname="helv", fontsize=10.5)

        stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
        blocks = _extract_single_page_blocks(page, 1, {}, stats)
        doc.close()
        texts = [b["source_text"] for b in blocks]
        self.assertTrue(any("snippet illustrates" in t for t in texts))
        self.assertFalse(any("Steps to follow" in t for t in texts))
        self.assertFalse(any("intrinsic value" in t for t in texts))
        self.assertGreaterEqual(stats["CODE_BLOCK_LOCKED"], 2)


if __name__ == "__main__":
    unittest.main()
