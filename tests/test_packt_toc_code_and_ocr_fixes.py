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

    def test_markdown_agent_output_headings_and_bold_are_prose_not_code(self):
        """Saídas Markdown de agentes ('### Summary', '1. **Current Ratio**: **0.8933**') devem ser PROSE; '# comment' e '**kwargs' continuam CODE_BLOCK."""
        md_cases = [
            "### Apple's Liquidity Ratios for the Most Recent Fiscal Year (2025)",
            "### Summary",
            "1. **Current Ratio**: **0.8933**",
            "- **Significance**: Indicates that Apple has 0.8933 times the amount of current assets.",
        ]
        for txt in md_cases:
            spans = [{"font": "Consolas", "flags": 0, "size": 9.0, "text": txt}]
            self.assertEqual(
                classify_block(spans, txt),
                "PROSE",
                msg=f"Esperava PROSE para saída Markdown: {txt!r}",
            )

        code_cases = [
            "# Calculate liquidity ratio",
            "#include <stdio.h>",
            "def compute(**kwargs):",
            "val = x ** 2",
        ]
        for txt in code_cases:
            spans = [{"font": "Consolas", "flags": 0, "size": 9.0, "text": txt}]
            self.assertEqual(
                classify_block(spans, txt),
                "CODE_BLOCK",
                msg=f"Esperava CODE_BLOCK para código real: {txt!r}",
            )

    def test_colored_green_prompt_string_inside_code_box_is_extracted_as_prose(self):
        """Instruções em linguagem natural em verde (string literal syntax-highlighted) dentro de caixa de código devem ser extraídas sem destravar código."""
        doc = pymupdf.open()
        page = doc.new_page(width=540, height=720)
        page.draw_rect(pymupdf.Rect(72, 80, 468, 280), fill=(0.97, 0.97, 0.97), color=None)
        green = (0x50 / 255.0, 0xA1 / 255.0, 0x4F / 255.0)
        page.insert_text((82, 110), "- Compare current allocation to the target risk budget.", fontname="cour", fontsize=9, color=green)
        page.insert_text((82, 128), "- Prioritize diversification and alignment with investor goals.", fontname="cour", fontsize=9, color=green)
        page.insert_text((82, 170), 'Always explain your reasoning.""",', fontname="cour", fontsize=9, color=green)
        page.insert_text((82, 190), 'model="gpt-4o-mini"', fontname="cour", fontsize=9, color=(0.2, 0.2, 0.2))

        stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
        blocks = _extract_single_page_blocks(page, 1, {}, stats)
        doc.close()
        texts = [b["source_text"] for b in blocks]
        self.assertTrue(any("Compare current allocation" in t for t in texts))
        self.assertFalse(any('model="gpt-4o-mini"' in t for t in texts))
        # Linha de fechamento `Always explain your reasoning.""",` agora é extraída com `""",` protegido em <c>
        closing_blks = [b for b in blocks if "Always explain your reasoning." in b["source_text"]]
        self.assertEqual(len(closing_blks), 1)
        self.assertIn('""",', closing_blks[0]["protected_tokens"].values())

    def test_colored_agent_prompt_extracts_full_instructions_and_locks_json_and_code(self):
        """Prompts verdes completos (títulos curtos, e.g., P/E, [A | B], chamadas de tool) devem ser extraídos sem destravar JSON ou código."""
        doc = pymupdf.open()
        page = doc.new_page(width=540, height=720)
        page.draw_rect(pymupdf.Rect(72, 60, 480, 420), fill=(0.97, 0.97, 0.97), color=None)
        dark = (0x38 / 255.0, 0x3A / 255.0, 0x42 / 255.0)
        green = (0x50 / 255.0, 0xA1 / 255.0, 0x4F / 255.0)

        page.insert_text((82, 85), 'FINANCIAL_DATA_INSTRUCTIONS = """', fontname="cour", fontsize=8.5, color=dark)
        page.insert_text((82, 98), "You are a senior financial analyst.", fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 122), "Tasks:", fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 135), "- Valuation (P/E, E/S)", fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 148), "1. Call get_income_statement(ticker) to fetch revenue and margins.", fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 161), "- VERDICT: One of [STRONG | SOLID | WEAK] (e.g., growing/declining).", fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 185), "{", fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 198), '  "ticker": "...",', fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 211), "}", fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 235), "Rules:", fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 248), "- Keep evidence short and specific.", fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 261), '"""', fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 285), "SELECT user_id FROM accounts;", fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 298), '"gpt-4o-mini"', fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 311), "financial_agent = Agent(model=MODEL)", fontname="cour", fontsize=8.5, color=dark)
        page.insert_text((82, 335), 'input_user_2="Reducing equity to 50%', fontname="cour", fontsize=8.5, color=dark)
        page.insert_text((82, 348), 'and cash to 15%."', fontname="cour", fontsize=8.5, color=green)
        page.insert_text((82, 370), "virattt/ai-hedge-fund", fontname="cour", fontsize=8.5, color=green)

        stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
        blocks = _extract_single_page_blocks(page, 1, {}, stats)
        doc.close()

        by_src = {b["source_text"]: b for b in blocks}
        texts = list(by_src.keys())
        self.assertTrue(any("You are a senior financial analyst." in t for t in texts))
        self.assertIn("Tasks:", by_src)
        self.assertIn("Rules:", by_src)
        self.assertTrue(any("Valuation (P/E, E/S)" in t for t in texts))
        self.assertTrue(any("[STRONG | SOLID | WEAK]" in t for t in texts))
        self.assertTrue(any("Keep evidence short and specific." in t for t in texts))

        # Chamada de ferramenta inline deve ser protegida em <c>
        call_blks = [b for b in blocks if "get_income_statement(ticker)" in b["source_text"]]
        self.assertEqual(len(call_blks), 1)
        self.assertIn('<c id="c1">get_income_statement(ticker)</c>', call_blks[0]["source_text"])
        self.assertEqual(call_blks[0]["protected_tokens"].get("c1"), "get_income_statement(ticker)")
        self.assertEqual(call_blks[0]["align"], "left")

        # Código executável, delimitadores, JSON, SQL, literais curtos, strings quebradas e slugs GitHub continuam travados
        self.assertFalse(any("FINANCIAL_DATA_INSTRUCTIONS" in t for t in texts))
        self.assertFalse(any('"""' in t for t in texts))
        self.assertFalse(any('"ticker"' in t for t in texts))
        self.assertFalse(any("SELECT user_id" in t for t in texts))
        self.assertFalse(any("gpt-4o-mini" in t for t in texts))
        self.assertFalse(any("financial_agent = Agent" in t for t in texts))
        self.assertFalse(any("and cash to 15%" in t for t in texts))
        self.assertFalse(any("virattt/ai-hedge-fund" in t for t in texts))

    def test_dark_box_react_and_slash_period_and_wrapped_comments(self):
        """Traces ReAct em caixa escura, barras com ponto final ('Healthcare/Utilities.') e comentários quebrados devem ser extraídos."""
        from src.verifier_pdf_scans import scan_compiled_pdf_for_residual_english
        import tempfile
        from pathlib import Path

        # 1) Barra seguida de ponto final em prosa monoespaçada é PROSE; caminho com extensão (.py) continua CODE_BLOCK
        spans_prose = [{"font": "Consolas", "flags": 0, "size": 8.0, "text": "Proposed reducing Tech and increasing Healthcare/Utilities."}]
        self.assertEqual(classify_block(spans_prose, spans_prose[0]["text"]), "PROSE")
        spans_path = [{"font": "Consolas", "flags": 0, "size": 8.0, "text": "Open src/app.py to inspect the module."}]
        self.assertEqual(classify_block(spans_path, spans_path[0]["text"]), "CODE_BLOCK")

        # 2) Caixa escura ReAct + comentário multi-linha quebrado + scanner residual_english
        doc = pymupdf.open()
        page = doc.new_page(width=540, height=720)
        page.draw_rect(pymupdf.Rect(72, 60, 480, 200), fill=(0.16, 0.17, 0.21), color=None)
        white = (0.97, 0.97, 0.95)
        page.insert_text((82, 85), "Thought: The current language of the user is English.", fontname="cour", fontsize=8.5, color=white)
        page.insert_text((82, 100), "Action: get_latest_price", fontname="cour", fontsize=8.5, color=white)
        page.insert_text((82, 115), 'Action Input: {"ticker_symbol": "AAPL"}', fontname="cour", fontsize=8.5, color=white)
        page.insert_text((82, 130), "Answer: The latest price of Apple (AAPL) is $234.06.", fontname="cour", fontsize=8.5, color=white)

        # Caixa clara com comentário # quebrado em 2 linhas
        page.draw_rect(pymupdf.Rect(72, 240, 480, 340), fill=(0.97, 0.97, 0.97), color=None)
        gray = (0xA0 / 255.0, 0xA1 / 255.0, 0xA7 / 255.0)
        dark = (0x38 / 255.0, 0x3A / 255.0, 0x42 / 255.0)
        page.insert_text((82, 265), "# Flatten the working memory into a", fontname="cour", fontsize=8.5, color=gray)
        page.insert_text((82, 278), "single string for the prompt", fontname="cour", fontsize=8.5, color=gray)
        page.insert_text((82, 292), "x = 1", fontname="cour", fontsize=8.5, color=dark)

        stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
        blocks = _extract_single_page_blocks(page, 1, {}, stats)
        texts = [b["source_text"] for b in blocks]
        self.assertTrue(any("Thought: The current language" in t for t in texts))
        self.assertTrue(any("Answer: The latest price of Apple" in t for t in texts))
        self.assertFalse(any("get_latest_price" in t for t in texts))
        self.assertFalse(any("ticker_symbol" in t for t in texts))
        self.assertTrue(any("Flatten the working memory into a single string for the prompt" in t for t in texts))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.pdf"
            doc.save(str(p))
            doc.close()
            res = scan_compiled_pdf_for_residual_english(p)
            self.assertIn(1, res["dark_box_pages"])
            self.assertIn(1, res["comment_pages"])
            self.assertEqual(res["pages_count"], 1)

    def test_fstring_url_triple_quote_and_dark_box_json_values_are_extracted_safely(self):
        """Prompts f-string `{var}`, URLs inline, linhas de fronteira `\"\"\"` e valores JSON/dict em caixas escuras devem ser extraídos com `<c>` sem quebrar sintaxe."""
        from src.verifier_pdf_scans import scan_compiled_pdf_for_residual_english
        import tempfile
        from pathlib import Path

        doc = pymupdf.open()
        page = doc.new_page(width=540, height=720)
        dark_bg = (0.16, 0.17, 0.21)
        light_bg = (0.97, 0.97, 0.97)
        white = (0.97, 0.97, 0.95)
        green = (0x50 / 255.0, 0xA1 / 255.0, 0x4F / 255.0)
        dark_ink = (0x38 / 255.0, 0x3A / 255.0, 0x42 / 255.0)
        red_ink = (0xE4 / 255.0, 0x56 / 255.0, 0x49 / 255.0)

        # Caixa clara: f-string com {var}, URL inline e fronteiras """
        page.draw_rect(pymupdf.Rect(72, 50, 480, 220), fill=light_bg, color=None)
        page.insert_text((82, 72), "input_user_1 = ", fontname="cour", fontsize=8.0, color=dark_ink)
        page.insert_text((154, 72), '"""Current Market Situation:', fontname="cour", fontsize=8.0, color=green)
        page.insert_text((82, 96), 'f"Get news between ', fontname="cour", fontsize=8.0, color=green)
        page.insert_text((174, 96), "{two_days_ago}", fontname="cour", fontsize=8.0, color=red_ink)
        page.insert_text((242, 96), ' and today."', fontname="cour", fontsize=8.0, color=green)
        page.insert_text((82, 120), '"Use only this resource: https://www.reuters.com/."', fontname="cour", fontsize=8.0, color=green)
        page.insert_text((82, 144), 'What rebalancing action should I take?"""', fontname="cour", fontsize=8.0, color=green)
        page.insert_text((82, 168), '"""', fontname="cour", fontsize=8.0, color=green)
        page.insert_text((82, 192), 'model = "gpt-4o-mini"', fontname="cour", fontsize=8.0, color=dark_ink)

        # Caixa escura: JSON e dict Python de resposta de LLM (misturando PT e EN para testar mixed_box_pages)
        page.draw_rect(pymupdf.Rect(72, 260, 480, 460), fill=dark_bg, color=None)
        page.insert_text((82, 282), "{", fontname="cour", fontsize=8.0, color=white)
        page.insert_text((82, 296), '  "company": "Apple",', fontname="cour", fontsize=8.0, color=white)
        page.insert_text((82, 310), '  "conversation_summary": "The conversation tracked portfolio rebalancing across markets.",', fontname="cour", fontsize=8.0, color=white)
        page.insert_text((82, 324), '  "trajectory": "[ { \\"market\\": \\"high\\" } ]",', fontname="cour", fontsize=8.0, color=white)
        page.insert_text((82, 338), '  "highlights": [', fontname="cour", fontsize=8.0, color=white)
        page.insert_text((82, 352), '    "Revenue increased 6% year-over-year to $98.7 billion",', fontname="cour", fontsize=8.0, color=white)
        page.insert_text((82, 366), '    "A liquidez em caixa deve ser equilibrada com cuidado para preservar flexibilidade"', fontname="cour", fontsize=8.0, color=white)
        page.insert_text((82, 380), "  ]", fontname="cour", fontsize=8.0, color=white)
        page.insert_text((82, 394), "}", fontname="cour", fontsize=8.0, color=white)
        page.insert_text((82, 420), "{'role': 'assistant', 'content': 'The winner of the 2022 World Cup was Argentina.'}", fontname="cour", fontsize=8.0, color=white)

        stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
        blocks = _extract_single_page_blocks(page, 1, {}, stats)

        # Verifica prompts coloridos (f-string, URL, fronteiras """)
        self.assertTrue(any("Current Market Situation:" in b["source_text"] for b in blocks))
        self.assertTrue(any("{two_days_ago}" in b["protected_tokens"].values() for b in blocks))
        self.assertTrue(any("https://www.reuters.com/" in b["protected_tokens"].values() for b in blocks))
        self.assertTrue(any("What rebalancing action should I take?" in b["source_text"] and '"""' in b["protected_tokens"].values() for b in blocks))
        # Bare """ e model = "gpt-4o-mini" continuam travados
        self.assertFalse(any(b["source_text"].strip() == '"""' for b in blocks))
        self.assertFalse(any("gpt-4o-mini" in b["source_text"] for b in blocks))

        # Verifica JSON/dict em caixa escura: chaves e aspas protegidas em <c>, valores curtos/escapados travados
        conv_blks = [b for b in blocks if "The conversation tracked portfolio rebalancing" in b["source_text"]]
        self.assertEqual(len(conv_blks), 1)
        self.assertIn('"conversation_summary": "', conv_blks[0]["protected_tokens"].values())
        hl_blks = [b for b in blocks if "Revenue increased 6% year-over-year" in b["source_text"]]
        self.assertEqual(len(hl_blks), 1)
        self.assertIn('"', hl_blks[0]["protected_tokens"].values())
        dict_blks = [b for b in blocks if "The winner of the 2022 World Cup" in b["source_text"]]
        self.assertEqual(len(dict_blks), 1)
        self.assertIn("{'role': 'assistant', 'content': '", dict_blks[0]["protected_tokens"].values())
        self.assertFalse(any('"company"' in b["source_text"] for b in blocks))
        self.assertFalse(any('\\"market\\"' in b["source_text"] for b in blocks))

        # Verifica detecção de caixa mista EN + PT-BR no scanner residual_english
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mixed.pdf"
            doc.save(str(p))
            doc.close()
            res = scan_compiled_pdf_for_residual_english(p)
            self.assertIn(1, res["mixed_box_pages"])
            self.assertIn(1, res["dark_box_pages"])
            self.assertIn(1, res["colored_prompt_pages"])


if __name__ == "__main__":
    unittest.main()
