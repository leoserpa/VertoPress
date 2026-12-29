"""
Testes TDD (Onda 20):
1. Extração de strings literais de prompt em argumentos nomeados e atribuições Python dentro
   de caixas de código com destaque de sintaxe (`input="What is today's date..."`,
   `input="What is the last price of NVIDIA."`, `prompt = "Who was..."`,
   `description="Get fundamental ratios..."`, `instructions="..."`, strings soltas
   terminadas em vírgula `"Retrieve valuation ratios...",`), preservando 100% da sintaxe
   e das cores originais em tokens `<c id="cN">` (inclusive quando o prefixo tem múltiplos
   `<span>` coloridos como `input` âmbar + `=` cinza + `"` verde).
2. Bloqueio rigoroso de identificadores técnicos (`name="Stock Price Agent"`,
   `model="gpt-4.1"`, `url="https://..."`, `sql="SELECT * FROM prices"`) para nunca
   quebrar código executável.
3. `scan_compiled_pdf_for_residual_english` detecta automaticamente páginas contendo
   atribuições de prompt em inglês (`input="What is..."`) em `colored_prompt_pages`.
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


class Wave20InlinePromptStringExtractionTests(unittest.TestCase):
    def _build_code_box_pdf(self, out_path: Path) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=540, height=792)
        mono_ttf = get_pillow_font_path("mono")

        # Caixa de código clara (#f7f7f7) igual à dos livros Packt/O'Reilly
        box = pymupdf.Rect(72.0, 90.0, 470.0, 290.0)
        page.draw_rect(box, color=None, fill=(0.97, 0.97, 0.97))

        dark = (0.22, 0.23, 0.26)     # #383a42
        amber = (0.76, 0.52, 0.0)     # #c18401
        green = (0.31, 0.63, 0.31)    # #50a14f

        # Linha 1: código puro
        page.insert_text((85.9, 112.0), "output = Runner.run_sync(", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        # Linha 2: name= (NÃO deve ser extraído para não quebrar identificador de agente)
        page.insert_text((103.5, 126.0), "name", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=amber)
        page.insert_text((121.1, 126.0), "=", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        page.insert_text((125.5, 126.0), '"Stock Price Agent"', fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=green)
        page.insert_text((209.1, 126.0), ",", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        # Linha 3: model= (NÃO deve ser extraído)
        page.insert_text((103.5, 140.0), "model", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=amber)
        page.insert_text((125.5, 140.0), "=", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        page.insert_text((129.9, 140.0), '"gpt-4.1"', fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=green)
        page.insert_text((169.5, 140.0), ",", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        # Linha 4: input= com apóstrofo interno e vírgula final (DEVE ser extraído!)
        page.insert_text((103.5, 154.0), "input", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=amber)
        page.insert_text((125.5, 154.0), "=", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        page.insert_text((129.9, 154.0), '"What is today\'s date, and what is the current stock price of Nvidia?"', fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=green)
        page.insert_text((438.0, 154.0), ",", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        # Linha 5: input= sem vírgula final (DEVE ser extraído!)
        page.insert_text((103.5, 168.0), "input", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=amber)
        page.insert_text((125.5, 168.0), "=", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        page.insert_text((129.9, 168.0), '"What is the last price of NVIDIA."', fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=green)
        # Linha 6: description= (DEVE ser extraído!)
        page.insert_text((103.5, 182.0), "description", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=amber)
        page.insert_text((151.9, 182.0), "=", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        page.insert_text((156.3, 182.0), '"Get fundamental ratios for a ticker."', fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=green)
        page.insert_text((323.5, 182.0), ",", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        # Linha 7: string solta terminada em vírgula (DEVE ser extraída!)
        page.insert_text((103.5, 196.0), '"Retrieve valuation ratios (P/E, EV/EBITDA, P/B, PEG) for a given ticker."', fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=green)
        page.insert_text((429.0, 196.0), ",", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        # Linha 8: atribuição de prompt simples (DEVE ser extraída!)
        page.insert_text((85.9, 210.0), "prompt = ", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)
        page.insert_text((125.5, 210.0), '"Who was the winner of the World Cup 2022?"', fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=green)
        # Linha 9: fechamento
        page.insert_text((85.9, 224.0), ")", fontsize=8.0, fontname="fmono", fontfile=mono_ttf, color=dark)

        doc.save(str(out_path))
        doc.close()

    def test_01_extractor_extracts_inline_kwarg_and_assignment_prompts_with_protected_code_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "inline_prompts.pdf"
            self._build_code_box_pdf(pdf_path)

            with pymupdf.open(str(pdf_path)) as doc:
                stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
                blocks = pdf_extractor._extract_single_page_blocks(doc[0], 1, {}, stats)

            sources = [b.get("source_text", "") for b in blocks]
            joined = "\n".join(sources)

            # Deve extrair os 5 prompts/descrições naturais
            self.assertIn("What is today", joined)
            self.assertIn("What is the last price of NVIDIA.", joined)
            self.assertIn("Get fundamental ratios for a ticker.", joined)
            self.assertIn("Retrieve valuation ratios", joined)
            self.assertIn("Who was the winner of the World Cup 2022?", joined)

            # NÃO deve extrair name= nem model=
            self.assertNotIn("Stock Price Agent", joined)
            self.assertNotIn("gpt-4.1", joined)

            # Garante que o prefixo `input=` e as aspas estão 100% protegidos em tags `<c>`
            blk_nvidia = next(b for b in blocks if "What is the last price of NVIDIA." in b["source_text"])
            prot_vals = "".join(str(v) for v in (blk_nvidia.get("protected_tokens") or {}).values())
            self.assertIn("input", prot_vals)
            self.assertIn("=", prot_vals)
            self.assertIn('"', prot_vals)
            self.assertIn('<c id="', blk_nvidia["source_text"])

    def test_02_residual_english_scanner_flags_untranslated_inline_kwarg_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "untranslated_kwarg.pdf"
            self._build_code_box_pdf(pdf_path)

            res = verifier_pdf_scans.scan_compiled_pdf_for_residual_english(pdf_path, start_page=1, end_page=1)
            self.assertIn(1, res.get("colored_prompt_pages", []))


if __name__ == "__main__":
    unittest.main()
