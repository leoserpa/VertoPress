"""
Testes TDD (Onda 17):
1. `pdf_extractor` / `extractor_geometry`: bullets com marcador separado à esquerda
   (`• ` em `87.32` + texto em `104.10`) jamais são classificados como `center`, não
   recebem `first_line_indent > 0` e gravam `hanging_indent` exato (~16.8pt).
2. `layout_doctor`: repara bullets herdados com `align="center"`/`"justify"` e
   `first_line_indent > 0` (mesmo quando `• ` vem depois no stream do PDF), calibrando
   `hanging_indent` e registrando em `bullet_alignment_fixes` (sem poluir
   `centered_prose_fixes`).
3. `pdf_typesetter`: renderiza listas com recuo deslocado verdadeiro (`table.vp-list`)
   preservando o glifo `•` na coluna esquerda (`87.32`) e alinhando todas as linhas de
   texto (1ª linha e linhas quebradas 2+) exatamente em `104.10`, sem perder palavras.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import layout_doctor, pdf_extractor, pdf_typesetter
from src.font_manager import get_font_archive, get_pillow_font_path


class Wave17BulletHangingIndentTests(unittest.TestCase):
    def test_01_extractor_never_centers_or_indents_hanging_bullets_and_records_hanging_indent(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "bullets.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=540, height=792)

            serif_ttf = get_pillow_font_path("serif")
            # Prosa de corpo normal em x0=72..465
            page.insert_text((72.0, 120.0), "To follow the examples and hands-on work in this chapter, you will need the following:", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)

            # Textos das 3 linhas de bullet em x0=104.10
            page.insert_text((104.10, 145.0), "Python 3.10 or later.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)

            page.insert_text((104.10, 165.0), "The following packages: ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((206.80, 165.0), "langgraph, langchain-core, langchain-anthropic,", fontsize=9.0, fontname="cour")
            page.insert_text((104.10, 180.0), "langchain-openai, yfinance", fontsize=9.0, fontname="cour")
            page.insert_text((245.00, 180.0), ", and ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((268.00, 180.0), "python-dotenv.", fontsize=9.0, fontname="cour")

            page.insert_text((104.10, 200.0), "Two API keys loaded from a .env file: an Anthropic key, used by every stage of the", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((104.10, 215.0), "pipeline, and an OpenAI key, used only by the bear agent in the debate stage.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)

            # Glifos '• ' emitidos no fim do stream em x0=87.32 (padrão Packt/InDesign)
            page.insert_text((87.32, 145.0), "• ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((87.32, 165.0), "• ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((87.32, 200.0), "• ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)

            doc.save(str(pdf_path))
            doc.close()

            with pymupdf.open(str(pdf_path)) as rdoc:
                stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
                blocks = pdf_extractor._extract_single_page_blocks(rdoc[0], 1, {}, stats)

            bullet_blocks = [
                b for b in blocks
                if (b.get("source_text") or "").lstrip().startswith("•")
            ]
            self.assertEqual(len(bullet_blocks), 3)
            for b in bullet_blocks:
                self.assertEqual(b["align"], "left", msg=f"Bullet {b['id']} align inesperado: {b['align']}")
                self.assertEqual(float(b.get("first_line_indent", -1.0)), 0.0)
                hang = float(b.get("hanging_indent") or 0.0)
                self.assertGreaterEqual(hang, 15.5, msg=f"hanging_indent baixo em {b['id']}: {hang}")
                self.assertLessEqual(hang, 18.0, msg=f"hanging_indent alto em {b['id']}: {hang}")

    def test_02_layout_doctor_resets_positive_bullet_indent_and_calibrates_hanging_indent(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "bullet_heal_book"
            pdir = tmp_work / book_id
            bdir = pdir / "batches"
            bdir.mkdir(parents=True, exist_ok=True)
            src_pdf = pdir / "source.pdf"

            doc = pymupdf.open()
            page = doc.new_page(width=540, height=792)
            serif_ttf = get_pillow_font_path("serif")
            # Primeiro as 2 linhas de texto em x0=104.10 e o bullet em x0=87.32 no fim do stream
            page.insert_text((104.10, 514.0), "Two API keys loaded from a .env file: an Anthropic key, used by every stage of the", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((104.10, 529.0), "pipeline, and an OpenAI key, used only by the bear agent in the debate stage.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((87.32, 514.0), "• ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)

            page.insert_text((104.10, 480.0), "The following packages: langgraph, langchain-core, langchain-anthropic.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((104.10, 495.0), "langchain-openai, yfinance, and python-dotenv.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((87.32, 480.0), "• ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            doc.save(str(src_pdf))
            doc.close()

            (pdir / "manifest.json").write_text(
                json.dumps({"book_id": book_id, "source_pdf": str(src_pdf)}),
                encoding="utf-8",
            )
            (bdir / "batch_001.json").write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "align": "justify",
                                "first_line_indent": 0.0,
                                "orig_line_count": 2,
                                "font_size": 10.5,
                                "bbox": [87.32, 470.0, 426.85, 500.0],
                                "source_text": "• The following packages: <c id=\"c1\">langgraph</c>, <c id=\"c2\">yfinance</c>.",
                                "translated_text": "• Os seguintes pacotes: <c id=\"c1\">langgraph</c>, <c id=\"c2\">yfinance</c>.",
                            },
                            {
                                "id": "p001_b002",
                                "page": 1,
                                "type": "PROSE",
                                "align": "center",
                                "first_line_indent": 16.8,
                                "orig_line_count": 2,
                                "font_size": 10.5,
                                "bbox": [87.32, 504.0, 441.51, 534.0],
                                "source_text": "• Two API keys loaded from a <c id=\"c1\">.env</c> file: an Anthropic key.",
                                "translated_text": "• Duas chaves de API carregadas de um arquivo <c id=\"c1\">.env</c>: uma da Anthropic, usada em todos os estágios.",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with mock.patch.object(layout_doctor, "WORK_DIR", tmp_work):
                rep = layout_doctor.diagnose_and_heal_project_layout(book_id, auto_fix=True)

            self.assertEqual(len(rep.get("centered_prose_fixes", [])), 0)
            self.assertGreaterEqual(len(rep.get("bullet_alignment_fixes", [])), 2)

            b_after = json.loads((bdir / "batch_001.json").read_text(encoding="utf-8"))["blocks"]
            for blk in b_after:
                self.assertEqual(blk["align"], "left")
                self.assertEqual(float(blk["first_line_indent"]), 0.0)
                hang = float(blk.get("hanging_indent") or 0.0)
                self.assertGreaterEqual(hang, 15.5)
                self.assertLessEqual(hang, 18.0)

    def test_03_typesetter_renders_true_hanging_indent_matching_original_coordinates(self):
        doc = pymupdf.open()
        page = doc.new_page(width=540, height=792)
        archive = get_font_archive()

        blocks = [
            {
                "id": "p466_b022",
                "page": 1,
                "type": "PROSE",
                "font_category": "serif",
                "orig_font_name": "Crimson-Pro",
                "font_size": 10.5,
                "line_height": 1.31,
                "color": "#000000",
                "align": "left",
                "first_line_indent": 0.0,
                "hanging_indent": 16.78,
                "orig_line_count": 1,
                "bbox": [87.32, 455.20, 466.0, 469.60],
                "source_text": "• Python 3.10 or later.",
                "translated_text": "• Python 3.10 ou superior.",
            },
            {
                "id": "p466_b023",
                "page": 1,
                "type": "PROSE",
                "font_category": "serif",
                "orig_font_name": "Crimson-Pro",
                "font_size": 10.5,
                "line_height": 1.31,
                "color": "#000000",
                "align": "left",
                "first_line_indent": 0.0,
                "hanging_indent": 16.78,
                "orig_line_count": 2,
                "bbox": [87.32, 472.12, 466.0, 502.40],
                "source_text": "• The following packages: <c id=\"c1\">langgraph</c>, <c id=\"c2\">langchain-core</c>.",
                "translated_text": "• Os seguintes pacotes: <c id=\"c1\">langgraph</c>, <c id=\"c2\">langchain-core</c>, <c id=\"c3\">langchain-anthropic</c>, <c id=\"c4\">langchain-openai</c>, <c id=\"c5\">yfinance</c> e <c id=\"c6\">python-dotenv</c>.",
                "protected_tokens": {
                    "c1": "langgraph",
                    "c2": "langchain-core",
                    "c3": "langchain-anthropic",
                    "c4": "langchain-openai",
                    "c5": "yfinance",
                    "c6": "python-dotenv",
                },
            },
            {
                "id": "p466_b024",
                "page": 1,
                "type": "PROSE",
                "font_category": "serif",
                "orig_font_name": "Crimson-Pro",
                "font_size": 10.5,
                "line_height": 1.31,
                "color": "#000000",
                "align": "left",
                "first_line_indent": 0.0,
                "hanging_indent": 16.78,
                "orig_line_count": 2,
                "bbox": [87.32, 506.06, 466.0, 540.00],
                "source_text": "• Two API keys loaded from a <c id=\"c1\">.env</c> file: an Anthropic key, used by every stage of the pipeline, and an OpenAI key, used only by the bear agent in the debate stage.",
                "translated_text": "• Duas chaves de API carregadas de um arquivo <c id=\"c1\">.env</c>: uma da Anthropic, usada em todos os estágios do pipeline, e uma da OpenAI, usada apenas pelo agente pessimista no debate.",
                "protected_tokens": {"c1": ".env"},
            },
        ]

        for blk in blocks:
            rect = pymupdf.Rect(blk["bbox"])
            res = pdf_typesetter.typeset_block_on_page(page, blk, rect, archive)
            self.assertIn(res["tier"], (1, 2, 3))

        full_text = page.get_text("text").replace("\u00a0", " ")
        self.assertIn("no debate.", full_text)

        bullet_x0s = []
        text_line_x0s = []
        for b_dict in page.get_text("dict")["blocks"]:
            if b_dict.get("type") != 0:
                continue
            for ln in b_dict["lines"]:
                ln_txt = "".join(sp["text"] for sp in ln["spans"]).strip()
                if not ln_txt:
                    continue
                if ln_txt == "•":
                    bullet_x0s.append(float(ln["bbox"][0]))
                else:
                    text_line_x0s.append((ln_txt, float(ln["bbox"][0])))

        self.assertEqual(len(bullet_x0s), 3, msg=f"Esperados 3 glifos • isolados, obtido: {bullet_x0s}")
        for bx in bullet_x0s:
            self.assertLessEqual(abs(bx - 87.32), 0.6, msg=f"Glifo • fora de 87.32: {bx}")
        self.assertGreaterEqual(len(text_line_x0s), 5)
        for ln_txt, tx in text_line_x0s:
            self.assertLessEqual(
                abs(tx - 104.10),
                0.8,
                msg=f"Linha '{ln_txt}' desalinhada de 104.10: {tx}",
            )

    def test_04_bullet_followed_by_flush_left_prose_splits_and_horizontal_overflow_scales_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "split_bullet.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=540, height=792)
            serif_ttf = get_pillow_font_path("serif")

            page.insert_text((104.10, 120.0), "Adjusted actions: sell Energy; increase Utilities", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((104.10, 136.0), "Final result: balanced allocation approved by the user", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((87.32, 120.0), "• ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((87.32, 136.0), "• ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            # Parágrafo flush-left logo abaixo da lista (x0=72.0) NÃO deve fundir com o bullet acima
            page.insert_text((72.0, 152.0), "Later, when a similar rebalancing task occurs, the agent can reuse reasoning.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            doc.save(str(pdf_path))
            doc.close()

            with pymupdf.open(str(pdf_path)) as rdoc:
                stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
                blocks = pdf_extractor._extract_single_page_blocks(rdoc[0], 1, {}, stats)

            src_texts = [b.get("source_text", "") for b in blocks]
            self.assertTrue(
                any("Final result" in s and "Later, when a similar" not in s for s in src_texts),
                msg=f"Bullet e parágrafo flush-left foram fundidos: {src_texts}",
            )
            self.assertTrue(
                any(s.lstrip().startswith("Later, when a similar") for s in src_texts),
                msg=f"Parágrafo flush-left ausente como bloco separado: {src_texts}",
            )

        # (b) Filename longo inquebrável em table.vp-list escala em vez de cortar na borda direita
        doc2 = pymupdf.open()
        page2 = doc2.new_page(width=540, height=792)
        archive = get_font_archive()
        blk_long = {
            "id": "p124_b003",
            "page": 124,
            "type": "PROSE",
            "font_category": "serif",
            "orig_font_name": "Crimson-Pro",
            "font_size": 10.5,
            "line_height": 1.20,
            "color": "#000000",
            "align": "left",
            "first_line_indent": 0.0,
            "hanging_indent": 14.18,
            "orig_line_count": 3,
            "bbox": [72.0, 80.71, 480.0, 141.45],
            "source_text": "• The content must be relevant (<c id=\"c1\">Chapter 2/</c> <c id=\"c2\">chapter_2_lab_5_Financial_News_agent_evaluator_optimizer_pattern.ipynb</c>).",
            "translated_text": "• O conteúdo deve ser relevante para uma região predefinida (Europa, Ásia ou Estados Unidos). Usaremos o padrão (<c id=\"c1\">Chapter 2/</c> <c id=\"c2\">chapter_2_lab_5_Financial_News_agent_evaluator_optimizer_pattern.ipynb</c>).",
            "protected_tokens": {
                "c1": "Chapter 2/",
                "c2": "chapter_2_lab_5_Financial_News_agent_evaluator_optimizer_pattern.ipynb",
            },
        }
        rect2 = pymupdf.Rect(blk_long["bbox"])
        res2 = pdf_typesetter.typeset_block_on_page(page2, blk_long, rect2, archive)
        self.assertIn(res2["tier"], (2, 3))
        rendered_txt = page2.get_text("text").replace("\u00a0", " ")
        self.assertIn("pattern.ipynb).", rendered_txt)
        for b_dict in page2.get_text("dict")["blocks"]:
            if b_dict.get("type") != 0:
                continue
            for ln in b_dict["lines"]:
                self.assertLessEqual(float(ln["bbox"][2]), rect2.x1 + 1.0)


if __name__ == "__main__":
    unittest.main()
