"""
Testes TDD (Onda 16):
1. Prompts coloridos com escapes (`\\n`), crases (`` ` ``), setas (`->`),
   `UPPER_SNAKE_CASE` (`SIZE_PCT`) e campos `highlights[]`/`risks[]` são
   extraídos como `PROSE` com proteção em `<c id="...">`.
2. Comentários Python iniciados com `# Define ...`, `# Include ...` ou
   `#identificador prosa...` são extraídos e NÃO neutralizados como diretivas C,
   enquanto `#define MAX_BUFFER 1024`, `#include <vector>`, `# noqa` permanecem bloqueados.
3. Caixas escuras com cabeçalhos ALL-CAPS (`MARKET SENTIMENT & CATALYSTS`),
   linhas KV com `&` (`Cash & Equivalents: $62B | Net Debt: -$52B`) e prosa
   quebrada seguida de `temperature=0.7` são extraídas como `PROSE`.
4. `residual_fixer.scan_and_extract_residual_blocks` substitui sub-blocos antigos
   truncados de 1 linha quando encontra o bloco completo de múltiplas linhas.
5. `layout_doctor.diagnose_and_heal_project_layout` muda bullets justificados
   com múltiplos tokens `<c>` para `align="left"`.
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

from src import classifier, code_comment_translator, layout_doctor, pdf_extractor, residual_fixer, semantic_qa, verifier


class Wave16PromptEscapeCommentsAndResidualTests(unittest.TestCase):
    def test_01_colored_prompt_extracts_lines_with_newline_escape_backticks_arrows_upper_snake_and_brackets(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "prompt_escapes.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            # Caixa cinza clara de código
            page.draw_rect(pymupdf.Rect(65, 80, 505, 360), color=(0.96, 0.96, 0.96), fill=(0.96, 0.96, 0.96))
            code_col = (0.22, 0.23, 0.26)
            green_col = (0.314, 0.631, 0.310)  # ~ #50a14f
            lines = [
                (100, "sys = SystemMessage(content=(", code_col),
                (118, '" - Weight RECENT articles more heavily than older ones (sentiment ', green_col),
                (132, 'decays).\\n"', green_col),
                (148, '"evidence than opinion outlets or sector blogs.\\n"', green_col),
                (164, '"  - SIZE_PCT : target position -> standard BUY; ~2% cap.\\n"', green_col),
                (180, '"Use `trade-evaluator` and return highlights[], risks[], outlook."""', green_col),
                (198, "))", code_col),
            ]
            for y, txt, col in lines:
                page.insert_text((80, y), txt, fontsize=8.5, fontname="cour", color=col)
            doc.save(str(pdf_path))
            doc.close()

            with pymupdf.open(str(pdf_path)) as rdoc:
                stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
                blks = pdf_extractor._extract_single_page_blocks(rdoc[0], 1, {}, stats)

            prose_texts = " || ".join(b.get("source_text", "") for b in blks if b.get("type") == "PROSE")
            self.assertNotIn("SystemMessage", prose_texts, "Chamada Python fora da string deve permanecer travada")
            for needle in ("decays", "evidence than opinion outlets", "target position", "standard BUY", "outlook"):
                self.assertIn(needle, prose_texts, f"Trecho '{needle}' do prompt verde deve ser extraído")

            all_protected = " ".join(
                str(v)
                for b in blks
                if b.get("type") == "PROSE"
                for v in (b.get("protected_tokens") or {}).values()
            )
            for prot_needle in ("\\n", "`trade-evaluator`", "SIZE_PCT", "highlights[]", "risks[]"):
                self.assertIn(prot_needle, all_protected, f"Token '{prot_needle}' deve estar protegido em <c>")

    def test_02_code_comments_extract_define_include_verbs_and_nospace_prose_while_blocking_c_macros(self):
        c1 = classifier.extract_code_comment("# Define an OpenAI embedding function using the specified model")
        self.assertIsNotNone(c1)
        self.assertEqual(c1[2], "Define an OpenAI embedding function using the specified model")
        self.assertFalse(code_comment_translator.is_false_positive_code_comment({
            "type": "CODE_COMMENT", "comment_marker": "#", "source_text": c1[2]
        }))

        c2 = classifier.extract_code_comment("# Include transaction costs in portfolio rebalancing")
        self.assertIsNotNone(c2)
        self.assertFalse(code_comment_translator.is_false_positive_code_comment({
            "type": "CODE_COMMENT", "comment_marker": "#", "source_text": c2[2]
        }))

        c3 = classifier.extract_code_comment("#transcript_apple_earnings_call holds the synthetic Apple Q3 2025 earnings call")
        self.assertIsNotNone(c3)
        self.assertIn("holds the synthetic", c3[2])

        # Diretivas reais C/linter continuam bloqueadas
        self.assertIsNone(classifier.extract_code_comment("#define MAX_BUFFER 1024"))
        self.assertIsNone(classifier.extract_code_comment("#include <vector>"))
        self.assertIsNone(classifier.extract_code_comment("# noqa: F401"))
        self.assertTrue(code_comment_translator.is_false_positive_code_comment({
            "type": "CODE_COMMENT", "comment_marker": "#", "source_text": "define MAX_BUFFER 1024"
        }))
        self.assertTrue(code_comment_translator.is_false_positive_code_comment({
            "type": "CODE_COMMENT", "comment_marker": "#", "source_text": "type: ignore"
        }))

    def test_03_dark_box_extracts_ampersand_kv_rows_allcaps_headers_and_wrapped_param_prose(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "dark_box_extra.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.draw_rect(pymupdf.Rect(65, 80, 520, 260), color=(0.12, 0.14, 0.18), fill=(0.12, 0.14, 0.18))
            white = (0.95, 0.95, 0.95)
            page.insert_text((80, 110), "MARKET SENTIMENT & CATALYSTS", fontsize=9.0, fontname="cour", color=white)
            page.insert_text((80, 134), "Cash & Equivalents: $62B | Net Debt: -$52B (net cash)", fontsize=9.0, fontname="cour", color=white)
            page.insert_text((80, 160), "[STEP 1] CoT system prompt configured. Sampling 5 paths at", fontsize=9.0, fontname="cour", color=white)
            page.insert_text((80, 173), "temperature=0.7 ...", fontsize=9.0, fontname="cour", color=white)
            doc.save(str(pdf_path))
            doc.close()

            with pymupdf.open(str(pdf_path)) as rdoc:
                stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
                blks = pdf_extractor._extract_single_page_blocks(rdoc[0], 1, {}, stats)

            prose_blks = [b for b in blks if b.get("type") in ("PROSE", "DIAGRAM_LABEL")]
            joined = " || ".join(b.get("source_text", "") for b in prose_blks)
            self.assertIn("MARKET SENTIMENT &amp; CATALYSTS", joined)
            self.assertIn("Cash &amp; Equivalents:", joined)
            self.assertIn("Sampling 5 paths at", joined)
            self.assertIn("temperature=0.7", joined)
            all_prot = " ".join(str(v) for b in prose_blks for v in (b.get("protected_tokens") or {}).values())
            self.assertIn("temperature=0.7", all_prot)

    def test_04_residual_fixer_replaces_truncated_subblock_with_complete_superset_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tmp_work = tmp_path / "work"
            book_id = "res_superset_book"
            pdir = tmp_work / book_id
            bdir = pdir / "batches"
            bdir.mkdir(parents=True, exist_ok=True)

            src_pdf = tmp_path / "src.pdf"
            comp_pdf = tmp_path / "comp.pdf"
            code_col = (0.22, 0.23, 0.26)
            green_col = (0.314, 0.631, 0.310)

            sdoc = pymupdf.open()
            sp = sdoc.new_page(width=595, height=842)
            sp.draw_rect(pymupdf.Rect(65, 80, 505, 220), color=(0.96, 0.96, 0.96), fill=(0.96, 0.96, 0.96))
            sp.insert_text((80, 110), "sys = SystemMessage(content=(", fontsize=8.5, fontname="cour", color=code_col)
            sp.insert_text((80, 130), '" - Weight RECENT articles more heavily than older ones (sentiment ', fontsize=8.5, fontname="cour", color=green_col)
            sp.insert_text((80, 143), 'decays).\\n"', fontsize=8.5, fontname="cour", color=green_col)
            sp.insert_text((80, 160), '"evidence than opinion outlets or sector blogs.\\n"', fontsize=8.5, fontname="cour", color=green_col)
            sp.insert_text((80, 178), "))", fontsize=8.5, fontname="cour", color=code_col)
            sdoc.save(str(src_pdf))
            sdoc.close()

            # PDF compilado com linha 1 em PT-BR e linha 2 + linha 3 ainda em inglês dentro da mesma caixa
            cdoc = pymupdf.open()
            cp = cdoc.new_page(width=595, height=842)
            cp.draw_rect(pymupdf.Rect(65, 80, 505, 220), color=(0.96, 0.96, 0.96), fill=(0.96, 0.96, 0.96))
            cp.insert_text((80, 110), "sys = SystemMessage(content=(", fontsize=8.5, fontname="cour", color=code_col)
            cp.insert_text((80, 130), '" - Dê mais peso a artigos RECENTES que aos antigos (o sentimento ', fontsize=8.5, fontname="cour", color=green_col)
            cp.insert_text((80, 143), 'decays).\\n"', fontsize=8.5, fontname="cour", color=green_col)
            cp.insert_text((80, 160), '"evidence than opinion outlets or sector blogs.\\n"', fontsize=8.5, fontname="cour", color=green_col)
            cp.insert_text((80, 178), "))", fontsize=8.5, fontname="cour", color=code_col)
            cdoc.save(str(comp_pdf))
            cdoc.close()

            (pdir / "manifest.json").write_text(json.dumps({"book_id": book_id, "source_pdf": str(src_pdf)}), encoding="utf-8")
            (bdir / "batch_001.json").write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "blocks": [
                            {
                                "id": "p001_v001",
                                "page": 1,
                                "type": "PROSE",
                                "font_category": "mono",
                                "color": "#50a14f",
                                "bbox": [80.0, 120.0, 445.0, 135.0],
                                "source_text": '" - Weight RECENT articles more heavily than older ones (sentiment',
                                "translated_text": '" - Dê mais peso a artigos RECENTES que aos antigos (o sentimento',
                            }
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            with mock.patch.object(residual_fixer, "WORK_DIR", tmp_work):
                res = residual_fixer.scan_and_extract_residual_blocks(book_id, pdf_path=str(comp_pdf), extract=True)

            self.assertIn("p001_v001", json.loads((pdir / "residual_queue.json").read_text(encoding="utf-8"))["replaced_subblocks"])
            self.assertGreaterEqual(res["extractable_blocks_count"], 1)
            b_after = json.loads((bdir / "batch_001.json").read_text(encoding="utf-8"))
            ids_after = [b["id"] for b in b_after["blocks"]]
            self.assertNotIn("p001_v001", ids_after)
            self.assertIn("decays", b_after["blocks"][0]["source_text"])

    def test_05_layout_doctor_switches_justified_code_heavy_bullets_to_left_align(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "bullet_align_book"
            bdir = tmp_work / book_id / "batches"
            bdir.mkdir(parents=True, exist_ok=True)
            (tmp_work / book_id / "manifest.json").write_text(json.dumps({"book_id": book_id, "source_pdf": ""}), encoding="utf-8")
            (bdir / "batch_001.json").write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "blocks": [
                            {
                                "id": "p466_b023",
                                "page": 466,
                                "type": "PROSE",
                                "align": "justify",
                                "orig_line_count": 2,
                                "font_size": 10.0,
                                "bbox": [72.0, 200.0, 468.0, 232.0],
                                "source_text": "• The following packages: <c id=\"c1\">langgraph</c>, <c id=\"c2\">langchain-core</c>, <c id=\"c3\">yfinance</c>.",
                                "translated_text": "• Os seguintes pacotes: <c id=\"c1\">langgraph</c>, <c id=\"c2\">langchain-core</c>, <c id=\"c3\">yfinance</c>.",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with mock.patch.object(layout_doctor, "WORK_DIR", tmp_work):
                rep = layout_doctor.diagnose_and_heal_project_layout(book_id, auto_fix=True)
            self.assertGreaterEqual(rep.get("total_issues_found", 0), 1)
            b_after = json.loads((bdir / "batch_001.json").read_text(encoding="utf-8"))
            self.assertEqual(b_after["blocks"][0]["align"], "left")

    def test_06_semantic_qa_skips_redact_only_and_normalizes_pt_br_numbers_and_endash(self):
        self.assertEqual(
            semantic_qa._clean_for_semantic("Retorno de 10\u201315% com Sharpe 0,8933"),
            "Retorno de 10-15% com Sharpe 0.8933",
        )
        blocks = [
            {
                "id": "p083_b004",
                "type": "PROSE",
                "source_text": "Downloaded from GitHub with permission by subscriber only.",
                "translated_text": "[REDACT_ONLY]",
            },
            {
                "id": "p088_b003",
                "type": "PROSE",
                "skip_redact": True,
                "source_text": "Watermarked copy for personal reference only.",
                "translated_text": "Texto ignorado",
            },
            {
                "id": "p090_b001",
                "type": "PROSE",
                "source_text": "Watermark",
                "translated_text": "[REMOVE_WATERMARK]",
            },
        ]
        captured_pairs = []

        def _fake_scores(pairs, batch_size=32):
            captured_pairs.extend(pairs)
            return [0.95 for _ in pairs]

        with (
            mock.patch.object(semantic_qa, "_load_runtime", return_value=True),
            mock.patch.object(semantic_qa, "_load_judge_runtime", return_value=False),
            mock.patch.object(semantic_qa, "score_translation_pairs", side_effect=_fake_scores),
        ):
            warns = semantic_qa.audit_batch_semantics(blocks)
        self.assertEqual(captured_pairs, [])
        self.assertEqual(warns, [])

    def test_07_verifier_ignores_jupyter_magic_pip_install_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "magic_pip_book"
            pdir = tmp_work / book_id
            bdir = pdir / "batches"
            bdir.mkdir(parents=True, exist_ok=True)
            (pdir / "manifest.json").write_text(json.dumps({"book_id": book_id, "source_pdf": ""}), encoding="utf-8")
            (bdir / "batch_001.json").write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "blocks": [
                            {
                                "id": "p086_b006",
                                "page": 86,
                                "type": "DIAGRAM_LABEL",
                                "font_category": "mono",
                                "orig_line_count": 1,
                                "target_char_budget": 60,
                                "source_text": "%pip install openai-agents financetoolkit -q",
                                "translated_text": "%pip install openai-agents financetoolkit -q",
                            }
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            with mock.patch.object(verifier, "WORK_DIR", tmp_work):
                rep = verifier.verify_single_batch(book_id, "batch_001.json", strict=True)
            self.assertEqual(rep["status"], "PASSED")
            self.assertEqual(rep["untranslated_echo_warnings"], [])
            self.assertEqual(rep["residual_english_warnings"], [])


if __name__ == "__main__":
    unittest.main()
