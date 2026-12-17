"""
Testes TDD (Onda 14):
1. `extract_pdf_project` gera automaticamente `work/<book_id>/style_guide.json`
   e registra `style_guide_generated=True` em `manifest.json`.
2. Detecção cirúrgica de prompts, caixas escuras e frases mistas EN + PT-BR
   (`detect_mixed_language_prompt_or_box`) sem falsos positivos em código puro
   ou prosa PT-BR com termos técnicos em inglês.
3. Portão no `verify_single_batch` bloqueando blocos `CODE_BLOCK` / `PROSE`
   parcialmente traduzidos (metade PT-BR, metade prompt/saída em inglês),
   preservando 100% os blocos `CODE_BLOCK` intocados.
4. Scanner pós-build (`scan_compiled_pdf_for_residual_english`) detectando
   mistura EN + PT-BR intra-linha em caixas escuras.
5. `SKILL.md` e `AGENTS.md` atualizados com o protocolo completo da Onda 13.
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

from src import config as cfg
from src import lang_detector, pdf_extractor, quality_lab, verifier, verifier_pdf_scans


class Wave14PromptCoherenceAndAutoStyleTests(unittest.TestCase):
    def test_01_extract_automatically_generates_style_guide_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_pdf = tmp_path / "sample_guide.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.insert_text(
                (72, 90),
                "Chapter 1: Building Reliable Agents",
                fontsize=16,
                fontname="helv",
            )
            page.insert_text(
                (72, 130),
                "Assuming that your pipeline runs out of the box, you will eventually see a bottleneck.",
                fontsize=11,
                fontname="helv",
            )
            page.insert_text(
                (72, 155),
                "In order to keep latency low, you should monitor every step under the hood.",
                fontsize=11,
                fontname="helv",
            )
            doc.save(str(src_pdf))
            doc.close()

            work_root = tmp_path / "work"
            with mock.patch.object(pdf_extractor, "WORK_DIR", work_root), \
                 mock.patch.object(cfg, "WORK_DIR", work_root):
                manifest = pdf_extractor.extract_pdf_project(
                    pdf_path=src_pdf,
                    book_id="auto_sg_book",
                )

            sg_path = work_root / "auto_sg_book" / "style_guide.json"
            self.assertTrue(sg_path.is_file(), "extract deve gerar style_guide.json automaticamente")
            self.assertTrue(manifest.get("style_guide_generated"))
            sg = json.loads(sg_path.read_text(encoding="utf-8"))
            self.assertEqual(sg["book_id"], "auto_sg_book")
            self.assertIn("você", sg["form_of_address"].lower())
            idiom_labels = {item["en"] for item in sg.get("false_cognates_and_idioms", [])}
            self.assertTrue({"assuming that", "eventually", "out of the box"} & idiom_labels)

    def test_02_mixed_language_detector_catches_half_translated_prompts_and_intra_line_leaks(self):
        # Caso real 1: prompt Python metade traduzido, metade inglês (ex.: pág. 88)
        half_prompt = (
            'INSTRUCTIONS_NEWS_SEARCH = (\n'
            '    "Você é um assistente de pesquisa de notícias especializado em Finanças. "\n'
            '    f"Get only the latest news between 2 days ago {two_days_ago} and today {today_date}. "\n'
            '    "Para cada item fornecido, especifique a data de publicação do artigo. "\n'
            ')'
        )
        hit_prompt = lang_detector.detect_mixed_language_prompt_or_box(half_prompt)
        self.assertIsNotNone(hit_prompt, "Deve detectar linha de prompt em inglês dentro de bloco já em PT-BR")
        self.assertTrue(hit_prompt.get("mixed_language"))

        # Caso real 2: mistura intra-linha com acento PT-BR na mesma sentença (ex.: pág. 328)
        intra_line_mixed = (
            "The consistent premium across P/E (+16%), EV/EBITDA (+9%), and a PEG of 2.49 "
            "combined with a net debt balance sheet — sugerem margem de segurança limitada at current prices."
        )
        hit_intra = lang_detector.detect_mixed_language_prompt_or_box(intra_line_mixed)
        self.assertIsNotNone(hit_intra, "Deve detectar corrida longa em inglês mesmo com diacrítico PT-BR na mesma frase")

        # Caso negativo 1: código Python 100% em inglês intocado (não pode dar falso positivo)
        pure_en_code = (
            'import json\n'
            'OPENAI_API_KEY = userdata.get("OPENAI_API_KEY")\n'
            'client = OpenAI(api_key=OPENAI_API_KEY)\n'
            'response = client.responses.create(model="gpt-4.1-mini", input=messages)\n'
        )
        self.assertIsNone(lang_detector.detect_mixed_language_prompt_or_box(pure_en_code))

        # Caso negativo 2: código Python com comentário PT-BR + código executável EN puro (não pode dar falso positivo)
        code_with_pt_comment = (
            '# Cria o cliente da API e executa a chamada\n'
            'OPENAI_API_KEY = userdata.get("OPENAI_API_KEY")\n'
            'client = OpenAI(api_key=OPENAI_API_KEY)\n'
            'response = client.responses.create(model="gpt-4.1-mini", input=messages)\n'
        )
        self.assertIsNone(lang_detector.detect_mixed_language_prompt_or_box(code_with_pt_comment))

        # Caso negativo 3: prosa PT-BR técnica cheia de nomes de frameworks/produtos em inglês
        pt_tech_prose = (
            "Usando GitHub Actions com Databricks Asset Bundles, OpenAI Agents SDK e "
            "LangGraph para implantar agentes financeiros em produção."
        )
        self.assertIsNone(lang_detector.detect_mixed_language_prompt_or_box(pt_tech_prose))

    def test_03_verify_single_batch_blocks_half_translated_code_prompt_but_allows_untouched_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "mixed_prompt_gate_book"
            bdir = tmp_work / book_id / "batches"
            bdir.mkdir(parents=True, exist_ok=True)
            (tmp_work / book_id / "glossary.json").write_text(
                json.dumps({"enforced_translations": {}, "keep_in_english": []}),
                encoding="utf-8",
            )

            batch_data = {
                "book_id": book_id,
                "batch_id": "batch_001",
                "blocks": [
                    {
                        "id": "p1_b001",
                        "page": 1,
                        "type": "CODE_BLOCK",
                        "bbox": [72, 100, 520, 180],
                        "font_size": 9.5,
                        "source_text": (
                            'client = OpenAI(api_key=OPENAI_API_KEY)\n'
                            'response = client.responses.create(model="gpt-4.1-mini")'
                        ),
                        "translated_text": (
                            'client = OpenAI(api_key=OPENAI_API_KEY)\n'
                            'response = client.responses.create(model="gpt-4.1-mini")'
                        ),
                    },
                    {
                        "id": "p1_b002",
                        "page": 1,
                        "type": "CODE_BLOCK",
                        "bbox": [72, 200, 520, 320],
                        "font_size": 9.5,
                        "source_text": (
                            'INSTRUCTIONS = (\n'
                            '    "You are a financial news assistant. "\n'
                            '    "Get only the latest news between 2 days ago and today. "\n'
                            '    "Provide the publication date for every article. "\n'
                            ')'
                        ),
                        "translated_text": (
                            'INSTRUCTIONS = (\n'
                            '    "Você é um assistente de notícias financeiras. "\n'
                            '    "Get only the latest news between 2 days ago and today. "\n'
                            '    "Informe a data de publicação para cada artigo. "\n'
                            ')'
                        ),
                    },
                    {
                        "id": "p1_b003",
                        "page": 1,
                        "type": "PROSE",
                        "bbox": [72, 340, 520, 400],
                        "font_size": 10.5,
                        "source_text": (
                            "The consistent premium across P/E and EV/EBITDA combined with a net debt "
                            "balance sheet suggest a limited margin of safety at current prices."
                        ),
                        "translated_text": (
                            "The consistent premium across P/E and EV/EBITDA combined with a net debt "
                            "balance sheet sugerem margem de segurança limitada at current prices."
                        ),
                    },
                ],
            }
            (bdir / "batch_001.json").write_text(json.dumps(batch_data, ensure_ascii=False, indent=2), encoding="utf-8")

            with mock.patch.object(verifier, "WORK_DIR", tmp_work), \
                 mock.patch.object(cfg, "WORK_DIR", tmp_work), \
                 mock.patch("src.semantic_qa.audit_batch_semantics", return_value=[]):
                rep = verifier.verify_single_batch(book_id, "batch_001.json", auto_fix=False, strict=True)

            self.assertEqual(rep["status"], "FAILED")
            res_ids = {w["id"] for w in rep["residual_english_warnings"]}
            self.assertNotIn("p1_b001", res_ids, "CODE_BLOCK puro e intocado não pode ser bloqueado")
            self.assertIn("p1_b002", res_ids, "CODE_BLOCK com prompt meio traduzido deve ser bloqueado")
            self.assertIn("p1_b003", res_ids, "PROSE com corrida EN + PT-BR na mesma linha deve ser bloqueado")

    def test_04_compiled_pdf_scanner_catches_intra_line_mixed_dark_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "mixed_dark_box.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            box = pymupdf.Rect(60, 100, 535, 220)
            page.draw_rect(box, color=(0.12, 0.14, 0.18), fill=(0.12, 0.14, 0.18))
            page.insert_text(
                (72, 135),
                "The consistent premium across P/E combined with a net debt balance sheet — sugerem margem de segurança limitada.",
                fontsize=9.5,
                fontname="helv",
                color=(0.95, 0.95, 0.95),
            )
            doc.save(str(pdf_path))
            doc.close()

            scan = verifier_pdf_scans.scan_compiled_pdf_for_residual_english(pdf_path)
            self.assertIn(1, scan["mixed_box_pages"], "Caixa escura com linha mista EN+PT deve marcar mixed_box_pages")
            self.assertIn(1, scan["dark_box_pages"], "Caixa escura com linha mista EN+PT deve marcar dark_box_pages")

    def test_05_skill_and_agents_docs_include_wave13_and_mixed_prompt_protocol(self):
        skill_txt = (ROOT / ".agent" / "skills" / "book-translator" / "SKILL.md").read_text(encoding="utf-8")
        agents_txt = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        for token in ("style_guide.json", "tm_examples", "proofread-export", "GEMBA-MQM", "candidates"):
            self.assertIn(token, skill_txt, f"SKILL.md deve documentar '{token}'")
        for token in ("style_guide.json", "proofread-export", "GEMBA-MQM"):
            self.assertIn(token, agents_txt, f"AGENTS.md deve documentar '{token}'")

    def test_06_mixed_detector_does_not_skip_english_outside_quoted_pt_prose(self):
        # Achado High do OCR: linha de prosa com trecho longo entre aspas retas PT-BR + inglês fora das aspas
        prose_with_quote = (
            '"Nota importante sobre exposição ao risco" '
            "The model should always return structured JSON output for every financial query."
        )
        hit = lang_detector.detect_mixed_language_prompt_or_box(prose_with_quote)
        self.assertIsNotNone(hit, "Inglês fora das aspas em linha de prosa não pode ser descartado pelo detector")
        self.assertTrue(hit.get("mixed_language"))

    def test_07_proofread_export_raises_on_missing_book_without_creating_ghost_dir(self):
        # Achado Medium do OCR: book_id inexistente deve levantar FileNotFoundError e não criar diretório vazio
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            with mock.patch.object(quality_lab, "WORK_DIR", tmp_work):
                with self.assertRaises(FileNotFoundError):
                    quality_lab.export_monolingual_proofread_queue("livro_que_nao_existe")
            self.assertFalse(
                (tmp_work / "livro_que_nao_existe").exists(),
                "Não deve criar diretório fantasma em work/ quando o livro não existe",
            )

    def test_08_extract_records_style_guide_error_when_brief_generation_fails(self):
        # Achado Medium do OCR: falha ao gerar style_guide.json deve ser registrada em manifest e emitir warning
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_pdf = tmp_path / "err_guide.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 100), "Chapter 1: Testing Error Reporting in Extraction.", fontsize=12, fontname="helv")
            doc.save(str(src_pdf))
            doc.close()

            work_root = tmp_path / "work"
            with mock.patch.object(pdf_extractor, "WORK_DIR", work_root), \
                 mock.patch.object(cfg, "WORK_DIR", work_root), \
                 mock.patch.object(quality_lab, "build_pre_translation_brief", side_effect=RuntimeError("boom_sg")):
                with self.assertWarns(RuntimeWarning):
                    manifest = pdf_extractor.extract_pdf_project(pdf_path=src_pdf, book_id="err_sg_book")
            self.assertFalse(manifest.get("style_guide_generated"))
            self.assertIn("boom_sg", str(manifest.get("style_guide_error") or ""))


if __name__ == "__main__":
    unittest.main()
