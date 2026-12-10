"""Testes unitários para as 5 travas editoriais/geométricas e a harmonização de capa por linha."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf

from src.layout_doctor import diagnose_and_heal_project_layout
from src.pdf_extractor import deduplicate_contained_overlapping_blocks
from src.typesetter_geometry import parse_toc_entry_parts
from src.verifier import verify_single_batch


class TestEditorialGuards(unittest.TestCase):
    def test_inline_bullet_autofix_and_english_step_heading_and_corrupted_toc(self):
        """verify_single_batch auto-converte bullets inline para <br/>•, detecta passos em inglês e bloqueia TOC corrompido."""
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            book_dir = work_dir / "guard_book"
            batches_dir = book_dir / "batches"
            batches_dir.mkdir(parents=True)
            batch_path = batches_dir / "batch_001.json"
            batch_data = {
                "blocks": [
                    {
                        "id": "p001_b001",
                        "page": 1,
                        "type": "PROSE",
                        "bbox": [50, 50, 450, 120],
                        "orig_line_count": 2,
                        "source_text": "fl First item fl Second item",
                        "translated_text": "• Primeiro item\n• Segundo item • Terceiro item",
                        "target_char_budget": 120,
                    },
                    {
                        "id": "p001_b002",
                        "page": 1,
                        "type": "PROSE",
                        "bbox": [50, 130, 450, 170],
                        "orig_line_count": 1,
                        "source_text": "<b>Create more tasks</b>: click Add Task.",
                        "translated_text": "<b>Create more tasks</b>: clique em Add Task.",
                        "target_char_budget": 100,
                    },
                    {
                        "id": "p008_b016",
                        "page": 8,
                        "type": "PROSE",
                        "bbox": [50, 200, 250, 220],
                        "orig_line_count": 1,
                        "source_text": "Filtering data with Apache Spark 40",
                        "translated_text": "40\u200340",
                        "target_char_budget": 60,
                    },
                ]
            }
            batch_path.write_text(json.dumps(batch_data, ensure_ascii=False), encoding="utf-8")

            with mock.patch("src.verifier.WORK_DIR", work_dir):
                res = verify_single_batch("guard_book", "batch_001.json", auto_fix=True)

            self.assertEqual(res["status"], "FAILED")
            self.assertEqual(res["toc_corrupted_warnings_count"], 1)
            self.assertEqual(res["english_step_heading_warnings_count"], 1)
            self.assertEqual(res["english_step_heading_warnings"][0]["heading"], "Create more tasks")

            saved = json.loads(batch_path.read_text(encoding="utf-8"))
            fixed_b1 = saved["blocks"][0]["translated_text"]
            self.assertNotIn("\n•", fixed_b1)
            self.assertIn("<br/>• Segundo item<br/>• Terceiro item", fixed_b1)

    def test_doctor_does_not_duplicate_toc_page_number_when_title_missing(self):
        """doctor --apply não deve transformar '40' em '40 40' quando o título do Sumário foi perdido."""
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            book_dir = work_dir / "toc_book"
            batches_dir = book_dir / "batches"
            batches_dir.mkdir(parents=True)
            manifest = {"book_id": "toc_book", "source_pdf": "", "total_pages": 10}
            (book_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            batch_data = {
                "blocks": [
                    {
                        "id": "p008_b001",
                        "page": 8,
                        "type": "PROSE",
                        "bbox": [50, 40, 200, 60],
                        "font_size": 12.0,
                        "orig_line_count": 1,
                        "source_text": "Table of Contents",
                        "translated_text": "Sumário",
                    },
                    {
                        "id": "p008_b002",
                        "page": 8,
                        "type": "PROSE",
                        "bbox": [50, 100, 230, 114],
                        "font_size": 10.0,
                        "orig_line_count": 1,
                        "source_text": "Filtering data with Apache Spark 40",
                        "translated_text": "40",
                    },
                ]
            }
            batch_path = batches_dir / "batch_001.json"
            batch_path.write_text(json.dumps(batch_data, ensure_ascii=False), encoding="utf-8")

            with mock.patch("src.layout_doctor.WORK_DIR", work_dir):
                rep = diagnose_and_heal_project_layout("toc_book", auto_fix=True)

            self.assertEqual(rep["toc_page_number_fixes"], [])
            saved = json.loads(batch_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["blocks"][1]["translated_text"], "40")

    def test_parse_toc_entry_parts_supports_two_column_toc_with_em_space(self):
        """parse_toc_entry_parts deve aceitar Sumário em 2 colunas (largura ~165pt na coluna esquerda) com \\u2003."""
        blk = {
            "type": "PROSE",
            "orig_line_count": 1,
            "bbox": [60.0, 200.0, 230.0, 214.0],
            "source_text": "Reading CSV data with Apache Spark 4",
            "translated_text": "Lendo dados CSV com Apache Spark\u20034",
        }
        rect = pymupdf.Rect(60.0, 200.0, 230.0, 214.0)
        parsed = parse_toc_entry_parts(
            blk,
            "<p>Lendo dados CSV com Apache Spark\u20034</p>",
            rect,
            page_width=538.0,
            fsize=9.5,
        )
        self.assertIsNotNone(parsed)
        title_raw, page_num, draw_dots = parsed
        self.assertEqual(page_num, "4")
        self.assertFalse(draw_dots)
        self.assertIn("Lendo dados CSV", title_raw)

    def test_deduplicate_contained_overlapping_blocks_removes_gdocs_duplicates(self):
        """Blocos curtos contidos >=80% dentro de um parágrafo pai com as mesmas palavras são descartados."""
        blocks = [
            {
                "id": "p015_b003",
                "type": "PROSE",
                "bbox": [76.0, 336.0, 535.0, 408.0],
                "source_text": "Much like most books related to LLMs, we begin by exploring the details of transformer architecture.",
            },
            {
                "id": "p015_b004",
                "type": "PROSE",
                "bbox": [176.0, 354.0, 199.0, 371.0],
                "source_text": "by",
            },
            {
                "id": "p015_b005",
                "type": "PROSE",
                "bbox": [213.0, 354.0, 287.0, 371.0],
                "source_text": "exploring",
            },
            {
                "id": "p015_b010",
                "type": "PROSE",
                "bbox": [76.0, 412.0, 535.0, 460.0],
                "source_text": "We then dive into the industry-focused sections.",
            },
        ]
        cleaned = deduplicate_contained_overlapping_blocks(blocks)
        ids = [b["id"] for b in cleaned]
        self.assertEqual(ids, ["p015_b003", "p015_b010"])

    def test_lang_detector_catches_english_and_ignores_pt_br_with_tech_terms(self):
        """detect_residual_english identifica títulos em inglês e não dispara falso positivo em PT-BR técnico."""
        from src.lang_detector import detect_residual_english, is_lingua_available

        if not is_lingua_available():
            self.assertIsNone(detect_residual_english("Choose file arrival trigger"))
            return

        hit = detect_residual_english("Choose file arrival trigger", min_confidence=0.85, min_words=2)
        self.assertIsNotNone(hit)
        self.assertGreaterEqual(hit["en_confidence"], 0.85)

        # Frases PT-BR com nomes próprios/produtos em inglês não devem gerar falso positivo
        self.assertIsNone(
            detect_residual_english("Usando GitHub Actions com Databricks Asset Bundles (DABs)")
        )
        self.assertIsNone(
            detect_residual_english("Implantar o bundle no ambiente dev")
        )

    def test_lama_onnx_inpaint_fallback_and_mask_composition(self):
        """inpaint_patch_lama_onnx retorna None sem modelo e compõe somente a máscara com sessão ONNX."""
        import numpy as np
        from src.image_inpaint_lama import inpaint_patch_lama_onnx

        patch = np.full((64, 64, 3), 200, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:40, 20:40] = 255

        # Sem modelo presente -> fallback gracioso (None)
        with mock.patch("src.image_inpaint_lama._get_lama_session", return_value=None):
            self.assertIsNone(inpaint_patch_lama_onnx(patch, mask))

        # Com sessão ONNX simulada retornando cor [50, 100, 150] em [0, 1] -> altera apenas a máscara
        class _FakeInp:
            def __init__(self, name):
                self.name = name

        class _FakeSession:
            def get_inputs(self):
                return [_FakeInp("image"), _FakeInp("mask")]

            def run(self, _outs, _feeds):
                out = np.zeros((1, 3, 512, 512), dtype=np.float32)
                out[0, 0] = 50.0 / 255.0
                out[0, 1] = 100.0 / 255.0
                out[0, 2] = 150.0 / 255.0
                return [out]

        with mock.patch("src.image_inpaint_lama._get_lama_session", return_value=_FakeSession()):
            res = inpaint_patch_lama_onnx(patch, mask)
            self.assertIsNotNone(res)
            self.assertEqual(res.shape, patch.shape)
            # Fora da máscara permanece 100% intacto
            self.assertEqual(tuple(res[0, 0]), (200, 200, 200))
            # Dentro da máscara recebeu o resultado da inferência
            self.assertEqual(tuple(res[30, 30]), (50, 100, 150))

    def test_strip_underlines_does_not_erase_table_borders_touched_by_cell_link(self) -> None:
        """Link curto dentro de célula de tabela encostado na borda horizontal não deve apagar bordas da tabela."""
        import pymupdf
        from src.pdf_postprocess import _strip_underlines_and_inline_pills

        with pymupdf.open() as doc:
            page = doc.new_page(width=540.0, height=700.0)
            # Desenha grade de tabela 2x2 (y=408..484, x=72..468)
            for y in (408.8, 446.4, 484.0):
                page.draw_line((72.0, y), (264.0, y), color=(0, 0, 0), width=0.75)
                page.draw_line((264.0, y), (468.0, y), color=(0, 0, 0), width=0.75)
            for x in (72.0, 264.0, 468.0):
                page.draw_line((x, 408.8), (x, 446.4), color=(0, 0, 0), width=0.75)
                page.draw_line((x, 446.4), (x, 484.0), color=(0, 0, 0), width=0.75)
            orig_drawings = len(page.get_drawings())

            # Link curto ("Chapter 9") na célula direita da linha 1, 4pt acima da borda y=446.4
            link_rect = pymupdf.Rect(394.1, 427.8, 431.5, 442.3)
            page_blocks = [
                {
                    "id": "p650_b020",
                    "type": "PROSE",
                    "bbox": [271.9, 429.5, 435.0, 440.6],
                    "redact_bbox": [271.9, 429.5, 435.0, 440.6],
                    "source_text": "section and Chapter 9)",
                    "translated_text": "seção e Cap. 9)",
                }
            ]
            _strip_underlines_and_inline_pills(
                page,
                page_blocks,
                pre_redact_link_rects=[link_rect],
            )
            self.assertEqual(len(page.get_drawings()), orig_drawings)


if __name__ == "__main__":
    unittest.main()
