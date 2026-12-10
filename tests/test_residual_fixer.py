"""Testes unitários para detecção de inglês residual via `lingua` e fluxo `vertopress fix-residual`."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf

from src.residual_fixer import apply_residual_queue, scan_and_extract_residual_blocks
from src.verifier_pdf_scans import scan_compiled_pdf_for_residual_english


class TestResidualFixer(unittest.TestCase):
    def test_lingua_detects_short_english_phrases_in_dark_and_green_boxes(self):
        """Frases curtas (3-4 palavras) em inglês sem stopwords óbvias devem ser detectadas via lingua, sem falsos positivos em PT-BR."""
        doc = pymupdf.open()
        p1 = doc.new_page(width=540, height=720)
        # Caixa escura com frase curta em inglês (4 palavras) e frase em PT-BR (mistura)
        p1.draw_rect(pymupdf.Rect(72, 60, 460, 180), fill=(0.16, 0.17, 0.21), color=None)
        white = (0.97, 0.97, 0.95)
        p1.insert_text((82, 90), '"Strong performance emerging markets",', fontname="cour", fontsize=8.5, color=white)
        p1.insert_text((82, 115), '"Forte desempenho em mercados emergentes"', fontname="cour", fontsize=8.5, color=white)

        # Página 2: 100% PT-BR + comandos shell e listas literais Python -> 0 detecções
        p2 = doc.new_page(width=540, height=720)
        p2.draw_rect(pymupdf.Rect(72, 60, 460, 180), fill=(0.16, 0.17, 0.21), color=None)
        p2.insert_text((82, 90), '"Receita subiu 6% ano contra ano",', fontname="cour", fontsize=8.5, color=white)
        p2.insert_text((82, 110), "pip install openai-agents", fontname="cour", fontsize=8.5, color=white)
        p2.insert_text((82, 130), '"Store, Apple Music, Apple Pay e nuvem.",', fontname="cour", fontsize=8.5, color=white)
        p2.draw_rect(pymupdf.Rect(72, 220, 460, 320), fill=(0.97, 0.97, 0.97), color=None)
        green = (0x50 / 255.0, 0xA1 / 255.0, 0x4F / 255.0)
        p2.insert_text((82, 250), "Passos a seguir:", fontname="cour", fontsize=8.5, color=green)
        p2.insert_text((82, 270), "['Gross Margin', 'Operating Margin', 'Net Margin']", fontname="cour", fontsize=8.5, color=green)

        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "lingua_check.pdf"
            doc.save(str(pdf_path))
            doc.close()

            res = scan_compiled_pdf_for_residual_english(pdf_path)
            self.assertIn(1, res["dark_box_pages"])
            self.assertIn(1, res["mixed_box_pages"])
            self.assertNotIn(2, res["dark_box_pages"])
            self.assertNotIn(2, res["colored_prompt_pages"])
            self.assertNotIn(2, res["mixed_box_pages"])

    def test_fix_residual_scan_extract_and_apply_closed_loop(self):
        """Valida ciclo fechado completo: scan -> --extract -> bloqueio PENDING_TRANSLATION -> tradução -> --apply -> 0 páginas residuais."""
        with tempfile.TemporaryDirectory() as td:
            tmp_work = Path(td) / "work"
            book_id = "demo_residual_book"
            proj = tmp_work / book_id
            (proj / "batches").mkdir(parents=True)
            (proj / "images").mkdir(parents=True)

            # Cria PDF fonte e PDF compilado inicial onde a caixa escura ainda ficou em inglês
            src_pdf = Path(td) / "source.pdf"
            out_pdf = Path(td) / "output_pt.pdf"

            doc = pymupdf.open()
            page = doc.new_page(width=540, height=720)
            page.insert_text((72, 70), "Here is the final response from the agent:", fontname="helv", fontsize=10.5, color=(0, 0, 0))
            page.draw_rect(pymupdf.Rect(72, 100, 468, 220), fill=(0.16, 0.17, 0.21), color=None)
            white = (0.97, 0.97, 0.95)
            page.insert_text((84, 125), "{", fontname="cour", fontsize=8.5, color=white)
            page.insert_text((84, 145), '  "summary": "The agent analyzed the portfolio and recommended defensive sectors.",', fontname="cour", fontsize=8.5, color=white)
            page.insert_text((84, 165), "}", fontname="cour", fontsize=8.5, color=white)
            doc.save(str(src_pdf))
            doc.save(str(out_pdf))
            doc.close()

            # Simula projeto já traduzido apenas na prosa principal (sem o campo JSON escuro)
            (proj / "manifest.json").write_text(
                json.dumps({"book_id": book_id, "source_pdf": str(src_pdf), "total_pages": 1}, ensure_ascii=False),
                encoding="utf-8",
            )
            (proj / "build_report.json").write_text(
                json.dumps({"output_pdf": str(out_pdf)}, ensure_ascii=False),
                encoding="utf-8",
            )
            (proj / "images_manifest.json").write_text(json.dumps({"images": []}), encoding="utf-8")
            (proj / "glossary.json").write_text(json.dumps({"terms": {}}), encoding="utf-8")
            (proj / "toc.json").write_text(json.dumps([]), encoding="utf-8")
            batch_path = proj / "batches" / "batch_001.json"
            batch_path.write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": "Here is the final response from the agent:",
                                "translated_text": "Aqui está a resposta final do agente:",
                                "orig_line_count": 1,
                                "source_char_count": 42,
                                "target_char_budget": 50,
                                "bbox": [72.0, 58.0, 320.0, 74.0],
                                "redact_bbox": [72.0, 58.0, 320.0, 74.0],
                                "font_category": "sans",
                                "orig_font_name": "Helvetica",
                                "font_size": 10.5,
                                "bold": False,
                                "italic": False,
                                "color": "#000000",
                                "align": "left",
                                "line_height": 1.2,
                                "first_line_indent": 0.0,
                                "protected_tokens": {},
                            }
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            with (
                mock.patch("src.residual_fixer.WORK_DIR", tmp_work),
                mock.patch("src.pdf_builder.WORK_DIR", tmp_work),
                mock.patch("src.verifier.WORK_DIR", tmp_work),
                mock.patch("src.image_editor.WORK_DIR", tmp_work),
                mock.patch("src.proof_sheet.WORK_DIR", tmp_work),
            ):
                # 1) Dry-run scan
                scan_dry = scan_and_extract_residual_blocks(book_id, extract=False)
                self.assertEqual(scan_dry["mode"], "scan")
                self.assertEqual(scan_dry["extractable_blocks_count"], 1)
                self.assertEqual(scan_dry["extractable_pages"], [1])
                self.assertFalse((proj / "residual_queue.json").exists())

                # 2) Extract
                ext = scan_and_extract_residual_blocks(book_id, extract=True)
                self.assertEqual(ext["mode"], "extract")
                self.assertEqual(ext["extractable_blocks_count"], 1)
                self.assertTrue((proj / "residual_queue.json").exists())

                # 3) Apply antes de traduzir deve bloquear com PENDING_TRANSLATION
                pending = apply_residual_queue(book_id, no_proof=True)
                self.assertEqual(pending["status"], "PENDING_TRANSLATION")
                self.assertEqual(pending["untranslated_count"], 1)

                # 4) Traduz o bloco enfileirado preservando tags <c>
                bdata = json.loads(batch_path.read_text(encoding="utf-8"))
                for blk in bdata["blocks"]:
                    if blk["id"].startswith("p001_r"):
                        blk["translated_text"] = (
                            '\u00a0\u00a0<c id="c1">"summary": "</c>'
                            'O agente analisou a carteira e recomendou setores defensivos.'
                            '<c id="c2">",</c>'
                        )
                batch_path.write_text(json.dumps(bdata, ensure_ascii=False, indent=2), encoding="utf-8")

                # 5) Apply pós-tradução emenda e zera o scanner de inglês residual
                applied = apply_residual_queue(book_id, no_proof=True)
                self.assertEqual(applied["status"], "APPLIED")
                self.assertEqual(applied["patched_pages"], [1])
                self.assertEqual(applied["scan_before"]["pages_count"], 1)
                self.assertEqual(applied["scan_after"]["pages_count"], 0)


if __name__ == "__main__":
    unittest.main()
