"""
Testes TDD para Wave 10 — Correções Empíricas de Auditoria em Livros Reais:
1. Autocura de blocos fantasma de largura zero (`\\u200b`/`\\u200c`) e sub-blocos largos duplicados (`doctor --apply` e `scan_compiled_pdf_for_layout_collisions`).
2. Guarda contra furo matemático interior em prosa multilinha e suporte a fontes matemáticas acadêmicas 8-bit (`AdvP4C4E74` / `AdvP4C4E59`).
3. Tolerância para contêineres largos em `scan_compiled_pdf_for_vector_text_overlaps` e filtro diferencial de emblemas/logos intocados.
4. Empacotamento explícito `onnxruntime` para Python 3.13+ e `PyMuPDF>=1.25.0` sem `reportlab`.
"""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import pymupdf

from src.config import WORK_DIR
from src.font_manager import detect_font_category
from src.layout_doctor import diagnose_and_heal_project_layout
from src.math_protector import decode_math_font_text
from src.pdf_builder import build_translated_pdf
from src.verifier_pdf_scans import (
    scan_compiled_pdf_for_glyph_overlaps,
    scan_compiled_pdf_for_layout_collisions,
    scan_compiled_pdf_for_vector_text_overlaps,
)


class EmpiricalAuditFixesTests(unittest.TestCase):
    def test_01_doctor_and_verifier_heal_zero_width_ghost_blocks_and_wide_duplicate_reextractions(self) -> None:
        tmp_book = "_test_empirical_dup_heal_tmp"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        shutil.rmtree(pdir, ignore_errors=True)
        bdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            dummy_pdf = Path(td) / "dummy_dup.pdf"
            doc = pymupdf.open()
            doc.new_page(width=595, height=842)
            p2 = doc.new_page(width=595, height=842)
            p2.insert_text((88, 210), "1. NVIDIA surpasses $3T market cap", fontname="helv", fontsize=10.5)
            doc.new_page(width=595, height=842)
            doc.save(str(dummy_pdf))
            doc.close()

            try:
                (pdir / "manifest.json").write_text(
                    json.dumps(
                        {
                            "book_id": tmp_book,
                            "source_pdf": str(dummy_pdf),
                            "total_pages": 3,
                            "extracted_page_range": [1, 3],
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                blocks = [
                    {
                        "id": "p002_b001",
                        "page": 2,
                        "type": "PROSE",
                        "bbox": [85.0, 194.0, 433.0, 244.0],
                        "redact_bbox": [85.0, 194.0, 433.0, 244.0],
                        "orig_line_count": 3,
                        "font_size": 10.5,
                        "target_char_budget": 120,
                        "source_text": "\u06ce\u03a1 1. **NVIDIA surpasses $3T market cap** - Strong GPU demand continues.",
                        "translated_text": "1. **NVIDIA ultrapassa US$ 3 trilhões em valor de mercado** - Forte demanda por GPUs.",
                    },
                    {
                        "id": "p002_u012",
                        "page": 2,
                        "type": "PROSE",
                        "bbox": [88.0, 196.0, 429.0, 242.0],
                        "redact_bbox": [88.0, 196.0, 429.0, 242.0],
                        "orig_line_count": 3,
                        "font_size": 10.5,
                        "target_char_budget": 120,
                        "source_text": "### 1. **NVIDIA surpasses $3T market cap** - Strong GPU demand continues.",
                        "translated_text": "# 1. **NVIDIA ultrapassa US$ 3 trilhões em valor de mercado** - Forte demanda por GPUs.",
                    },
                    {
                        "id": "p002_b004",
                        "page": 2,
                        "type": "PROSE",
                        "bbox": [176.0, 210.0, 250.0, 226.0],
                        "redact_bbox": [176.0, 210.0, 250.0, 226.0],
                        "orig_line_count": 1,
                        "font_size": 10.5,
                        "target_char_budget": 20,
                        "source_text": "market cap",
                        "translated_text": "\u200b\u200c",
                    },
                ]
                bpath = bdir / "batch_001.json"
                bpath.write_text(json.dumps({"batch_id": 1, "blocks": blocks}, ensure_ascii=False, indent=2), encoding="utf-8")

                # Também testa scan_compiled_pdf_for_layout_collisions isoladamente com bloco \u200b residual
                ghost_only_blocks = [
                    {
                        "id": "p002_b001",
                        "page": 2,
                        "type": "PROSE",
                        "bbox": [85.0, 194.0, 433.0, 244.0],
                        "source_text": "Main text",
                        "translated_text": "Texto principal válido.",
                    },
                    {
                        "id": "p002_b004",
                        "page": 2,
                        "type": "PROSE",
                        "bbox": [176.0, 210.0, 250.0, 226.0],
                        "source_text": "ghost",
                        "translated_text": "\u200b",
                    },
                ]
                col_rep = scan_compiled_pdf_for_layout_collisions(dummy_pdf, dummy_pdf, ghost_only_blocks)
                self.assertEqual(col_rep["block_bbox_overlaps"], [])

                rep = diagnose_and_heal_project_layout(tmp_book, auto_fix=True)
                self.assertEqual(len(rep.get("zero_width_ghost_fixes", [])), 1)
                self.assertGreaterEqual(len(rep.get("contained_block_fixes", [])), 1)

                saved = json.loads(bpath.read_text(encoding="utf-8"))
                by_id = {b["id"]: b for b in saved["blocks"]}
                self.assertEqual(by_id["p002_b004"]["translated_text"], "[REDACT_ONLY]")
                self.assertEqual(by_id["p002_u012"]["translated_text"], "[REDACT_ONLY]")
                # A caixa de redaction externa deve cobrir ambas as caixas
                r_out = pymupdf.Rect(by_id["p002_b001"]["redact_bbox"])
                r_dup = pymupdf.Rect(by_id["p002_u012"]["redact_bbox"])
                self.assertTrue(r_out.contains(r_dup))
            finally:
                shutil.rmtree(pdir, ignore_errors=True)

    def test_02_interior_math_cluster_inside_multiline_prose_does_not_leave_floating_collision_glyph(self) -> None:
        tmp_book = "_test_interior_math_hole_guard_tmp"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        shutil.rmtree(pdir, ignore_errors=True)
        bdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            src_pdf = Path(td) / "math_hole_src.pdf"
            out_pdf = Path(td) / "math_hole_out.pdf"
            doc = pymupdf.open()
            doc.new_page(width=595, height=842)
            p2 = doc.new_page(width=595, height=842)
            p2.insert_text((60, 90), "Computing the variance metric across all sessions yields", fontname="helv", fontsize=10.5)
            p2.insert_text((60, 103), "standard deviation estimate ", fontname="helv", fontsize=10.5)
            p2.insert_text((210, 103), "\xd6", fontname="Symbol", fontsize=11.0)
            p2.insert_text((222, 103), "(0.05*(1 - 0.05)) cleanly", fontname="helv", fontsize=10.5)
            p2.insert_text((60, 116), "without extra adjustments across independent trials.", fontname="helv", fontsize=10.5)
            doc.save(str(src_pdf))
            doc.close()

            try:
                (pdir / "manifest.json").write_text(
                    json.dumps(
                        {
                            "book_id": tmp_book,
                            "source_pdf": str(src_pdf),
                            "total_pages": 2,
                            "extracted_page_range": [1, 2],
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                blocks = [
                    {
                        "id": "p002_b001",
                        "page": 2,
                        "type": "PROSE",
                        "bbox": [60.0, 80.0, 375.0, 120.0],
                        "redact_bbox": [60.0, 80.0, 375.0, 120.0],
                        "orig_line_count": 3,
                        "font_size": 10.5,
                        "font_category": "sans",
                        "align": "left",
                        "target_char_budget": 180,
                        "source_text": "Computing the variance metric across all sessions yields standard deviation estimate √(0.05*(1 - 0.05)) cleanly without extra adjustments across independent trials.",
                        "translated_text": "O cálculo da variância em todas as sessões resulta em variância σ² = 0,05(1 - 0,05) de forma direta sem ajustes extras nos testes independentes.",
                    }
                ]
                (bdir / "batch_001.json").write_text(
                    json.dumps({"batch_id": 1, "blocks": blocks}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                build_translated_pdf(tmp_book, output_path=out_pdf, write_build_report=False)
                overlaps = scan_compiled_pdf_for_glyph_overlaps(out_pdf)
                self.assertEqual(overlaps, [], f"Glifo matemático interno não deveria colidir com prosa refluída: {overlaps}")

                # Também valida decodificação e detecção de fontes acadêmicas 8-bit (AdvP4C4E74)
                self.assertEqual(decode_math_font_text("ABCDEF+AdvP4C4E74", "ðx \x02 yÞ ¼ 0"), "(x − y) = 0")
                self.assertEqual(detect_font_category("ABCDEF+AdvP4C4E74"), "math")
            finally:
                shutil.rmtree(pdir, ignore_errors=True)

    def test_03_vector_text_overlaps_ignores_wide_rounded_callout_containers_and_untouched_source_logos(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig_pdf = Path(td) / "vec_orig.pdf"
            comp_pdf = Path(td) / "vec_comp.pdf"

            odoc = pymupdf.open()
            odoc.new_page(width=595, height=842)
            op2 = odoc.new_page(width=595, height=842)
            # Case A: caixa larga com bordas arredondadas (18 segmentos) e preenchimento colorido + "Nota" tocando a borda superior por 0.3pt
            sh_o = op2.new_shape()
            pts_o = [
                (72.0, 311.1), (454.5, 311.1), (454.5, 352.3), (72.0, 352.3),
            ] + [(72.0 + i * 20.0, 311.1) for i in range(14)]
            sh_o.draw_polyline(pts_o)
            sh_o.finish(fill=(0.15, 0.25, 0.45), color=None, closePath=True)
            sh_o.commit()
            op2.insert_text((84.0, 319.8), "Note", fontsize=10.0, color=(0.0, 0.0, 0.0))

            # Case B: logo vetorial preenchido + texto "UNIVERSITY PRESS" intocado
            sh_logo_o = op2.new_shape()
            logo_pts = [(173.2 + (i % 10) * 1.5, 85.3 + (i % 2) * 5.0) for i in range(20)]
            sh_logo_o.draw_polyline(logo_pts)
            sh_logo_o.finish(fill=(0.1, 0.1, 0.1), color=None, closePath=True)
            sh_logo_o.commit()
            op2.insert_text((170.0, 90.0), "UNIVERSITY PRESS", fontsize=9.0, color=(0.0, 0.0, 0.0))

            # Case C (original): "NOTE"
            sh_c_o = op2.new_shape()
            c_pts = [(100.0 + i * 0.9, 120.0 + (i % 2) * 8.0) for i in range(20)]
            sh_c_o.draw_polyline(c_pts)
            sh_c_o.finish(fill=(0.0, 0.0, 0.25), color=None, closePath=True)
            sh_c_o.commit()
            op2.insert_text((100.0, 127.0), "NOTE", fontsize=10.0, color=(0.0, 0.0, 0.0))
            odoc.new_page(width=595, height=842)
            odoc.save(str(orig_pdf))
            odoc.close()

            cdoc = pymupdf.open()
            cdoc.new_page(width=595, height=842)
            cp2 = cdoc.new_page(width=595, height=842)
            # Case A traduzido: "Nota" raspando y=310.8 (0.3pt acima de dr.y0=311.1) dentro da caixa larga [72, 311.1, 454.5, 352.3]
            sh_c = cp2.new_shape()
            sh_c.draw_polyline(pts_o)
            sh_c.finish(fill=(0.15, 0.25, 0.45), color=None, closePath=True)
            sh_c.commit()
            cp2.insert_text((84.0, 319.8), "Nota", fontsize=10.0, color=(0.0, 0.0, 0.0))

            # Case B intocado: mesmo logo e mesmo texto "UNIVERSITY PRESS"
            sh_logo_c = cp2.new_shape()
            sh_logo_c.draw_polyline(logo_pts)
            sh_logo_c.finish(fill=(0.1, 0.1, 0.1), color=None, closePath=True)
            sh_logo_c.commit()
            cp2.insert_text((170.0, 90.0), "UNIVERSITY PRESS", fontsize=9.0, color=(0.0, 0.0, 0.0))

            # Case C defeito real: "NOTA" desenhado sobre o contorno pequeno vetorial de "NOTE" que sobreviveu
            sh_c_c = cp2.new_shape()
            sh_c_c.draw_polyline(c_pts)
            sh_c_c.finish(fill=(0.0, 0.0, 0.25), color=None, closePath=True)
            sh_c_c.commit()
            cp2.insert_text((100.0, 127.0), "NOTA", fontsize=10.0, color=(0.0, 0.0, 0.0))
            cdoc.new_page(width=595, height=842)
            cdoc.save(str(comp_pdf))
            cdoc.close()

            hits = scan_compiled_pdf_for_vector_text_overlaps(comp_pdf, source_pdf=orig_pdf)
            self.assertEqual(len(hits), 1, f"Deveria detectar apenas o defeito real Case C: {hits}")
            self.assertEqual(hits[0]["text_snippet"], "NOTA")

    def test_04_packaging_manifests_declare_explicit_onnxruntime_and_pymupdf_125(self) -> None:
        root = Path(__file__).resolve().parent.parent
        pyproject_txt = (root / "pyproject.toml").read_text(encoding="utf-8")
        req_txt = (root / "requirements.txt").read_text(encoding="utf-8")

        self.assertIn("onnxruntime>=", pyproject_txt)
        self.assertIn("onnxruntime>=", req_txt)
        for line in req_txt.splitlines():
            if "onnxruntime>=" in line and "rapidocr" not in line:
                self.assertNotIn("3.13", line)
        self.assertIn("PyMuPDF>=1.25.0", req_txt)
        self.assertNotIn("reportlab", req_txt)


if __name__ == "__main__":
    unittest.main()
