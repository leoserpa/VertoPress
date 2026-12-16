"""
Testes TDD para a Otimização Sem Perda de PDFs (Desduplicação + Font Subsetting) e
Harmonização Terminológica Unificada entre Lotes Vetoriais e Diagramas Raster (`images_manifest.json`).
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw
import pymupdf

import cli
from src.config import WORK_DIR
from src.font_manager import get_font_archive
from src.pdf_postprocess import optimize_existing_pdf_file, splice_pages_into_pdf
from src.terminology_harmonizer import analyze_terminology_consistency


class FinalOptimizationAndHarmonizationTests(unittest.TestCase):
    def test_01_lossless_pdf_stream_dedup_and_font_subsetting_eliminates_multi_page_font_bloat(self) -> None:
        tmp_book = "_test_pdf_font_dedup_tmp"
        pdir = WORK_DIR / tmp_book
        shutil.rmtree(pdir, ignore_errors=True)
        with tempfile.TemporaryDirectory() as td:
            src_pdf = Path(td) / "bloat_src.pdf"
            out_pdf = Path(td) / "bloat_out.pdf"
            patch_pdf = Path(td) / "patch_src.pdf"

            doc = pymupdf.open()
            for p_idx in range(1, 21):
                pg = doc.new_page(width=595, height=842)
                pg.insert_text(
                    (72, 110),
                    f"Page {p_idx} analyzes portfolio liquidity risk across volatile macroeconomic regimes.",
                    fontname="helv",
                    fontsize=11,
                )
            doc.save(str(src_pdf))
            doc.close()

            try:
                with redirect_stdout(io.StringIO()):
                    cli.cmd_extract(
                        argparse.Namespace(
                            pdf_path=str(src_pdf),
                            book_id=tmp_book,
                            pages=None,
                            chapter=None,
                            vision=False,
                            no_vision=True,
                        )
                    )
                for bp in sorted((pdir / "batches").glob("batch_*.json")):
                    bdata = json.loads(bp.read_text(encoding="utf-8"))
                    for blk in bdata["blocks"]:
                        pno = blk["page"]
                        blk["translated_text"] = (
                            f"A página {pno} analisa risco de liquidez e alocação: çãõéêúà — “Citação técnica”."
                        )
                    bp.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                with redirect_stdout(io.StringIO()):
                    cli.cmd_build(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(out_pdf),
                            pages=None,
                            chunk_size=0,
                            bilingual=False,
                            theme=None,
                            strict=True,
                            full=True,
                            optimize_existing=False,
                        )
                    )

                # Com subset_fonts + garbage=4 + deflate_fonts, 20 páginas com fontes Unicode embarcadas ficam < 500 KB (em vez de ~20 MB com garbage=2!)
                self.assertLess(out_pdf.stat().st_size, 600_000)

                # Valida que `splice_pages_into_pdf` também mantém o PDF compacto após emenda cirúrgica
                shutil.copy2(out_pdf, patch_pdf)
                splice_pages_into_pdf(out_pdf, patch_pdf, pages=[2, 5])
                self.assertLess(out_pdf.stat().st_size, 600_000)

                with pymupdf.open(str(out_pdf)) as cdoc:
                    self.assertIn("çãõéêúà", cdoc[0].get_text("text"))
                    self.assertIn("Citação técnica", cdoc[19].get_text("text"))
            finally:
                shutil.rmtree(pdir, ignore_errors=True)

    def test_02_cli_build_optimize_existing_compacts_bloated_pdf_losslessly_with_zero_pixel_diff(self) -> None:
        tmp_book = "_test_opt_existing_cli_tmp"
        pdir = WORK_DIR / tmp_book
        shutil.rmtree(pdir, ignore_errors=True)
        pdir.mkdir(parents=True, exist_ok=True)
        arch = get_font_archive()
        css = "* { font-family: Gelasio; font-size: 11pt; }"

        with tempfile.TemporaryDirectory() as td:
            bloated_pdf = Path(td) / "bloated.pdf"
            d = pymupdf.open()
            for i in range(18):
                pg = d.new_page(width=595, height=842)
                for j in range(4):
                    pg.insert_htmlbox(
                        pymupdf.Rect(60, 70 + j * 110, 520, 160 + j * 110),
                        f"<p>Bloco {i+1}.{j+1}: <b>Sistemas multiagentes</b> e <i>índices financeiros</i> com <code>sharpe_ratio</code>.</p>",
                        css=css,
                        archive=arch,
                    )
            # Simula PDF antigo salvo com garbage=2 sem subset_fonts (> 12 MB)
            d.save(str(bloated_pdf), garbage=2, deflate=True)
            d.close()

            before_size = bloated_pdf.stat().st_size
            self.assertGreater(before_size, 8_000_000)

            with pymupdf.open(str(bloated_pdf)) as d_before:
                pix_before = d_before[8].get_pixmap(dpi=150, alpha=False)
                arr_before = np.frombuffer(pix_before.samples, dtype=np.uint8).copy()

            try:
                (pdir / "manifest.json").write_text(
                    json.dumps({"book_id": tmp_book, "source_pdf": str(bloated_pdf), "total_pages": 18}),
                    encoding="utf-8",
                )
                (pdir / "build_report.json").write_text(
                    json.dumps({"book_id": tmp_book, "output_pdf": str(bloated_pdf), "output_pdf_size": before_size}),
                    encoding="utf-8",
                )

                buf = io.StringIO()
                with redirect_stdout(buf):
                    cli.cmd_build(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(bloated_pdf),
                            pages=None,
                            chunk_size=0,
                            bilingual=False,
                            theme=None,
                            strict=False,
                            full=False,
                            optimize_existing=True,
                        )
                    )
                res = json.loads(buf.getvalue())
                self.assertGreaterEqual(res["saved_pct"], 85.0)
                self.assertLess(bloated_pdf.stat().st_size, 600_000)

                with pymupdf.open(str(bloated_pdf)) as d_after:
                    pix_after = d_after[8].get_pixmap(dpi=150, alpha=False)
                    arr_after = np.frombuffer(pix_after.samples, dtype=np.uint8)
                max_diff = int(np.max(np.abs(arr_before.astype(np.int16) - arr_after.astype(np.int16))))
                self.assertEqual(max_diff, 0, "A otimização sem perda não pode alterar nenhum pixel renderizado!")
            finally:
                shutil.rmtree(pdir, ignore_errors=True)

    def test_03_unified_terminology_harmonizer_aligns_images_manifest_with_vector_blocks_and_preserves_spans(self) -> None:
        tmp_book = "_test_unified_img_harmonizer_tmp"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        idir = pdir / "images"
        shutil.rmtree(pdir, ignore_errors=True)
        bdir.mkdir(parents=True, exist_ok=True)
        idir.mkdir(parents=True, exist_ok=True)
        try:
            blocks = [
                {
                    "id": f"p00{i}_b001",
                    "page": i,
                    "type": "DIAGRAM_LABEL",
                    "bbox": [80, 120, 220, 140],
                    "target_char_budget": 24,
                    "source_text": "Portfolio Risk",
                    "translated_text": "Risco da carteira",
                }
                for i in range(1, 5)
            ]
            (bdir / "batch_001.json").write_text(
                json.dumps({"batch_id": 1, "blocks": blocks}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (idir / "images_manifest.json").write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "xref": 42,
                                "pages": [5],
                                "has_translatable_text": True,
                                "original_file": "orig_xref_42.png",
                                "translated_file": "translated_xref_42.png",
                                "proof_file": "proof_xref_42.png",
                                "regions": [
                                    {
                                        "region_id": "r01",
                                        "bbox": [20, 20, 180, 48],
                                        "source_text": "Portfolio Risk",
                                        "translated_text": "risco de portfólio",
                                    },
                                    {
                                        "region_id": "r02",
                                        "bbox": [20, 60, 200, 88],
                                        "source_text": "Portfolio Risk",
                                        "translated_text": '<span style="color:#0a509c">Risco de portfólio</span>',
                                    },
                                    {
                                        "region_id": "r03",
                                        "bbox": [20, 100, 95, 124],
                                        "source_text": "Portfolio Risk",
                                        "translated_text": "Risco cart.",
                                    },
                                ],
                            }
                        ]
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            rep = analyze_terminology_consistency(tmp_book, auto_harmonize=True)
            self.assertEqual(rep["harmonized_image_regions_count"], 1)

            im_after = json.loads((idir / "images_manifest.json").read_text(encoding="utf-8"))
            regs = {r["region_id"]: r["translated_text"] for r in im_after["images"][0]["regions"]}
            # r01 harmonizada preservando inicial minúscula ("risco da carteira")
            self.assertEqual(regs["r01"], "risco da carteira")
            # r02 com <span> colorido preservada intacta
            self.assertEqual(regs["r02"], '<span style="color:#0a509c">Risco de portfólio</span>')
            # r03 abreviada propositalmente preservada intacta
            self.assertEqual(regs["r03"], "Risco cart.")
        finally:
            shutil.rmtree(pdir, ignore_errors=True)

    def test_04_cmd_build_harmonizes_image_terms_before_rendering_pngs(self) -> None:
        tmp_book = "_test_build_harmonize_before_render_tmp"
        pdir = WORK_DIR / tmp_book
        shutil.rmtree(pdir, ignore_errors=True)
        with tempfile.TemporaryDirectory() as td:
            src_pdf = Path(td) / "img_harm_src.pdf"
            out_pdf = Path(td) / "img_harm_out.pdf"
            raw_png = Path(td) / "fig.png"

            img = Image.new("RGB", (340, 120), (245, 247, 250))
            drw = ImageDraw.Draw(img)
            drw.rectangle([20, 25, 310, 90], outline=(60, 80, 120), width=2)
            drw.text((40, 48), "Risk Manager", fill=(20, 20, 20))
            img.save(str(raw_png))

            doc = pymupdf.open()
            p1 = doc.new_page(width=595, height=842)
            p1.draw_rect(pymupdf.Rect(70, 90, 210, 125), color=(0.2, 0.3, 0.5), width=1.0)
            p1.insert_text((85, 112), "Risk Manager", fontname="helv", fontsize=10)
            p1.draw_rect(pymupdf.Rect(240, 90, 380, 125), color=(0.2, 0.3, 0.5), width=1.0)
            p1.insert_text((255, 112), "Risk Manager", fontname="helv", fontsize=10)
            p1.insert_image(pymupdf.Rect(70, 180, 325, 270), filename=str(raw_png))
            doc.save(str(src_pdf))
            doc.close()

            try:
                with redirect_stdout(io.StringIO()):
                    cli.cmd_extract(
                        argparse.Namespace(
                            pdf_path=str(src_pdf),
                            book_id=tmp_book,
                            pages=None,
                            chapter=None,
                            vision=False,
                            no_vision=True,
                        )
                    )
                bpath = pdir / "batches" / "batch_001.json"
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                for blk in bdata["blocks"]:
                    blk["translated_text"] = "Gestor de risco"
                bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                im_path = pdir / "images" / "images_manifest.json"
                im_data = json.loads(im_path.read_text(encoding="utf-8"))
                self.assertGreaterEqual(len(im_data.get("images", [])), 1)
                im_data["images"][0]["has_translatable_text"] = True
                im_data["images"][0]["regions"] = [
                    {
                        "region_id": "r01",
                        "bbox": [34, 40, 220, 74],
                        "source_text": "Risk Manager",
                        "translated_text": "Gerente de risco",
                    }
                ]
                im_path.write_text(json.dumps(im_data, indent=2, ensure_ascii=False), encoding="utf-8")

                with redirect_stdout(io.StringIO()):
                    cli.cmd_build(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(out_pdf),
                            pages=None,
                            chunk_size=0,
                            bilingual=False,
                            theme=None,
                            strict=True,
                            full=True,
                            optimize_existing=False,
                        )
                    )

                im_after = json.loads(im_path.read_text(encoding="utf-8"))
                self.assertEqual(im_after["images"][0]["regions"][0]["translated_text"], "Gestor de risco")
                trans_png = pdir / "images" / im_after["images"][0]["translated_file"]
                self.assertTrue(trans_png.is_file())
            finally:
                shutil.rmtree(pdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
