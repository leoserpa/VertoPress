"""Testes TDD para o pipeline fechado em modo compilador (Zero-Leak Extract, Self-Healing Diagrams, Compiler Build e Certify)."""
import argparse
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw

import cli
from src.config import WORK_DIR
from src.image_editor import _fit_and_draw_region_text, _render_single_image_entry
from src.pdf_extractor import (
    _compute_extraction_health,
    _extract_single_page_blocks,
    scan_source_pdf_for_unextracted_prose,
)


class ClosedLoopPipelineTests(unittest.TestCase):
    def test_01_zero_leak_extraction_auditor_flags_missed_prose_and_ignores_locked_code(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text(
            (72, 110),
            "Modern financial agents combine deterministic tools with structured reasoning traces.",
            fontname="helv",
            fontsize=10.5,
            color=(0.12, 0.12, 0.14),
        )
        # Caixa cinza de código Python executável (deve permanecer travada sem falso positivo)
        page.draw_rect(pymupdf.Rect(64, 145, 530, 235), fill=(0.95, 0.95, 0.95), color=None)
        page.insert_text((76, 168), "def compute_sharpe(returns, periods=252):", fontname="cour", fontsize=9.0, color=(0.2, 0.2, 0.24))
        page.insert_text((76, 184), '    logger.info("Running Sharpe ratio check for selected tickers")', fontname="cour", fontsize=9.0, color=(0.2, 0.2, 0.24))
        page.insert_text((76, 200), "    return (returns.mean() / returns.std()) * (periods ** 0.5)", fontname="cour", fontsize=9.0, color=(0.2, 0.2, 0.24))

        page.insert_text(
            (72, 285),
            "This critical risk warning explains why position limits prevent catastrophic drawdowns.",
            fontname="helv",
            fontsize=10.5,
            color=(0.12, 0.12, 0.14),
        )
        try:
            stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
            full_blocks = _extract_single_page_blocks(page, 1, {}, stats)
            self.assertGreaterEqual(len(full_blocks), 2)

            clean_scan = scan_source_pdf_for_unextracted_prose(doc, full_blocks, 1, 1)
            self.assertEqual(clean_scan["unextracted_prose_leaks_count"], 0, f"Falso positivo inesperado: {clean_scan}")

            # Simula ponto cego de extração removendo o 2º parágrafo
            partial_blocks = [b for b in full_blocks if "catastrophic drawdowns" not in b.get("source_text", "")]
            health = _compute_extraction_health(doc, partial_blocks, stats, 1, 1)
            self.assertEqual(health["unextracted_prose_leaks_count"], 1)
            self.assertIn(1, health["unextracted_prose_pages"])
            self.assertIn("catastrophic drawdowns", health["unextracted_prose_leaks"][0]["text"])
            self.assertEqual(health["status"], "WARNING")
        finally:
            doc.close()

    def test_02_cmd_extract_runs_preflight_doctor_and_image_glossary_automatically(self) -> None:
        tmp_book = "_test_closed_loop_extract_tmp"
        pdir = WORK_DIR / tmp_book
        shutil.rmtree(pdir, ignore_errors=True)
        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "sample_extract.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.insert_text(
                (72, 120),
                "Portfolio rebalancing requires explicit transaction cost constraints before execution.",
                fontname="helv",
                fontsize=11,
            )
            doc.save(str(pdf_path))
            doc.close()

            try:
                buf = io.StringIO()
                args = argparse.Namespace(
                    pdf_path=str(pdf_path),
                    book_id=tmp_book,
                    pages=None,
                    chapter=None,
                    vision=False,
                    no_vision=True,
                )
                with redirect_stdout(buf):
                    cli.cmd_extract(args)
                summary = json.loads(buf.getvalue())
                self.assertEqual(summary["book_id"], tmp_book)
                self.assertIn("extraction_health", summary)
                self.assertEqual(summary["unextracted_prose_leaks_count"], 0)
                self.assertIn("preflight_healed_count", summary)
                self.assertIn("glossary_enriched_images", summary)
            finally:
                shutil.rmtree(pdir, ignore_errors=True)

    def test_03_closed_loop_diagram_renderer_self_heals_region_and_obstacle_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            images_dir = Path(td)
            img = np.full((270, 380, 3), 255, dtype=np.uint8)
            cv2.putText(img, "OVERVIEW", (120, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
            cv2.putText(img, "Cash buffer", (95, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)
            cv2.putText(img, "Step A", (80, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)
            cv2.putText(img, "Step B", (205, 216), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)
            # Barra estrutural escura imediatamente abaixo de r02 (y=131..146), fora de r02["bbox"]=[80,90,220,130]
            cv2.rectangle(img, (75, 131), (245, 146), (30, 60, 140), -1)
            Image.fromarray(img).save(str(images_dir / "orig_xref_99.png"))

            regions = [
                {
                    "region_id": "r01",
                    "bbox": [95, 16, 285, 42],
                    "line_count": 1,
                    "rotation": 0,
                    "align": "center",
                    "bold": True,
                    "bg_color": "#ffffff",
                    "fg_color": "#141414",
                    "bg_std": 1.0,
                    "source_text": "OVERVIEW",
                    "translated_text": "VISÃO GERAL",
                },
                {
                    "region_id": "r02",
                    "bbox": [80, 90, 220, 130],
                    "line_count": 2,
                    "rotation": 0,
                    "align": "center",
                    "bold": False,
                    "bg_color": "#ffffff",
                    "fg_color": "#141414",
                    "bg_std": 1.0,
                    "source_text": "Cash buffer\nminimum rule",
                    "translated_text": "Reserva mínima obrigatória de liquidez operacional imediata para cobertura diária",
                },
                # Dois nós em diagonal de fluxograma (sobreposição vertical de 1px <= 2px e gap horizontal de 5px):
                # no passe bruto ambos expandem horizontal e verticalmente colidindo no canto (`region_overlap`)!
                {
                    "region_id": "r03",
                    "bbox": [50, 155, 175, 195],
                    "line_count": 2,
                    "rotation": 0,
                    "align": "center",
                    "bold": False,
                    "bg_color": "#ffffff",
                    "fg_color": "#141414",
                    "bg_std": 1.0,
                    "source_text": "Step A\ninput check",
                    "translated_text": "Validação completa dos limites operacionais de exposição setorial da carteira",
                },
                {
                    "region_id": "r04",
                    "bbox": [180, 194, 305, 234],
                    "line_count": 2,
                    "rotation": 0,
                    "align": "center",
                    "bold": False,
                    "bg_color": "#ffffff",
                    "fg_color": "#141414",
                    "bg_std": 1.0,
                    "source_text": "Step B\norder router",
                    "translated_text": "Roteamento inteligente das ordens de rebalanceamento com controle de impacto",
                },
            ]
            img_entry = {
                "xref": 99,
                "pages": [1],
                "has_translatable_text": True,
                "original_file": "orig_xref_99.png",
                "translated_file": "translated_xref_99.png",
                "proof_file": "proof_xref_99.png",
                "regions": regions,
            }

            # Confirma que no passe único sem autocura ocorre colisão real entre nós diagonais ou com o obstáculo
            probe_pil = Image.fromarray(img.copy())
            probe_draw = ImageDraw.Draw(probe_pil)
            d2_raw = _fit_and_draw_region_text(probe_pil, probe_draw, regions[1], all_regions=regions, erased_img_np=img)
            d3_raw = _fit_and_draw_region_text(probe_pil, probe_draw, regions[2], all_regions=regions, erased_img_np=img)
            d4_raw = _fit_and_draw_region_text(probe_pil, probe_draw, regions[3], all_regions=regions, erased_img_np=img)
            assert d2_raw is not None and d3_raw is not None and d4_raw is not None
            raw_iw = min(d3_raw[2], d4_raw[2]) - max(d3_raw[0], d4_raw[0])
            raw_ih = min(d3_raw[3], d4_raw[3]) - max(d3_raw[1], d4_raw[1])
            has_raw_collision = (d2_raw[3] > 131) or (raw_iw >= 3 and raw_ih >= 3)
            self.assertTrue(has_raw_collision, f"Cenário bruto deveria colidir: d2={d2_raw}, d3={d3_raw}, d4={d4_raw}")

            proof_path, alerts = _render_single_image_entry(img_entry, images_dir)
            self.assertIsNotNone(proof_path)
            overlap_or_obs = [a for a in alerts if a.get("type") in ("region_overlap", "obstacle_collision")]
            self.assertEqual(overlap_or_obs, [], f"Loop fechado deveria eliminar colisões da imagem: {overlap_or_obs}")
            self.assertTrue((images_dir / "translated_xref_99.png").is_file())

    def test_04_compiler_mode_cmd_build_heals_prebuild_and_runs_scoped_post_build_qa(self) -> None:
        tmp_book = "_test_compiler_build_tmp"
        pdir = WORK_DIR / tmp_book
        shutil.rmtree(pdir, ignore_errors=True)
        with tempfile.TemporaryDirectory() as td:
            src_pdf = Path(td) / "compiler_src.pdf"
            out_pdf = Path(td) / "compiler_out.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.insert_text(
                (72, 110),
                "Quantitative risk controls ensure portfolio stability across volatile macroeconomic regimes.",
                fontname="helv",
                fontsize=10.5,
            )
            doc.save(str(src_pdf))
            doc.close()

            try:
                extract_buf = io.StringIO()
                with redirect_stdout(extract_buf):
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
                # Injeta negrito fantasma (ausente no source_text) para provar que cmd_build executa doctor --apply
                bdata["blocks"][0]["translated_text"] = (
                    "<b>Controles quantitativos de risco garantem estabilidade da carteira em regimes voláteis.</b>"
                )
                bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                build_buf = io.StringIO()
                with redirect_stdout(build_buf):
                    cli.cmd_build(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(out_pdf),
                            pages=None,
                            chunk_size=0,
                            bilingual=False,
                            theme=None,
                            strict=True,
                        )
                    )
                build_res = json.loads(build_buf.getvalue())
                self.assertIn("post_build_qa", build_res)
                self.assertEqual(build_res["post_build_qa"]["status"], "PASSED")

                healed_bdata = json.loads(bpath.read_text(encoding="utf-8"))
                self.assertNotIn("<b>", healed_bdata["blocks"][0]["translated_text"])

                # Também valida que `build --pages 1` executa post_build_qa escopado à página 1
                inc_buf = io.StringIO()
                with redirect_stdout(inc_buf):
                    cli.cmd_build(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(out_pdf),
                            pages="1",
                            chunk_size=0,
                            bilingual=False,
                            theme=None,
                            strict=True,
                        )
                    )
                inc_res = json.loads(inc_buf.getvalue())
                self.assertIn("post_build_qa", inc_res)
                self.assertEqual(inc_res["post_build_qa"]["scoped_pages"], [1])
                self.assertEqual(inc_res["post_build_qa"]["status"], "PASSED")
            finally:
                shutil.rmtree(pdir, ignore_errors=True)

    def test_05_certify_project_blocks_defective_book_and_certifies_clean_book(self) -> None:
        from src.certifier import certify_project

        tmp_book = "_test_certifier_pipeline_tmp"
        pdir = WORK_DIR / tmp_book
        shutil.rmtree(pdir, ignore_errors=True)
        with tempfile.TemporaryDirectory() as td:
            src_pdf = Path(td) / "certify_src.pdf"
            out_pdf = Path(td) / "certify_out.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.insert_text(
                (72, 120),
                "The supervisor agent evaluates liquidity ratios across every technology peer.",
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
                bpath = pdir / "batches" / "batch_001.json"
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                # Fase A: deixa eco em inglês sem traduzir -> certify DEVE reprovar e gerar repair_queue
                bdata["blocks"][0]["translated_text"] = (
                    "The supervisor agent evaluates liquidity ratios across every technology peer."
                )
                bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                failed_rep = certify_project(tmp_book, output_path=out_pdf, scan_rendered_images=False, generate_proofs=False)
                self.assertEqual(failed_rep["status"], "FAILED")
                self.assertIn("batch_verification_failed", failed_rep["blocking_gates"])
                self.assertEqual(len(failed_rep["repair_queue"]["failed_batches"]), 1)
                self.assertTrue((pdir / "certification_report.json").is_file())

                # Fase B: traduz em PT-BR idiomático -> certify DEVE aprovar com selo CERTIFIED
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                bdata["blocks"][0]["translated_text"] = (
                    "O agente supervisor avalia índices de liquidez em todos os pares de tecnologia."
                )
                bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                cert_rep = certify_project(tmp_book, output_path=out_pdf, scan_rendered_images=False, generate_proofs=False)
                self.assertEqual(cert_rep["status"], "CERTIFIED", f"Certificação deveria aprovar livro limpo: {cert_rep}")
                self.assertEqual(cert_rep["blocking_gates"], [])
                self.assertEqual(cert_rep["repair_queue"]["failed_batches"], [])
                self.assertTrue(out_pdf.is_file())

                # Fase C: valida `cmd_certify` via CLI (código 0 em livro aprovado e código 1 em reprovado sem --report-only)
                cli_ok_buf = io.StringIO()
                with redirect_stdout(cli_ok_buf):
                    cli.cmd_certify(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(out_pdf),
                            no_ocr_scan=True,
                            allow_residual=False,
                            no_build=True,
                            no_proof=True,
                            report_only=False,
                        )
                    )
                self.assertEqual(json.loads(cli_ok_buf.getvalue())["status"], "CERTIFIED")

                # Reintroduz tradução vazia -> deve disparar SystemExit(1) quando report_only=False, mas retornar normalmente com report_only=True
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                bdata["blocks"][0]["translated_text"] = ""
                bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                with redirect_stdout(io.StringIO()):
                    cli.cmd_certify(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(out_pdf),
                            no_ocr_scan=True,
                            allow_residual=False,
                            no_build=True,
                            no_proof=True,
                            report_only=True,
                        )
                    )

                with self.assertRaises(SystemExit) as ctx:
                    with redirect_stdout(io.StringIO()):
                        cli.cmd_certify(
                            argparse.Namespace(
                                book_id=tmp_book,
                                output=str(out_pdf),
                                no_ocr_scan=True,
                                allow_residual=False,
                                no_build=True,
                                no_proof=True,
                                report_only=False,
                            )
                        )
                self.assertEqual(ctx.exception.code, 1)

                # Fase D: `--no-build` apontando para PDF inexistente deve levantar FileNotFoundError explícito (sem rebuild silencioso)
                with self.assertRaises(FileNotFoundError):
                    certify_project(
                        tmp_book,
                        output_path=Path(td) / "missing_compiled.pdf",
                        auto_build=False,
                        scan_rendered_images=False,
                        generate_proofs=False,
                    )
            finally:
                shutil.rmtree(pdir, ignore_errors=True)

    def test_06_sliced_partial_chapter_pdf_residual_scan_maps_source_page_numbers(self) -> None:
        from src.verifier_pdf_scans import scan_compiled_pdf_for_residual_english

        with tempfile.TemporaryDirectory() as td:
            sliced_pdf = Path(td) / "sliced_p50_51.pdf"
            doc = pymupdf.open()
            p50 = doc.new_page(width=595, height=842)
            p50.insert_text((72, 120), "Esta primeira página do capítulo parcial está cem por cento em português.", fontname="helv", fontsize=11)
            p51 = doc.new_page(width=595, height=842)
            # Caixa escura mista (PT-BR + EN) na página 2 do PDF fatiado (página 51 do livro original!)
            p51.draw_rect(pymupdf.Rect(60, 100, 535, 210), fill=(0.14, 0.15, 0.18), color=None)
            p51.insert_text((72, 130), "Resumo executivo da recomendação para a carteira institucional:", fontname="cour", fontsize=9, color=(0.95, 0.95, 0.95))
            p51.insert_text(
                (72, 152),
                "The portfolio shows strong profitability across the technology sector with low debt.",
                fontname="cour",
                fontsize=9,
                color=(0.95, 0.95, 0.95),
            )
            doc.save(str(sliced_pdf))
            doc.close()

            res_all = scan_compiled_pdf_for_residual_english(sliced_pdf, start_page=50, end_page=51)
            self.assertIn(51, res_all["mixed_box_pages"])

            res_scoped = scan_compiled_pdf_for_residual_english(sliced_pdf, start_page=50, end_page=51, pages=[51])
            self.assertEqual(res_scoped["mixed_box_pages"], [51])


if __name__ == "__main__":
    unittest.main()
