"""Testes TDD para os 4 multiplicadores de qualidade editorial de gráfica (Tabelas/Micro-Fonte, Bordas/Grades, Pixel-Diff Matemático e Live Book TM)."""
import argparse
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import pymupdf

import cli
from src.config import WORK_DIR
from src.font_manager import get_font_archive
from src.math_protector import (
    scan_compiled_pdf_for_lost_math_symbols,
    scan_compiled_pdf_for_math_zone_pixel_damage,
)
from src.pdf_extractor import extract_pdf_project
from src.pdf_typesetter import equalize_sibling_box_scales
from src.tm_store import propagate_book_tm_hints
from src.verifier import verify_single_batch
from src.verifier_pdf_scans import scan_compiled_pdf_for_stroke_and_box_crossings


class PrintHouseMultipliersTests(unittest.TestCase):
    def test_01_table_scale_equalizer_harmonizes_multiline_top_aligned_cells_with_outlier_guard(self) -> None:
        archive = get_font_archive()
        page_rect = pymupdf.Rect(0, 0, 595, 842)
        blocks = [
            {
                "id": "t_r1c1",
                "page": 1,
                "type": "TABLE_CELL",
                "bbox": [60.0, 100.0, 145.0, 114.0],
                "orig_line_count": 1,
                "font_size": 9.5,
                "font_category": "sans",
                "bold": False,
                "align": "left",
                "source_text": "Sharpe Ratio",
                "translated_text": "Índice Sharpe",
            },
            {
                "id": "t_r1c2",
                "page": 1,
                "type": "PROSE",
                "table_col_bounds": [155.0, 258.0],
                "bbox": [160.0, 100.0, 255.0, 131.0],
                "orig_line_count": 3,
                "font_size": 9.5,
                "font_category": "sans",
                "bold": False,
                "align": "left",
                "source_text": "Risk-adjusted return divided by volatility across periods.",
                "translated_text": "Retorno anualizado ajustado ao risco dividido pela volatilidade histórica total da carteira institucional em múltiplos regimes.",
            },
            {
                "id": "t_r2c1",
                "page": 1,
                "type": "TABLE_CELL",
                "bbox": [60.0, 148.0, 145.0, 162.0],
                "orig_line_count": 1,
                "font_size": 9.5,
                "font_category": "sans",
                "bold": False,
                "align": "left",
                "source_text": "Max Drawdown",
                "translated_text": "Drawdown Máx.",
            },
            {
                "id": "t_r2c2",
                "page": 1,
                "type": "TABLE_CELL",
                "bbox": [160.0, 148.0, 290.0, 176.0],
                "orig_line_count": 2,
                "font_size": 9.5,
                "font_category": "sans",
                "bold": False,
                "align": "left",
                "source_text": "Peak-to-trough decline of equity curve.",
                "translated_text": "Queda máxima acumulada do pico ao vale na curva de patrimônio.",
            },
        ]
        all_bboxes = [b["bbox"] for b in blocks]
        eq_groups = equalize_sibling_box_scales(blocks, all_bboxes, page_rect, archive)
        self.assertGreaterEqual(eq_groups, 1)
        sizes = {b["font_size"] for b in blocks}
        self.assertEqual(len(sizes), 1, f"Todas as células de corpo da tabela deveriam ter fonte uniforme: {sizes}")
        common_sz = next(iter(sizes))
        self.assertLess(common_sz, 9.5)
        self.assertGreaterEqual(common_sz, round(9.5 * 0.78, 2))

        # Guarda contra outlier extremo: 1 célula patológica não deve arrastar toda a tabela abaixo de 78%
        blocks_outlier = [dict(b, font_size=9.5) for b in blocks]
        blocks_outlier[3]["translated_text"] = " ".join(["Texto excessivamente verboso na célula"] * 8)
        equalize_sibling_box_scales(blocks_outlier, [b["bbox"] for b in blocks_outlier], page_rect, archive)
        self.assertGreaterEqual(blocks_outlier[0]["font_size"], round(9.5 * 0.78, 2))

    def test_02_verify_single_batch_auto_tightens_and_enqueues_style_over_compressed_mqm(self) -> None:
        tmp_book = "_test_ant_font_mqm_tmp"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        bdir.mkdir(parents=True, exist_ok=True)
        try:
            bpath = bdir / "batch_001.json"
            bpath.write_text(
                json.dumps(
                    {
                        "batch_id": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "DIAGRAM_LABEL",
                                "bbox": [100.0, 100.0, 148.0, 113.0],
                                "font_size": 9.5,
                                "font_category": "sans",
                                "align": "center",
                                "orig_line_count": 1,
                                "source_char_count": 6,
                                "target_char_budget": 10,
                                "protected_tokens": {},
                                "source_text": "Router",
                                "translated_text": "Roteador com a finalidade de distribuir chamadas complexas entre múltiplos agentes",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rep = verify_single_batch(tmp_book, "batch_001.json", auto_fix=True, strict=True)
            saved = json.loads(bpath.read_text(encoding="utf-8"))
            # Confirmamos que auto_tighten trocou "com a finalidade de" -> "para"
            self.assertNotIn("com a finalidade de", saved["blocks"][0]["translated_text"])
            # E como ainda ficou comprimido demais (< 78%) na caixa estreita, entrou na fila MQM com meta de caracteres
            mqm_cats = [m["mqm_category"] for m in rep["mqm_refine_queue"]]
            self.assertIn("Style/OverCompressed", mqm_cats)
            over_item = next(m for m in rep["mqm_refine_queue"] if m["mqm_category"] == "Style/OverCompressed")
            self.assertIn("chars", over_item["detail"])
        finally:
            shutil.rmtree(pdir, ignore_errors=True)

    def test_03_stroke_and_box_crossing_scanner_catches_table_and_box_overflows_without_underline_false_positives(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig_pdf = Path(td) / "orig_boxes.pdf"
            clean_pdf = Path(td) / "clean_boxes.pdf"
            bad_pdf = Path(td) / "bad_boxes.pdf"

            # 1) Original em inglês (inclui banner decorativo intencional cruzando levemente a borda em y=410)
            odoc = pymupdf.open()
            op = odoc.new_page(width=595, height=842)
            op.draw_rect(pymupdf.Rect(70, 90, 210, 130), color=(0.2, 0.3, 0.5), width=1.0)
            op.insert_text((84, 114), "Supervisor Agent", fontname="helv", fontsize=10)
            op.draw_rect(pymupdf.Rect(70, 400, 142, 430), color=(0.4, 0.4, 0.4), width=1.0)
            op.insert_text((84, 418), "Section Lab 1", fontname="helv", fontsize=10)
            odoc.save(str(orig_pdf))
            odoc.close()

            # 2) Traduzido limpo (com caixa, grade de tabela, sublinhado `<u>`, tachado `<s>` e banner pré-existente traduzido!)
            cdoc = pymupdf.open()
            cp = cdoc.new_page(width=595, height=842)
            cp.draw_rect(pymupdf.Rect(70, 90, 210, 130), color=(0.2, 0.3, 0.5), width=1.0)
            cp.insert_text((84, 114), "Agente Supervisor", fontname="helv", fontsize=10)
            cp.draw_rect(pymupdf.Rect(70, 400, 142, 430), color=(0.4, 0.4, 0.4), width=1.0)
            cp.insert_text((84, 418), "Seção Lab 1", fontname="helv", fontsize=10)
            # Sublinhado legítimo sob palavra
            cp.insert_text((72, 170), "Conceito importante", fontname="helv", fontsize=11)
            cp.draw_line(pymupdf.Point(72, 172), pymupdf.Point(175, 172), color=(0, 0, 0), width=0.8)
            # Tachado inline curto sobre uma palavra isolada (largura == largura da palavra)
            cp.insert_text((72, 200), " legado ", fontname="helv", fontsize=11)
            cp.draw_line(pymupdf.Point(72, 196.5), pymupdf.Point(110, 196.5), color=(0, 0, 0), width=0.8)
            # Tabela limpa 2 colunas
            cp.draw_line(pymupdf.Point(70, 250), pymupdf.Point(460, 250), color=(0.3, 0.3, 0.3), width=0.8)
            cp.draw_line(pymupdf.Point(240, 230), pymupdf.Point(240, 300), color=(0.3, 0.3, 0.3), width=0.8)
            cp.insert_text((80, 244), "Métrica", fontname="helv", fontsize=10)
            cp.insert_text((252, 244), "Resultado", fontname="helv", fontsize=10)
            cdoc.save(str(clean_pdf))
            cdoc.close()

            clean_hits = scan_compiled_pdf_for_stroke_and_box_crossings(clean_pdf, source_pdf=orig_pdf)
            self.assertEqual(clean_hits, [], f"Zero falsos positivos esperados no PDF limpo: {clean_hits}")

            # 3) Traduzido com 3 defeitos reais: escape de borda de caixa, corte de linha vertical e corte de linha horizontal
            bdoc = pymupdf.open()
            bp = bdoc.new_page(width=595, height=842)
            # Defeito A: texto começa dentro da caixa [70..170] e vaza para fora da borda direita x=170
            bp.draw_rect(pymupdf.Rect(70, 90, 170, 130), color=(0.2, 0.3, 0.5), width=1.0)
            bp.insert_text((80, 114), "Agente Supervisor Institucional", fontname="helv", fontsize=10)
            # Defeito B: palavra atravessando linha vertical de tabela em x=240
            bp.draw_line(pymupdf.Point(240, 220), pymupdf.Point(240, 310), color=(0.2, 0.2, 0.2), width=0.9)
            bp.insert_text((212, 260), "Rebalanceamento", fontname="helv", fontsize=10)
            # Defeito C: linha divisória horizontal de tabela (largura 390pt) cortando o meio da palavra em y=356
            bp.draw_line(pymupdf.Point(70, 356), pymupdf.Point(460, 356), color=(0.2, 0.2, 0.2), width=0.9)
            bp.insert_text((90, 360), "Volatilidade Anualizada", fontname="helv", fontsize=11)
            bdoc.save(str(bad_pdf))
            bdoc.close()

            bad_hits = scan_compiled_pdf_for_stroke_and_box_crossings(bad_pdf, source_pdf=orig_pdf)
            kinds = {h["kind"] for h in bad_hits}
            self.assertIn("box_border_escape", kinds, f"Deveria detectar texto saindo da caixa: {bad_hits}")
            self.assertIn("vertical_rule_crossing", kinds, f"Deveria detectar corte de coluna vertical: {bad_hits}")
            self.assertIn("horizontal_rule_crossing", kinds, f"Deveria detectar corte de linha horizontal de tabela: {bad_hits}")

    def test_04_math_zone_pixel_guardian_detects_bitten_algebraic_exponent_and_ignores_sepia_theme(self) -> None:
        tmp_book = "_test_math_pixel_guard_tmp"
        pdir = WORK_DIR / tmp_book
        shutil.rmtree(pdir, ignore_errors=True)
        with tempfile.TemporaryDirectory() as td:
            orig_pdf = Path(td) / "math_orig.pdf"
            sepia_pdf = Path(td) / "math_sepia.pdf"
            bitten_pdf = Path(td) / "math_bitten.pdf"

            def _draw_page(target: Path, bg_rgb=(1.0, 1.0, 1.0), bite_exponent: bool = False) -> None:
                d = pymupdf.open()
                p = d.new_page(width=595, height=842)
                if bg_rgb != (1.0, 1.0, 1.0):
                    p.draw_rect(p.rect, fill=bg_rgb, color=None)
                p.insert_text((72, 100), "The attention score scales the dot product by key dimension:", fontname="helv", fontsize=10.5)
                # Equação puramente algébrica/latina sem ∑ ou ∫ (x_i = Q K^T / sqrt(d_k))
                p.insert_text((180, 152), "Score(Q, K) = ", fontname="tiit", fontsize=12)
                p.insert_text((268, 143), "Q K", fontname="tiit", fontsize=11)
                p.insert_text((290, 138), "T", fontname="tiit", fontsize=8)
                p.draw_line(pymupdf.Point(265, 148), pymupdf.Point(304, 148), color=(0, 0, 0), width=0.9)
                p.insert_text((276, 160), "d_k", fontname="tiit", fontsize=10)
                if bite_exponent:
                    # Simula redaction vizinha que mordeu o expoente 'T' e a ponta direita da barra de fração
                    p.draw_rect(pymupdf.Rect(288, 131, 306, 150), fill=(1.0, 1.0, 1.0), color=None)
                d.save(str(target))
                d.close()

            _draw_page(orig_pdf)
            _draw_page(sepia_pdf, bg_rgb=(0.97, 0.94, 0.89), bite_exponent=False)
            _draw_page(bitten_pdf, bite_exponent=True)

            try:
                manifest = extract_pdf_project(orig_pdf, book_id=tmp_book, use_vision=False)
                zones = manifest.get("locked_math_zones", [])
                self.assertGreaterEqual(len(zones), 1, f"Extrator deveria registrar locked_math_zones no manifest: {manifest}")

                # Símbolos ∑/∫ não existem nessa equação algébrica -> scanner antigo retorna []
                self.assertEqual(scan_compiled_pdf_for_lost_math_symbols(orig_pdf, bitten_pdf), [])

                # Tema sépia sem dano na equação -> 0 falsos positivos
                sepia_dmg = scan_compiled_pdf_for_math_zone_pixel_damage(orig_pdf, sepia_pdf, locked_math_zones=zones)
                self.assertEqual(sepia_dmg, [], f"Tema sépia não pode gerar falso positivo em equação intacta: {sepia_dmg}")

                # Expoente 'T' e barra de fração mordidos -> detectado imediatamente pelo guardião pixel-a-pixel!
                bitten_dmg = scan_compiled_pdf_for_math_zone_pixel_damage(orig_pdf, bitten_pdf, locked_math_zones=zones)
                self.assertGreaterEqual(len(bitten_dmg), 1, "Deveria detectar dano visual no expoente/fração da equação travada")
                self.assertEqual(bitten_dmg[0]["page"], 1)
            finally:
                shutil.rmtree(pdir, ignore_errors=True)

    def test_05_live_intra_book_tm_records_on_check_batch_and_propagates_to_pending_batches_and_images(self) -> None:
        tmp_book = "_test_live_book_tm_tmp"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        idir = pdir / "images"
        bdir.mkdir(parents=True, exist_ok=True)
        idir.mkdir(parents=True, exist_ok=True)
        try:
            (pdir / "manifest.json").write_text(
                json.dumps({"book_id": tmp_book, "source_pdf": "", "total_pages": 4, "extracted_page_range": [1, 4]}),
                encoding="utf-8",
            )
            (bdir / "batch_001.json").write_text(
                json.dumps(
                    {
                        "batch_id": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "TABLE_CELL",
                                "bbox": [60, 100, 180, 116],
                                "orig_line_count": 1,
                                "target_char_budget": 30,
                                "protected_tokens": {},
                                "source_text": "Portfolio Risk Metric",
                                "translated_text": "Métrica de risco da carteira",
                            },
                            {
                                "id": "p001_b002",
                                "page": 1,
                                "type": "PROSE",
                                "bbox": [60, 140, 480, 170],
                                "orig_line_count": 2,
                                "target_char_budget": 95,
                                "protected_tokens": {},
                                "source_text": "Evaluate liquidity ratios for Q1 2024 across technology sector peers.",
                                "translated_text": "Avalie os índices de liquidez do 1º tri de 2024 entre os pares do setor de tecnologia.",
                            },
                            {
                                "id": "p001_b003",
                                "page": 1,
                                "type": "DIAGRAM_LABEL",
                                "bbox": [60, 190, 180, 206],
                                "orig_line_count": 1,
                                "target_char_budget": 24,
                                "skip_redact": True,
                                "protected_tokens": {},
                                "source_text": "Sample Dataset Token",
                                "translated_text": "Sample Dataset Token",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (bdir / "batch_002.json").write_text(
                json.dumps(
                    {
                        "batch_id": 2,
                        "blocks": [
                            {
                                "id": "p003_b001",
                                "page": 3,
                                "type": "TABLE_CELL",
                                "bbox": [60, 100, 180, 116],
                                "orig_line_count": 1,
                                "target_char_budget": 30,
                                "protected_tokens": {},
                                "source_text": "Portfolio Risk Metric",
                                "translated_text": "",
                            },
                            {
                                "id": "p003_b002",
                                "page": 3,
                                "type": "PROSE",
                                "bbox": [60, 140, 480, 170],
                                "orig_line_count": 2,
                                "target_char_budget": 95,
                                "protected_tokens": {},
                                "source_text": "Evaluate liquidity ratios for Q2 2025 across technology sector peers.",
                                "translated_text": "",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (idir / "images_manifest.json").write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "xref": 12,
                                "pages": [3],
                                "has_translatable_text": True,
                                "original_file": "orig_12.png",
                                "translated_file": "trans_12.png",
                                "proof_file": "proof_12.png",
                                "regions": [
                                    {
                                        "region_id": "r01",
                                        "bbox": [20, 20, 180, 44],
                                        "source_text": "Portfolio Risk Metric",
                                        "translated_text": "",
                                    }
                                ],
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # 1) `check-batch` no lote 1 grava automaticamente `book_tm.json` sem tocar no `batch_002.json` em paralelo
            rep1 = verify_single_batch(tmp_book, "batch_001.json", auto_fix=True, strict=True)
            self.assertEqual(rep1["status"], "PASSED", f"Lote 1 deveria passar: {rep1}")
            self.assertTrue((pdir / "book_tm.json").is_file())
            saved_book_tm = json.loads((pdir / "book_tm.json").read_text(encoding="utf-8"))
            self.assertNotIn("Sample Dataset Token", saved_book_tm["exact_map"])

            # 2) `propagate_book_tm_hints` (e `sync-tm --book-id --autofill-exact`) propaga para lote 2 e imagens!
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli.cmd_sync_tm(argparse.Namespace(book_id=tmp_book, autofill_exact=True))
            sync_out = json.loads(buf.getvalue())
            self.assertGreaterEqual(sync_out["book_tm_sync"]["exact_autofilled_blocks"], 1)
            self.assertGreaterEqual(sync_out["book_tm_sync"]["fuzzy_hints_injected"], 1)
            self.assertGreaterEqual(sync_out["book_tm_sync"]["image_regions_autofilled"], 1)

            b2_after = json.loads((bdir / "batch_002.json").read_text(encoding="utf-8"))
            self.assertEqual(b2_after["blocks"][0]["translated_text"], "Métrica de risco da carteira")
            self.assertIn("tm_hint", b2_after["blocks"][1])
            self.assertGreaterEqual(b2_after["blocks"][1]["tm_hint"]["score"], 88.0)

            im_after = json.loads((idir / "images_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(im_after["images"][0]["regions"][0]["translated_text"], "Métrica de risco da carteira")
        finally:
            shutil.rmtree(pdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
