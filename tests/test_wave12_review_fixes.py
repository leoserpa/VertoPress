"""
Testes TDD da Wave 12 (correções dos 6 achados do Open Code Review em `85bf4c6..HEAD`):
1. Sincronizador/portão Prosa x Figura nunca altera tokens protegidos `<c>`/`<m>` nem casa aspas de atributos HTML,
   e reconhece rótulos `<b><span style="color:#HEX">...</span></b>` (Regra 2.2).
2. Retentativa apertada (`_tight_fit_retry >= 2`) do loop de autocura de imagens preserva o recuo interno
   diante de ícones/barras preservados dentro da bbox.
3. `certify` roda a autocura das imagens ANTES de sincronizar os rótulos de UI na prosa.
4. Páginas escaneadas vetorizadas: hash incremental sensível a `scanned_bg_color` e pintura de papel também
   para blocos `[REDACT_ONLY]` / `[REMOVE_WATERMARK]`.
5. Tema `sepia` em build incremental não empilha retângulos repetidos nas páginas não alteradas.
6. Pedido de `--bilingual` sem páginas alteradas gera só o PDF bilíngue, sem recompilar o livro inteiro.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw
import pymupdf

import cli
import src.certifier as certifier_mod
import src.pdf_builder as pdf_builder_mod
import src.verifier_linguistics as verifier_ling_mod
from src.config import WORK_DIR
from src.image_text_fit import _compute_region_font_fit
from src.pdf_postprocess import apply_reading_theme_to_pdf
from src.verifier_linguistics import check_prose_figure_ui_coherence, sync_prose_figure_ui_coherence

_SEPIA = (0.984, 0.969, 0.937)


def _count_sepia_fills(page: pymupdf.Page) -> int:
    cnt = 0
    for d in page.get_drawings():
        fill = d.get("fill")
        if fill and len(fill) >= 3 and all(abs(float(fill[i]) - _SEPIA[i]) <= 0.01 for i in range(3)):
            cnt += 1
    return cnt


class Wave12ReviewFixesTests(unittest.TestCase):
    # ------------------------------------------------------------------ 1
    def _make_ui_project(self, root: Path, blocks: list, regions: list) -> str:
        book = "_w12_ui_sync"
        pdir = root / book
        (pdir / "batches").mkdir(parents=True)
        (pdir / "images").mkdir(parents=True)
        (pdir / "batches" / "batch_001.json").write_text(
            json.dumps({"batch_index": 1, "blocks": blocks}, ensure_ascii=False), encoding="utf-8"
        )
        (pdir / "images" / "images_manifest.json").write_text(
            json.dumps(
                {"images": [{"xref": 7, "pages": [3], "has_translatable_text": True, "regions": regions}]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return book

    def test_01a_ui_sync_never_rewrites_protected_code_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            blk = {
                "id": "p003_b001",
                "page": 3,
                "type": "PROSE",
                "source_text": 'Click the <b>Yes</b> button and set <c id="c1">action = "Submit"</c>.',
                "translated_text": 'Clique no botão <b>Yes</b> e defina <c id="c1">action = "Submit"</c>.',
                "protected_tokens": {"c1": 'action = "Submit"'},
            }
            regions = [
                {"region_id": "r01", "source_text": "Yes", "translated_text": "Sim"},
                {"region_id": "r02", "source_text": "Submit", "translated_text": "Enviar"},
            ]
            book = self._make_ui_project(root, [blk], regions)
            with mock.patch.object(verifier_ling_mod, "WORK_DIR", root):
                sync_prose_figure_ui_coherence(book, auto_fix=True)
            out = json.loads((root / book / "batches" / "batch_001.json").read_text(encoding="utf-8"))
            trn = out["blocks"][0]["translated_text"]
            self.assertIn("<b>Sim</b>", trn)
            self.assertIn('<c id="c1">action = "Submit"</c>', trn, f"Token protegido foi corrompido: {trn}")

    def test_01b_ui_sync_handles_colored_span_inside_bold_label(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            blk = {
                "id": "p003_b002",
                "page": 3,
                "type": "PROSE",
                "source_text": 'Press the <b><span style="color:#0a509c">Yes</span></b> button.',
                "translated_text": 'Pressione o botão <b><span style="color:#0a509c">Yes</span></b>.',
            }
            regions = [{"region_id": "r01", "source_text": "Yes", "translated_text": "Sim"}]
            book = self._make_ui_project(root, [blk], regions)
            with mock.patch.object(verifier_ling_mod, "WORK_DIR", root):
                res = sync_prose_figure_ui_coherence(book, auto_fix=True)
            out = json.loads((root / book / "batches" / "batch_001.json").read_text(encoding="utf-8"))
            self.assertEqual(
                out["blocks"][0]["translated_text"],
                'Pressione o botão <b><span style="color:#0a509c">Sim</span></b>.',
            )
            self.assertEqual(res["synced_ui_terms_count"], 1)

    def test_01c_ui_coherence_gate_ignores_html_attribute_quotes(self) -> None:
        blocks = [{
            "id": "p003_b003",
            "page": 3,
            "type": "PROSE",
            "source_text": "Click <b>Build</b> in the figure to start.",
            "translated_text": 'Clique em <b>Construir</b> na <span style="color:#333333">figura</span> para começar.',
        }]
        manifest = {"images": [{
            "xref": 9, "pages": [3], "has_translatable_text": True,
            "regions": [{"source_text": "Build", "translated_text": "Criar"}],
        }]}
        warns = check_prose_figure_ui_coherence(blocks, manifest)
        self.assertEqual(len(warns), 1, f"Divergência Construir x Criar deveria ser apontada: {warns}")
        self.assertEqual(warns[0]["prose_term"], "Construir")

    # ------------------------------------------------------------------ 2
    def test_02_tight_retry_keeps_inner_inset_next_to_preserved_bar(self) -> None:
        w, h = 320, 80
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        img[20:60, 24:35] = (40, 40, 40)
        region = {
            "bbox": [20, 20, 300, 60],
            "translated_text": "Texto curto",
            "align": "left",
            "bg_color": "#ffffff",
            "bg_std": 0.0,
            "line_count": 1,
            "font_category": "sans",
        }
        draw = ImageDraw.Draw(Image.fromarray(img.copy()))
        base = _compute_region_font_fit(draw, (w, h), dict(region), erased_img_np=img)
        self.assertIsNotNone(base)
        base_x1 = base[3]
        self.assertGreater(base_x1, 34, "O recuo inicial deveria pular a barra preservada")
        for lvl in (1, 2):
            tight = _compute_region_font_fit(
                draw, (w, h), {**region, "_tight_fit_retry": lvl}, max_font_size=12, erased_img_np=img
            )
            self.assertIsNotNone(tight)
            self.assertGreaterEqual(tight[3], base_x1, f"Retentativa {lvl} desfez o recuo interno: {tight[3]}")

    # ------------------------------------------------------------------ 3
    def test_03_certify_runs_image_autofix_before_prose_ui_sync(self) -> None:
        class _Stop(Exception):
            pass

        order: list = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "_w12_order").mkdir()
            (root / "_w12_order" / "manifest.json").write_text(json.dumps({"source_pdf": ""}), encoding="utf-8")
            patches = {
                "sync_duplicate_image_translations": mock.Mock(return_value={}),
                "diagnose_and_heal_project_layout": mock.Mock(return_value={}),
                "analyze_terminology_consistency": mock.Mock(return_value={}),
                "audit_and_fix_code_comments": mock.Mock(return_value={}),
                "synchronize_book_titles": mock.Mock(return_value={}),
                "sort_project_index_pt_br": mock.Mock(return_value={}),
                "audit_toc_bookmarks": mock.Mock(return_value={}),
                "sync_prose_figure_ui_coherence": mock.Mock(side_effect=lambda *a, **k: order.append("ui_sync") or {}),
                "audit_project_images": mock.Mock(side_effect=lambda *a, **k: order.append("images") or {}),
                "render_translated_images": mock.Mock(side_effect=_Stop()),
            }
            with mock.patch.object(certifier_mod, "WORK_DIR", root), mock.patch.multiple(certifier_mod, **patches):
                with self.assertRaises(_Stop):
                    certifier_mod.certify_project("_w12_order")
        self.assertEqual(order, ["images", "ui_sync"])

    # ------------------------------------------------------------------ 4
    def test_04a_page_fingerprint_tracks_scanned_paper_color(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_pdf = root / "s.pdf"
            src_pdf.write_bytes(b"%PDF-1.4\n")
            base = {
                "id": "p001_b001", "page": 1, "bbox": [50, 50, 300, 80], "type": "PROSE",
                "source_text": "Hello world", "translated_text": "Olá mundo", "is_scanned_ocr_block": True,
            }
            fp_white = pdf_builder_mod._compute_project_page_fingerprints(
                root, src_pdf, 1, [{**base, "scanned_bg_color": "#ffffff"}]
            )[2]
            fp_cream = pdf_builder_mod._compute_project_page_fingerprints(
                root, src_pdf, 1, [{**base, "scanned_bg_color": "#f4ecd8"}]
            )[2]
            self.assertNotEqual(fp_white["1"], fp_cream["1"])

    def test_04b_scanned_paper_fill_also_covers_redact_only_blocks(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=400)
        blocks = [
            {"id": "a", "bbox": [20, 20, 200, 40], "translated_text": "[REDACT_ONLY]", "is_scanned_ocr_block": True},
            {"id": "b", "bbox": [20, 60, 200, 80], "translated_text": "[REMOVE_WATERMARK]", "is_scanned_ocr_block": True},
            {"id": "c", "bbox": [20, 100, 200, 120], "translated_text": "", "is_scanned_ocr_block": True},
            {"id": "d", "bbox": [20, 140, 200, 160], "translated_text": "Texto", "is_scanned_ocr_block": False},
        ]
        painted = pdf_builder_mod._paint_scanned_ocr_paper_fills(page, blocks)
        self.assertEqual(painted, 2)
        self.assertEqual(len(page.get_drawings()), 2)
        doc.close()

    # ------------------------------------------------------------------ 5
    def test_05a_reading_theme_can_be_scoped_to_pages(self) -> None:
        doc = pymupdf.open()
        for _ in range(5):
            doc.new_page(width=300, height=300)
        tinted = apply_reading_theme_to_pdf(doc, theme="sepia", only_pages={3})
        self.assertEqual(tinted, 1)
        self.assertEqual([_count_sepia_fills(p) for p in doc], [0, 0, 1, 0, 0])
        doc.close()

    # ------------------------------------------------------------------ 5 + 6
    def test_05b_06_incremental_sepia_does_not_stack_and_bilingual_only_skips_rebuild(self) -> None:
        tmp_book = "_test_w12_sepia_bilingual_tmp"
        pdir = WORK_DIR / tmp_book
        shutil.rmtree(pdir, ignore_errors=True)
        with tempfile.TemporaryDirectory() as td:
            src_pdf = Path(td) / "w12_src.pdf"
            out_pdf = Path(td) / "w12_out.pdf"
            doc = pymupdf.open()
            for en_line in (
                "Page one introduces quantitative portfolio construction.",
                "Page two analyzes drawdown limits across market regimes.",
                "Page three summarizes execution slippage benchmarks.",
            ):
                p = doc.new_page(width=595, height=842)
                p.insert_text((72, 120), en_line, fontname="helv", fontsize=11)
            doc.save(str(src_pdf))
            doc.close()

            def _build(bilingual: bool) -> dict:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    cli.cmd_build(argparse.Namespace(
                        book_id=tmp_book, output=str(out_pdf), pages=None, chunk_size=0,
                        bilingual=bilingual, theme="sepia", strict=False, full=False,
                    ))
                return json.loads(buf.getvalue())

            try:
                with redirect_stdout(io.StringIO()):
                    cli.cmd_extract(argparse.Namespace(
                        pdf_path=str(src_pdf), book_id=tmp_book, pages=None, chapter=None, vision=False, no_vision=True,
                    ))
                bpath = pdir / "batches" / "batch_001.json"
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                for blk, pt_txt in zip(bdata["blocks"], [
                    "A página um introduz a construção quantitativa de carteiras.",
                    "A página dois analisa limites de perda em regimes de mercado.",
                    "A página três resume referenciais de custo de execução.",
                ]):
                    blk["translated_text"] = pt_txt
                bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                b1 = _build(bilingual=False)
                self.assertFalse(b1["incremental"])
                with pymupdf.open(str(out_pdf)) as cdoc:
                    self.assertEqual(_count_sepia_fills(cdoc[2]), 1)

                # 6) Sem páginas sujas, pedir --bilingual gera só o PDF bilíngue (sem recompilar o livro)
                b2 = _build(bilingual=True)
                self.assertTrue(b2.get("auto_incremental_noop"), f"Deveria reaproveitar o PDF: {b2}")
                self.assertTrue(b2.get("bilingual_pdf") and Path(b2["bilingual_pdf"]).is_file())

                # 5) Edita só a página 2: a página 3 não pode ganhar um segundo retângulo sépia
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                for blk in bdata["blocks"]:
                    if int(blk["page"]) == 2:
                        blk["translated_text"] = "A página dois revisa limites rigorosos de drawdown institucional."
                bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")
                b3 = _build(bilingual=False)
                self.assertEqual(b3["only_pages"], [2])
                with pymupdf.open(str(out_pdf)) as cdoc:
                    self.assertEqual([_count_sepia_fills(p) for p in cdoc], [1, 1, 1])
            finally:
                shutil.rmtree(pdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
