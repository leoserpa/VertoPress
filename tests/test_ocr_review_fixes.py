"""Testes de regressão para os achados corrigidos na rodada de Open Code Review (19de514..HEAD)."""
import json
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pymupdf

from src.glossary_enforcer import extract_recurring_structural_labels
from src.image_inpaint import _surgical_erase_region
from src.image_pipeline import sync_duplicate_image_translations
from src.layout_doctor import diagnose_and_heal_project_layout
from src.pdf_builder import build_translated_pdf
from src.term_fixer import parse_term_fix_rules
from src.verifier import verify_single_batch


class TestOpenCodeReviewFixes(unittest.TestCase):
    def test_lama_inpaint_runs_for_standard_complex_art_without_erase_fg_color(self) -> None:
        # Imagem 100x100 com fundo complexo/texturizado (alto desvio-padrão) e texto escuro no miolo
        rng = np.random.default_rng(42)
        img = rng.integers(140, 240, size=(100, 100, 3), dtype=np.uint8)
        img[30:70, 20:80] = (15, 15, 15)

        region = {
            "bbox": [20, 30, 80, 70],
            "bg_color": "#c0c0c0",
            "fg_color": "#0f0f0f",
            "bg_std": 45.0,
            "bg_type": "complex_art",
        }
        sentinel = np.full((60, 80, 3), 200, dtype=np.uint8)
        with mock.patch("src.image_inpaint_lama.inpaint_patch_lama_onnx", return_value=sentinel) as m_lama:
            _surgical_erase_region(img, region, structural_mask=None)
            self.assertEqual(m_lama.call_count, 1)
            # Confirma que a saída do LaMa foi gravada na área do patch (pad_e=2 + pad=8 => 10px cada lado)
            self.assertTrue(np.array_equal(img[20:80, 10:90], sentinel))

    def test_lama_session_cache_is_thread_safe_single_load(self) -> None:
        import src.image_inpaint_lama as lama_mod

        created = []
        fake_session = object()

        class _FakeSessionOptions:
            graph_optimization_level = None
            intra_op_num_threads = 0
            inter_op_num_threads = 0

        class _FakeGraphOpt:
            ORT_ENABLE_ALL = 99

        def _slow_session(*args, **kwargs):
            time.sleep(0.05)
            created.append(1)
            return fake_session

        fake_ort = types.SimpleNamespace(
            SessionOptions=_FakeSessionOptions,
            GraphOptimizationLevel=_FakeGraphOpt,
            InferenceSession=_slow_session,
        )

        with tempfile.TemporaryDirectory() as td:
            fake_model = Path(td) / "lama_fp32.onnx"
            fake_model.write_bytes(b"0" * 1024)
            orig_cache = dict(lama_mod._LAMA_SESSION_CACHE)
            lama_mod._LAMA_SESSION_CACHE["session"] = None
            lama_mod._LAMA_SESSION_CACHE["path"] = None
            try:
                results = []
                with mock.patch.dict("sys.modules", {"onnxruntime": fake_ort}):
                    threads = [
                        threading.Thread(
                            target=lambda: results.append(lama_mod._get_lama_session(model_path=fake_model))
                        )
                        for _ in range(4)
                    ]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()
                self.assertEqual(len(created), 1)
                self.assertEqual(len(results), 4)
                self.assertTrue(all(r is fake_session for r in results))
            finally:
                lama_mod._LAMA_SESSION_CACHE.update(orig_cache)

    def test_layout_doctor_preserves_protected_code_and_math_bullets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td)
            pdir = work_root / "doc_bul"
            bdir = pdir / "batches"
            bdir.mkdir(parents=True)
            (pdir / "manifest.json").write_text(json.dumps({"book_id": "doc_bul", "source_pdf": ""}), encoding="utf-8")

            batch = {
                "batch_id": "batch_001",
                "blocks": [
                    {
                        "id": "p001_b001",
                        "page": 1,
                        "type": "PROSE",
                        "source_text": 'Product <m id="m1">a • b</m> and <c id="c1">x • y</c> plus • item',
                        "translated_text": 'Produto <m id="m1">a • b</m> e <c id="c1">x • y</c> mais • item',
                        "bbox": [50, 50, 400, 80],
                        "orig_line_count": 1,
                        "font_size": 10.0,
                        "align": "left",
                    },
                    {
                        "id": "p001_b002",
                        "page": 1,
                        "type": "CODE_COMMENT",
                        "source_text": "# alpha • beta",
                        "translated_text": "# alfa • beta",
                        "bbox": [50, 90, 400, 110],
                        "orig_line_count": 1,
                        "font_size": 9.0,
                        "align": "left",
                    },
                ],
            }
            bf = bdir / "batch_001.json"
            bf.write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")

            with mock.patch("src.layout_doctor.WORK_DIR", work_root):
                diagnose_and_heal_project_layout("doc_bul", auto_fix=True)

            saved = json.loads(bf.read_text(encoding="utf-8"))
            b1_trn = saved["blocks"][0]["translated_text"]
            b2_trn = saved["blocks"][1]["translated_text"]
            self.assertIn('<m id="m1">a • b</m>', b1_trn)
            self.assertIn('<c id="c1">x • y</c>', b1_trn)
            self.assertIn("mais<br/>• item", b1_trn)
            self.assertEqual(b2_trn, "# alfa • beta")

    def test_pdf_builder_incremental_mode_on_page_count_mismatch_and_closes_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_pdf = root / "src.pdf"
            out_pdf = root / "out.pdf"
            with pymupdf.open() as d:
                for i in range(3):
                    pg = d.new_page()
                    pg.insert_text((72, 72), f"Page {i + 1} English")
                d.save(str(src_pdf))
            # PDF de saída existente com contagem de páginas diferente (1 página vs 3)
            with pymupdf.open() as d2:
                d2.new_page().insert_text((72, 72), "Stale partial")
                d2.save(str(out_pdf))

            work_root = root / "work"
            pdir = work_root / "inc_book"
            bdir = pdir / "batches"
            bdir.mkdir(parents=True)
            (pdir / "manifest.json").write_text(
                json.dumps({
                    "book_id": "inc_book",
                    "source_pdf": str(src_pdf),
                    "total_pages": 3,
                    "extracted_page_range": [1, 3],
                }),
                encoding="utf-8",
            )
            (bdir / "batch_001.json").write_text(
                json.dumps({"batch_id": "batch_001", "blocks": []}),
                encoding="utf-8",
            )

            with mock.patch("src.pdf_builder.WORK_DIR", work_root), mock.patch("src.pdf_builder.OUTPUT_DIR", root):
                rep = build_translated_pdf("inc_book", output_path=out_pdf, only_pages=[2], write_build_report=False)
                self.assertTrue(rep["incremental"])
                self.assertEqual(rep["only_pages"], [2])

            # Confirma que doc.close() é chamado mesmo quando ocorre exceção no meio do build
            opened_docs = []
            real_open = pymupdf.open

            def _tracking_open(*args, **kwargs):
                d = real_open(*args, **kwargs)
                opened_docs.append(d)
                return d

            with mock.patch("src.pdf_builder.WORK_DIR", work_root), mock.patch(
                "src.pdf_builder.OUTPUT_DIR", root
            ), mock.patch("src.pdf_builder.pymupdf.open", side_effect=_tracking_open), mock.patch(
                "src.pdf_builder.load_all_project_blocks", side_effect=RuntimeError("boom")
            ):
                with self.assertRaises(RuntimeError):
                    build_translated_pdf("inc_book", output_path=out_pdf, write_build_report=False)

            self.assertTrue(opened_docs)
            self.assertTrue(all(d.is_closed for d in opened_docs))

    def test_sync_duplicate_image_translations_does_not_overwrite_concise_or_skipped_master(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td)
            img_dir = work_root / "dup_book" / "images"
            img_dir.mkdir(parents=True)
            png_bytes = b"\x89PNG\r\n\x1a\nIDENTICAL"
            (img_dir / "orig_10.png").write_bytes(png_bytes)
            (img_dir / "orig_20.png").write_bytes(png_bytes)

            # xref 10 foi refinado (mais conciso + 1 região marcada skip_region=True)
            # xref 20 ainda tem o texto antigo mais longo e sem skip_region
            manifest = {
                "images": [
                    {
                        "xref": 10,
                        "pages": [5],
                        "original_file": "orig_10.png",
                        "regions": [
                            {"region_id": "r1", "source_text": "Long label", "translated_text": "Curto"},
                            {"region_id": "r2", "source_text": "Widget", "translated_text": "Widget", "skip_region": True},
                        ],
                    },
                    {
                        "xref": 20,
                        "pages": [9],
                        "original_file": "orig_20.png",
                        "regions": [
                            {"region_id": "r1", "source_text": "Long label", "translated_text": "Texto antigo muito mais longo"},
                            {"region_id": "r2", "source_text": "Widget", "translated_text": "Componente antigo"},
                        ],
                    },
                ]
            }
            mpath = img_dir / "images_manifest.json"
            mpath.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

            res = sync_duplicate_image_translations("dup_book", work_dir=work_root)
            self.assertEqual(res["clones_synced"], 0)
            after = json.loads(mpath.read_text(encoding="utf-8"))
            self.assertEqual(after["images"][0]["regions"][0]["translated_text"], "Curto")
            self.assertTrue(after["images"][0]["regions"][1].get("skip_region"))

    def test_verify_single_batch_ignores_english_inside_protected_c_tags_before_colon(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td)
            pdir = work_root / "v_book"
            bdir = pdir / "batches"
            bdir.mkdir(parents=True)
            bf = bdir / "batch_001.json"
            bf.write_text(
                json.dumps(
                    {
                        "batch_id": "batch_001",
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": '<c id="c1">Create Table</c>: creates the table in the catalog.',
                                "translated_text": '<c id="c1">Create Table</c>: cria a tabela no catálogo.',
                                "protected_tokens": {"c1": "Create Table"},
                                "bbox": [50, 50, 450, 75],
                                "orig_line_count": 1,
                                "font_size": 10.0,
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with mock.patch("src.verifier.WORK_DIR", work_root):
                rep = verify_single_batch("v_book", "batch_001.json", auto_fix=False)
            self.assertEqual(rep["english_step_heading_warnings_count"], 0)

    def test_term_fix_rejects_conflicting_duplicate_forms(self) -> None:
        with self.assertRaises(ValueError):
            parse_term_fix_rules(["lote -> batch", "Lote -> pacote"])

    def test_extract_recurring_structural_labels_ignores_code_block(self) -> None:
        blocks = [
            {"type": "CODE_BLOCK", "source_text": "return None"},
            {"type": "CODE_BLOCK", "source_text": "return None"},
            {"type": "CODE_BLOCK", "source_text": "return None"},
            {"type": "PROSE", "source_text": "TRY IT NOW"},
            {"type": "PROSE", "source_text": "TRY IT NOW"},
            {"type": "PROSE", "source_text": "TRY IT NOW"},
        ]
        labels = [item["source_label"] for item in extract_recurring_structural_labels(blocks, min_count=3)]
        self.assertIn("TRY IT NOW", labels)
        self.assertNotIn("return None", labels)

    def test_extract_candidate_terms_discovers_compound_domain_keyphrases_with_yake(self) -> None:
        from src.extractor_enrichment import _extract_candidate_terms

        blocks = [
            {
                "type": "PROSE",
                "source_text": (
                    "Delta Live Tables automates streaming pipelines while Unity Catalog manages governance "
                    'and <c id="c1">raw_internal_var</c> stays protected.'
                ),
            }
            for _ in range(6)
        ]
        terms = _extract_candidate_terms(blocks, top_n=30)
        by_term = {t["term_en"]: t for t in terms}
        self.assertTrue(
            "delta live tables" in by_term or "unity catalog" in by_term,
            f"Esperava termo composto técnico no YAKE, obtido: {list(by_term.keys())[:10]}",
        )
        self.assertNotIn("raw_internal_var", by_term)

    def test_extract_candidate_terms_graceful_fallback_without_yake(self) -> None:
        from src.extractor_enrichment import _extract_candidate_terms

        blocks = [
            {
                "type": "PROSE",
                "source_text": "Large Language Model (LLM) powers modern neural search pipelines in production.",
            }
            for _ in range(4)
        ]
        with mock.patch.dict("sys.modules", {"yake": None}):
            terms = _extract_candidate_terms(blocks, top_n=20)
        term_names = [t["term_en"] for t in terms]
        self.assertIn("Large Language Model (LLM)", term_names)

    def test_image_auditor_extract_normalized_integers_supports_br_time_format(self) -> None:
        from src.image_auditor import _extract_normalized_integers

        self.assertEqual(_extract_normalized_integers("10h06 - Cancela corrida"), {"10", "06"})
        self.assertEqual(_extract_normalized_integers("6h30 · 11 de out. de 2020"), {"30", "11", "2020"})

    def test_layout_collision_scanner_ignores_3char_alphabetic_white_table_headers(self) -> None:
        from src.verifier_pdf_scans import scan_compiled_pdf_for_layout_collisions

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_pdf = root / "src.pdf"
            out_pdf = root / "out.pdf"
            for pdf_p, txt in ((src_pdf, "How"), (out_pdf, "Como")):
                with pymupdf.open() as d:
                    d.new_page()  # p1 (capa ignorada)
                    pg = d.new_page()
                    pg.draw_rect(pymupdf.Rect(100, 100, 180, 120), fill=(0.1, 0.1, 0.1))
                    pg.insert_text((105, 114), txt, fontsize=10, color=(1, 1, 1))
                    d.save(str(pdf_p))

            blocks = [
                {
                    "id": "p002_b001",
                    "page": 2,
                    "type": "DIAGRAM_LABEL",
                    "color": "#ffffff",
                    "bbox": [105.0, 104.0, 150.0, 116.0],
                    "source_text": "How",
                    "translated_text": "Como",
                }
            ]
            col = scan_compiled_pdf_for_layout_collisions(src_pdf, out_pdf, blocks)
            self.assertEqual(col["callout_badge_collisions"], [])

    def test_font_manager_classifies_gilroy_and_guardian_as_sans(self) -> None:
        from src.font_manager import detect_font_category

        self.assertEqual(detect_font_category("Gilroy-SemiBold", flags=20), "sans")
        self.assertEqual(detect_font_category("Gilroy-Medium", flags=4), "sans")
        self.assertEqual(detect_font_category("GuardianSansNarrow-Regul", flags=4), "sans")

    def test_promote_contrasting_medium_fonts_to_bold_only_when_regular_exists(self) -> None:
        from src.pdf_extractor import _promote_contrasting_medium_fonts_to_bold

        text_dict = {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {"spans": [{"font": "GuardianSans-Regular", "flags": 4, "text": "body"}]},
                        {"spans": [{"font": "GuardianSans-Medium", "flags": 4, "text": "Chip Huyen"}]},
                        {"spans": [{"font": "Gilroy-Medium", "flags": 4, "text": "Quote text"}]},
                    ],
                }
            ]
        }
        _promote_contrasting_medium_fonts_to_bold(text_dict)
        spans = [ln["spans"][0] for ln in text_dict["blocks"][0]["lines"]]
        self.assertEqual(spans[0]["flags"] & 16, 0)
        self.assertNotEqual(spans[1]["flags"] & 16, 0)
        # Gilroy não tem Regular/Light na página, logo Gilroy-Medium não vira negrito
        self.assertEqual(spans[2]["flags"] & 16, 0)

    def test_segment_paragraphs_splits_italic_attribution_after_quote(self) -> None:
        from src.extractor_geometry import _segment_block_into_logical_paragraphs

        raw_block = {
            "bbox": [77.0, 215.0, 432.0, 281.0],
            "lines": [
                {
                    "bbox": [85.2, 251.4, 432.0, 264.9],
                    "spans": [{"font": "MinionPro-Regular", "size": 10.0, "flags": 4, "text": "this book is essential."}],
                },
                {
                    "bbox": [249.3, 267.3, 432.0, 280.9],
                    "spans": [{"font": "MinionPro-It", "size": 10.0, "flags": 6, "text": "—Laurence Moroney, Google"}],
                },
            ],
        }
        groups = _segment_block_into_logical_paragraphs(raw_block, [], [], [])
        self.assertEqual(len(groups), 2)
        self.assertIn("Laurence Moroney", groups[1][0]["text"])

    def test_typeset_block_never_silently_truncates_when_mupdf_filled_exceeds_rect(self) -> None:
        from src.font_manager import get_font_archive
        from src.pdf_typesetter import typeset_block_on_page

        block = {
            "id": "p005_b003",
            "page": 5,
            "type": "PROSE",
            "font_category": "serif",
            "orig_font_name": "MinionPro-SemiboldIt",
            "font_size": 18.0,
            "bold": True,
            "italic": True,
            "color": "#000000",
            "align": "right",
            "line_height": 1.2,
            "orig_line_count": 1,
            "bbox": [234.99, 207.31, 431.99, 228.91],
            "source_text": "An Iterative Process for",
            "translated_text": "Um processo iterativo para",
        }
        with pymupdf.open() as d:
            pg = d.new_page(width=504.0, height=661.5)
            typeset_block_on_page(pg, block, pymupdf.Rect(234.99, 207.31, 431.99, 228.91), get_font_archive())
            rendered = " ".join(pg.get_text("text").split())
        self.assertEqual(rendered, "Um processo iterativo para")

    def test_typeset_mono_block_never_silently_truncates_when_overflowing(self) -> None:
        from src.font_manager import get_font_archive
        from src.pdf_typesetter import typeset_block_on_page

        block = {
            "id": "p010_c001",
            "page": 10,
            "type": "CODE_COMMENT",
            "font_category": "mono",
            "orig_font_name": "CourierNewPSMT",
            "font_size": 10.0,
            "bold": False,
            "italic": False,
            "color": "#333333",
            "align": "left",
            "line_height": 1.2,
            "orig_line_count": 1,
            "bbox": [100.0, 100.0, 220.0, 112.0],
            "source_text": "# train model",
            "translated_text": "# treina o modelo com validacao cruzada completa",
        }
        with pymupdf.open() as d:
            pg = d.new_page(width=504.0, height=661.5)
            typeset_block_on_page(pg, block, pymupdf.Rect(100.0, 100.0, 220.0, 112.0), get_font_archive())
            rendered = " ".join(pg.get_text("text").split())
        self.assertIn("completa", rendered)

    def test_segment_paragraphs_does_not_split_mid_paragraph_italic_line_at_normal_leading(self) -> None:
        from src.extractor_geometry import _segment_block_into_logical_paragraphs

        raw_block = {
            "bbox": [72.0, 200.0, 432.0, 228.0],
            "lines": [
                {
                    "bbox": [72.0, 200.0, 428.0, 212.0],
                    "spans": [{"font": "MinionPro-Regular", "size": 10.0, "flags": 4, "text": "As discussed in the classic monograph"}],
                },
                {
                    "bbox": [72.0, 214.2, 420.0, 226.2],
                    "spans": [{"font": "MinionPro-It", "size": 10.0, "flags": 6, "text": "Designing Machine Learning Systems for Production"}],
                },
            ],
        }
        groups = _segment_block_into_logical_paragraphs(raw_block, [], [], [])
        self.assertEqual(len(groups), 1)

    def test_yake_sampling_spans_tail_of_long_few_segment_corpus(self) -> None:
        from src.extractor_enrichment import _extract_yake_keyphrases

        # 20 segmentos longos (cada um ~600 chars = 12.000 chars) com max_corpus_chars=2500:
        # o termo no final do corpus deve entrar na amostra uniforme (step_by_chars >= 5)
        head = [f"Introductory paragraph {i} covering general background overview text. " * 9 for i in range(10)]
        tail = [
            "Distributed feature store pipelines enable real-time inference latency tracking. " * 8
            for _ in range(10)
        ]
        res = _extract_yake_keyphrases(head + tail, stop_words={"the", "and", "for"}, top_k=20, max_corpus_chars=2500)
        terms = [t for t, _ in res]
        self.assertTrue(
            any("feature store" in t or "inference latency" in t or "distributed feature" in t for t in terms),
            f"Termos da cauda ausentes na amostra uniforme: {terms}",
        )

    def test_ultra_condensed_left_block_clamps_width_to_page_right_margin(self) -> None:
        from src.typesetter_special import _try_typeset_ultra_condensed_display_block

        block = {
            "id": "p001_u001",
            "page": 1,
            "type": "HEADING",
            "font_category": "sans",
            "orig_font_name": "BodegaSans-Black",
            "font_size": 24.0,
            "bold": True,
            "italic": False,
            "color": "#000000",
            "align": "left",
            "orig_line_count": 1,
            "bbox": [400.0, 100.0, 460.0, 128.0],
            "source_text": "Title",
            "translated_text": "Titulo muito longo para caber",
        }
        with pymupdf.open() as d:
            pg = d.new_page(width=500.0, height=660.0)
            res = _try_typeset_ultra_condensed_display_block(pg, block, 24.0, "#000000", "BodegaSans-Black")
            self.assertIsNotNone(res)
            words = pg.get_text("words")
            self.assertTrue(words)
            max_x1 = max(w[2] for w in words)
        self.assertLessEqual(max_x1, 488.0)

    def test_indented_new_paragraph_after_full_sentence_line_does_not_glue_as_hanging_wrap(self) -> None:
        from src.extractor_geometry import _segment_block_into_logical_paragraphs

        def _mk_line(x0: float, y0: float, x1: float, y1: float, text: str) -> dict:
            return {
                "bbox": [x0, y0, x1, y1],
                "dir": [1.0, 0.0],
                "spans": [{"text": text, "size": 10.0, "font": "Times-Roman", "flags": 0, "color": 0}],
            }

        raw_block = {
            "lines": [
                _mk_line(53.6, 196.0, 385.2, 206.0, "After the input image is processed by multiple convolution blocks, we can"),
                _mk_line(53.6, 208.0, 368.0, 218.0, "to complete specific image processing tasks, such as image classification."),
                _mk_line(65.5, 220.0, 385.2, 230.0, "According to the previous introduction, it is not difficult to understand that the"),
                _mk_line(53.6, 232.0, 385.2, 242.0, "feature map after convolution and pooling becomes smaller, leading to a smaller"),
            ]
        }
        groups = _segment_block_into_logical_paragraphs(raw_block)
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(groups[0]), 2)
        self.assertEqual(len(groups[1]), 2)


if __name__ == "__main__":
    unittest.main()
