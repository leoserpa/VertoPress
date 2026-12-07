"""Testes unitários das 4 melhorias de precisão editorial (echo check, microtipografia, term-fix e glossário por lote)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.glossary_enforcer import inject_batch_glossary_hints
from src.term_fixer import apply_term_fix_to_text, parse_term_fix_rules, run_term_fix
from src.verifier_linguistics import check_untranslated_echo, sanitize_pt_br_typography


class EditorialPrecisionEnhancementsTests(unittest.TestCase):
    def test_check_untranslated_echo_detects_copied_english_and_ignores_code(self) -> None:
        src = "This chapter explains how to build reliable data stories for executives."
        self.assertIsNotNone(check_untranslated_echo(src, src))
        self.assertIsNone(
            check_untranslated_echo(src, "Este capítulo explica como criar histórias de dados confiáveis para executivos.")
        )
        # Blocos curtos ou compostos só de código/URL não devem disparar falso positivo
        self.assertIsNone(check_untranslated_echo("Figure 8.1", "Figure 8.1"))
        self.assertIsNone(
            check_untranslated_echo(
                '<c id="c1">SELECT * FROM customers WHERE active = true</c>',
                '<c id="c1">SELECT * FROM customers WHERE active = true</c>',
            )
        )

    def test_sanitize_pt_br_typography_cleans_prose_and_preserves_code_and_html(self) -> None:
        raw = (
            'O modelo  &mdash;  com <span style="color:#0a509c">ganho &amp; precisão</span> , '
            'melhorou &hellip; Veja <c id="c1">a  ,  b &mdash;</c> .'
        )
        fixed, issues = sanitize_pt_br_typography(raw, auto_fix=True)
        self.assertTrue(len(issues) >= 3)
        self.assertIn("—", fixed)
        self.assertIn("…", fixed)
        self.assertIn("&amp;", fixed)  # mantido escapado para insert_htmlbox
        self.assertIn("</span>, melhorou", fixed)
        self.assertIn("</c>.", fixed)
        self.assertIn('<c id="c1">a  ,  b &mdash;</c>', fixed)
        self.assertIn('<span style="color:#0a509c">', fixed)

    def test_term_fix_rejects_recursive_rules_and_preserves_case_and_code(self) -> None:
        with self.assertRaises(ValueError):
            parse_term_fix_rules(["papel -> papel principal"])

        rules = parse_term_fix_rules(["papel|papéis -> função"])
        txt = 'PAPEL do usuário: o Papel em <c id="c1">papel_id</c> e o <span style="color:#111">papel</span>.'
        out, hits = apply_term_fix_to_text(txt, rules)
        self.assertEqual(hits, 3)
        self.assertEqual(
            out,
            'FUNÇÃO do usuário: o Função em <c id="c1">papel_id</c> e o <span style="color:#111">função</span>.',
        )

    def test_run_term_fix_scan_and_apply_across_batches_toc_and_images(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td)
            proj = work_root / "demo_book"
            (proj / "batches").mkdir(parents=True)
            (proj / "images").mkdir(parents=True)

            b_path = proj / "batches" / "batch_001.json"
            b_path.write_text(
                json.dumps(
                    {
                        "blocks": [
                            {"id": "p10_b1", "page": 10, "type": "PROSE", "translated_text": "Agregue por papel."},
                            {"id": "p10_b2", "page": 10, "type": "CODE_BLOCK", "translated_text": "papel = 1"},
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            toc_path = proj / "toc.json"
            toc_path.write_text(
                json.dumps([{"index": 0, "level": 1, "page": 10, "title_en": "Data by role", "title_pt_br": "Dados por papel"}], ensure_ascii=False),
                encoding="utf-8",
            )
            im_path = proj / "images" / "images_manifest.json"
            im_path.write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "xref": 42,
                                "pages": [15],
                                "regions": [
                                    {"region_id": "r01", "translated_text": "POR PAPEL"},
                                ],
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            rules = parse_term_fix_rules(["papel -> função"])
            with mock.patch("src.term_fixer.WORK_DIR", work_root):
                scan_res = run_term_fix("demo_book", rules, apply=False)
                self.assertEqual(scan_res["mode"], "scan")
                self.assertEqual(scan_res["total_replacements"], 3)
                self.assertEqual(scan_res["affected_pages"], [10, 15])
                self.assertEqual(scan_res["affected_pages_csv"], "10,15")
                # Dry-run não deve alterar o arquivo
                self.assertIn("papel", b_path.read_text(encoding="utf-8"))

                apply_res = run_term_fix("demo_book", rules, apply=True)
                self.assertEqual(apply_res["mode"], "apply")
                self.assertEqual(apply_res["total_replacements"], 3)
                b_after = json.loads(b_path.read_text(encoding="utf-8"))
                self.assertEqual(b_after["blocks"][0]["translated_text"], "Agregue por função.")
                self.assertEqual(b_after["blocks"][1]["translated_text"], "papel = 1")
                toc_after = json.loads(toc_path.read_text(encoding="utf-8"))
                self.assertEqual(toc_after[0]["title_pt_br"], "Dados por função")
                im_after = json.loads(im_path.read_text(encoding="utf-8"))
                self.assertEqual(im_after["images"][0]["regions"][0]["translated_text"], "POR FUNÇÃO")

    def test_inject_batch_glossary_hints_filters_per_batch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td)
            proj = work_root / "demo_book"
            (proj / "batches").mkdir(parents=True)
            (proj / "glossary.json").write_text(
                json.dumps(
                    {
                        "enforced_translations": {
                            "database": {"canonical_pt_br": "banco de dados", "forbidden_pt": {}},
                            "throughput": {"canonical_pt_br": "vazão", "forbidden_pt": {}},
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            b1 = proj / "batches" / "batch_001.json"
            b2 = proj / "batches" / "batch_002.json"
            b1.write_text(json.dumps({"blocks": [{"source_text": "Query the database fast."}]}, ensure_ascii=False), encoding="utf-8")
            b2.write_text(json.dumps({"blocks": [{"source_text": "Measure system throughput."}]}, ensure_ascii=False), encoding="utf-8")

            res = inject_batch_glossary_hints("demo_book", work_dir=work_root)
            self.assertEqual(res["batches_updated"], 2)
            self.assertEqual(json.loads(b1.read_text(encoding="utf-8"))["batch_glossary_hints"], {"database": "banco de dados"})
            self.assertEqual(json.loads(b2.read_text(encoding="utf-8"))["batch_glossary_hints"], {"throughput": "vazão"})

    def test_sync_duplicate_image_translations_propagates_master_to_clone_by_sha256(self) -> None:
        from src.image_pipeline import sync_duplicate_image_translations

        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td)
            imgs_dir = work_root / "demo_book" / "images"
            imgs_dir.mkdir(parents=True)
            png_bytes = b"\x89PNG\r\n\x1a\nIDENTICAL_CHART_CONTENT"
            (imgs_dir / "orig_xref_10.png").write_bytes(png_bytes)
            (imgs_dir / "orig_xref_20.png").write_bytes(png_bytes)

            manifest = {
                "book_id": "demo_book",
                "images": [
                    {
                        "xref": 10,
                        "pages": [153],
                        "original_file": "orig_xref_10.png",
                        "translated_file": "translated_xref_10.png",
                        "proof_file": "proof_xref_10.png",
                        "has_translatable_text": True,
                        "regions": [
                            {"region_id": "r01", "source_text": "Title", "translated_text": '<b><span style="color:#111">Título</span></b>'},
                            {"region_id": "r02", "source_text": "Sub", "translated_text": "Subtítulo"},
                        ],
                    },
                    {
                        "xref": 20,
                        "pages": [170],
                        "original_file": "orig_xref_20.png",
                        "translated_file": None,
                        "proof_file": None,
                        "has_translatable_text": False,
                        "regions": [],
                    },
                ],
            }
            mpath = imgs_dir / "images_manifest.json"
            mpath.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

            res = sync_duplicate_image_translations("demo_book", work_dir=work_root)
            self.assertEqual(res["duplicate_groups"], 1)
            self.assertEqual(res["clones_synced"], 1)
            self.assertEqual(res["synced_xrefs"], [20])

            updated = json.loads(mpath.read_text(encoding="utf-8"))
            clone = updated["images"][1]
            self.assertTrue(clone["has_translatable_text"])
            self.assertEqual(clone["translated_file"], "translated_xref_20.png")
            self.assertEqual(len(clone["regions"]), 2)
            self.assertEqual(clone["image_sha256"], updated["images"][0]["image_sha256"])

    def test_partition_and_save_batches_records_source_batch_sha256(self) -> None:
        from src.extractor_enrichment import partition_and_save_batches

        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            blocks = [
                {"id": "p1_b1", "page": 1, "type": "PROSE", "source_text": "First paragraph on page one."},
                {"id": "p1_b2", "page": 1, "type": "PROSE", "source_text": "Second paragraph on page one."},
            ]
            meta = partition_and_save_batches(blocks, bdir, candidate_terms=[])
            self.assertEqual(len(meta), 1)
            self.assertEqual(len(meta[0]["source_batch_sha256"]), 64)

    def test_compute_adaptive_ocr_scale_upscales_only_small_figures(self) -> None:
        from src.image_ocr_rapid import compute_adaptive_ocr_scale

        self.assertEqual(compute_adaptive_ocr_scale(600, 400), 2.0)
        self.assertEqual(compute_adaptive_ocr_scale(800, 500), 1.5)
        self.assertEqual(compute_adaptive_ocr_scale(1400, 900), 1.0)
        self.assertEqual(compute_adaptive_ocr_scale(80, 80), 1.0)  # ícone minúsculo não amplia

    def test_score_page_layout_confidence_flags_complex_overlapping_pages(self) -> None:
        from src.layout_vision import score_page_layout_confidence

        clean_blocks = [
            {"bbox": [72, 100, 540, 140], "source_text": "This is a clean normal prose paragraph on a simple page."},
            {"bbox": [72, 155, 540, 195], "source_text": "This is a second clean prose paragraph with no overlaps."},
        ]
        clean_res = score_page_layout_confidence(clean_blocks, page_width=612.0)
        self.assertEqual(clean_res["confidence"], 1.0)
        self.assertFalse(clean_res["needs_layout_vision"])

        dense_overlap = [
            {"bbox": [50 + (i % 5) * 90, 100 + (i // 5) * 18, 130 + (i % 5) * 90, 128 + (i // 5) * 18], "source_text": f"Val {i}"}
            for i in range(20)
        ]
        hard_res = score_page_layout_confidence(dense_overlap, page_width=612.0)
        self.assertTrue(hard_res["needs_layout_vision"])
        self.assertLess(hard_res["confidence"], 0.75)

    def test_merge_collinear_lines_merges_justified_words_without_trailing_spaces(self) -> None:
        from src.extractor_line_merge import _merge_collinear_lines

        raw_lines = [
            {"bbox": [120.0, 216.6, 142.4, 226.6], "spans": [{"text": "from", "font": "Times", "size": 10.0, "color": 0, "flags": 0}], "dir": (1.0, 0.0)},
            {"bbox": [150.8, 216.6, 172.2, 226.6], "spans": [{"text": "time", "font": "Times", "size": 10.0, "color": 0, "flags": 0}], "dir": (1.0, 0.0)},
            {"bbox": [180.6, 216.6, 191.8, 226.6], "spans": [{"text": "to", "font": "Times", "size": 10.0, "color": 0, "flags": 0}], "dir": (1.0, 0.0)},
            {"bbox": [200.2, 216.6, 224.6, 226.6], "spans": [{"text": "time,", "font": "Times", "size": 10.0, "color": 0, "flags": 0}], "dir": (1.0, 0.0)},
        ]
        merged = _merge_collinear_lines(raw_lines)
        self.assertEqual(len(merged), 1)
        txt = "".join(s["text"] for s in merged[0]["spans"])
        self.assertEqual(txt, "from time to time,")

    def test_normalize_ligatures_fixes_manning_x82_fl(self) -> None:
        from src.pdf_extractor import normalize_extracted_pdf_ligatures

        self.assertEqual(normalize_extracted_pdf_ligatures("Data Work\x82ows"), "Data Workflows")


if __name__ == "__main__":
    unittest.main()
