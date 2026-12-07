"""Testes de regressão para blocos de código Type3, anotações #A-#D, collinear merge, TM atômica e guarda de PDF vazio."""
import json
from pathlib import Path
import tempfile
import unittest

from src.classifier import classify_block
from src.extractor_geometry import _segment_block_into_logical_paragraphs
from src.extractor_line_merge import _merge_collinear_lines
from src.tm_store import _atomic_write_json
from src.verifier_pdf_scans import (
    _scan_compiled_pdf_for_english_leaks,
    scan_compiled_pdf_for_emptied_colored_boxes,
    scan_compiled_pdf_for_glyph_overlaps,
    scan_compiled_pdf_for_layout_collisions,
    scan_compiled_pdf_for_margin_overflows,
    scan_compiled_pdf_for_missing_rendered_blocks,
    scan_compiled_pdf_for_vector_text_overlaps,
    verify_internal_pdf_links,
)


class TestType3CodeAndPatchGuards(unittest.TestCase):
    def test_type3_python_listing_classified_as_code_block(self):
        text = (
            "# Process JSON\n"
            "rows = []\n"
            "for order in orders:\n"
            "    ax.set_xlabel('Play number')"
        )
        spans = [
            {"text": "# Process JSON", "font": "Type3 (811 0 R)", "size": 8.0, "flags": 0},
            {"text": "rows = []", "font": "Type3 (811 0 R)", "size": 8.0, "flags": 0},
            {"text": "for order in orders:", "font": "Type3 (811 0 R)", "size": 8.0, "flags": 0},
            {"text": "ax.set_xlabel('Play number')", "font": "Type3 (811 0 R)", "size": 8.0, "flags": 0},
        ]
        self.assertEqual(classify_block(spans, text), "CODE_BLOCK")

    def test_type3_prose_with_from_class_not_misclassified_as_code(self):
        text = "Results from the class return higher accuracy on test data."
        spans = [{"text": text, "font": "Type3 (12 0 R)", "size": 9.5, "flags": 0}]
        self.assertNotEqual(classify_block(spans, text), "CODE_BLOCK")

    def test_type3_pure_math_remains_math_block(self):
        text = "∑ x_i = 0"
        spans = [{"text": text, "font": "Type3 (10 0 R)", "size": 10.0, "flags": 0}]
        self.assertEqual(classify_block(spans, text), "MATH_BLOCK")

    def test_type3_indented_code_lines_stay_grouped_together(self):
        raw_block = {
            "bbox": [74.0, 100.0, 320.0, 134.0],
            "lines": [
                {
                    "bbox": [74.0, 100.0, 200.0, 109.0],
                    "spans": [{"text": "for order in orders:", "font": "Type3 (811 0 R)", "size": 8.0, "flags": 0, "color": 0, "bbox": [74.0, 100.0, 200.0, 109.0]}],
                },
                {
                    "bbox": [90.0, 112.0, 240.0, 121.0],
                    "spans": [{"text": "if order['status'] != 'canceled':", "font": "Type3 (811 0 R)", "size": 8.0, "flags": 0, "color": 0, "bbox": [90.0, 112.0, 240.0, 121.0]}],
                },
                {
                    "bbox": [106.0, 124.0, 260.0, 133.0],
                    "spans": [{"text": "rows.append(order)", "font": "Type3 (811 0 R)", "size": 8.0, "flags": 0, "color": 0, "bbox": [106.0, 124.0, 260.0, 133.0]}],
                },
            ],
        }
        groups = _segment_block_into_logical_paragraphs(raw_block)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 3)

    def test_manning_callout_annotations_split_into_separate_groups(self):
        raw_block = {
            "bbox": [74.0, 300.0, 340.0, 333.0],
            "lines": [
                {
                    "bbox": [74.0, 300.0, 320.0, 310.0],
                    "spans": [{"text": "#A Add X/Y axis labels and a descriptive title", "font": "FranklinGothic-Medium", "size": 8.0, "flags": 0, "color": 0, "bbox": [74.0, 300.0, 320.0, 310.0]}],
                },
                {
                    "bbox": [74.0, 311.5, 340.0, 321.5],
                    "spans": [{"text": "#B Display a legend and grid lines to guide the eye", "font": "FranklinGothic-Medium", "size": 8.0, "flags": 0, "color": 0, "bbox": [74.0, 311.5, 340.0, 321.5]}],
                },
                {
                    "bbox": [74.0, 323.0, 310.0, 333.0],
                    "spans": [{"text": "#C Fix the Y-axis from 0 to 11 for clarity", "font": "FranklinGothic-Medium", "size": 8.0, "flags": 0, "color": 0, "bbox": [74.0, 323.0, 310.0, 333.0]}],
                },
            ],
        }
        groups = _segment_block_into_logical_paragraphs(raw_block)
        self.assertEqual(len(groups), 3)

    def test_collinear_merge_below_9_2pt_requires_trailing_space_for_wide_gap(self):
        # Dois rótulos separados em 8.5pt (<= 9.2pt) sem espaço à direita (gap = 8.0pt > 3.2pt) NÃO devem fundir
        no_space_lines = [
            {
                "bbox": [100.0, 100.0, 150.0, 109.5],
                "dir": (1.0, 0.0),
                "spans": [{"text": "ColumnA", "font": "Helvetica", "size": 8.5, "color": 0, "flags": 0}],
            },
            {
                "bbox": [158.0, 100.0, 210.0, 109.5],
                "dir": (1.0, 0.0),
                "spans": [{"text": "ColumnB", "font": "Helvetica", "size": 8.5, "color": 0, "flags": 0}],
            },
        ]
        merged_no_space = _merge_collinear_lines(no_space_lines)
        self.assertEqual(len(merged_no_space), 2)

        # Com espaço à direita no texto justificado em 8.5pt (gap = 8.0pt <= 10.2pt), DEVE fundir
        justified_lines = [
            {
                "bbox": [100.0, 100.0, 150.0, 109.5],
                "dir": (1.0, 0.0),
                "spans": [{"text": "justified ", "font": "Helvetica", "size": 8.5, "color": 0, "flags": 0}],
            },
            {
                "bbox": [158.0, 100.0, 210.0, 109.5],
                "dir": (1.0, 0.0),
                "spans": [{"text": "word", "font": "Helvetica", "size": 8.5, "color": 0, "flags": 0}],
            },
        ]
        merged_justified = _merge_collinear_lines(justified_lines)
        self.assertEqual(len(merged_justified), 1)

    def test_all_pdf_scanners_handle_empty_or_missing_file_safely(self):
        with tempfile.TemporaryDirectory() as td:
            empty_pdf = Path(td) / "empty.pdf"
            empty_pdf.write_bytes(b"")
            missing_pdf = Path(td) / "missing.pdf"

            for target in (empty_pdf, missing_pdf):
                self.assertEqual(_scan_compiled_pdf_for_english_leaks(target), [])
                self.assertEqual(scan_compiled_pdf_for_glyph_overlaps(target), [])
                self.assertEqual(scan_compiled_pdf_for_margin_overflows(target), [])
                self.assertEqual(scan_compiled_pdf_for_vector_text_overlaps(target), [])
                self.assertEqual(scan_compiled_pdf_for_missing_rendered_blocks(target, []), [])
                self.assertEqual(
                    scan_compiled_pdf_for_layout_collisions(target, target, []),
                    {"callout_badge_collisions": [], "block_bbox_overlaps": []},
                )
                self.assertEqual(scan_compiled_pdf_for_emptied_colored_boxes(target, target), [])
                self.assertEqual(
                    verify_internal_pdf_links(target),
                    {"total_internal_links": 0, "broken_internal_links": [], "total_toc_bookmarks": 0, "broken_toc_bookmarks": []},
                )

    def test_atomic_write_json_persists_cleanly_without_leftover_tmp(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "global_tm_cache.json"
            payload = {"Hello": "Olá", "Chapter 1": "Capítulo 1"}
            _atomic_write_json(target, payload)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), payload)
            leftovers = list(Path(td).glob("*.tmp"))
            self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
