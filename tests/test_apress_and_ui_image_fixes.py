"""Testes de regressão para extração /ActualText (Apress/Springer), Sumário com pontilhados e segmentação/apagamento de screenshots de UI."""
import unittest
import cv2
import numpy as np
import pymupdf

from src.classifier import classify_block
from src.config import PDF_DICT_TEXT_FLAGS, PDF_EXTRACT_TEXT_FLAGS
from src.extractor_geometry import _segment_block_into_logical_paragraphs
from src.image_editor import _surgical_erase_region
from src.image_pipeline import (
    compute_structural_border_mask,
    merge_ocr_regions_inside_closed_boxes,
)
from src.pdf_extractor import _normalize_broken_smallcaps_line


class TestApressActualTextAndTOC(unittest.TestCase):
    def test_extract_flags_ignore_actualtext(self):
        ignore_flag = getattr(pymupdf, "TEXT_IGNORE_ACTUALTEXT", 0)
        if ignore_flag:
            self.assertTrue(bool(PDF_EXTRACT_TEXT_FLAGS & ignore_flag))
            self.assertTrue(bool(PDF_DICT_TEXT_FLAGS & ignore_flag))

    def test_normalize_broken_smallcaps_running_headers(self):
        cases = [
            ("abouT The auThors", "ABOUT THE AUTHORS"),
            ("Table of ConTenTs", "TABLE OF CONTENTS"),
            ("Chapter 17  Data Warehousing With DatabriCks sQL", "CHAPTER 17  DATA WAREHOUSING WITH DATABRICKS SQL"),
            ("Chapter 8  Lakebase: the OLtp engine fOr inteLLigent appLiCatiOns", "CHAPTER 8  LAKEBASE: THE OLTP ENGINE FOR INTELLIGENT APPLICATIONS"),
        ]
        for raw, expected in cases:
            ln = {
                "bbox": [36.0, 51.8, 350.0, 63.3],
                "spans": [{"text": raw, "size": 10.0}],
            }
            _normalize_broken_smallcaps_line(ln)
            self.assertEqual(ln["spans"][0]["text"], expected)

        # Body line (y >= 85) with normal CamelCase must NOT be uppercased
        body_ln = {
            "bbox": [36.0, 120.0, 350.0, 132.0],
            "spans": [{"text": "Using PyTorch and MLflow with OpenAI", "size": 11.0}],
        }
        _normalize_broken_smallcaps_line(body_ln)
        self.assertEqual(body_ln["spans"][0]["text"], "Using PyTorch and MLflow with OpenAI")

    def test_classifier_does_not_mark_bel_bs_headings_as_math(self):
        for heading in ("Pre-Training\x07", "Conclusion\x08", "\x07Custom LLM", "What Is Ray?\x08"):
            spans = [{"text": heading, "font": "HelveticaNeueLTStd-BdCn", "flags": 16, "size": 14.0}]
            self.assertEqual(classify_block(spans, heading), "PROSE")

    def test_toc_dotted_leader_lines_split_into_separate_blocks(self):
        raw_block = {
            "lines": [
                {
                    "bbox": [45.5, 75.4, 450.0, 88.2],
                    "dir": (1.0, 0.0),
                    "spans": [{"text": "Retrieval-Augmented Generation (RAG) .................................. 25", "size": 11.0, "font": "HelveticaNeue", "flags": 4, "color": 0}],
                },
                {
                    "bbox": [60.0, 93.4, 450.0, 106.2],
                    "dir": (1.0, 0.0),
                    "spans": [{"text": "Metadata Filtering .................................................... 28", "size": 11.0, "font": "HelveticaNeue", "flags": 4, "color": 0}],
                },
                {
                    "bbox": [60.0, 111.4, 450.0, 124.2],
                    "dir": (1.0, 0.0),
                    "spans": [{"text": "Conclusion ............................................................ 35", "size": 11.0, "font": "HelveticaNeue", "flags": 4, "color": 0}],
                },
            ]
        }
        groups = _segment_block_into_logical_paragraphs(raw_block)
        self.assertEqual(len(groups), 3)


class TestUIImageBorderMaskAndCardMerger(unittest.TestCase):
    def test_structural_mask_does_not_protect_bold_dark_letters_in_word(self):
        # Synthetic high-res white canvas with bold dark letters forming a word (like 'Create vector')
        img = np.full((200, 600, 3), 255, dtype=np.uint8)
        cv2.putText(img, "Create vector search", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 4, cv2.LINE_AA)
        sm, _ = compute_structural_border_mask(img)
        # None of the bold letters in the word should be flagged as structural border/badge!
        word_sm = sm[40:95, 25:460]
        self.assertLess(float(word_sm.mean()), 0.005)

    def test_surgical_erase_wipes_floating_internal_dark_blob_even_in_structural_mask(self):
        img = np.full((100, 200, 3), 255, dtype=np.uint8)
        # Draw a dark floating letter-like blob strictly inside bbox [20, 20, 180, 80]
        img[40:60, 80:100] = (20, 20, 20)
        # Draw a real box border along the left edge touching ROI boundary
        img[10:90, 17:20] = (180, 180, 180)
        fake_sm = np.zeros((100, 200), dtype=bool)
        fake_sm[40:60, 80:100] = True  # mistakenly marked internal dark blob
        fake_sm[10:90, 17:20] = True   # real border touching ROI edge

        reg = {"bbox": [20, 20, 180, 80], "bg_color": "#ffffff", "bg_std": 0.0, "bg_type": "solid"}
        _surgical_erase_region(img, reg, structural_mask=fake_sm)
        # The floating dark blob inside bbox MUST be completely erased to white!
        self.assertTrue(np.all(img[40:60, 80:100] == 255))
        # The real border on the edge MUST be preserved!
        self.assertTrue(np.all(img[40:60, 17:20] == 180))

    def test_closed_box_merger_does_not_collapse_ui_card_with_blue_button(self):
        img = np.full((320, 500, 3), 255, dtype=np.uint8)
        # Draw outer card border [20, 20, 480, 300]
        cv2.rectangle(img, (20, 20), (480, 300), (200, 200, 200), 2)
        # Draw blue filled 'Build' button at bottom-right [380, 230, 460, 280]
        cv2.rectangle(img, (380, 230), (460, 280), (36, 100, 164), -1)
        sm = np.zeros((320, 500), dtype=bool)
        sm[20:22, 20:480] = True
        sm[298:300, 20:480] = True
        sm[20:300, 20:22] = True
        sm[20:300, 478:480] = True

        regions = [
            {"region_id": "r01", "source_text": "Information Extraction", "bbox": [80, 40, 320, 72], "line_count": 1, "rotation": 0, "bg_color": "#ffffff", "fg_color": "#111111"},
            {"region_id": "r02", "source_text": "Extract key info from docs", "bbox": [40, 100, 420, 170], "line_count": 3, "rotation": 0, "bg_color": "#ffffff", "fg_color": "#555555"},
            {"region_id": "r03", "source_text": "Build", "bbox": [392, 244, 448, 268], "line_count": 1, "rotation": 0, "bg_color": "#2464a4", "fg_color": "#ffffff"},
        ]
        merged = merge_ocr_regions_inside_closed_boxes(img, regions, structural_mask=sm)
        self.assertEqual(len(merged), 3)


if __name__ == "__main__":
    unittest.main()
