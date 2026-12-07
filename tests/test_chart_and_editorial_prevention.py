import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from src.font_manager import get_pillow_font_path
from src.image_auditor import _check_manifest_region_issues
from src.image_editor import _fit_and_draw_region_text
from src.image_inpaint import (
    _ensure_contrasting_rgb,
    _parse_styled_segments,
    _surgical_erase_region,
)
from src.image_ocr_rapid import _detect_inline_word_colors, _merge_horizontal_rapidocr_segments
from src.image_text_fit import _compute_region_font_fit
from src.typesetter_geometry import extract_page_vector_obstacles
from src.verifier_pdf_scans import scan_compiled_pdf_for_emptied_colored_boxes


class TestChartAndEditorialPrevention(unittest.TestCase):
    def test_parse_styled_segments_nested_bold_and_color(self) -> None:
        line = 'Grupo: <b><span style="color:#338473">Mais da metade</span></b> dos <b>alunos</b>'
        segs = _parse_styled_segments(line, (20, 20, 20), default_bold=False, bg_rgb=(255, 255, 255))
        self.assertEqual(len(segs), 4)
        self.assertEqual(segs[0], ("Grupo: ", (20, 20, 20), False))
        self.assertEqual(segs[1][0], "Mais da metade")
        self.assertTrue(segs[1][2])
        # Preserva matiz verde-petróleo (G > R)
        self.assertGreater(segs[1][1][1], segs[1][1][0] + 25)
        self.assertEqual(segs[2], (" dos ", (20, 20, 20), False))
        self.assertEqual(segs[3], ("alunos", (20, 20, 20), True))

    def test_ensure_contrasting_rgb_preserves_data_ink_teal_and_blue(self) -> None:
        teal = _ensure_contrasting_rgb((34, 189, 190), (255, 255, 255))
        blue = _ensure_contrasting_rgb((34, 179, 232), (255, 255, 255))
        # Não pode colapsar para cinza/preto neutro — precisa manter saturação cromática
        self.assertGreater(max(teal) - min(teal), 60)
        self.assertGreater(teal[1], teal[0] + 40)
        self.assertGreater(max(blue) - min(blue), 60)
        self.assertGreater(blue[2], blue[0] + 40)

    def test_surgical_erase_removes_large_bold_colored_letters_without_ghosts(self) -> None:
        img = Image.new("RGB", (500, 140), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = ImageFont.truetype(get_pillow_font_path("sans", bold=True), 64)
        purple = (102, 51, 128)
        draw.text((20, 30), "I don't feel like I'm", font=font, fill=purple)
        arr = np.array(img)
        erased = arr.copy()
        _surgical_erase_region(
            erased,
            {
                "bbox": [10, 20, 490, 120],
                "bg_color": "#ffffff",
                "fg_color": "#663380",
                "bg_type": "solid",
            },
            structural_mask=None,
        )
        # Nenhum pixel roxo fantasma (I/l) deve sobrar dentro da região apagada
        roi = erased[20:120, 10:490]
        non_white = np.any(roi < 230, axis=2)
        self.assertLess(int(non_white.sum()), 15)

    def test_horizontal_axis_ticks_distributed_across_full_width(self) -> None:
        img = Image.new("RGB", (900, 80), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        region = {
            "region_id": "r01",
            "bbox": [40, 20, 860, 52],
            "source_text": "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC",
            "translated_text": "JAN FEV MAR ABR MAI JUN JUL AGO SET OUT NOV DEZ",
            "bg_color": "#ffffff",
            "fg_color": "#222222",
            "align": "center",
            "line_count": 1,
            "rotation": 0,
        }
        drawn_box = _fit_and_draw_region_text(img, draw, region)
        self.assertIsNotNone(drawn_box)
        # Deve cobrir quase toda a largura do eixo [40..860] em vez de aglomerar no centro
        self.assertLessEqual(drawn_box[0], 60)
        self.assertGreaterEqual(drawn_box[2], 840)

    def test_compute_region_font_fit_ignores_skipped_vertical_siblings(self) -> None:
        img = Image.new("RGB", (1000, 400), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        main_reg = {
            "region_id": "r01",
            "bbox": [10, 20, 960, 260],
            "source_text": "Title line one",
            "translated_text": "Título linha um\nTítulo linha dois",
            "line_count": 2,
            "rotation": 0,
            "align": "left",
        }
        skipped_sibling = {
            "region_id": "r02",
            "bbox": [10, 140, 950, 250],
            "source_text": "Title line two",
            "translated_text": "Título linha dois",
            "skip_region": True,
            "line_count": 1,
            "rotation": 0,
        }
        fit_with_skip = _compute_region_font_fit(
            draw, (1000, 400), main_reg, all_regions=[main_reg, skipped_sibling]
        )
        fit_alone = _compute_region_font_fit(draw, (1000, 400), main_reg, all_regions=[main_reg])
        self.assertIsNotNone(fit_with_skip)
        self.assertIsNotNone(fit_alone)
        # A região ignorada (skip_region=True) não pode encolher a fonte do título consolidado
        self.assertEqual(fit_with_skip[0].size, fit_alone[0].size)

    def test_merge_horizontal_segments_does_not_swallow_legend_circle_o(self) -> None:
        img = np.full((100, 600, 3), 255, dtype=np.uint8)
        segs = [
            {"text": "TARGET", "x1": 20, "y1": 30, "x2": 110, "y2": 58, "fg_color": "#333333", "bg_color": "#ffffff"},
            {"text": "O", "x1": 122, "y1": 30, "x2": 144, "y2": 58, "fg_color": "#333333", "bg_color": "#ffffff"},
            {"text": "CLOSED", "x1": 156, "y1": 30, "x2": 260, "y2": 58, "fg_color": "#333333", "bg_color": "#ffffff"},
        ]
        merged = _merge_horizontal_rapidocr_segments(segs, img, structural_mask=None)
        self.assertEqual(len(merged), 3)

    def test_detect_inline_word_colors_and_bold(self) -> None:
        img = Image.new("RGB", (900, 90), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        f_reg = ImageFont.truetype(get_pillow_font_path("sans", bold=False), 40)
        f_bold = ImageFont.truetype(get_pillow_font_path("sans", bold=True), 40)
        x = 20
        for txt, font, col in [
            ("More ", f_bold, (51, 132, 115)),
            ("than ", f_bold, (51, 132, 115)),
            ("half ", f_bold, (51, 132, 115)),
            ("of ", f_reg, (30, 30, 30)),
            ("recent ", f_reg, (30, 30, 30)),
            ("alumni", f_reg, (30, 30, 30)),
        ]:
            draw.text((x, 20), txt, font=font, fill=col)
            x += int(draw.textlength(txt, font=font))
        out = _detect_inline_word_colors(
            np.array(img),
            [15, 15, x + 10, 75],
            "More than half of recent alumni",
            "#1e1e1e",
            "#ffffff",
            detect_inline_bold=True,
        )
        self.assertIn("<span style=\"color:#", out)
        self.assertIn("More than half", out)
        self.assertNotIn("<span style=\"color:#", out.split("of recent alumni")[1] if "of recent alumni" in out else "")

    def test_extract_page_vector_obstacles_includes_inline_qr_image(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=500, height=700)
        qr_img = Image.new("RGB", (60, 60), (0, 120, 100))
        with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
            qr_img.save(tmp.name)
            page.insert_image(pymupdf.Rect(380, 480, 452, 552), filename=tmp.name)
            obstacles = extract_page_vector_obstacles(page)
        doc.close()
        has_qr_left_wall = any(abs(o.x0 - 378.0) <= 2.0 and o.y0 <= 482.0 and o.y1 >= 550.0 for o in obstacles)
        self.assertTrue(has_qr_left_wall)

    def test_image_auditor_flags_injected_bullets(self) -> None:
        reg = {
            "region_id": "r03",
            "source_text": "Not looking Passively searching Actively looking",
            "translated_text": "Não busca • Busca passiva • Busca ativa",
        }
        res = _check_manifest_region_issues(330, [79], reg)
        self.assertEqual(len(res["injected_bullets"]), 1)
        self.assertEqual(res["injected_bullets"][0]["bullet_count"], 2)

    def test_compute_region_font_fit_preserves_span_tags_when_all_caps(self) -> None:
        img = Image.new("RGB", (1200, 120), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        reg = {
            "region_id": "r01",
            "bbox": [20, 20, 1180, 90],
            "source_text": "MARKET MODEL: REASSESS TARGET",
            "translated_text": 'Modelo: <span style="color:#3a76c4">reavaliar meta</span> ou <b>mudar</b>',
            "all_caps": True,
            "line_count": 1,
            "rotation": 0,
        }
        fit = _compute_region_font_fit(draw, (1200, 120), reg)
        self.assertIsNotNone(fit)
        joined = " ".join(fit[1])
        self.assertIn('<span style="color:#3a76c4">REAVALIAR META</span>', joined)
        self.assertIn("<b>MUDAR</b>", joined)

    def test_scan_emptied_colored_boxes_catches_blank_key_lessons_box(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig_p = Path(td) / "orig.pdf"
            comp_bad_p = Path(td) / "comp_bad.pdf"
            comp_ok_p = Path(td) / "comp_ok.pdf"

            for path, include_text in [(orig_p, True), (comp_bad_p, False), (comp_ok_p, True)]:
                doc = pymupdf.open()
                p = doc.new_page(width=500, height=700)
                box = pymupdf.Rect(60, 380, 440, 560)
                p.draw_rect(box, color=None, fill=(0.30, 0.58, 0.52))
                if include_text:
                    p.insert_text((90, 420), "key lessons - design should be invisible", fontsize=14, color=(1, 1, 1))
                doc.save(str(path))
                doc.close()

            bad_hits = scan_compiled_pdf_for_emptied_colored_boxes(orig_p, comp_bad_p)
            ok_hits = scan_compiled_pdf_for_emptied_colored_boxes(orig_p, comp_ok_p)
            self.assertEqual(len(bad_hits), 1)
            self.assertEqual(bad_hits[0]["page"], 1)
            self.assertEqual(len(ok_hits), 0)

    def test_check_pt_br_editorial_format_flags_ampm_and_dot_pct_outside_code(self) -> None:
        from src.verifier_linguistics import check_pt_br_editorial_format

        w_bad = check_pt_br_editorial_format("O sistema caiu às 9:53am com perda de 0.6% no total.")
        self.assertEqual(len(w_bad), 2)
        w_code = check_pt_br_editorial_format('No código <c id="c1">0.6% 9:53am</c> ficou em 0,6% às 9h53.')
        self.assertEqual(w_code, [])

    def test_detect_multi_color_missing_span_on_bicolor_vs_monochrome_text(self) -> None:
        from src.image_auditor import detect_multi_color_missing_span

        # Imagem BGR: fundo branco com 1 bloco preto à esquerda e 1 bloco azul à direita
        bicolor = np.full((80, 400, 3), 255, dtype=np.uint8)
        bicolor[20:55, 30:140] = (20, 20, 20)
        bicolor[20:55, 190:310] = (200, 100, 30)  # BGR azul
        hit = detect_multi_color_missing_span(bicolor, [10, 10, 360, 70])
        self.assertIsNotNone(hit)
        self.assertGreaterEqual(hit["rgb_distance"], 80)

        mono = np.full((80, 400, 3), 255, dtype=np.uint8)
        mono[20:55, 30:140] = (20, 20, 20)
        mono[20:55, 190:310] = (25, 25, 25)
        self.assertIsNone(detect_multi_color_missing_span(mono, [10, 10, 360, 70]))

    def test_is_suspicious_center_align_flags_left_anchored_prose(self) -> None:
        from src.image_auditor import is_suspicious_center_align

        left_anchored = {
            "align": "center",
            "rotation": 0,
            "bbox": [40, 100, 620, 160],
            "translated_text": "O treinamento melhorou o conhecimento dos participantes",
        }
        self.assertTrue(is_suspicious_center_align(left_anchored, img_width=1000))

        truly_centered = {
            "align": "center",
            "rotation": 0,
            "bbox": [200, 100, 800, 160],
            "translated_text": "O treinamento melhorou o conhecimento dos participantes",
        }
        self.assertFalse(is_suspicious_center_align(truly_centered, img_width=1000))

    def test_detect_zero_regions_top_text_catches_slide_title(self) -> None:
        from src.image_auditor import detect_zero_regions_top_text

        slide = np.full((800, 1200, 3), 255, dtype=np.uint8)
        # Simula 10 letras escuras no topo (y=40..100)
        for i in range(10):
            x0 = 80 + i * 50
            slide[40:100, x0:x0 + 25] = (15, 15, 15)
        bb = detect_zero_regions_top_text(slide)
        self.assertIsNotNone(bb)
        self.assertLess(bb[1], 100)

        blank = np.full((800, 1200, 3), 255, dtype=np.uint8)
        self.assertIsNone(detect_zero_regions_top_text(blank))

    def test_splice_pages_into_pdf_preserves_toc_and_metadata(self) -> None:
        from src.pdf_postprocess import splice_pages_into_pdf

        with tempfile.TemporaryDirectory() as td:
            target_p = Path(td) / "target.pdf"
            patch_p = Path(td) / "patch.pdf"

            d1 = pymupdf.open()
            for idx in range(1, 4):
                pg = d1.new_page(width=400, height=500)
                pg.insert_text((50, 100), f"ORIGINAL_PAGE_{idx}", fontsize=14)
            d1.set_toc([[1, "Capitulo 1", 1], [1, "Capitulo 2", 2], [1, "Capitulo 3", 3]])
            d1.set_metadata({"title": "Livro Teste PT-BR", "author": "Autor"})
            d1.save(str(target_p))
            d1.close()

            d2 = pymupdf.open()
            for idx in range(1, 4):
                pg = d2.new_page(width=400, height=500)
                pg.insert_text((50, 100), f"PATCHED_PAGE_{idx}", fontsize=14)
            d2.save(str(patch_p))
            d2.close()

            res = splice_pages_into_pdf(target_p, patch_p, [2])
            self.assertEqual(res["patched_pages"], [2])
            self.assertEqual(res["toc_entries"], 3)

            out = pymupdf.open(str(target_p))
            try:
                self.assertIn("ORIGINAL_PAGE_1", out[0].get_text())
                self.assertIn("PATCHED_PAGE_2", out[1].get_text())
                self.assertIn("ORIGINAL_PAGE_3", out[2].get_text())
                self.assertEqual(len(out.get_toc()), 3)
                self.assertEqual(out.metadata.get("title"), "Livro Teste PT-BR")
            finally:
                out.close()


if __name__ == "__main__":
    unittest.main()
