"""
Suite de testes de integração "Golden Fixtures" (ADR-010):
Valida ponta a ponta as proteções permanentes do motor contra os erros sistêmicos observados em produção:
1. Detecção automática do perfil editorial Apress/Springer (`profiles/apress.json`).
2. Extração de tabelas *booktabs* (sem grades verticais e com células mescladas/colspan) sem colapso de colunas.
3. Auditor diferencial `source_pdf × compiled_pdf` para cabeçalhos mutilados (`BOU HE HORS`) e títulos curtos (`Pre-Training`, `Conclusion`, `What Is Ray?`).
4. Cura pós-apagamento de tinta fantasma (`_heal_floating_ghost_ink`) preservando bordas e ícones coloridos.
5. Detector de destruição de botões/widgets coloridos de UI (`check_rendered_image_visual_integrity`).
6. Cobertura automática de mini-ícones raster inline (<= 24×24pt) dentro de parágrafos `PROSE` no build.
7. Preflight de saúde da extração (`_compute_extraction_health`).
"""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from src.editorial_polisher import polish_editorial_pt_br
from src.extractor_geometry import extract_page_table_regions
from src.glossary_enforcer import DEFAULT_ENFORCED_TRANSLATIONS, enforce_glossary_on_block
from src.image_auditor import check_rendered_image_visual_integrity
from src.image_editor import _heal_floating_ghost_ink
from src.image_pipeline import (
    _sample_region_colors,
    classify_diagram_image_kind,
    merge_ocr_regions_inside_closed_boxes,
)
from src.pdf_extractor import _compute_extraction_health
from src.publisher_profiles import detect_publisher_profile, list_publisher_profiles
from src.verifier import (
    check_prose_figure_ui_coherence,
    scan_compiled_pdf_for_heading_and_header_defects,
    scan_compiled_pdf_for_missing_rendered_blocks,
)


class TestGoldenRegressionSuite(unittest.TestCase):
    def test_apress_publisher_profile_auto_detected(self) -> None:
        self.assertIn("apress", list_publisher_profiles())
        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "apress_sample.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=504, height=720)
            page.insert_text((54, 100), "Databricks Data Intelligence Platform", fontsize=16)
            page.insert_text((54, 140), "Published by Apress Media LLC, part of Springer Nature.", fontsize=10)
            page.insert_text((54, 160), "All rights are reserved by the Publisher.", fontsize=10)
            doc.save(str(pdf_path))
            doc.close()

            prof = detect_publisher_profile(pdf_path)
            self.assertEqual(prof["profile_id"], "apress")
            self.assertTrue(prof["layout_rules"].get("ignore_actualtext"))
            self.assertTrue(prof["layout_rules"].get("booktabs_tables"))

    def test_booktabs_table_with_colspan_extracts_distinct_columns(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=504, height=720)
        # Réguas horizontais estilo booktabs (sem nenhuma linha vertical)
        page.draw_line((54, 95), (454, 95), width=1.0)
        page.draw_line((54, 130), (454, 130), width=0.6)
        page.draw_line((54, 230), (454, 230), width=1.0)
        # Cabeçalho + 3 linhas de 3 colunas bem definidas
        rows = [
            (110, ("Feature", "App Authorization", "User Authorization")),
            (150, ("Identity", "Service principal", "End user identity")),
            (180, ("Data View", "Uniform for all", "Personalized view")),
            (210, ("Policy", "No row filters", "Enforces RLS/ABAC")),
        ]
        xs = (54, 140, 300)
        for y, vals in rows:
            for x, txt in zip(xs, vals):
                page.insert_text((x, y), txt, fontsize=10)

        regions = extract_page_table_regions(page)
        doc.close()
        self.assertGreaterEqual(len(regions), 1)
        cols = regions[0]["col_bounds"]
        self.assertGreaterEqual(len(cols), 3)
        # Nenhuma coluna pode invadir/engolir a largura inteira da tabela
        for x0, x1 in cols:
            self.assertLess(x1 - x0, 260.0)
        for i in range(len(cols) - 1):
            self.assertLessEqual(cols[i][1], cols[i + 1][0] + 6.0)

    def test_heading_and_header_differential_detector_catches_defects(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_pdf = Path(td) / "src.pdf"
            bad_pdf = Path(td) / "bad.pdf"
            good_pdf = Path(td) / "good.pdf"

            # Original em inglês
            d_src = pymupdf.open()
            p1 = d_src.new_page(width=504, height=720)
            p1.insert_text((54, 58), "ABOUT THE AUTHORS", fontsize=9.5)
            p1.insert_text((54, 160), "Pre-Training", fontsize=15)
            p1.insert_text((54, 260), "What Is Ray?", fontsize=14)
            p1.insert_text((54, 360), "Conclusion", fontsize=15)
            d_src.save(str(src_pdf))
            d_src.close()

            # PDF traduzido com defeitos reais (cabeçalho mutilado + 3 títulos curtos não traduzidos)
            d_bad = pymupdf.open()
            p2 = d_bad.new_page(width=504, height=720)
            p2.insert_text((54, 58), "BOU HE HORS", fontsize=9.5)
            p2.insert_text((54, 160), "Pre-Training", fontsize=15)
            p2.insert_text((54, 260), "What Is Ray?", fontsize=14)
            p2.insert_text((54, 360), "Conclusion", fontsize=15)
            d_bad.save(str(bad_pdf))
            d_bad.close()

            # PDF traduzido limpo em PT-BR
            d_good = pymupdf.open()
            p3 = d_good.new_page(width=504, height=720)
            p3.insert_text((54, 58), "SOBRE OS AUTORES", fontsize=9.5)
            p3.insert_text((54, 160), "Pré-Treinamento", fontsize=15)
            p3.insert_text((54, 260), "O que é o Ray?", fontsize=14)
            p3.insert_text((54, 360), "Conclusão", fontsize=15)
            d_good.save(str(good_pdf))
            d_good.close()

            bad_res = scan_compiled_pdf_for_heading_and_header_defects(src_pdf, bad_pdf)
            self.assertEqual(bad_res["broken_running_headers_count"], 1)
            self.assertEqual(bad_res["untranslated_headings_count"], 3)

            good_res = scan_compiled_pdf_for_heading_and_header_defects(src_pdf, good_pdf)
            self.assertEqual(good_res["broken_running_headers_count"], 0)
            self.assertEqual(good_res["untranslated_headings_count"], 0)

    def test_ghost_ink_post_erasure_healer_removes_floating_dark_remnants(self) -> None:
        roi = np.full((40, 120, 3), 255, dtype=np.uint8)
        bg = np.array([255, 255, 255], dtype=np.float32)
        # Borda esquerda conectada (deve ser preservada)
        roi[:, 0:2] = (40, 40, 40)
        # Quadrado azul saturado interno (ícone/legenda: deve ser preservado)
        roi[14:26, 16:28] = (20, 100, 220)
        # Glifo fantasma escuro flutuante no meio (baixa saturação, sem tocar borda: DEVE ser apagado)
        roi[14:26, 60:72] = (30, 30, 30)

        healed = _heal_floating_ghost_ink(roi, bg)
        self.assertGreater(healed, 0)
        # Glifo fantasma virou branco
        self.assertGreater(float(roi[16:24, 62:70].mean()), 250.0)
        # Borda esquerda intacta
        self.assertLess(float(roi[10:30, 0:2].mean()), 60.0)
        # Quadrado azul saturado intacto
        self.assertGreater(int(roi[20, 22, 2]) - int(roi[20, 22, 0]), 150)

    def test_ui_widget_loss_auditor_detects_vanished_blue_button(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig_p = Path(td) / "orig.png"
            broken_p = Path(td) / "broken.png"
            ok_p = Path(td) / "ok.png"

            orig = np.full((160, 260, 3), 255, dtype=np.uint8)
            # Botão azul sólido estilo Databricks ("Build") em BGR
            orig[110:136, 175:235] = (200, 110, 25)
            cv2.imwrite(str(orig_p), orig)

            # Versão quebrada: botão azul apagado para branco
            broken = orig.copy()
            broken[110:136, 175:235] = (255, 255, 255)
            cv2.imwrite(str(broken_p), broken)

            # Versão preservada: botão azul intacto com novo texto branco fino dentro
            ok = orig.copy()
            cv2.putText(ok, "Criar", (184, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imwrite(str(ok_p), ok)

            bad_losses = check_rendered_image_visual_integrity(orig_p, broken_p)
            self.assertEqual(len(bad_losses), 1)
            self.assertGreaterEqual(bad_losses[0]["lost_fraction"], 0.9)

            ok_losses = check_rendered_image_visual_integrity(orig_p, ok_p)
            self.assertEqual(len(ok_losses), 0)

    def test_extraction_health_warns_on_high_math_ratio(self) -> None:
        doc = pymupdf.open()
        p = doc.new_page(width=504, height=720)
        p.insert_text((54, 100), "Normal technical paragraph about Databricks.", fontsize=10)
        blocks = [{"id": f"p001_b{i:03d}"} for i in range(40)]

        healthy = _compute_extraction_health(doc, blocks, {"MATH_BLOCK_LOCKED": 1}, 1, 1)
        self.assertEqual(healthy["status"], "HEALTHY")

        warned = _compute_extraction_health(doc, blocks, {"MATH_BLOCK_LOCKED": 10}, 1, 1)
        self.assertEqual(warned["status"], "WARNING")
        self.assertGreater(len(warned["warnings"]), 0)
        doc.close()

    def test_dark_banner_polarity_never_inverts_bg_and_fg(self) -> None:
        img = np.full((80, 420, 3), (3, 72, 82), dtype=np.uint8)
        cv2.putText(img, "MEDALLION LAKEHOUSE", (30, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
        res = _sample_region_colors(img, [24, 24, 385, 60])
        bg = tuple(int(res["bg_color"][i : i + 2], 16) for i in (1, 3, 5))
        fg = tuple(int(res["fg_color"][i : i + 2], 16) for i in (1, 3, 5))
        bg_lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
        fg_lum = 0.299 * fg[0] + 0.587 * fg[1] + 0.114 * fg[2]
        self.assertLess(bg_lum, 95.0)
        self.assertGreater(fg_lum, 180.0)

    def test_image_kind_classifier_distinguishes_ui_screenshot_and_chart(self) -> None:
        ui_img = np.full((600, 900, 3), 255, dtype=np.uint8)
        # Desenha uma caixa fechada real em torno dos 3 primeiros rótulos para provar que o modo ui_screenshot bloqueia a fusão
        cv2.rectangle(ui_img, (30, 12), (260, 120), (120, 120, 120), 2)
        ui_regions = [
            {
                "region_id": f"r{i:02d}",
                "source_text": f"Field {i}",
                "bbox": [40, 20 + i * 32, 220, 42 + i * 32],
                "rotation": 0,
                "bg_color": "#ffffff",
                "fg_color": "#222222",
                "line_count": 1,
            }
            for i in range(15)
        ]
        self.assertEqual(classify_diagram_image_kind(ui_img, ui_regions), "ui_screenshot")
        kept_ui = merge_ocr_regions_inside_closed_boxes(ui_img, ui_regions, image_kind="ui_screenshot")
        self.assertEqual(len(kept_ui), len(ui_regions))
        # No modo architecture_diagram, os 3 rótulos dentro da caixa fechada são fundidos em 1 bloco
        merged_diag = merge_ocr_regions_inside_closed_boxes(ui_img, ui_regions, image_kind="architecture_diagram")
        self.assertLess(len(merged_diag), len(ui_regions))

        chart_img = np.full((400, 500, 3), 255, dtype=np.uint8)
        chart_regions = [
            {"region_id": "r01", "source_text": "Latency (ms)", "bbox": [10, 120, 30, 260], "rotation": 90},
            {"region_id": "r02", "source_text": "Epoch", "bbox": [200, 360, 260, 380], "rotation": 0},
        ]
        self.assertEqual(classify_diagram_image_kind(chart_img, chart_regions), "chart_plot")

    def test_packt_and_pragprog_profiles_auto_detected(self) -> None:
        profs = list_publisher_profiles()
        self.assertIn("packt", profs)
        self.assertIn("pragprog", profs)
        with tempfile.TemporaryDirectory() as td:
            p_packt = Path(td) / "packt.pdf"
            d1 = pymupdf.open()
            d1.new_page().insert_text((54, 100), "Published by Packt Publishing Ltd., Livery Place, Birmingham.", fontsize=10)
            d1.save(str(p_packt))
            d1.close()
            self.assertEqual(detect_publisher_profile(p_packt)["profile_id"], "packt")

            p_prag = Path(td) / "pragprog.pdf"
            d2 = pymupdf.open()
            d2.new_page().insert_text((54, 100), "The Pragmatic Bookshelf — Pragmatic Programmers, Raleigh, North Carolina.", fontsize=10)
            d2.save(str(p_prag))
            d2.close()
            self.assertEqual(detect_publisher_profile(p_prag)["profile_id"], "pragprog")

    def test_editorial_polisher_fixes_new_calques_and_false_cognates(self) -> None:
        src = "Actually, this deprecated method can be seen as shown in Figure 2.1."
        trn = "Atualmente, este método depreciado pode ser visto que como é mostrado na figura 2.1."
        polished, notes = polish_editorial_pt_br(trn, source_text=src)
        self.assertIn("Na verdade", polished)
        self.assertIn("obsoleto", polished)
        self.assertIn("nota-se que", polished)
        self.assertIn("como mostra a figura", polished)
        self.assertGreaterEqual(len(notes), 4)

    def test_glossary_enforcer_blocks_robotic_tech_terms(self) -> None:
        gl = {"enforced_translations": DEFAULT_ENFORCED_TRANSLATIONS}
        fixed, warns = enforce_glossary_on_block(
            "The deployment endpoint has overhead and is deprecated.",
            "O ponto final de desdobramento tem despesa geral e está depreciado.",
            gl,
            auto_fix=True,
        )
        self.assertIn("endpoint", fixed.lower())
        self.assertIn("implantação", fixed.lower())
        self.assertIn("sobrecarga", fixed.lower())
        self.assertIn("obsoleto", fixed.lower())
        self.assertGreaterEqual(len(warns), 4)
        # Não altera 'ponto final' quando a origem não menciona 'endpoint' nem altera dentro de <c>
        safe1, w1 = enforce_glossary_on_block("End the sentence with a period.", "Termine a frase com um ponto final.", gl, auto_fix=True)
        self.assertEqual(safe1, "Termine a frase com um ponto final.")
        self.assertEqual(len(w1), 0)
        safe2, _ = enforce_glossary_on_block("Send to endpoint.", 'Envie <c id="c1">ponto final</c> ao endpoint.', gl, auto_fix=True)
        self.assertIn('<c id="c1">ponto final</c>', safe2)

    def test_prose_figure_ui_coherence_flags_button_mismatch(self) -> None:
        blocks = [
            {
                "id": "p067_b004",
                "page": 67,
                "source_text": "Click the <b>Build</b> button shown in Figure 3-2.",
                "translated_text": "Clique no botão <b>Construir</b> mostrado na Figura 3-2.",
            }
        ]
        manifest_bad = {
            "images": [
                {
                    "xref": 259,
                    "pages": [67],
                    "has_translatable_text": True,
                    "regions": [
                        {"region_id": "r01", "source_text": "Build", "translated_text": "Criar"}
                    ],
                }
            ]
        }
        warns = check_prose_figure_ui_coherence(blocks, manifest_bad)
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["prose_term"], "Construir")
        self.assertEqual(warns[0]["image_term"], "Criar")

        manifest_ok = {
            "images": [
                {
                    "xref": 259,
                    "pages": [67],
                    "has_translatable_text": True,
                    "regions": [
                        {"region_id": "r01", "source_text": "Build", "translated_text": "Construir"}
                    ],
                }
            ]
        }
        self.assertEqual(len(check_prose_figure_ui_coherence(blocks, manifest_ok)), 0)

    def test_untranslated_caption_detected_in_compiled_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "src.pdf"
            bad_p = Path(td) / "bad.pdf"
            good_p = Path(td) / "good.pdf"
            for path, cap in (
                (src_p, "Figure 3-2. Agent Bricks use cases"),
                (bad_p, "Figure 3-2. Agent Bricks use cases"),
                (good_p, "Figura 3-2. Casos de uso do Agent Bricks"),
            ):
                d = pymupdf.open()
                d.new_page(width=504, height=720).insert_text((54, 420), cap, fontsize=10.5)
                d.save(str(path))
                d.close()
            self.assertEqual(scan_compiled_pdf_for_heading_and_header_defects(src_p, bad_p)["untranslated_headings_count"], 1)
            self.assertEqual(scan_compiled_pdf_for_heading_and_header_defects(src_p, good_p)["untranslated_headings_count"], 0)

    def test_missing_rendered_block_not_masked_by_neighbor_word(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "out.pdf"
            d = pymupdf.open()
            p = d.new_page(width=504, height=720)
            # Apenas uma palavra vizinha diferente encosta no retângulo onde "API" deveria estar
            p.insert_text((100, 100), "Outro", fontsize=10)
            d.save(str(out_p))
            d.close()
            blocks = [{"id": "p001_b001", "page": 1, "bbox": [98.0, 90.0, 125.0, 104.0], "translated_text": "API"}]
            missing = scan_compiled_pdf_for_missing_rendered_blocks(out_p, blocks)
            self.assertEqual(len(missing), 1)
            self.assertEqual(missing[0]["block_id"], "p001_b001")

    def test_vector_outlined_text_stripped_and_scanned(self) -> None:
        from src.pdf_postprocess import _strip_underlines_and_inline_pills
        from src.verifier_pdf_scans import scan_compiled_pdf_for_vector_text_overlaps

        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "outlined.pdf"
            doc = pymupdf.open()
            doc.new_page(width=400, height=400)  # capa (ignorado pelo scanner)
            page = doc.new_page(width=400, height=400)
            # Fundo claro de página (1 item) — jamais deve ser apagado
            page.draw_rect(pymupdf.Rect(20, 20, 380, 380), color=None, fill=(0.98, 0.98, 0.98))
            # Controle positivo: caminho vetorial complexo (20 segmentos preenchidos) sobreposto ao span "NOTE"
            sh = page.new_shape()
            pts = [(100 + i * 1.0, 120 + (i % 2) * 8.0) for i in range(20)]
            sh.draw_polyline(pts)
            sh.finish(fill=(0.0, 0.0, 0.25), color=None, closePath=True)
            sh.commit()
            # Controle negativo: ícone decorativo (20 segmentos preenchidos) em espaço livre sem span de texto
            sh_icon = page.new_shape()
            icon_pts = [(165 + i * 0.5, 120 + (i % 2) * 8.0) for i in range(20)]
            sh_icon.draw_polyline(icon_pts)
            sh_icon.finish(fill=(0.0, 0.0, 0.0), color=None, closePath=True)
            sh_icon.commit()
            # Texto selecionável original apenas sobre o contorno "NOTE"
            page.insert_text((100, 127), "NOTA texto", fontsize=10, color=(0.0, 0.0, 0.0))
            doc.new_page(width=400, height=400)  # quarta-capa
            doc.save(str(pdf_path))
            doc.close()

            # 1. Scanner detecta a sobreposição antes da limpeza
            hits = scan_compiled_pdf_for_vector_text_overlaps(pdf_path)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["page"], 2)

            # 2. _strip_underlines_and_inline_pills remove o contorno duplicado, preserva texto, fundo e ícone
            doc2 = pymupdf.open(str(pdf_path))
            p2 = doc2[1]
            span_rects = [
                pymupdf.Rect(sp["bbox"])
                for rb in p2.get_text("dict").get("blocks", [])
                if rb.get("type") == 0
                for ln in rb.get("lines", [])
                for sp in ln.get("spans", [])
                if (sp.get("text") or "").strip()
            ]
            _strip_underlines_and_inline_pills(
                p2,
                [{
                    "id": "p002_b001",
                    "type": "PROSE",
                    "bbox": [98.0, 118.0, 180.0, 132.0],
                    "redact_bbox": [98.0, 118.0, 180.0, 132.0],
                    "color": "#000000",
                    "source_text": "NOTE text",
                    "translated_text": "NOTA texto",
                }],
                pre_redact_span_rects=span_rects,
            )
            clean_path = Path(tmp) / "outlined_clean.pdf"
            doc2.save(str(clean_path))
            doc2.close()

            # Reabre e valida: texto preservado, fundo preservado, ícone decorativo preservado, contorno removido
            doc3 = pymupdf.open(str(clean_path))
            try:
                p3 = doc3[1]
                self.assertIn("NOTA texto", p3.get_text("text"))
                remaining_drawings = p3.get_drawings()
                # Restam exatamente o fundo [20..380] e o ícone [165..175], sem o contorno em [100..120]
                self.assertEqual(len(remaining_drawings), 2)
                self.assertTrue(any(d["rect"].width > 300 for d in remaining_drawings))
                self.assertTrue(any(163 <= d["rect"].x0 <= 167 for d in remaining_drawings))
                self.assertFalse(any(98 <= d["rect"].x0 <= 102 for d in remaining_drawings))
            finally:
                doc3.close()
            self.assertEqual(scan_compiled_pdf_for_vector_text_overlaps(clean_path), [])

    def test_corner_grazing_link_does_not_underline_heading(self) -> None:
        from src.extractor_text_norm import _build_rich_prose_payload

        # Simula um título largo [200..460] tocado na borda direita por uma âncora estreita [458..461]
        lines = [{
            "bbox": [200.0, 122.0, 463.0, 150.0],
            "spans": [{
                "text": "Understanding",
                "size": 24.0,
                "font": "FranklinGothic-Medium",
                "flags": 0,
                "color": 0x010043,
                "bbox": [200.0, 122.0, 463.0, 150.0],
            }],
        }]
        grazing_anchor = [pymupdf.Rect(460.5, 116.0, 463.0, 134.0)]
        rich_no_u, _ = _build_rich_prose_payload(
            lines, base_bold=False, base_italic=False, base_color="#010043", link_rects=grazing_anchor
        )
        self.assertNotIn("text-decoration:underline", rich_no_u)

        # Já um link genuíno cobrindo todo o span continua sublinhado
        real_link = [pymupdf.Rect(199.0, 122.0, 463.5, 150.0)]
        rich_with_u, _ = _build_rich_prose_payload(
            lines, base_bold=False, base_italic=False, base_color="#000000", link_rects=real_link
        )
        self.assertIn("text-decoration:underline", rich_with_u)

    def test_extraction_health_counts_math_block_key(self) -> None:
        from src.pdf_extractor import _compute_extraction_health

        doc = pymupdf.open()
        doc.new_page(width=400, height=400)
        try:
            health = _compute_extraction_health(
                doc,
                all_blocks=[{"id": f"p001_b{i:03d}"} for i in range(10)],
                skipped_stats={"MATH_BLOCK": 6},
                start_p=1,
                end_p=1,
            )
            self.assertEqual(health["math_block_count"], 6)
            self.assertEqual(health["status"], "WARNING")
        finally:
            doc.close()

    def test_detect_alignment_centers_single_line_title_page(self) -> None:
        from src.extractor_geometry import _detect_alignment

        # Linha centralizada na folha de rosto (page_width=532.4, centro=266.2)
        centered_line = [{"text": "Build a Reasoning Model (From Scratch)", "size": 14.0, "bbox": [146.4, 298.0, 386.1, 314.4]}]
        align, indent = _detect_alignment(
            centered_line, [146.4, 298.0, 386.1, 314.4], in_diagram=False, page_left_margin=140.0, page_width=532.4
        )
        self.assertEqual((align, indent), ("center", 0.0))

        # Linha curta alinhada à margem esquerda normal não deve ser marcada como center
        left_line = [{"text": "1.1 Defining reasoning", "size": 12.5, "bbox": [74.7, 120.0, 220.0, 134.0]}]
        align_l, _ = _detect_alignment(
            left_line, [74.7, 120.0, 220.0, 134.0], in_diagram=False, page_left_margin=74.7, page_width=532.4
        )
        self.assertEqual(align_l, "left")

    def test_stratified_proof_pages_include_cover_title_and_chapter_opener(self) -> None:
        import json
        from unittest.mock import patch
        from src import proof_sheet

        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            proj = work_root / "sample_book"
            proj.mkdir(parents=True)
            (proj / "manifest.json").write_text(
                json.dumps({"total_pages": 20, "extracted_page_range": [1, 20]}),
                encoding="utf-8",
            )
            fake_blocks = [
                {"id": "p002_b001", "page": 2, "type": "PROSE", "font_size": 14.0, "bbox": [140, 300, 380, 315], "source_text": "MEAP Edition"},
                {"id": "p005_b001", "page": 5, "type": "PROSE", "font_size": 24.0, "bbox": [260, 122, 463, 178], "source_text": "1 Understanding models"},
                {"id": "p012_b001", "page": 12, "type": "DIAGRAM_LABEL", "font_size": 9.0, "bbox": [100, 200, 200, 212], "source_text": "Input"},
            ]
            with patch.object(proof_sheet, "WORK_DIR", work_root), \
                 patch.object(proof_sheet, "load_all_project_blocks", return_value=fake_blocks), \
                 patch("src.layout_doctor.diagnose_and_heal_project_layout", return_value={"stratified_qa_categories": {}}):
                pages = proof_sheet.select_high_density_proof_pages("sample_book", max_pages=8, stratified=True)
            self.assertIn(1, pages)
            self.assertIn(2, pages)
            self.assertIn(5, pages)
            self.assertIn(20, pages)

    def test_parse_toc_entry_parts_handles_dotted_space_aligned_and_wrapped_toc(self) -> None:
        from src.typesetter_geometry import parse_toc_entry_parts

        # 1. Capítulo com pontilhado no original e \u2003 no traduzido
        b_ch = {
            "type": "PROSE",
            "bbox": [72.0, 290.0, 432.0, 304.0],
            "orig_line_count": 1,
            "source_text": "1. Building Machine Learning Systems. . . . . . . . . 3",
            "translated_text": "1. Criando Sistemas de Machine Learning\u20033",
        }
        res_ch = parse_toc_entry_parts(
            b_ch, "<p><b>1. Criando Sistemas de Machine Learning\u20033</b></p>",
            pymupdf.Rect(b_ch["bbox"]), 504.0, 10.5,
        )
        self.assertEqual(res_ch, ("<b>1. Criando Sistemas de Machine Learning</b>", "3", True))

        # 2. Subseção estilo O'Reilly sem pontilhado (espaços largos até x1=432.0)
        b_sub = {
            "type": "PROSE",
            "bbox": [91.4, 64.9, 432.0, 79.1],
            "orig_line_count": 1,
            "source_text": "Titanic Survival as an ML System Built with ML Pipelines 44",
            "translated_text": "Sobrevivência no Titanic como Sistema de ML com Pipelines de ML 44",
        }
        res_sub = parse_toc_entry_parts(
            b_sub, "<p>Sobrevivência no Titanic como Sistema de ML com Pipelines de ML 44</p>",
            pymupdf.Rect(b_sub["bbox"]), 504.0, 10.5,
        )
        self.assertEqual(res_sub, ("Sobrevivência no Titanic como Sistema de ML com Pipelines de ML", "44", False))

        # 3. Subseção de 2 linhas cujo \u2003 foi convertido em \xa0 pelo prepare_block_html
        b_2l = {
            "type": "PROSE",
            "bbox": [91.4, 382.0, 432.0, 408.7],
            "orig_line_count": 2,
            "source_text": "A Unified Architecture for AI Systems: Feature, Training, and Inference Pipelines 18",
            "translated_text": "Arquitetura Unificada para Sistemas de IA: Pipelines de Features, Treinamento e Inferência\u200318",
        }
        res_2l = parse_toc_entry_parts(
            b_2l, "<p>Arquitetura Unificada para Sistemas de IA: Pipelines de Features, Treinamento e Inferência\xa018</p>",
            pymupdf.Rect(b_2l["bbox"]), 504.0, 10.5,
        )
        self.assertEqual(
            res_2l,
            ("Arquitetura Unificada para Sistemas de IA: Pipelines de Features, Treinamento e Inferência", "18", False),
        )

        # 4. Guardas negativos: índice remissivo com vírgula e ano de 4 dígitos em prosa comum
        b_idx = {
            "type": "PROSE",
            "bbox": [72.0, 100.0, 432.0, 112.0],
            "orig_line_count": 1,
            "source_text": "feature store, 91",
            "translated_text": "feature store, 91",
        }
        self.assertIsNone(parse_toc_entry_parts(b_idx, "<p>feature store, 91</p>", pymupdf.Rect(b_idx["bbox"]), 504.0, 9.5))

        b_year = {
            "type": "PROSE",
            "bbox": [72.0, 120.0, 432.0, 134.0],
            "orig_line_count": 1,
            "source_text": "Published in 2025",
            "translated_text": "Publicado em 2025",
        }
        self.assertIsNone(parse_toc_entry_parts(b_year, "<p>Publicado em 2025</p>", pymupdf.Rect(b_year["bbox"]), 504.0, 10.5))

        # Reticências no meio da prosa não podem disparar has_src_dots em frase terminada por ano
        b_ellipsis = {
            "type": "PROSE",
            "bbox": [72.0, 140.0, 432.0, 154.0],
            "orig_line_count": 1,
            "source_text": "The survey ... was published by the research group in 2025",
            "translated_text": "A pesquisa ... foi publicada pelo grupo em 2025",
        }
        self.assertIsNone(
            parse_toc_entry_parts(b_ellipsis, "<p>A pesquisa ... foi publicada pelo grupo em 2025</p>", pymupdf.Rect(b_ellipsis["bbox"]), 504.0, 10.5)
        )

    def test_extract_pdf_marks_toc_flags_and_preserves_isolated_centered_title(self) -> None:
        from src.pdf_extractor import _extract_single_page_blocks

        doc = pymupdf.open()
        try:
            page = doc.new_page(width=504.0, height=660.0)
            # Título centralizado isolado (sem vizinho na mesma faixa) -> deve permanecer align='center'
            title_txt = "Centered Standalone Title"
            tw = pymupdf.get_text_length(title_txt, fontname="helv", fontsize=14.0)
            page.insert_text(((504.0 - tw) / 2.0, 80.0), title_txt, fontname="helv", fontsize=14.0)
            # Prefixo 'Part I.' + título na mesma faixa -> não pode virar align='center'
            page.insert_text((72.0, 130.0), "Part I.", fontname="helv", fontsize=12.0)
            part_txt = "The FTI Pipeline Architecture"
            pw = pymupdf.get_text_length(part_txt, fontname="helv", fontsize=12.0)
            page.insert_text(((504.0 - pw) / 2.0, 130.0), part_txt, fontname="helv", fontsize=12.0)
            # Linha de Sumário com pontilhado até x1 >= 0.72*504
            page.insert_text((72.0, 170.0), "1. Building ML Systems " + (". " * 45) + " 3", fontname="helv", fontsize=10.0)
            # Subseção estilo O'Reilly com espaços largos sem pontilhado até x1 >= 0.72*504
            page.insert_text((90.0, 195.0), "The Anatomy of an ML System" + (" " * 72) + "4", fontname="helv", fontsize=10.0)

            skipped: dict[str, int] = {}
            blocks = _extract_single_page_blocks(page, page_num=1, tm_cache={}, skipped_stats=skipped)

            centered_blk = next(b for b in blocks if "Centered Standalone Title" in b["source_text"])
            self.assertEqual(centered_blk["align"], "center")

            part_title = next(b for b in blocks if "The FTI Pipeline Architecture" in b["source_text"])
            self.assertEqual(part_title["align"], "left")

            dotted_toc = next(b for b in blocks if "Building ML Systems" in b["source_text"])
            self.assertTrue(dotted_toc.get("toc_entry"))
            self.assertTrue(dotted_toc.get("toc_has_dots"))

            spaced_toc = next(b for b in blocks if "The Anatomy of an ML System" in b["source_text"])
            self.assertTrue(spaced_toc.get("toc_entry"))
            self.assertFalse(spaced_toc.get("toc_has_dots"))
        finally:
            doc.close()

    def test_merge_horizontal_rapidocr_segments_merges_split_banner_words(self) -> None:
        import numpy as np
        from src.image_ocr_rapid import _merge_horizontal_rapidocr_segments

        img_rgb = np.full((600, 1600, 3), (21, 158, 113), dtype=np.uint8)
        structural_mask = np.zeros((600, 1600), dtype=bool)
        segs = [
            {"text": "We", "x1": 90, "y1": 200, "x2": 380, "y2": 380, "fg_color": "#ffffff", "bg_color": "#159e71"},
            {"text": "run", "x1": 430, "y1": 240, "x2": 700, "y2": 380, "fg_color": "#ffffff", "bg_color": "#159e71"},
            {"text": "the", "x1": 750, "y1": 200, "x2": 1030, "y2": 380, "fg_color": "#ffffff", "bg_color": "#159e71"},
            {"text": "infra.", "x1": 1080, "y1": 200, "x2": 1480, "y2": 380, "fg_color": "#ffffff", "bg_color": "#159e71"},
        ]
        # Também deve funcionar quando structural_mask=None (sem AttributeError)
        merged_none = _merge_horizontal_rapidocr_segments(segs, img_rgb, None)
        self.assertEqual(len(merged_none), 1)
        self.assertEqual(merged_none[0]["text"], "We run the infra.")

        merged = _merge_horizontal_rapidocr_segments(segs, img_rgb, structural_mask)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["text"], "We run the infra.")
        self.assertEqual([merged[0]["x1"], merged[0]["y1"], merged[0]["x2"], merged[0]["y2"]], [90, 200, 1480, 380])

        # Com barreira estrutural vertical entre "We" e "run", não deve fundir
        structural_mask[180:400, 405:408] = True
        blocked = _merge_horizontal_rapidocr_segments(segs, img_rgb, structural_mask)
        self.assertEqual(len(blocked), 2)
        self.assertEqual(blocked[0]["text"], "We")
        self.assertEqual(blocked[1]["text"], "run the infra.")

    def test_detect_bold_stroke_distinguishes_high_res_bold_and_regular(self) -> None:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from src.font_manager import get_pillow_font_path
        from src.image_ocr_rapid import _detect_bold_stroke

        def _render_sample(bold: bool) -> tuple[np.ndarray, list[int]]:
            img = Image.new("RGB", (900, 240), (21, 158, 113))
            draw = ImageDraw.Draw(img)
            font = ImageFont.truetype(get_pillow_font_path(category="sans", bold=bold), 120)
            draw.text((40, 40), "You ship AI.", font=font, fill=(255, 255, 255))
            tb = draw.textbbox((40, 40), "You ship AI.", font=font)
            return np.array(img), [int(tb[0]), int(tb[1]), int(tb[2]), int(tb[3])]

        bold_img, bold_box = _render_sample(bold=True)
        reg_img, reg_box = _render_sample(bold=False)
        self.assertTrue(_detect_bold_stroke(bold_img, bold_box, "You ship AI.", "#159e71", is_all_caps=False))
        self.assertFalse(_detect_bold_stroke(reg_img, reg_box, "You ship AI.", "#159e71", is_all_caps=False))

    def test_compute_region_font_fit_keeps_single_line_banner_on_one_line(self) -> None:
        import numpy as np
        from PIL import Image, ImageDraw
        from src.image_editor import _compute_region_font_fit

        img = Image.new("RGB", (2100, 2766), (21, 158, 113))
        draw = ImageDraw.Draw(img)
        erased_np = np.array(img)
        structural_mask = np.zeros((2766, 2100), dtype=np.uint8)
        reg = {
            "bbox": [348, 945, 1751, 1252],
            "source_text": "You ship AI.",
            "translated_text": "Você entrega IA.",
            "bold": True,
            "align": "center",
            "line_count": 1,
            "font_category": "sans",
            "fg_color": "#ffffff",
            "bg_color": "#159e71",
            "bg_std": 0.5,
        }
        fit = _compute_region_font_fit(
            draw, img.size, reg,
            structural_mask=structural_mask,
            all_regions=[reg],
            erased_img_np=erased_np,
        )
        self.assertIsNotNone(fit)
        _, lines, _, _, _, _ = fit
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0], "Você entrega IA.")

    def test_detect_publisher_profiles_nostarch_wiley_springer_and_apress(self) -> None:
        from src.publisher_profiles import detect_publisher_profile, list_publisher_profiles

        available = set(list_publisher_profiles())
        self.assertTrue({"nostarch", "wiley", "springer", "apress"}.issubset(available))

        cases = [
            ("No Starch Press\nThe Finest in Geek Entertainment\nnostarch.com", "nostarch"),
            ("Published by John Wiley & Sons, Inc.\nwiley.com\nSybex / Wrox", "wiley"),
            ("Springer-Verlag Berlin Heidelberg\nLecture Notes in Computer Science\nSpringerLink", "springer"),
            ("Apress Media, LLC\nSpringer Nature\nAll rights are reserved by the publisher", "apress"),
        ]
        for sample_text, expected_id in cases:
            doc = pymupdf.open()
            try:
                page = doc.new_page(width=400, height=500)
                page.insert_text((40, 80), sample_text, fontname="helv", fontsize=11)
                prof = detect_publisher_profile(doc)
                self.assertEqual(prof["profile_id"], expected_id)
            finally:
                doc.close()

    def test_ui_widget_loss_ignores_banner_letter_counter_but_catches_lost_button(self) -> None:
        import cv2
        import numpy as np
        from src.image_auditor import check_rendered_image_visual_integrity

        with tempfile.TemporaryDirectory() as tmp:
            orig_p = Path(tmp) / "orig.png"
            rend_p = Path(tmp) / "rend.png"

            # Banner verde (#159e71 -> BGR 113, 158, 21) com "letra branca O" gigante dentro da região [40..300, 40..220]
            # e um cartão branco [380..540, 60..150] contendo um botão azul sólido (#1a5fb4 -> BGR 180, 95, 26)
            orig = np.full((300, 600, 3), (113, 158, 21), dtype=np.uint8)
            # Anel branco (letra O) criando contraforma verde isolada de 50x50px em [120..170, 100..150]
            orig[80:170, 100:190] = (255, 255, 255)
            orig[100:150, 120:170] = (113, 158, 21)
            # Cartão branco com botão azul sólido separado
            orig[60:150, 380:540] = (245, 245, 245)
            orig[80:130, 400:520] = (180, 95, 26)

            # Renderizado: a letra O foi substituída por texto branco cobrindo o miolo verde, mas o botão azul foi preservado
            rend_ok = orig.copy()
            rend_ok[100:150, 120:170] = (255, 255, 255)

            cv2.imwrite(str(orig_p), orig)
            cv2.imwrite(str(rend_p), rend_ok)

            regions = [{"bbox": [40, 40, 300, 220], "bg_color": "#159e71", "fg_color": "#ffffff", "skip_region": False}]
            self.assertEqual(check_rendered_image_visual_integrity(orig_p, rend_p, regions=regions), [])

            # Agora simula destruição do botão azul (apagado para branco) -> deve continuar sendo flagrado!
            rend_lost = rend_ok.copy()
            rend_lost[80:130, 400:520] = (240, 240, 240)
            cv2.imwrite(str(rend_p), rend_lost)
            losses = check_rendered_image_visual_integrity(orig_p, rend_p, regions=regions)
            self.assertEqual(len(losses), 1)
            self.assertGreaterEqual(losses[0]["bbox"][0], 395)

            # Botão verde da mesma cor do bg_color dentro de uma região substituída com fundo cinza/texto preto
            # (sem anel fechado de fg_color ao redor) NÃO é contraforma e deve continuar sendo flagrado se apagado!
            orig2 = np.full((300, 600, 3), (245, 245, 245), dtype=np.uint8)
            orig2[90:140, 100:220] = (113, 158, 21)
            rend2 = np.full((300, 600, 3), (245, 245, 245), dtype=np.uint8)
            cv2.imwrite(str(orig_p), orig2)
            cv2.imwrite(str(rend_p), rend2)
            regions2 = [{"bbox": [40, 40, 300, 220], "bg_color": "#159e71", "fg_color": "#111111", "skip_region": False}]
            losses2 = check_rendered_image_visual_integrity(orig_p, rend_p, regions=regions2)
            self.assertEqual(len(losses2), 1)

    def test_pt_spellchecker_allows_ml_infra_neologisms(self) -> None:
        from src.pt_spellchecker import check_pt_br_spelling, get_pt_br_spellchecker

        if get_pt_br_spellchecker() is None:
            self.skipTest("Dicionário Hunspell pt_BR indisponível")
        clean = "Fluxo agêntico com latência em subsegundos, backfill de streaming, logs, pods, proxy e autoescalador."
        self.assertEqual(check_pt_br_spelling(clean), [])
        bad = "O algoritimo falhou no compuatdor."
        flagged = [w.lower() for w in check_pt_br_spelling(bad)]
        self.assertIn("algoritimo", flagged)
        self.assertIn("compuatdor", flagged)

    def test_heading_defect_scan_ignores_code_and_citations_but_flags_headings(self) -> None:
        from src.verifier_pdf_scans import scan_compiled_pdf_for_heading_and_header_defects

        with tempfile.TemporaryDirectory() as tmp:
            src_p = Path(tmp) / "src.pdf"
            out_p = Path(tmp) / "out.pdf"
            for p in (src_p, out_p):
                doc = pymupdf.open()
                try:
                    page = doc.new_page(width=500, height=500)
                    # Código e citação bibliográfica em negrito >= 10pt não podem ser flagrados
                    page.insert_text((50, 80), 'inputs = tokenizer("What is 2+2?", return_tensors="pt").to', fontname="cobo", fontsize=10.5)
                    page.insert_text((50, 110), "What is Change Data Capture (CDC)? | Confluent. (n.d.).", fontname="hebo", fontsize=10.5)
                    # Título real em inglês não traduzido DEVE ser flagrado
                    page.insert_text((50, 150), "1.1 Introduction", fontname="hebo", fontsize=14.0)
                    doc.save(str(p))
                finally:
                    doc.close()

            res = scan_compiled_pdf_for_heading_and_header_defects(src_p, out_p)
            self.assertEqual(res["untranslated_headings_count"], 1)
            self.assertIn("Introduction", res["untranslated_headings"][0]["text"])

    def test_strip_underlines_with_pre_redact_links_and_wide_email_pills(self) -> None:
        from src.pdf_postprocess import _strip_underlines_and_inline_pills
        from src.typesetter_geometry import prepare_block_html

        with tempfile.TemporaryDirectory() as tmp:
            pdf_p = Path(tmp) / "links_and_pills.pdf"
            doc = pymupdf.open()
            try:
                page = doc.new_page(width=595.0, height=792.0)
                # 1. Link azul com traço vetorial (#0000ee) + anotação /Link
                page.insert_text((77.0, 200.0), "http://console.aws.amazon.com", fontname="cour", fontsize=13.0)
                page.draw_rect(pymupdf.Rect(77.0, 203.0, 316.0, 204.5), color=None, fill=(0.0, 0.0, 0.9333))
                page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(77.0, 188.0, 316.0, 206.0), "uri": "http://console.aws.amazon.com"})
                # 2. Pílula cinza larga (154pt > antigo limite 140pt) atrás de e-mail inline
                page.draw_rect(pymupdf.Rect(77.0, 240.0, 231.0, 255.8), color=None, fill=(0.8235, 0.8235, 0.8235))
                page.insert_text((80.0, 252.0), "questions@packtpub.com", fontname="cour", fontsize=12.0)
                doc.save(str(pdf_p))
            finally:
                doc.close()

            doc = pymupdf.open(str(pdf_p))
            try:
                page = doc[0]
                pre_links = [pymupdf.Rect(lnk["from"]) for lnk in page.get_links() if lnk.get("from")]
                self.assertEqual(len(pre_links), 1)
                page.add_redact_annot(pymupdf.Rect(75.0, 186.0, 340.0, 260.0), fill=None)
                page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
                self.assertEqual(len(page.get_links()), 0)

                b_url = {
                    "id": "p001_b001", "type": "PROSE", "bbox": [77.0, 188.0, 340.0, 206.0],
                    "source_text": 'Acesse <c id="c1">http://console.aws.amazon.com</c>',
                    "translated_text": 'Acesse <c id="c1">http://console.aws.amazon.com</c>',
                    "protected_tokens": {"c1": "http://console.aws.amazon.com"},
                }
                b_mail = {
                    "id": "p001_b002", "type": "PROSE", "bbox": [77.0, 238.0, 420.0, 258.0],
                    "source_text": 'Envie para <c id="c1">questions@packtpub.com</c>.',
                    "translated_text": 'Envie para <c id="c1">questions@packtpub.com</c>.',
                    "protected_tokens": {"c1": "questions@packtpub.com"},
                }
                _strip_underlines_and_inline_pills(page, [b_url, b_mail], pre_redact_link_rects=pre_links)
                # Tanto o traço azul quanto a pílula cinza de 154pt devem ter sido removidos
                remaining = [d for d in page.get_drawings() if d.get("fill") is not None]
                self.assertEqual(len(remaining), 0)
                self.assertEqual(b_url.get("_link_underline_color"), "#0000ee")
                self.assertEqual(b_mail.get("_inline_pill_color"), "#d2d2d2")
                html_out = prepare_block_html(b_url)
                self.assertIn("color:#0000ee;text-decoration:underline", html_out)
            finally:
                doc.close()

    def test_detect_alignment_never_justifies_large_or_bold_headings(self) -> None:
        from src.extractor_geometry import _detect_alignment

        heading_lines = [
            {
                "text": "Download a free PDF copy of this",
                "size": 27.5,
                "bbox": [77.0, 100.0, 520.0, 130.0],
                "spans": [{"text": "Download a free PDF copy of this", "size": 27.5, "flags": 16, "font": "Arial-Bold"}],
            },
            {
                "text": "book",
                "size": 27.5,
                "bbox": [77.0, 135.0, 145.0, 165.0],
                "spans": [{"text": "book", "size": 27.5, "flags": 16, "font": "Arial-Bold"}],
            },
        ]
        align, _ = _detect_alignment(heading_lines, [77.0, 100.0, 520.0, 165.0], in_diagram=False, page_left_margin=77.0, page_width=595.0)
        self.assertEqual(align, "left")

    def test_image_text_fit_clamps_height_against_skipped_vertical_sibling(self) -> None:
        import numpy as np
        from PIL import Image, ImageDraw
        from src.image_text_fit import _compute_region_font_fit, _measure_multiline

        img = Image.new("RGB", (600, 400), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        reg = {
            "bbox": [428, 131, 561, 166],
            "container_box": [420, 95, 570, 205],
            "source_text": "Make predictions with\nmodels & new features",
            "translated_text": "Prever com modelos\ne novas features",
            "align": "left",
            "line_count": 2,
            "font_category": "sans",
            "fg_color": "#000000",
            "bg_color": "#ffffff",
            "bg_std": 0.0,
        }
        skipped_below = {"bbox": [428, 166, 566, 198], "skip_region": True}
        fit = _compute_region_font_fit(
            draw, img.size, reg,
            structural_mask=np.zeros((400, 600), dtype=bool),
            all_regions=[reg, skipped_below],
            erased_img_np=np.array(img),
        )
        self.assertIsNotNone(fit)
        font, lines, _, _, _, _ = fit
        _, total_h = _measure_multiline(draw, lines, font)
        self.assertLessEqual(total_h, 35)

    def test_detect_span_style_no_false_italic_on_itc_fonts(self) -> None:
        from src.font_manager import detect_span_style

        st_bodoni = detect_span_style("BodoniSvtyTwoITCTT-Bold", 20)
        self.assertTrue(st_bodoni["bold"])
        self.assertFalse(st_bodoni["italic"])
        st_real_it = detect_span_style("MinionPro-It", 0)
        self.assertTrue(st_real_it["italic"])

    def test_toc_multiline_entry_clamps_right_limit_before_page_number_column(self) -> None:
        import pymupdf
        from src.typesetter_geometry import compute_smart_target_rect

        block = {
            "type": "PROSE",
            "bbox": [117.0, 552.57, 457.61, 566.01],
            "font_size": 10.0,
            "orig_line_count": 1,
            "align": "left",
        }
        all_bboxes = [
            block["bbox"],
            [472.0, 566.5, 484.0, 578.0],  # page number '22' on line below
        ]
        rect = compute_smart_target_rect(
            block,
            page_rect=pymupdf.Rect(0, 0, 531, 666),
            all_page_bboxes=all_bboxes,
        )
        self.assertLessEqual(rect.x1, 460.0)

    def test_prose_inline_math_overlap_clamps_vertical_bounds(self) -> None:
        import pymupdf
        from src.typesetter_geometry import compute_smart_target_rect

        block = {
            "type": "PROSE",
            "bbox": [54.0, 174.67, 479.57, 245.79],
            "font_size": 10.0,
            "orig_line_count": 6,
            "align": "justify",
        }
        inline_math_line = [94.91, 233.63, 479.5, 250.15]
        rect = compute_smart_target_rect(
            block,
            page_rect=pymupdf.Rect(0, 0, 531, 666),
            all_page_bboxes=[block["bbox"], inline_math_line],
        )
        self.assertLessEqual(rect.y1, 233.0)

    def test_strip_zero_height_dark_link_underline(self) -> None:
        import pymupdf
        from src.pdf_postprocess import _strip_underlines_and_inline_pills

        doc = pymupdf.open()
        page = doc.new_page(width=531, height=666)
        page.draw_line(
            pymupdf.Point(76.3, 593.0),
            pymupdf.Point(303.8, 593.0),
            color=(0.137, 0.122, 0.125),
            width=0.55,
        )
        block = {
            "bbox": [54.0, 530.97, 461.6, 594.66],
            "redact_bbox": [54.0, 530.97, 461.6, 594.66],
            "type": "PROSE",
        }
        link_rect = pymupdf.Rect(76.3, 583.0, 303.8, 594.7)
        _strip_underlines_and_inline_pills(
            page,
            [block],
            pre_redact_link_rects=[link_rect],
        )
        self.assertEqual(block.get("_link_underline_color"), "#231f20")
        doc.close()

    def test_table_cell_centered_text_expands_to_full_column_width(self) -> None:
        import pymupdf
        from src.typesetter_geometry import compute_smart_target_rect

        block = {
            "type": "PROSE",
            "bbox": [422.72, 119.13, 438.14, 131.15],
            "font_size": 9.0,
            "orig_line_count": 1,
            "align": "left",
            "table_col_bounds": [384.12, 476.77],
        }
        rect = compute_smart_target_rect(
            block,
            page_rect=pymupdf.Rect(0, 0, 531, 666),
            all_page_bboxes=[block["bbox"]],
        )
        self.assertEqual(block["align"], "center")
        self.assertAlmostEqual(rect.x0, 386.12, places=1)
        self.assertAlmostEqual(rect.x1, 474.77, places=1)

    def test_extractor_splits_line_across_vertical_divider_bar(self) -> None:
        import pymupdf
        from collections import Counter
        from src.pdf_extractor import _extract_single_page_blocks

        doc = pymupdf.open()
        page = doc.new_page(width=531, height=666)
        # Draw Manning-style vertical red divider bar at x=423.4
        page.draw_line(
            pymupdf.Point(423.4, 33.8),
            pymupdf.Point(423.4, 71.1),
            color=(0.73, 0.35, 0.41),
            width=1.2,
        )
        page.insert_text((80, 64), "It is common sense, except done by a computer", fontsize=16)
        page.insert_text((446, 68), "1", fontsize=44)
        blocks = _extract_single_page_blocks(page, page_num=23, tm_cache={}, skipped_stats=Counter())
        joined = " ".join(b.get("source_text", "") for b in blocks)
        self.assertIn("common sense", joined)
        # The title block must stop to the left of the vertical divider bar (x=423.4)
        title_blk = next(b for b in blocks if "common sense" in b.get("source_text", ""))
        self.assertLessEqual(title_blk["bbox"][2], 424.0)
        doc.close()

    def test_merge_collinear_lines_merges_inline_mono_and_serif_on_same_baseline(self) -> None:
        from src.extractor_line_merge import _merge_collinear_lines

        lines = [
            {
                "bbox": [93.0, 115.5, 288.6, 127.3],
                "spans": [{"text": "it would fail because ", "font": "Minion-Regular", "flags": 4, "size": 10.0}],
            },
            {
                "bbox": [291.1, 117.3, 382.9, 126.7],
                "spans": [{"text": "authDB.deleteToken", "font": "CourierStd", "flags": 0, "size": 8.5}],
            },
            {
                "bbox": [387.8, 115.5, 465.0, 127.3],
                "spans": [{"text": "in the production", "font": "Minion-Regular", "flags": 4, "size": 10.0}],
            },
        ]
        merged = _merge_collinear_lines(lines)
        self.assertEqual(len(merged), 1)
        joined = "".join(s["text"] for s in merged[0]["spans"])
        self.assertIn("authDB.deleteToken", joined)
        self.assertIn("in the production", joined)

    def test_decode_adobe_symbol_font_text_maps_greek_and_preserves_normal_fonts(self) -> None:
        from src.math_protector import decode_adobe_symbol_font_text

        self.assertEqual(decode_adobe_symbol_font_text("EuclidSymbol-Italic", "h"), "η")
        self.assertEqual(decode_adobe_symbol_font_text("SymbolMT", "l"), "λ")
        self.assertEqual(decode_adobe_symbol_font_text("EuclidSymbol", "s"), "σ")
        self.assertEqual(decode_adobe_symbol_font_text("EuclidSymbol-BoldItalic", "b"), "β")
        self.assertEqual(decode_adobe_symbol_font_text("EuclidSymbol", "¢"), "′")
        self.assertEqual(decode_adobe_symbol_font_text("EuclidSymbol", "Ç"), "∩")
        self.assertEqual(decode_adobe_symbol_font_text("EuclidSymbol", "³"), "≥")
        self.assertEqual(decode_adobe_symbol_font_text("EuclidSymbol", "¥"), "∞")
        # Normal text fonts must NEVER be altered
        self.assertEqual(decode_adobe_symbol_font_text("Minion-Regular", "hello"), "hello")
        self.assertEqual(decode_adobe_symbol_font_text("Helvetica-Bold", "lambda"), "lambda")

    def test_math_protector_subtracts_protected_holes_and_preserves_fraction_bar(self) -> None:
        import pymupdf
        from src.math_protector import (
            should_preserve_math_cluster,
            subtract_protected_rects,
        )

        base = pymupdf.Rect(54.0, 174.0, 480.0, 246.0)
        hole = pymupdf.Rect(82.0, 228.0, 105.0, 249.0)
        pieces = subtract_protected_rects(base, [hole])
        self.assertGreaterEqual(len(pieces), 2)
        for p in pieces:
            inter = p & hole
            self.assertTrue(inter.is_empty or inter.get_area() < 1.0)
        self.assertTrue(should_preserve_math_cluster("∑", "Parece feia à primeira vista"))
        self.assertFalse(should_preserve_math_cluster("∑", "A soma ∑ i vale 10"))
        self.assertTrue(should_preserve_math_cluster("__FRAC__", "onde o gradiente é dado por"))
        self.assertFalse(should_preserve_math_cluster("__FRAC__", "a fração 1/4"))

    def test_scan_compiled_pdf_for_lost_math_symbols_detects_missing_operator(self) -> None:
        import tempfile
        from pathlib import Path
        import pymupdf
        from src.math_protector import scan_compiled_pdf_for_lost_math_symbols

        with tempfile.TemporaryDirectory() as tmp:
            from src.font_manager import get_pillow_font_path

            ttf = get_pillow_font_path("serif")
            orig_p = Path(tmp) / "orig.pdf"
            trans_p = Path(tmp) / "trans.pdf"
            d1 = pymupdf.open()
            p1 = d1.new_page()
            p1.insert_text((72, 100), "Sum \u2211 and partial \u2202", fontsize=12, fontname="u0", fontfile=ttf)
            d1.save(orig_p)
            d1.close()

            d2 = pymupdf.open()
            p2 = d2.new_page()
            p2.insert_text((72, 100), "Soma \u2211 e parcial", fontsize=12, fontname="u0", fontfile=ttf)
            d2.save(trans_p)
            d2.close()

            losses = scan_compiled_pdf_for_lost_math_symbols(orig_p, trans_p)
            self.assertEqual(len(losses), 1)
            self.assertEqual(losses[0]["symbol"], "\u2202")
            self.assertEqual(losses[0]["page"], 1)

    def test_scan_compiled_pdf_for_lost_math_symbols_supports_partial_range_pdf(self) -> None:
        import tempfile
        from pathlib import Path
        import pymupdf
        from src.font_manager import get_pillow_font_path
        from src.math_protector import scan_compiled_pdf_for_lost_math_symbols

        with tempfile.TemporaryDirectory() as tmp:
            ttf = get_pillow_font_path("serif")
            orig_p = Path(tmp) / "orig.pdf"
            trans_p = Path(tmp) / "partial.pdf"
            # Original has 4 pages; page 3 (1-based) contains ∑ and ∂
            d1 = pymupdf.open()
            for idx in range(4):
                pg = d1.new_page()
                if idx == 2:
                    pg.insert_text((72, 100), "Formula \u2211 and \u2202", fontsize=12, fontname="u0", fontfile=ttf)
            d1.save(orig_p)
            d1.close()

            # Partial translated PDF only covers pages 3-4 (2 pages total, index 0 == page 3)
            d2 = pymupdf.open()
            p_a = d2.new_page()
            p_a.insert_text((72, 100), "Fórmula \u2211 sem derivada", fontsize=12, fontname="u0", fontfile=ttf)
            d2.new_page()
            d2.save(trans_p)
            d2.close()

            losses = scan_compiled_pdf_for_lost_math_symbols(orig_p, trans_p, start_page=3, end_page=4)
            self.assertEqual(len(losses), 1)
            self.assertEqual(losses[0]["page"], 3)
            self.assertEqual(losses[0]["symbol"], "\u2202")

    def test_table_grid_border_not_classified_as_math_fraction(self) -> None:
        import pymupdf
        from src.math_protector import collect_protected_inline_math_clusters

        doc = pymupdf.open()
        page = doc.new_page(width=500, height=500)
        # Draw a 2-column table border grid with horizontal cell borders touching vertical dividers
        page.draw_line((72, 100), (140, 100), color=(0.1, 0.1, 0.1), width=0.5)
        page.draw_line((140, 100), (220, 100), color=(0.1, 0.1, 0.1), width=0.5)
        page.draw_line((72, 80), (72, 125), color=(0.1, 0.1, 0.1), width=0.5)
        page.draw_line((140, 80), (140, 125), color=(0.1, 0.1, 0.1), width=0.5)
        page.insert_text((76, 95), "Method", fontsize=9)
        page.insert_text((76, 114), "Exact", fontsize=9)
        clusters = collect_protected_inline_math_clusters(page, page.get_text("dict"))
        doc.close()
        self.assertEqual([c for c in clusters if c[1] == "__FRAC__"], [])

    def test_code_line_at_top_not_flagged_as_untranslated_index_header(self) -> None:
        from src.verifier_pdf_scans import _CODE_LINE_IN_TOP_RE, _UNTRANSLATED_HEADER_RE

        self.assertIsNone(_UNTRANSLATED_HEADER_RE.match("index.hnsw.efSearch = ef_search"))
        self.assertIsNotNone(_CODE_LINE_IN_TOP_RE.search("index.hnsw.efSearch = ef_search"))
        self.assertIsNotNone(_UNTRANSLATED_HEADER_RE.match("Index"))
        self.assertIsNotNone(_UNTRANSLATED_HEADER_RE.match("INDEX 285"))

    def test_merge_collinear_lines_merges_justified_prose_words(self) -> None:
        from src.extractor_line_merge import _merge_collinear_lines

        raw_lines = [
            {"bbox": [136.8, 367.7, 164.3, 380.6], "spans": [{"text": "three). ", "font": "MinionPro-Regular", "size": 9.5, "color": 0, "flags": 4}]},
            {"bbox": [172.4, 367.7, 223.1, 380.6], "spans": [{"text": "Applications ", "font": "MinionPro-Regular", "size": 9.5, "color": 0, "flags": 4}]},
            {"bbox": [231.2, 367.7, 259.5, 380.6], "spans": [{"text": "should ", "font": "MinionPro-Regular", "size": 9.5, "color": 0, "flags": 4}]},
        ]
        merged = _merge_collinear_lines(raw_lines)
        self.assertEqual(len(merged), 1)
        full_txt = "".join(sp["text"] for sp in merged[0]["spans"])
        self.assertEqual(full_txt, "three). Applications should ")

    def test_oreilly_horizontal_rule_heading_clearance_and_right_alignment(self) -> None:
        import pymupdf
        from src.typesetter_geometry import compute_smart_target_rect

        page_rect = pymupdf.Rect(0, 0, 504, 661.5)
        h_rule = pymupdf.Rect(72.0, 99.43, 432.0, 99.93)
        chap_label = {
            "id": "p021_b001",
            "type": "PROSE",
            "bbox": [372.84, 75.84, 432.0, 95.99],
            "font_size": 16.82,
            "orig_line_count": 1,
            "align": "left",
        }
        chap_title = {
            "id": "p021_b002",
            "type": "PROSE",
            "bbox": [159.8, 97.78, 432.0, 128.0],
            "font_size": 25.22,
            "orig_line_count": 1,
            "align": "left",
        }
        all_bboxes = [chap_label["bbox"], chap_title["bbox"]]
        r_label = compute_smart_target_rect(chap_label, all_bboxes, page_rect, vector_obstacles=[h_rule])
        r_title = compute_smart_target_rect(chap_title, all_bboxes, page_rect, vector_obstacles=[h_rule])
        self.assertEqual(chap_label["align"], "right")
        self.assertAlmostEqual(r_label.x1, 432.0, delta=0.5)
        self.assertEqual(chap_title["align"], "right")
        self.assertAlmostEqual(r_title.x1, 432.0, delta=0.5)
        self.assertGreaterEqual(r_title.y0, h_rule.y1 + 5.0)

    def test_right_running_footer_anchors_left_of_pipe_and_expands_leftward(self) -> None:
        import pymupdf
        from src.typesetter_geometry import compute_smart_target_rect

        page_rect = pymupdf.Rect(0, 0, 504, 661.5)
        footer_title = {
            "id": "p017_b014",
            "type": "PROSE",
            "bbox": [383.3, 610.2, 406.8, 621.0],
            "font_size": 9.0,
            "orig_line_count": 1,
            "align": "left",
        }
        page_num = [425.3, 610.2, 432.0, 621.0]
        r = compute_smart_target_rect(footer_title, [footer_title["bbox"], page_num], page_rect)
        self.assertEqual(footer_title["align"], "right")
        self.assertLessEqual(r.x1, 408.5)
        self.assertLess(r.x0, 350.0)

    def test_table_horizontal_rule_splits_vertically_adjacent_cells(self) -> None:
        from src.extractor_geometry import _segment_block_into_logical_paragraphs

        raw_lines = [
            {"bbox": [388.6, 345.7, 417.1, 355.6], "spans": [{"text": "projections", "font": "MyriadPro-Regular", "size": 7.5, "color": 0, "flags": 4}]},
            {"bbox": [388.6, 359.1, 419.1, 369.1], "spans": [{"text": "4 and 6 bits", "font": "MyriadPro-Regular", "size": 7.5, "color": 0, "flags": 4}]},
        ]
        groups = _segment_block_into_logical_paragraphs(
            {"lines": raw_lines},
            all_page_lines=raw_lines,
            horizontal_rules=[(384.7, 432.1, 358.2)],
        )
        self.assertEqual(len(groups), 2)

    def test_diagram_dingbat_normalization_and_left_align_for_bullets(self) -> None:
        from PIL import Image, ImageDraw
        from src.image_text_fit import _compute_region_font_fit

        img = Image.new("RGB", (600, 300), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        reg = {
            "bbox": [20, 20, 420, 160],
            "align": "center",
            "bg_color": "#ffffff",
            "translated_text": "✕ Sem busca por similaridade\n✕ Apenas palavras-chave",
            "line_count": 2,
        }
        fit = _compute_region_font_fit(draw, img.size, reg)
        self.assertIsNotNone(fit)
        _, lines, _, _, _, eff_align = fit
        self.assertEqual(eff_align, "left")
        joined = "\n".join(lines)
        self.assertEqual(joined.count("×"), 2)
        self.assertNotIn("✕", joined)


if __name__ == "__main__":
    unittest.main()
