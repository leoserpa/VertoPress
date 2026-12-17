"""
Testes TDD para Wave 11 — Salto Empírico de Qualidade Tipográfica, Preservação de Widgets/Ícones em Diagramas,
Ciclo Fechado de Reparo no `certify` e Fallback Vetorial para Páginas Escaneadas:
1. Cabeçalhos correntes alinhados à margem direita sem vizinho direito e Sumário em 1 linha sem esmagamento.
2. Proteção contra divisão de abertura `Part 1`/`Parte 1` como TOC, margem de blocos centralizados e clamp de `justify` outlier.
3. Equalização de títulos display empilhados e renderização Zero-Drop para micro-rótulos/caixas ultra-estreitas.
4. Escudo cirúrgico em imagens para widgets da mesma cor do texto, barras verticais isoladas e ícones P&B + recuo de texto.
5. `is_suspicious_center_align` ciente de `container_box`, tolerância de flexão Prosa-Figura, `sync_prose_figure_ui_coherence` e `repair_pack.json` no `certify`.
6. Fallback vetorial automático em páginas escaneadas somente-imagem (extração OCR, skip de re-render raster e compilação vetorial PT-BR).
"""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pymupdf

import src.certifier as certifier_mod
import src.code_comment_translator as code_comment_mod
import src.config as config_mod
import src.glossary_enforcer as glossary_mod
import src.image_auditor as image_auditor_mod
import src.image_editor as image_editor_mod
import src.image_pipeline as image_pipeline_mod
import src.index_sorter as index_sorter_mod
import src.layout_doctor as layout_doctor_mod
import src.pdf_builder as pdf_builder_mod
import src.pdf_extractor as pdf_extractor_mod
import src.proof_sheet as proof_sheet_mod
import src.residual_fixer as residual_fixer_mod
import src.terminology_harmonizer as term_harm_mod
import src.title_synchronizer as title_sync_mod
import src.tm_store as tm_store_mod
import src.verifier as verifier_mod
import src.verifier_linguistics as verifier_ling_mod

from src.font_manager import get_font_archive, get_pillow_font_path
from src.image_auditor import (
    audit_project_images,
    check_rendered_image_visual_integrity,
    is_suspicious_center_align,
)
from src.image_editor import _fit_and_draw_region_text
from src.image_inpaint import _surgical_erase_region
from src.image_text_fit import _compute_barrier_safe_bounds
from src.pdf_builder import build_translated_pdf
from src.pdf_extractor import extract_pdf_project
from src.image_pipeline import extract_pdf_images
from src.pdf_typesetter import equalize_sibling_box_scales, typeset_block_on_page
from src.typesetter_geometry import compute_smart_target_rect, parse_toc_entry_parts
from src.verifier_linguistics import check_prose_figure_ui_coherence, sync_prose_figure_ui_coherence
from src.verifier_pdf_scans import scan_compiled_pdf_for_missing_rendered_blocks


def _patch_work_and_output_dirs(work_dir: Path, output_dir: Path) -> ExitStack:
    stack = ExitStack()
    work_modules = [
        config_mod,
        certifier_mod,
        code_comment_mod,
        glossary_mod,
        image_auditor_mod,
        image_editor_mod,
        image_pipeline_mod,
        index_sorter_mod,
        layout_doctor_mod,
        pdf_builder_mod,
        pdf_extractor_mod,
        proof_sheet_mod,
        residual_fixer_mod,
        term_harm_mod,
        title_sync_mod,
        tm_store_mod,
        verifier_mod,
        verifier_ling_mod,
    ]
    for mod in work_modules:
        stack.enter_context(mock.patch.object(mod, "WORK_DIR", work_dir, create=True))
    for mod in (config_mod, certifier_mod, pdf_builder_mod, verifier_mod):
        stack.enter_context(mock.patch.object(mod, "OUTPUT_DIR", output_dir, create=True))
    return stack


class Wave11QualityLeapTests(unittest.TestCase):
    def test_01_flush_right_running_headers_and_single_line_toc_expand_without_crushing(self) -> None:
        page_rect = pymupdf.Rect(0, 0, 540, 720)
        header_blk = {
            "id": "p040_b001",
            "page": 40,
            "type": "PROSE",
            "bbox": [394.66, 43.55, 468.04, 54.11],
            "font_size": 9.5,
            "orig_line_count": 1,
            "align": "left",
            "source_text": "What Are AI Agents?",
            "translated_text": "O que são agentes de IA?",
            "font_category": "serif",
        }
        body_blk = {
            "id": "p040_b003",
            "page": 40,
            "type": "PROSE",
            "bbox": [72.0, 98.37, 468.0, 140.0],
            "font_size": 10.5,
            "orig_line_count": 3,
            "align": "justify",
            "source_text": "Body text",
            "translated_text": "Texto de corpo",
        }
        all_bboxes = [header_blk["bbox"], body_blk["bbox"]]
        h_rect = compute_smart_target_rect(header_blk, all_bboxes, page_rect)
        self.assertEqual(header_blk["align"], "right")
        self.assertLessEqual(h_rect.x1, 469.5)
        self.assertLessEqual(h_rect.x0, 260.0)

        archive = get_font_archive()
        tmp_doc = pymupdf.open()
        try:
            tp = tmp_doc.new_page(width=540, height=720)
            h_res = typeset_block_on_page(tp, header_blk, h_rect, archive, measure_only=True)
            self.assertEqual(h_res["tier"], 1)
            self.assertGreaterEqual(h_res["scale"], 0.98)

            toc_blk = {
                "id": "p009_b030",
                "page": 9,
                "type": "PROSE",
                "bbox": [105.0, 529.64, 267.64, 541.86],
                "font_size": 11.0,
                "orig_line_count": 1,
                "align": "left",
                "source_text": "Lazy loading of nested memory files • 59",
                "translated_text": "Carregamento sob demanda de arquivos de memória aninhados • 59",
                "font_category": "serif",
            }
            toc_body_ref = [72.0, 64.0, 468.0, 120.0]
            t_rect = compute_smart_target_rect(toc_blk, [toc_blk["bbox"], toc_body_ref], page_rect)
            self.assertGreaterEqual(t_rect.x1, 440.0)
            t_res = typeset_block_on_page(tp, toc_blk, t_rect, archive, measure_only=True)
            self.assertEqual(t_res["tier"], 1)
        finally:
            tmp_doc.close()

    def test_02_part_opener_not_split_as_toc_and_outlier_justify_clamped_to_margin(self) -> None:
        part_blk = {
            "id": "p030_b001",
            "page": 30,
            "type": "PROSE",
            "align": "center",
            "bbox": [72.0, 89.28, 468.0, 158.64],
            "orig_line_count": 1,
            "font_size": 48.0,
            "source_text": "Part 1",
            "translated_text": "Parte\u00a01",
        }
        part_rect = pymupdf.Rect(part_blk["bbox"])
        self.assertIsNone(
            parse_toc_entry_parts(
                part_blk,
                "<p>Parte\u00a01</p>",
                part_rect,
                page_width=540.0,
                fsize=48.0,
            )
        )

        page_rect = pymupdf.Rect(0, 0, 540, 720)
        centered_rect = compute_smart_target_rect(dict(part_blk), [part_blk["bbox"]], page_rect)
        self.assertGreaterEqual(centered_rect.x0, 24.0)
        self.assertLessEqual(centered_rect.x1, 516.0)

        outlier_blk = {
            "id": "p233_b013",
            "page": 233,
            "type": "PROSE",
            "align": "justify",
            "bbox": [87.32, 230.82, 544.39, 285.16],
            "orig_line_count": 4,
            "font_size": 10.5,
            "source_text": "EV/EBITDA sits above financing.",
            "translated_text": "O EV/EBITDA fica acima da linha de financiamento.",
        }
        normal_peer_bbox = [72.0, 185.0, 460.0, 215.0]
        clamped_rect = compute_smart_target_rect(
            outlier_blk, [outlier_blk["bbox"], normal_peer_bbox], page_rect
        )
        self.assertLessEqual(clamped_rect.x1, 504.0)

    def test_03_stacked_display_title_equalization_and_zero_drop_micro_typesetting(self) -> None:
        archive = get_font_archive()
        page_rect = pymupdf.Rect(0, 0, 595, 842)
        title_blocks = [
            {
                "id": "p001_b003",
                "page": 1,
                "type": "PROSE",
                "bbox": [56.69, 290.27, 391.75, 356.41],
                "font_size": 59.0,
                "orig_line_count": 1,
                "align": "left",
                "bold": True,
                "font_category": "sans",
                "source_text": "Natural Language",
                "translated_text": "Processamento de",
            },
            {
                "id": "p001_b004",
                "page": 1,
                "type": "PROSE",
                "bbox": [56.69, 348.26, 337.89, 414.40],
                "font_size": 59.0,
                "orig_line_count": 1,
                "align": "left",
                "bold": True,
                "font_category": "sans",
                "source_text": "Processing and",
                "translated_text": "Linguagem Natural e",
            },
            {
                "id": "p001_b005",
                "page": 1,
                "type": "PROSE",
                "bbox": [56.69, 406.26, 357.76, 472.40],
                "font_size": 59.0,
                "orig_line_count": 1,
                "align": "left",
                "bold": True,
                "font_category": "sans",
                "source_text": "Large Language",
                "translated_text": "Grandes Modelos de",
            },
            {
                "id": "p001_b006",
                "page": 1,
                "type": "PROSE",
                "bbox": [56.69, 464.26, 189.38, 530.40],
                "font_size": 59.0,
                "orig_line_count": 1,
                "align": "left",
                "bold": True,
                "font_category": "sans",
                "source_text": "Models",
                "translated_text": "Linguagem",
            },
        ]
        all_bboxes = [b["bbox"] for b in title_blocks]
        eq_groups = equalize_sibling_box_scales(title_blocks, all_bboxes, page_rect, archive)
        self.assertGreaterEqual(eq_groups, 1)
        eq_sizes = {b["font_size"] for b in title_blocks}
        self.assertEqual(len(eq_sizes), 1, f"Tamanhos divergentes no título empilhado: {eq_sizes}")
        for b in title_blocks:
            self.assertGreaterEqual(b["font_size"] / 59.0, 0.72)

        with tempfile.TemporaryDirectory() as td:
            out_pdf = Path(td) / "micro_zero_drop.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            micro_blocks = [
                {
                    "id": "p091_b019",
                    "page": 1,
                    "type": "DIAGRAM_LABEL",
                    "bbox": [101.7, 539.7, 128.6, 549.0],
                    "font_size": 4.4,
                    "orig_line_count": 1,
                    "align": "center",
                    "font_category": "sans",
                    "source_text": "m<sub>1</sub>–m<sub>200</sub>",
                    "translated_text": "m<sub>1</sub>–m<sub>200</sub>",
                },
                {
                    "id": "p042_b006",
                    "page": 1,
                    "type": "PROSE",
                    "bbox": [520.8, 90.3, 534.5, 107.8],
                    "font_size": 15.0,
                    "orig_line_count": 1,
                    "align": "left",
                    "font_category": "sans",
                    "source_text": "in",
                    "translated_text": "em",
                },
            ]
            for mb in micro_blocks:
                typeset_block_on_page(page, mb, pymupdf.Rect(mb["bbox"]), archive, measure_only=False)
            doc.save(str(out_pdf))
            doc.close()

            missing = scan_compiled_pdf_for_missing_rendered_blocks(out_pdf, micro_blocks, start_page=1)
            self.assertEqual(missing, [], f"Blocos micro deveriam renderizar glifos reais: {missing}")

    def test_04_surgical_erase_preserves_same_color_widgets_vertical_bars_and_bw_icons(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Parte 1: barra vertical laranja (39x121px) + quadrado laranja (41x43px) + texto da mesma cor (#f37042)
            bg_rgb = (241, 238, 229)  # #f1eee5
            fg_rgb = (243, 112, 66)   # #f37042
            orig_pil = Image.new("RGB", (600, 260), bg_rgb)
            draw_o = ImageDraw.Draw(orig_pil)
            draw_o.rectangle([40, 30, 78, 150], fill=fg_rgb)   # barra vertical 39x121
            draw_o.rectangle([40, 165, 80, 207], fill=fg_rgb)  # quadrado 41x43
            font_sans = ImageFont.truetype(get_pillow_font_path("sans", bold=True), 22)
            draw_o.text((130, 80), "Finance", font=font_sans, fill=fg_rgb)

            reg_color = {
                "region_id": "r01",
                "bbox": [20, 20, 540, 230],
                "bg_color": "#f1eee5",
                "fg_color": "#f37042",
                "bg_std": 0.0,
                "line_count": 1,
                "align": "left",
                "font_category": "sans",
                "bold": True,
                "source_text": "Finance",
                "translated_text": "Finanças",
            }
            img_np = np.array(orig_pil)
            _surgical_erase_region(img_np, reg_color, structural_mask=None)
            # Letras antigas à direita (x=130..240) devem ter sido limpas ao fundo
            text_zone_diff = np.linalg.norm(
                img_np[75:110, 130:250].astype(np.float32) - np.array(bg_rgb, dtype=np.float32),
                axis=2,
            )
            self.assertLess(float((text_zone_diff > 25.0).mean()), 0.01)

            erased_copy = img_np.copy()
            rend_pil = Image.fromarray(img_np)
            draw_r = ImageDraw.Draw(rend_pil)
            _fit_and_draw_region_text(
                rend_pil,
                draw_r,
                reg_color,
                structural_mask=None,
                all_regions=[reg_color],
                erased_img_np=erased_copy,
            )
            orig_p1 = td_path / "orig1.png"
            rend_p1 = td_path / "rend1.png"
            orig_pil.save(str(orig_p1))
            rend_pil.save(str(rend_p1))
            losses1 = check_rendered_image_visual_integrity(orig_p1, rend_p1, regions=[reg_color])
            self.assertEqual(losses1, [], f"Widgets laranja da mesma cor do texto deveriam sobreviver: {losses1}")

            # Parte 2: ícone gráfico P&B (38x46px) na margem esquerda + 3 linhas de texto 14px à direita
            orig_bw = Image.new("RGB", (600, 220), (255, 255, 255))
            draw_bw = ImageDraw.Draw(orig_bw)
            draw_bw.rectangle([28, 45, 65, 90], fill=(12, 12, 12))  # ícone 38x46 (area ~1748px)
            small_font = ImageFont.truetype(get_pillow_font_path("sans", bold=False), 14)
            draw_bw.text((90, 42), "Approximately 25-30 students and staff", font=small_font, fill=(5, 5, 5))
            draw_bw.text((90, 72), "participated in the baseline user study", font=small_font, fill=(5, 5, 5))
            draw_bw.text((90, 102), "across three academic semesters total", font=small_font, fill=(5, 5, 5))

            reg_bw = {
                "region_id": "r02",
                "bbox": [20, 30, 520, 190],
                "bg_color": "#ffffff",
                "fg_color": "#050505",
                "bg_std": 0.0,
                "line_count": 3,
                "align": "left",
                "font_category": "sans",
                "source_text": "Approximately 25-30 students and staff participated",
                "translated_text": "Cerca de 25 a 30 alunos participaram",
            }
            bw_np = np.array(orig_bw)
            _surgical_erase_region(bw_np, reg_bw, structural_mask=None)
            sx1, _sx2, _align = _compute_barrier_safe_bounds(
                reg_bw["bbox"],
                orig_bw.size,
                structural_mask=None,
                all_regions=[reg_bw],
                erased_img_np=bw_np,
                bg_rgb=(255, 255, 255),
                explicit_align="left",
                bg_std=0.0,
            )
            self.assertGreaterEqual(sx1, 66)

            bw_erased_copy = bw_np.copy()
            rend_bw = Image.fromarray(bw_np)
            draw_bw_r = ImageDraw.Draw(rend_bw)
            _fit_and_draw_region_text(
                rend_bw,
                draw_bw_r,
                reg_bw,
                structural_mask=None,
                all_regions=[reg_bw],
                erased_img_np=bw_erased_copy,
            )
            orig_p2 = td_path / "orig2.png"
            rend_p2 = td_path / "rend2.png"
            orig_bw.save(str(orig_p2))
            rend_bw.save(str(rend_p2))
            losses2 = check_rendered_image_visual_integrity(orig_p2, rend_p2, regions=[reg_bw])
            self.assertEqual(losses2, [], f"Ícone P&B protegido não deveria sofrer perda: {losses2}")

    def test_05_container_aware_center_align_prose_figure_inflection_and_certify_repair_pack(self) -> None:
        boxed_reg = {
            "align": "center",
            "rotation": 0,
            "container_box": [10, 85, 150, 155],
            "bbox": [15, 91, 142, 148],
            "translated_text": "Entrada de texto: Um texto longo",
        }
        self.assertFalse(is_suspicious_center_align(boxed_reg, img_width=1360))

        loose_reg = {
            "region_id": "r01",
            "align": "center",
            "rotation": 0,
            "bbox": [22, 84, 467, 158],
            "source_text": "PaddlePaddle is a deep learning framework",
            "translated_text": "PaddlePaddle é uma plataforma de aprendizado profundo",
        }
        self.assertTrue(is_suspicious_center_align(loose_reg, img_width=1360))

        # Flexão verbal em check_prose_figure_ui_coherence
        inflected_blocks = [
            {
                "id": "p256_b002",
                "page": 256,
                "source_text": 'Click the button <b>update your progress</b>.',
                "translated_text": 'Clique no botão <b>atualizar seu progresso</b>.',
            }
        ]
        inflected_manifest = {
            "images": [
                {
                    "xref": 1021,
                    "pages": [256],
                    "has_translatable_text": True,
                    "regions": [
                        {
                            "region_id": "r01",
                            "source_text": "update your progress",
                            "translated_text": "Atualize seu progresso",
                        }
                    ],
                }
            ]
        }
        self.assertEqual(check_prose_figure_ui_coherence(inflected_blocks, inflected_manifest), [])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            work_dir = td_path / "work"
            out_dir = td_path / "output"
            work_dir.mkdir()
            out_dir.mkdir()

            with _patch_work_and_output_dirs(work_dir, out_dir):
                src_pdf = td_path / "repair_src.pdf"
                doc = pymupdf.open()
                p1 = doc.new_page(width=595, height=842)
                p1.insert_htmlbox(pymupdf.Rect(72, 105, 450, 140), "Click the <b>Yes</b> button on the panel.")
                p2 = doc.new_page(width=595, height=842)
                p2.insert_text(
                    (72, 120),
                    "This entire paragraph was left completely untranslated in English for testing.",
                    fontname="helv",
                    fontsize=11,
                )
                doc.save(str(src_pdf))
                doc.close()

                book_id = "wave11_repair_book"
                with redirect_stdout(io.StringIO()):
                    extract_pdf_project(src_pdf, book_id=book_id, use_vision=False)

                # Cria imagem dummy + manifesto para testar auto_fix de suspicious_center_align e sync_prose_figure_ui_coherence
                img_dir = work_dir / book_id / "images"
                img_dir.mkdir(parents=True, exist_ok=True)
                dummy_img = Image.new("RGB", (1360, 400), (255, 255, 255))
                dummy_img.save(str(img_dir / "orig_xref_900.png"))
                (img_dir / "images_manifest.json").write_text(
                    json.dumps(
                        {
                            "book_id": book_id,
                            "images": [
                                {
                                    "xref": 900,
                                    "pages": [1],
                                    "width": 1360,
                                    "height": 400,
                                    "original_file": "orig_xref_900.png",
                                    "translated_file": "translated_xref_900.png",
                                    "proof_file": "proof_xref_900.png",
                                    "has_translatable_text": True,
                                    "regions": [
                                        {
                                            "region_id": "r01",
                                            "bbox": [22, 84, 467, 158],
                                            "align": "center",
                                            "rotation": 0,
                                            "bg_color": "#ffffff",
                                            "fg_color": "#111111",
                                            "bg_std": 0.0,
                                            "line_count": 2,
                                            "source_text": "PaddlePaddle is a deep learning framework",
                                            "translated_text": "PaddlePaddle é uma plataforma de aprendizado profundo",
                                        },
                                        {
                                            "region_id": "r02",
                                            "bbox": [520, 90, 620, 125],
                                            "align": "center",
                                            "rotation": 0,
                                            "bg_color": "#ffffff",
                                            "fg_color": "#111111",
                                            "bg_std": 0.0,
                                            "line_count": 1,
                                            "source_text": "Yes",
                                            "translated_text": "Sim",
                                        },
                                    ],
                                }
                            ],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                bpath = work_dir / book_id / "batches" / "batch_001.json"
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                for b in bdata["blocks"]:
                    if b["page"] == 1:
                        b["translated_text"] = "Clique no botão <b>Yes</b> no painel."
                    else:
                        # Deixa propositalmente em inglês igual ao original para provocar falha bloqueante no certify
                        b["translated_text"] = "This entire paragraph was left completely untranslated in English for testing."
                bpath.write_text(json.dumps(bdata, ensure_ascii=False, indent=2), encoding="utf-8")

                # 1. audit_project_images com auto_fix=True corrige align='center' suspeito para 'left'
                img_rep = audit_project_images(book_id, scan_rendered=False, auto_fix=True)
                self.assertEqual(img_rep["counts"]["suspicious_center_align"], 0)
                updated_man = json.loads((img_dir / "images_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(updated_man["images"][0]["regions"][0]["align"], "left")

                # 2. sync_prose_figure_ui_coherence traduz <b>Yes</b> na prosa para <b>Sim</b>
                sync_res = sync_prose_figure_ui_coherence(book_id, auto_fix=True)
                self.assertEqual(sync_res["synced_ui_terms_count"], 1)
                updated_batch = json.loads(bpath.read_text(encoding="utf-8"))
                self.assertIn("<b>Sim</b>", updated_batch["blocks"][0]["translated_text"])

                # 3. certify_project com lote reprovado gera repair_pack.json com affected_pages e recommended_commands
                cert = certifier_mod.certify_project(book_id, scan_rendered_images=False, generate_proofs=False)
                self.assertEqual(cert["status"], "FAILED")
                repair_pack_path = work_dir / book_id / "repair_pack.json"
                self.assertTrue(repair_pack_path.is_file())
                self.assertEqual(cert.get("repair_pack_path"), str(repair_pack_path))
                rq = cert["repair_queue"]
                self.assertIn("affected_pages", rq)
                self.assertIn("recommended_commands", rq)
                self.assertTrue(isinstance(rq["recommended_commands"], list))

    def test_06_scanned_image_only_pdf_page_ocr_fallback_builds_searchable_vector_pt_br(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            work_dir = td_path / "work"
            out_dir = td_path / "output"
            work_dir.mkdir()
            out_dir.mkdir()

            # Cria imagem escaneada de página inteira (papel branco, texto inglês nítido desenhado com Pillow)
            scan_img = Image.new("RGB", (1190, 1684), (255, 255, 255))
            sdraw = ImageDraw.Draw(scan_img)
            hfont = ImageFont.truetype(get_pillow_font_path("sans", bold=True), 44)
            pfont = ImageFont.truetype(get_pillow_font_path("sans", bold=False), 32)
            sdraw.text((130, 180), "Scanned Chapter Overview", font=hfont, fill=(15, 15, 15))
            sdraw.text(
                (130, 290),
                "Modern systems process scanned pages with",
                font=pfont,
                fill=(20, 20, 20),
            )
            sdraw.text(
                (130, 340),
                "editable vector output in Portuguese.",
                font=pfont,
                fill=(20, 20, 20),
            )
            scan_png = td_path / "scanned_p2.png"
            scan_img.save(str(scan_png))

            src_pdf = td_path / "mixed_scanned.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page(width=595, height=842)
            p1.insert_text((72, 120), "Vector Introduction Page", fontname="helv", fontsize=16)
            p2 = doc.new_page(width=595, height=842)
            p2.insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(scan_png))
            doc.save(str(src_pdf))
            doc.close()

            with _patch_work_and_output_dirs(work_dir, out_dir):
                book_id = "wave11_scanned_book"
                manifest = extract_pdf_project(src_pdf, book_id=book_id, use_vision=False)
                img_manifest = extract_pdf_images(src_pdf, book_id=book_id)

                self.assertEqual(manifest.get("scanned_ocr_pages"), [2])
                self.assertEqual(manifest.get("extraction_health", {}).get("scanned_ocr_pages_count"), 1)

                # A imagem raster de pág. 2 foi vetorizada por fallback OCR -> marcada como skip_image=True
                p2_imgs = [im for im in img_manifest.get("images", []) if 2 in im.get("pages", [])]
                self.assertEqual(len(p2_imgs), 1)
                self.assertTrue(p2_imgs[0].get("skip_image"))
                self.assertEqual(p2_imgs[0].get("image_kind"), "scanned_page_vectorized")

                bpath = work_dir / book_id / "batches" / "batch_001.json"
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                p2_blocks = [b for b in bdata["blocks"] if b["page"] == 2 and b.get("is_scanned_ocr_block")]
                self.assertGreaterEqual(len(p2_blocks), 2)

                for b in bdata["blocks"]:
                    if b["page"] == 1:
                        b["translated_text"] = "Página Vetorial de Introdução"
                    elif "overview" in b["source_text"].lower():
                        b["translated_text"] = "Visão Geral do Capítulo Escaneado"
                    else:
                        b["translated_text"] = "Sistemas modernos processam páginas escaneadas com cuidado."
                bpath.write_text(json.dumps(bdata, ensure_ascii=False, indent=2), encoding="utf-8")

                out_pdf = td_path / "compiled_scanned_ptbr.pdf"
                build_translated_pdf(book_id, output_path=out_pdf, auto_incremental=False)
                self.assertTrue(out_pdf.is_file())

                with pymupdf.open(str(out_pdf)) as out_doc:
                    p2_text = out_doc[1].get_text("text")
                    self.assertIn("Capítulo Escaneado", p2_text)
                    self.assertIn("Sistemas modernos", p2_text)


if __name__ == "__main__":
    unittest.main()
