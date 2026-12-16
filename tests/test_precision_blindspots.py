"""Testes de regressão para fechamento de pontos cegos de extração, diagramas, respiro vertical e autocura."""
import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from src.config import WORK_DIR
from src.extractor_tables import _line_metrics
from src.image_auditor import audit_project_images, check_rendered_image_visual_integrity
from src.image_text_fit import _compute_region_font_fit
from src.layout_doctor import diagnose_and_heal_project_layout
from src.pdf_extractor import _extract_single_page_blocks
from src.typesetter_geometry import compute_smart_target_rect, extract_page_vector_obstacles
from src.verifier_linguistics import check_style_fidelity
from src.verifier_pdf_scans import scan_compiled_pdf_for_residual_english


class PrecisionBlindspotsTests(unittest.TestCase):
    def test_line_metrics_keeps_mono_category_when_emoji_present(self) -> None:
        line = {
            "bbox": [72.0, 100.0, 310.0, 112.0],
            "spans": [
                {"text": "###", "font": "Courier", "size": 9.0, "flags": 0, "color": 0xF8F8F2, "bbox": [72, 100, 90, 112]},
                {"text": "✅", "font": "NotoEmoji", "size": 9.0, "flags": 0, "color": 0x50FA7B, "bbox": [91, 100, 101, 112]},
                {
                    "text": " Bottom Line Recommendation",
                    "font": "Courier",
                    "size": 9.0,
                    "flags": 0,
                    "color": 0xF8F8F2,
                    "bbox": [102, 100, 310, 112],
                },
            ],
        }
        metrics = _line_metrics(line)
        self.assertEqual(metrics["category"], "mono")

    def test_extractor_handles_spaced_docstrings_concat_prompts_fstrings_and_quoted_args(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        # Caixa cinza de código (#f3f3f3)
        page.draw_rect(pymupdf.Rect(54, 60, 540, 470), fill=(0.95, 0.95, 0.95), color=None)

        # 0. Cauda de código no topo de caixa cinza isolada — JAMAIS pode virar DIAGRAM_LABEL
        page.draw_rect(pymupdf.Rect(54, 18, 540, 48), fill=(0.95, 0.95, 0.95), color=None)
        page.insert_text((70, 30), ")", fontname="cour", fontsize=8.5, color=(0.22, 0.23, 0.26))
        page.insert_text((70, 42), "return new, obs", fontname="cour", fontsize=8.5, color=(0.65, 0.15, 0.64))

        # 1. Docstring com espaço imediatamente após """
        page.insert_text(
            (66, 80),
            'def get_ratios(ticker: str):',
            fontname="cour",
            fontsize=8.5,
            color=(0.22, 0.23, 0.26),
        )
        page.insert_text(
            (78, 94),
            '""" Get profitability, valuation and liquidity ratios for a given ticker. """',
            fontname="cour",
            fontsize=8.5,
            color=(0.31, 0.63, 0.31),
        )

        # 2. f-string multi-span com chave de dicionário + linha só com variável + dict Python real (deve ficar travado)
        page.insert_text((66, 118), 'doc_txt = f"""', fontname="cour", fontsize=8.5, color=(0.22, 0.23, 0.26))
        page.insert_text((66, 132), "What Worked: ", fontname="cour", fontsize=8.5, color=(0.31, 0.63, 0.31))
        page.insert_text((136, 132), "{episodic_memory[", fontname="cour", fontsize=8.5, color=(0.89, 0.34, 0.29))
        page.insert_text((226, 132), "'what_worked'", fontname="cour", fontsize=8.5, color=(0.31, 0.63, 0.31))
        page.insert_text((296, 132), "]}", fontname="cour", fontsize=8.5, color=(0.89, 0.34, 0.29))

        page.insert_text((66, 146), "{episodic_memory[", fontname="cour", fontsize=8.5, color=(0.89, 0.34, 0.29))
        page.insert_text((156, 146), "'trajectory'", fontname="cour", fontsize=8.5, color=(0.31, 0.63, 0.31))
        page.insert_text((222, 146), "]}", fontname="cour", fontsize=8.5, color=(0.89, 0.34, 0.29))
        page.insert_text((66, 160), '"""', fontname="cour", fontsize=8.5, color=(0.31, 0.63, 0.31))

        page.insert_text((66, 178), '"what_worked"', fontname="cour", fontsize=8.5, color=(0.31, 0.63, 0.31))
        page.insert_text((138, 178), ': episodic_memory["what_worked"],', fontname="cour", fontsize=8.5, color=(0.22, 0.23, 0.26))

        # 3. Prompt concatenado com `+ f""""` e continuação na linha seguinte
        page.insert_text(
            (66, 206),
            "msg = base_msg + ",
            fontname="cour",
            fontsize=8.5,
            color=(0.22, 0.23, 0.26),
        )
        page.insert_text(
            (156, 206),
            'f""""Here are relevant insights from',
            fontname="cour",
            fontsize=8.5,
            color=(0.31, 0.63, 0.31),
        )
        page.insert_text(
            (66, 220),
            "past rebalancing episodes. Use them as guidance:",
            fontname="cour",
            fontsize=8.5,
            color=(0.31, 0.63, 0.31),
        )
        page.insert_text((66, 234), '"""', fontname="cour", fontsize=8.5, color=(0.31, 0.63, 0.31))

        # 4. Argumento de chamada em linha própria com prompt natural vs literal técnico (que deve ficar travado)
        page.insert_text(
            (66, 260),
            "res = Runner.run(agent,",
            fontname="cour",
            fontsize=8.5,
            color=(0.22, 0.23, 0.26),
        )
        page.insert_text(
            (82, 274),
            "'Provide Apple fundamentals'",
            fontname="cour",
            fontsize=8.5,
            color=(0.31, 0.63, 0.31),
        )
        page.insert_text((230, 274), ")", fontname="cour", fontsize=8.5, color=(0.22, 0.23, 0.26))
        page.insert_text(
            (82, 294),
            '"text-embedding-3-small"',
            fontname="cour",
            fontsize=8.5,
            color=(0.31, 0.63, 0.31),
        )
        page.insert_text((212, 294), ")", fontname="cour", fontsize=8.5, color=(0.22, 0.23, 0.26))

        blocks = _extract_single_page_blocks(page, 1, {}, Counter())
        doc.close()

        srcs = [b["source_text"] for b in blocks]
        joined = "\n".join(srcs)

        # Cauda `) return new, obs` deve permanecer 100% travada
        self.assertFalse(any("return" in s and "obs" in s for s in srcs), f"Código vazou: {srcs}")
        # Docstring com espaço após """ extraída
        self.assertIn("Get profitability, valuation and liquidity ratios", joined)
        # f-string `What Worked:` extraída com `{episodic_memory['what_worked']}` protegido em <c>
        ww_blk = next((b for b in blocks if "What Worked:" in b["source_text"]), None)
        self.assertIsNotNone(ww_blk, f"Faltou linha f-string What Worked: {srcs}")
        self.assertTrue(
            any("episodic_memory" in v for v in (ww_blk["protected_tokens"] or {}).values()),
            f"Expressão f-string não protegida em <c>: {ww_blk}",
        )
        # Linha pura `{episodic_memory['trajectory']}` e dict `"what_worked": ...` continuam travados
        self.assertFalse(any("trajectory" in s for s in srcs), f"Placeholder puro não deveria extrair: {srcs}")
        self.assertFalse(any(': episodic_memory' in s for s in srcs), f"Linha de dict Python vazou: {srcs}")
        # Prompt concatenado `+ f""""Here are relevant insights...` extraído junto com continuação e prefixo em <c>
        concat_blk = next(
            (b for b in blocks if "Here are relevant insights" in b["source_text"] and "past rebalancing episodes" in b["source_text"]),
            None,
        )
        self.assertIsNotNone(concat_blk, f"Prompt concatenado não extraído completo: {srcs}")
        self.assertTrue(
            any("msg = base_msg +" in v for v in (concat_blk["protected_tokens"] or {}).values()),
            f"Prefixo de atribuição concatenada não protegido em <c>: {concat_blk}",
        )
        # Argumento natural `'Provide Apple fundamentals')` extraído com aspas/parêntese em <c>, mas `"text-embedding-3-small")` travado
        arg_blk = next((b for b in blocks if "Provide Apple fundamentals" in b["source_text"]), None)
        self.assertIsNotNone(arg_blk, f"Argumento de prompt faltou: {srcs}")
        self.assertTrue(
            any(")" in v for v in (arg_blk["protected_tokens"] or {}).values()),
            f"Parêntese final do argumento não protegido em <c>: {arg_blk}",
        )
        self.assertFalse(any("text-embedding-3-small" in s for s in srcs), f"Nome de modelo vazou: {srcs}")

    def test_dark_box_json_array_dict_continuation_and_kv_table_rows(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)

        # Caixa escura 1: continuação de array JSON no topo da página
        page.draw_rect(pymupdf.Rect(54, 40, 540, 130), fill=(0.14, 0.15, 0.18), color=None)
        page.insert_text((66, 58), 'especially when reallocating aggressively.",', fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))
        page.insert_text((66, 72), '"Rebalancing decisions should consider user\\u2019s risk profile and potential', fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))
        page.insert_text((66, 86), 'trading costs alongside market signals."', fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))
        page.insert_text((66, 100), "]", fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))
        page.insert_text((66, 114), "}", fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))

        # Caixa escura 2: continuação de dict Python sem `{` inicial na página
        page.draw_rect(pymupdf.Rect(54, 150, 540, 220), fill=(0.14, 0.15, 0.18), color=None)
        page.insert_text((66, 170), "'score': 8,", fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))
        page.insert_text((66, 184), '\'reasoning\': "The put spread sizing scores well across all three dimensions."}', fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))

        # Caixa escura 3: tabela de console alinhada `Key : Value` (não deve colapsar em 1 único parágrafo!)
        page.draw_rect(pymupdf.Rect(54, 240, 540, 340), fill=(0.14, 0.15, 0.18), color=None)
        page.insert_text((66, 260), "Universe        : TSLA, MSFT, NVDA", fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))
        page.insert_text((66, 274), "Window          : 2026-01-01 to 2026-04-01  (weekly W-FRI rebalance)", fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))
        page.insert_text((66, 288), "Trades executed : 24", fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))
        page.insert_text((66, 302), "Hit rate        : 54.2%", fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))

        blocks = _extract_single_page_blocks(page, 1, {}, Counter())
        doc.close()

        srcs = [b["source_text"] for b in blocks]
        self.assertTrue(any("especially when reallocating aggressively" in s for s in srcs), srcs)
        self.assertTrue(any("Rebalancing decisions should consider" in s for s in srcs), srcs)

        dict_blk = next((b for b in blocks if "put spread sizing scores well" in b["source_text"]), None)
        self.assertIsNotNone(dict_blk, f"Continuação de dict não extraída: {srcs}")
        self.assertTrue(
            any("reasoning" in v for v in (dict_blk["protected_tokens"] or {}).values()),
            f"Chaves de continuação de dict não foram protegidas em <c>: {dict_blk}",
        )

        # Cada linha `Key : Value` deve ser extraída individualmente (orig_line_count == 1), preservando a tabela!
        kv_blocks = [b for b in blocks if any(k in b["source_text"] for k in ("Universe", "Window", "Trades executed", "Hit rate"))]
        self.assertEqual(len(kv_blocks), 4, f"Linhas Key:Value deveriam ficar separadas (4 blocos): {kv_blocks}")
        self.assertTrue(all(b["orig_line_count"] == 1 for b in kv_blocks))

    def test_residual_scanner_ignores_pure_triple_quote_openers_schemas_and_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_p = Path(tmp) / "compiled.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=595, height=842)
            page.draw_rect(pymupdf.Rect(54, 60, 540, 180), fill=(0.95, 0.95, 0.95), color=None)
            page.insert_text((66, 80), 'FINANCIAL_DATA_INSTRUCTIONS = """', fontname="cour", fontsize=8.5, color=(0.31, 0.63, 0.31))
            page.insert_text((66, 100), '"stance": "BUY|HOLD|SELL",', fontname="cour", fontsize=8.5, color=(0.31, 0.63, 0.31))
            page.insert_text((66, 120), '"reasons": [string, string, string],', fontname="cour", fontsize=8.5, color=(0.31, 0.63, 0.31))

            page.draw_rect(pymupdf.Rect(54, 210, 540, 280), fill=(0.14, 0.15, 0.18), color=None)
            page.insert_text((66, 230), "[ ] agent:OrchestratorAgent (9665 ms)", fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))
            page.insert_text((66, 246), "ticker verdict          llm tools errs cost$     ms", fontname="cour", fontsize=8.5, color=(0.97, 0.97, 0.95))
            doc.save(str(pdf_p))
            doc.close()

            res = scan_compiled_pdf_for_residual_english(pdf_p)
            self.assertEqual(res["pages_count"], 0, f"Falso alarme em linhas técnicas válidas: {res}")

    def test_chart_xy_axis_bold_harmonization_and_left_margin_caption_align(self) -> None:
        from src.image_editor import _render_single_image_entry

        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp)
            img = Image.new("RGB", (800, 500), (255, 255, 255))
            img.save(str(img_dir / "chart_orig.png"))
            entry = {
                "xref": 101,
                "pages": [10],
                "image_kind": "chart_plot",
                "original_file": "chart_orig.png",
                "translated_file": "chart_pt.png",
                "proof_file": "chart_proof.png",
                "has_translatable_text": True,
                "regions": [
                    # Eixo Y rotacionado 90° com falso positivo bold=True
                    {
                        "region_id": "r01",
                        "bbox": [24, 120, 46, 360],
                        "rotation": 90,
                        "line_count": 1,
                        "bold": True,
                        "bg_color": "#ffffff",
                        "fg_color": "#111111",
                        "source_text": "Cumulative Return (%)",
                        "translated_text": "Retorno acumulado (%)",
                    },
                    # Eixo X horizontal embaixo com bold=False
                    {
                        "region_id": "r02",
                        "bbox": [310, 452, 490, 474],
                        "rotation": 0,
                        "line_count": 1,
                        "bold": False,
                        "bg_color": "#ffffff",
                        "fg_color": "#111111",
                        "source_text": "Trading Days",
                        "translated_text": "Dias de negociação",
                    },
                ],
            }
            _render_single_image_entry(entry, img_dir)
            self.assertFalse(entry["regions"][0]["bold"], "Eixo Y deveria harmonizar bold=False com eixo X par")
            self.assertFalse(entry["regions"][1]["bold"])

            # Nota ancorada à margem esquerda (>= 5 palavras, sem container_box) deve usar eff_align == 'left'
            draw = ImageDraw.Draw(img)
            left_note = {
                "bbox": [40, 20, 380, 44],
                "rotation": 0,
                "line_count": 1,
                "align": "center",
                "bg_color": "#ffffff",
                "fg_color": "#111111",
                "translated_text": "Decompor o objetivo em subtarefas com dependências claras",
            }
            fit = _compute_region_font_fit(draw, img.size, left_note)
            self.assertIsNotNone(fit)
            self.assertEqual(fit[5], "left")

    def test_widget_loss_ignores_single_erased_letter_but_blocks_on_colored_widget_loss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = WORK_DIR / "_test_widget_gate_tmp"
            idir = pdir / "images"
            idir.mkdir(parents=True, exist_ok=True)
            try:
                # 1. Região de texto alta onde apenas uma letra maiúscula P&B 17x17px desapareceu -> NÃO é bw_icon_loss
                orig = np.full((240, 400, 3), 255, dtype=np.uint8)
                orig[80:97, 60:77] = 20  # letra 17x17px
                rend = np.full((240, 400, 3), 255, dtype=np.uint8)
                orig_p = Path(tmp) / "o1.png"
                rend_p = Path(tmp) / "r1.png"
                cv2.imwrite(str(orig_p), orig)
                cv2.imwrite(str(rend_p), rend)
                regs = [{"bbox": [40, 60, 280, 140], "line_count": 3, "bg_color": "#ffffff", "fg_color": "#111111"}]
                self.assertEqual(check_rendered_image_visual_integrity(orig_p, rend_p, regions=regs), [])

                # 2. Botão colorido destruído em projeto real -> check-images deve retornar status == FAILED
                orig2 = np.full((240, 400, 3), 255, dtype=np.uint8)
                orig2[90:135, 120:220] = (180, 95, 26)  # botão azul sólido
                rend2 = np.full((240, 400, 3), 255, dtype=np.uint8)
                cv2.imwrite(str(idir / "img_orig.png"), orig2)
                cv2.imwrite(str(idir / "img_pt.png"), rend2)
                (idir / "images_manifest.json").write_text(
                    json.dumps(
                        {
                            "images": [
                                {
                                    "xref": 55,
                                    "pages": [3],
                                    "width": 400,
                                    "height": 240,
                                    "has_translatable_text": True,
                                    "original_file": "img_orig.png",
                                    "translated_file": "img_pt.png",
                                    "regions": [
                                        {
                                            "region_id": "r01",
                                            "bbox": [110, 80, 230, 145],
                                            "bg_color": "#f5f5f5",
                                            "fg_color": "#111111",
                                            "source_text": "Submit order",
                                            "translated_text": "Enviar ordem",
                                        }
                                    ],
                                }
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                rep = audit_project_images("_test_widget_gate_tmp", scan_rendered=False)
                self.assertEqual(rep["status"], "FAILED")
                self.assertGreaterEqual(rep["hard_errors_count"], 1)
            finally:
                shutil.rmtree(pdir, ignore_errors=True)

    def test_heading_maintains_breathing_room_above_box_top_border(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        # Caixa escura começando em y0 = 216.0
        page.draw_rect(pymupdf.Rect(66, 216.0, 520, 340.0), fill=(0.14, 0.15, 0.18), color=None)
        vec_obs = extract_page_vector_obstacles(page)
        doc.close()

        heading_blk = {
            "id": "p010_b004",
            "type": "HEADING",
            "bbox": [66.0, 200.0, 240.0, 214.0],
            "font_size": 12.0,
            "bold": True,
            "align": "left",
            "orig_line_count": 1,
            "source_text": "Reading the output",
            "translated_text": "Lendo a saída",
        }
        t_rect = compute_smart_target_rect(
            heading_blk,
            [heading_blk["bbox"]],
            pymupdf.Rect(0, 0, 595, 842),
            vector_obstacles=vec_obs,
        )
        # Deve manter pelo menos 3.5pt de respiro antes da borda superior da caixa (y0 = 216.0)
        self.assertLessEqual(t_rect.y1, 212.6, f"Título colou na caixa abaixo: {t_rect}")

    def test_style_fidelity_allows_markdown_bold_and_doctor_heals_phantom_bold(self) -> None:
        # 1. Markdown **...** convertido em <b>...</b> NÃO é negrito fantasma
        md_findings = check_style_fidelity(
            "2. **The PEG of 2.49 is the most concerning single figure.** It signals premium pricing.",
            "2. <b>O PEG de 2,49 é o número isolado mais preocupante.</b> Ele sinaliza preço elevado.",
            block_bold=False,
        )
        self.assertEqual([f for f in md_findings if f["kind"] == "phantom_bold_added"], [])

        # 2. Doctor --apply remove negrito fantasma de bloco inteiro quando o original tinha zero negrito
        tmp_book = "_test_doctor_phantom_bold"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        bdir.mkdir(parents=True, exist_ok=True)
        try:
            (pdir / "manifest.json").write_text(
                json.dumps({"book_id": tmp_book, "source_pdf": "nonexistent.pdf", "total_pages": 5}),
                encoding="utf-8",
            )
            bfile = bdir / "batch_001.json"
            bfile.write_text(
                json.dumps(
                    {
                        "batch_id": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "bbox": [72.0, 120.0, 480.0, 150.0],
                                "font_size": 10.0,
                                "bold": False,
                                "orig_line_count": 2,
                                "source_text": "This paragraph explains how portfolio risk constraints work in production.",
                                "translated_text": "<b>Este parágrafo explica como as restrições de risco da carteira funcionam em produção.</b>",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rep = diagnose_and_heal_project_layout(tmp_book, auto_fix=True)
            self.assertEqual(rep["status"], "HEALED")
            self.assertEqual(len(rep["phantom_bold_fixes"]), 1)
            saved_trn = json.loads(bfile.read_text(encoding="utf-8"))["blocks"][0]["translated_text"]
            self.assertNotIn("<b>", saved_trn)
            self.assertIn("Este parágrafo explica", saved_trn)

            # 3. Doctor --apply também corrige align='center' suspeito ancorado à esquerda em images_manifest.json
            idir = pdir / "images"
            idir.mkdir(parents=True, exist_ok=True)
            im_file = idir / "images_manifest.json"
            im_file.write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "xref": 77,
                                "pages": [2],
                                "width": 1000,
                                "height": 400,
                                "has_translatable_text": True,
                                "original_file": "x.png",
                                "translated_file": "x.png",
                                "regions": [
                                    {
                                        "region_id": "r01",
                                        "bbox": [40, 20, 420, 48],
                                        "align": "center",
                                        "rotation": 0,
                                        "source_text": "Decompose into subtasks with clear dependencies",
                                        "translated_text": "Decompor em subtarefas com dependências claras",
                                    }
                                ],
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (idir / "x.png").write_bytes(b"png")
            rep2 = diagnose_and_heal_project_layout(tmp_book, auto_fix=True)
            self.assertEqual(len(rep2["image_center_align_fixes"]), 1)
            self.assertIn(2, rep2["affected_pages"])
            saved_im = json.loads(im_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_im["images"][0]["regions"][0]["align"], "left")
        finally:
            shutil.rmtree(pdir, ignore_errors=True)

    def test_extracted_fstring_and_quoted_arg_blocks_pass_strict_check_batch_roundtrip(self) -> None:
        from src.verifier import verify_single_batch

        tmp_book = "_test_strict_roundtrip_tmp"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        bdir.mkdir(parents=True, exist_ok=True)
        try:
            bfile = bdir / "batch_001.json"
            bfile.write_text(
                json.dumps(
                    {
                        "batch_id": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "orig_line_count": 1,
                                "target_char_budget": 80,
                                "protected_tokens": {"c1": "{episodic_memory['what_worked']}"},
                                "source_text": 'What Worked: <span style="color:#e3574a"><c id="c1">{episodic_memory[&#x27;what_worked&#x27;]}</c></span>',
                                "translated_text": 'O que funcionou: <span style="color:#e3574a"><c id="c1">{episodic_memory[&#x27;what_worked&#x27;]}</c></span>',
                            },
                            {
                                "id": "p001_b002",
                                "page": 1,
                                "type": "PROSE",
                                "orig_line_count": 1,
                                "target_char_budget": 60,
                                "protected_tokens": {"c1": "'", "c2": "'", "c3": ")"},
                                "source_text": '<span style="color:#4fa14f"><c id="c1">&#x27;</c>Provide Apple fundamentals<c id="c2">&#x27;</c></span> <c id="c3">)</c>',
                                "translated_text": '<span style="color:#4fa14f"><c id="c1">&#x27;</c>Forneça os fundamentos da Apple<c id="c2">&#x27;</c></span> <c id="c3">)</c>',
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rep = verify_single_batch(tmp_book, "batch_001.json", strict=True)
            self.assertEqual(rep["status"], "PASSED", f"Falha inesperada no check-batch estrito: {rep}")
        finally:
            shutil.rmtree(pdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
