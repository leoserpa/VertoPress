"""
Testes TDD (Onda 18):
1. Listas numeradas e alfabéticas (`1.`, `2.`, `a)`, `(1)`) com marcador separado do texto
   na extração (`pdf_extractor`) e no `layout_doctor` recebem `hanging_indent` calibrado,
   `first_line_indent=0.0` e `align="left"` (sem afetar títulos numerados como `2.1 Título`
   ou prosa com decimal `1.5`).
2. `pdf_typesetter.typeset_block_on_page` renderiza listas numeradas com `hanging_indent >= 6.0`
   via `table.vp-list`, mantendo `1.`/`2.`/`a)` alinhados em `x0` e todas as linhas de texto
   alinhadas em `x0 + hanging_indent`.
3. `verifier_pdf_scans.scan_compiled_pdf_for_horizontal_alignment_drift` detecta automaticamente
   no PDF compilado: (a) marcador deslocado horizontalmente (`+16.8pt`, como o antigo erro da
   pág. 466), (b) linha de continuação que voltou para baixo do marcador sem recuo deslocado,
   e (c) retorna lista vazia `[]` quando o PDF compilado está perfeitamente alinhado.
4. `audit_project_quality(..., strict_compiled_pdf=True)` integra `horizontal_alignment_drifts_count`
   ao relatório e reprova (`status="FAILED"`) quando há desvio horizontal real de lista.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import (
    image_auditor,
    layout_doctor,
    pdf_builder,
    pdf_extractor,
    pdf_typesetter,
    title_synchronizer,
    verifier,
    verifier_pdf_scans,
)
from src.font_manager import get_font_archive, get_pillow_font_path


class Wave18NumberedListsAndAlignmentAuditTests(unittest.TestCase):
    def test_01_extractor_and_doctor_calibrate_numbered_list_hanging_indent_without_touching_headings(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            pdf_path = tmp_work / "numbered.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=540, height=792)
            serif_ttf = get_pillow_font_path("serif")

            # Título numerado (não é lista — fonte 14pt e '2.1')
            page.insert_text((72.0, 90.0), "2.1 Architecture overview", fontsize=14.0, fontname="fserif", fontfile=serif_ttf)

            # Itens de lista numerada com marcador separado em x0=87.32 e texto em x0=106.00 (hang ~ 18.68pt)
            page.insert_text((106.00, 130.0), "First step: collect historical price and earnings data from the primary API", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((106.00, 145.0), "and validate missing dates before computing financial ratios.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)

            page.insert_text((106.00, 168.0), "Second step: run the risk evaluation agent over the normalized features.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)

            page.insert_text((106.00, 191.0), "Optional fallback: log warnings when secondary providers are unavailable.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)

            # Marcadores no fim do stream em x0=87.32
            page.insert_text((87.32, 130.0), "1. ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((87.32, 168.0), "2. ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            page.insert_text((87.32, 191.0), "a) ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)

            doc.save(str(pdf_path))
            doc.close()

            with pymupdf.open(str(pdf_path)) as rdoc:
                stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
                blocks = pdf_extractor._extract_single_page_blocks(rdoc[0], 1, {}, stats)

            heading_blks = [b for b in blocks if "2.1 Architecture" in b.get("source_text", "")]
            self.assertEqual(len(heading_blks), 1)
            self.assertNotIn("hanging_indent", heading_blks[0])

            list_blks = [
                b for b in blocks
                if any(b.get("source_text", "").lstrip().startswith(p) for p in ("1. ", "2. ", "a) "))
            ]
            self.assertEqual(len(list_blks), 3, msg=f"Blocos extraídos: {[b.get('source_text') for b in blocks]}")
            for b in list_blks:
                self.assertEqual(b["align"], "left")
                self.assertEqual(float(b.get("first_line_indent", -1.0)), 0.0)
                hang = float(b.get("hanging_indent") or 0.0)
                self.assertGreaterEqual(hang, 17.5, msg=f"hanging_indent baixo em {b['id']}: {hang}")
                self.assertLessEqual(hang, 20.0, msg=f"hanging_indent alto em {b['id']}: {hang}")

            # Testa também autocura no layout_doctor para lote legado com first_line_indent=18.7 e align=center
            book_id = "num_heal_book"
            pdir = tmp_work / book_id
            bdir = pdir / "batches"
            bdir.mkdir(parents=True, exist_ok=True)
            (pdir / "manifest.json").write_text(
                json.dumps({"book_id": book_id, "source_pdf": str(pdf_path)}),
                encoding="utf-8",
            )
            (bdir / "batch_001.json").write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "blocks": [
                            {
                                "id": "p001_b002",
                                "page": 1,
                                "type": "PROSE",
                                "align": "center",
                                "first_line_indent": 18.7,
                                "orig_line_count": 2,
                                "font_size": 10.5,
                                "bbox": [87.32, 120.0, 445.0, 150.0],
                                "source_text": "1. First step: collect historical price and earnings data from the primary API and validate missing dates.",
                                "translated_text": "1. Primeiro passo: colete dados históricos de preços e lucros da API principal e valide datas ausentes.",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with mock.patch.object(layout_doctor, "WORK_DIR", tmp_work):
                rep = layout_doctor.diagnose_and_heal_project_layout(book_id, auto_fix=True)

            self.assertEqual(len(rep.get("centered_prose_fixes", [])), 0)
            self.assertGreaterEqual(len(rep.get("bullet_alignment_fixes", [])), 1)
            healed = json.loads((bdir / "batch_001.json").read_text(encoding="utf-8"))["blocks"][0]
            self.assertEqual(healed["align"], "left")
            self.assertEqual(float(healed["first_line_indent"]), 0.0)
            self.assertGreaterEqual(float(healed.get("hanging_indent") or 0.0), 17.5)

    def test_02_typesetter_renders_numbered_list_with_true_hanging_indent(self):
        doc = pymupdf.open()
        page = doc.new_page(width=540, height=792)
        archive = get_font_archive()

        blocks = [
            {
                "id": "p001_b001",
                "page": 1,
                "type": "PROSE",
                "font_category": "serif",
                "orig_font_name": "Crimson-Pro",
                "font_size": 10.5,
                "line_height": 1.25,
                "color": "#000000",
                "align": "left",
                "first_line_indent": 0.0,
                "hanging_indent": 18.68,
                "orig_line_count": 2,
                "bbox": [87.32, 120.0, 466.0, 156.0],
                "source_text": "1. First step: collect historical price and earnings data from the primary API and validate missing dates before computing financial ratios.",
                "translated_text": "1. Primeiro passo: colete dados históricos de preços e lucros da API principal e valide as datas ausentes antes de calcular os índices financeiros.",
            },
            {
                "id": "p001_b002",
                "page": 1,
                "type": "PROSE",
                "font_category": "serif",
                "orig_font_name": "Crimson-Pro",
                "font_size": 10.5,
                "line_height": 1.25,
                "color": "#000000",
                "align": "left",
                "first_line_indent": 0.0,
                "hanging_indent": 18.68,
                "orig_line_count": 1,
                "bbox": [87.32, 165.0, 466.0, 182.0],
                "source_text": "2. Second step: run the risk evaluation agent.",
                "translated_text": "2. Segundo passo: execute o agente de avaliação de risco.",
            },
            # Parágrafo comum começando com '1. ' SEM hanging_indent NÃO deve virar tabela
            {
                "id": "p001_b003",
                "page": 1,
                "type": "PROSE",
                "font_category": "serif",
                "orig_font_name": "Crimson-Pro",
                "font_size": 10.5,
                "line_height": 1.25,
                "color": "#000000",
                "align": "left",
                "first_line_indent": 0.0,
                "orig_line_count": 1,
                "bbox": [72.0, 210.0, 466.0, 228.0],
                "source_text": "1. Plain inline numbered note without measured hanging indent.",
                "translated_text": "1. Nota numerada comum sem recuo deslocado medido.",
            },
        ]

        for blk in blocks:
            pdf_typesetter.typeset_block_on_page(page, blk, pymupdf.Rect(blk["bbox"]), archive)

        marker_x0s = []
        list_text_x0s = []
        plain_note_x0 = None
        for b_dict in page.get_text("dict")["blocks"]:
            if b_dict.get("type") != 0:
                continue
            for ln in b_dict["lines"]:
                txt = "".join(sp["text"] for sp in ln["spans"]).strip()
                if not txt:
                    continue
                if txt in ("1.", "2."):
                    marker_x0s.append(float(ln["bbox"][0]))
                elif ln["bbox"][1] < 195.0:
                    list_text_x0s.append((txt, float(ln["bbox"][0])))
                else:
                    plain_note_x0 = float(ln["bbox"][0])

        self.assertEqual(len(marker_x0s), 2, msg=f"Esperados 2 marcadores isolados 1./2., obtido: {marker_x0s}")
        for mx in marker_x0s:
            self.assertLessEqual(abs(mx - 87.32), 0.6)
        self.assertGreaterEqual(len(list_text_x0s), 3)
        for txt, tx in list_text_x0s:
            self.assertLessEqual(abs(tx - 106.00), 0.8, msg=f"Linha '{txt}' desalinhada de 106.00: {tx}")
        self.assertIsNotNone(plain_note_x0)
        self.assertLessEqual(abs(plain_note_x0 - 72.0), 1.0)

    def test_03_horizontal_alignment_drift_scanner_detects_shifted_markers_and_passes_clean_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_pdf = Path(tmp) / "bad_align.pdf"
            good_pdf = Path(tmp) / "good_align.pdf"
            serif_ttf = get_pillow_font_path("serif")

            blocks = [
                {
                    "id": "p001_b001",
                    "page": 1,
                    "type": "PROSE",
                    "align": "left",
                    "first_line_indent": 0.0,
                    "hanging_indent": 16.78,
                    "font_size": 10.5,
                    "orig_line_count": 2,
                    "bbox": [87.32, 120.0, 455.0, 152.0],
                    "source_text": "• Two API keys loaded from a file.",
                    "translated_text": "• Duas chaves de API carregadas de um arquivo para todos os estágios do pipeline.",
                },
                {
                    "id": "p001_b002",
                    "page": 1,
                    "type": "PROSE",
                    "align": "left",
                    "first_line_indent": 0.0,
                    "hanging_indent": 16.78,
                    "font_size": 10.5,
                    "orig_line_count": 2,
                    "bbox": [87.32, 165.0, 455.0, 197.0],
                    "source_text": "• Second bullet with missing hanging continuation.",
                    "translated_text": "• Segundo item cuja linha de continuação voltou para baixo do marcador.",
                },
            ]

            # PDF com defeitos: b001 deslocado +16.8pt (marcador em 104.12); b002 com linha 2 em 87.32 em vez de 104.10
            bdoc = pymupdf.open()
            bp = bdoc.new_page(width=540, height=792)
            bp.insert_text((104.12, 130.0), "• Duas chaves de API carregadas de um arquivo", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            bp.insert_text((87.32, 145.0), "para todos os estágios do pipeline.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)

            bp.insert_text((87.32, 175.0), "•", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            bp.insert_text((104.10, 175.0), "Segundo item cuja linha de continuação", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            bp.insert_text((87.32, 190.0), "voltou para baixo do marcador.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            bdoc.save(str(bad_pdf))
            bdoc.close()

            drifts_bad = verifier_pdf_scans.scan_compiled_pdf_for_horizontal_alignment_drift(bad_pdf, blocks)
            kinds_by_id = {d["block_id"]: d["kind"] for d in drifts_bad}
            self.assertEqual(kinds_by_id.get("p001_b001"), "list_marker_x0_drift")
            self.assertEqual(kinds_by_id.get("p001_b002"), "list_hanging_continuation_drift")

            # PDF limpo renderizado com o nosso typesetter: 0 desvios!
            gdoc = pymupdf.open()
            gp = gdoc.new_page(width=540, height=792)
            arch = get_font_archive()
            for blk in blocks:
                pdf_typesetter.typeset_block_on_page(gp, blk, pymupdf.Rect(blk["bbox"]), arch)
            gdoc.save(str(good_pdf))
            gdoc.close()

            drifts_good = verifier_pdf_scans.scan_compiled_pdf_for_horizontal_alignment_drift(good_pdf, blocks)
            self.assertEqual(drifts_good, [])

    def test_04_audit_project_quality_blocks_when_compiled_pdf_has_list_alignment_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "drift_audit_book"
            pdir = tmp_work / book_id
            bdir = pdir / "batches"
            bdir.mkdir(parents=True, exist_ok=True)
            src_pdf = pdir / "source.pdf"
            comp_pdf = pdir / "compiled.pdf"
            serif_ttf = get_pillow_font_path("serif")

            sdoc = pymupdf.open()
            sp = sdoc.new_page(width=540, height=792)
            sp.insert_text((87.32, 130.0), "• ", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            sp.insert_text((104.10, 130.0), "Two API keys loaded from a file.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            sdoc.save(str(src_pdf))
            sdoc.close()

            # PDF compilado com marcador deslocado +16.8pt para a direita
            cdoc = pymupdf.open()
            cp = cdoc.new_page(width=540, height=792)
            cp.insert_text((104.12, 130.0), "• Duas chaves de API carregadas de um arquivo.", fontsize=10.5, fontname="fserif", fontfile=serif_ttf)
            cdoc.save(str(comp_pdf))
            cdoc.close()

            (pdir / "manifest.json").write_text(
                json.dumps({"book_id": book_id, "source_pdf": str(src_pdf), "extracted_page_range": [1, 1]}),
                encoding="utf-8",
            )
            (bdir / "batch_001.json").write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "align": "left",
                                "first_line_indent": 0.0,
                                "hanging_indent": 16.78,
                                "font_size": 10.5,
                                "orig_line_count": 1,
                                "bbox": [87.32, 120.0, 440.0, 136.0],
                                "source_text": "• Two API keys loaded from a file.",
                                "translated_text": "• Duas chaves de API carregadas de um arquivo.",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.object(verifier, "WORK_DIR", tmp_work),
                mock.patch.object(pdf_builder, "WORK_DIR", tmp_work),
                mock.patch.object(image_auditor, "WORK_DIR", tmp_work),
                mock.patch.object(title_synchronizer, "WORK_DIR", tmp_work),
            ):
                rep = verifier.audit_project_quality(
                    book_id,
                    strict_compiled_pdf=True,
                    scan_rendered_images=False,
                    compiled_pdf_path=comp_pdf,
                )

            cqa = rep["compiled_pdf_qa"]
            self.assertGreaterEqual(cqa.get("horizontal_alignment_drifts_count", 0), 1)
            self.assertEqual(rep["status"], "FAILED")


if __name__ == "__main__":
    unittest.main()
