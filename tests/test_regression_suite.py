"""
Suíte Completa de Testes Automatizados de Regressão (10/10) — Traduz_Livro.
Cobre todos os bugs geométricos, tipográficos e semânticos reais enfrentados em livros da O'Reilly e Manning:
1. Círculos pretos de chamada (❶ ❷ ❸ com dígitos brancos #ffffff) jamais fundidos como sobrescrito (Pág. 80 Fig. 4.1).
2. Glifos fantasma duplicados/sobrepostos no PDF original ('Con', 'ormation.') filtrados na extração (Pág. 228 Fig. 9.6).
3. Caixas de diagrama vizinhas na mesma altura Y ('[Route] [Transform] [Expand]', cores distintas) jamais fundidas (Págs. 158 e 234).
4. Caixas de tokens repetidos empilhadas verticalmente ('[The] [teacher] [teaches]') separadas por linha (Pág. 27 Fig. 1.4).
5. Células multi-linha de tabela com leitura intercalada agrupadas por proximidade 2D (Pág. 224 Fig. 9.2).
6. Capitulares gigantes (Drop-Caps 34pt) separadas do 1º verso do parágrafo (10pt) (Pág. 21 Parte 1).
7. Entradas de Índice Remissivo de 2 colunas terminadas em números de página jamais fundidas com a linha seguinte (Págs. 249-256).
8. Costura semântica de frases quebradas entre páginas consecutivas (Cross-Page Sentence Stitching) + Lotes coesos por página.
9. Verificador Editorial 10/10: anti-PT-PT, imposição de glossário, invariância numérica ('1,250,307' -> '1.250.307'), negação e balanço HTML.
10. Simulador Tipográfico no Loop + Build Incremental por página (--pages) + Auditoria de colisão zero em livro E2E.
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
import pymupdf

from src.config import WORK_DIR
from src.glossary_enforcer import DEFAULT_ENFORCED_TRANSLATIONS, enforce_glossary_on_block
from src.pdf_builder import build_bilingual_study_pdf, build_translated_pdf, load_all_project_blocks
from src.pdf_extractor import (
    _enrich_blocks_with_context_and_cross_page_stitch,
    _merge_collinear_lines,
    _segment_block_into_logical_paragraphs,
    extract_pdf_project,
)
from src.pdf_typesetter import (
    compute_smart_target_rect,
    extract_page_vector_obstacles,
    simulate_project_typesetting,
    typeset_block_on_page,
)
from src.verifier import (
    audit_project_quality,
    check_and_fix_html_tag_balance,
    check_and_fix_pt_br_text,
    check_negation_invariance,
    check_numeric_invariance,
    scan_compiled_pdf_for_missing_rendered_blocks,
)
try:
    from tests.create_sample_book import create_sample_book
except ModuleNotFoundError:
    from create_sample_book import create_sample_book


def _make_raw_line(text: str, bbox: list, size: float = 10.0, font: str = "ArialMT", color: int = 0x030404, flags: int = 0) -> dict:
    return {
        "bbox": [float(x) for x in bbox],
        "dir": (1.0, 0.0),
        "spans": [
            {
                "text": text,
                "bbox": [float(x) for x in bbox],
                "origin": (float(bbox[0]), float(bbox[3]) - 1.5),
                "size": float(size),
                "font": font,
                "color": int(color),
                "flags": int(flags),
            }
        ],
    }


class TestRegressionSuite(unittest.TestCase):
    def test_01_white_callout_badge_not_merged_as_superscript(self) -> None:
        """Garante que o dígito branco '2' (#ffffff) dentro de um círculo preto acima de 'Augmentation' não vira Augmentation²."""
        raw_lines = [
            _make_raw_line("1", [192.1, 104.9, 195.5, 113.3], size=6.0, font="Arial-BoldMT", color=0xFFFFFF),
            _make_raw_line("2", [277.5, 104.9, 280.9, 113.3], size=6.0, font="Arial-BoldMT", color=0xFFFFFF),
            _make_raw_line("3", [364.8, 104.9, 368.2, 113.3], size=6.0, font="Arial-BoldMT", color=0xFFFFFF),
            _make_raw_line("Retrieval", [179.0, 113.7, 208.6, 123.4], size=7.0, font="Arial-BoldMT", color=0x030404),
            _make_raw_line("Augmentation", [255.7, 114.2, 302.7, 124.0], size=7.0, font="Arial-BoldMT", color=0x030404),
            _make_raw_line("Generation", [348.1, 114.2, 385.0, 124.0], size=7.0, font="Arial-BoldMT", color=0x030404),
        ]
        merged = _merge_collinear_lines(raw_lines)
        texts = ["".join(s["text"] for s in ln["spans"]).strip() for ln in merged]
        self.assertIn("Augmentation", texts)
        self.assertIn("2", texts)
        self.assertNotIn("Augmentation2", texts)

    def test_02_ghost_overlapping_spans_filtered(self) -> None:
        """Garante que fragmentos fantasma sobrepostos ('Con', 'ormation.') contidos em uma linha maior são removidos."""
        raw_lines = [
            _make_raw_line("Connect to source", [199.0, 286.5, 281.4, 297.3], size=9.0, font="HumanistMann521-BoldCond"),
            _make_raw_line("Con", [199.0, 286.5, 212.0, 297.3], size=9.0, font="HumanistMann521-BoldCond"),
            _make_raw_line("information.", [170.5, 254.3, 207.2, 263.6], size=7.0, font="ArialMT"),
            _make_raw_line("ormation.", [178.0, 254.3, 207.2, 263.6], size=7.0, font="ArialMT"),
        ]
        merged = _merge_collinear_lines(raw_lines)
        texts = ["".join(s["text"] for s in ln["spans"]).strip() for ln in merged]
        self.assertEqual(texts, ["information.", "Connect to source"])

    def test_03_adjacent_diagram_boxes_not_merged_horizontally(self) -> None:
        """Garante que caixas de diagrama vizinhas na mesma linha Y ('Route', 'Transform', 'Expand' ou cores distintas) não se fundem."""
        raw_lines = [
            _make_raw_line("Route", [104.5, 358.2, 124.3, 368.0], size=7.0, font="Arial-BoldMT", color=0xF16A4B),
            _make_raw_line("Transform", [132.4, 358.2, 167.0, 368.0], size=7.0, font="Arial-BoldMT", color=0xF16A4B),
            _make_raw_line("Expand", [173.9, 358.2, 199.2, 368.0], size=7.0, font="Arial-BoldMT", color=0xF16A4B),
            _make_raw_line("Re-rank Compress", [306.2, 328.4, 370.6, 338.6], size=7.0, font="Arial-BoldMT", color=0xF16A4B),
            _make_raw_line("Augmentation", [377.0, 329.8, 424.2, 339.6], size=7.0, font="Arial-BoldMT", color=0x0A509C),
        ]
        merged = _merge_collinear_lines(raw_lines)
        texts = ["".join(s["text"] for s in ln["spans"]).strip() for ln in merged]
        self.assertEqual(len(texts), 5)
        self.assertIn("Route", texts)
        self.assertIn("Transform", texts)
        self.assertIn("Expand", texts)
        self.assertIn("Re-rank Compress", texts)
        self.assertIn("Augmentation", texts)

    def test_04_stacked_repeated_token_boxes_split_vertically(self) -> None:
        """Garante que caixas de tokens repetidos empilhadas verticalmente ('teacher' em cima de 'teacher') não viram 1 bloco."""
        raw_lines = [
            _make_raw_line("teacher", [110.0, 210.0, 140.0, 219.0], size=7.0, font="Arial-BoldMT", color=0xFFFFFF),
            _make_raw_line("teacher", [110.0, 222.0, 140.0, 231.0], size=7.0, font="Arial-BoldMT", color=0xFFFFFF),
        ]
        groups = _segment_block_into_logical_paragraphs({"lines": raw_lines}, all_page_lines=raw_lines)
        self.assertEqual(len(groups), 2)

    def test_05_interleaved_table_cells_clustered_cleanly(self) -> None:
        """Garante que células multi-linha de tabela emitidas de forma intercalada no PDF são agrupadas por coluna/célula."""
        raw_lines = [
            _make_raw_line("No: LLMs do not", [176.0, 150.0, 226.0, 158.0], size=7.0, font="ArialMT"),
            _make_raw_line("No: User", [373.0, 150.0, 405.0, 158.0], size=7.0, font="ArialMT"),
            _make_raw_line("need any", [187.0, 158.5, 215.0, 166.5], size=7.0, font="ArialMT"),
            _make_raw_line("expectations", [367.0, 158.5, 411.0, 166.5], size=7.0, font="ArialMT"),
        ]
        groups = _segment_block_into_logical_paragraphs({"lines": raw_lines}, all_page_lines=raw_lines)
        self.assertEqual(len(groups), 2)
        group_texts = [" ".join(ln["text"].strip() for ln in g) for g in groups]
        self.assertIn("No: LLMs do not need any", group_texts)
        self.assertIn("No: User expectations", group_texts)

    def test_06_dropcap_split_from_paragraph(self) -> None:
        """Garante que capitulares gigantes (Drop-Caps 34pt) são separadas da 1ª linha do parágrafo (10pt)."""
        dropcap_line = {
            "bbox": [93.0, 195.0, 450.0, 230.0],
            "dir": (1.0, 0.0),
            "spans": [
                {"text": "T", "bbox": [93.0, 195.0, 115.0, 230.0], "size": 34.0, "font": "NewBaskervilleStd-Roman", "color": 0x476B85, "flags": 4},
                {"text": "his first part of the book introduces RAG.", "bbox": [116.0, 218.0, 450.0, 229.0], "size": 10.0, "font": "NewBaskervilleStd-Roman", "color": 0x231F20, "flags": 4},
            ],
        }
        merged = _merge_collinear_lines([dropcap_line])
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["spans"][0]["text"], "T")
        self.assertTrue(merged[1]["spans"][0]["text"].startswith("his first part"))

    def test_07_index_entries_ending_with_page_numbers_never_merge(self) -> None:
        """Garante que entradas de Índice Remissivo terminadas em números de página jamais engolem a entrada abaixo."""
        raw_lines = [
            _make_raw_line("embeddings 46, 148", [72.0, 120.0, 165.0, 129.0], size=8.5, font="NewBaskervilleStd-Roman"),
            _make_raw_line("evaluation metrics 91", [72.0, 130.5, 170.0, 139.5], size=8.5, font="NewBaskervilleStd-Roman"),
        ]
        groups = _segment_block_into_logical_paragraphs({"lines": raw_lines}, all_page_lines=raw_lines)
        self.assertEqual(len(groups), 2)

    def test_08_cross_page_sentence_stitching(self) -> None:
        """Verifica se frases cortadas entre o final da página N e o topo da página N+1 recebem metadados cross_page_stitch."""
        blocks = [
            {
                "id": "p050_b001",
                "page": 50,
                "type": "PROSE",
                "source_text": "In production systems, the retriever must carefully balance",
                "translated_text": None,
                "font_size": 10.0,
                "orig_line_count": 2,
                "bbox": [93.0, 580.0, 468.0, 605.0],
            },
            {
                "id": "p051_b001",
                "page": 51,
                "type": "PROSE",
                "source_text": "Chapter 3 Indexing pipeline",
                "translated_text": None,
                "font_size": 9.0,
                "orig_line_count": 1,
                "bbox": [180.0, 25.0, 340.0, 35.0],
            },
            {
                "id": "p051_b002",
                "page": 51,
                "type": "PROSE",
                "source_text": "latency and recall across all user queries.",
                "translated_text": None,
                "font_size": 10.0,
                "orig_line_count": 2,
                "bbox": [93.0, 52.0, 468.0, 76.0],
            },
        ]
        _enrich_blocks_with_context_and_cross_page_stitch(blocks)
        self.assertEqual(blocks[1]["context_hint"]["layout_role"], "running_header")
        self.assertIn("cross_page_stitch", blocks[0])
        self.assertIn("cross_page_stitch", blocks[2])
        self.assertEqual(blocks[0]["cross_page_stitch"]["continues_to_block_id"], "p051_b002")
        self.assertEqual(
            blocks[0]["cross_page_stitch"]["full_sentence_en"],
            "In production systems, the retriever must carefully balance latency and recall across all user queries.",
        )

    def test_09_verifier_semantic_invariance_and_glossary(self) -> None:
        """Testa auto-correção PT-PT -> PT-BR, glossário, invariância numérica, negação e balanço de tags HTML."""
        fixed_pt, pt_issues = check_and_fix_pt_br_text("O utilizador guardou o ficheiro no ecrã.", auto_fix=True)
        self.assertEqual(fixed_pt, "O usuário guardou o arquivo no tela.")
        self.assertEqual(len(pt_issues), 3)

        fixed_gl, gl_issues = enforce_glossary_on_block(
            "The knowledge base stores ground truth data in a vector database.",
            "A base de saber guarda a verdade terrestre em uma base de dados vetorial.",
            {"enforced_translations": DEFAULT_ENFORCED_TRANSLATIONS},
            auto_fix=True,
        )
        self.assertIn("base de conhecimento", fixed_gl)
        self.assertIn("gabarito", fixed_gl)
        self.assertIn("banco de dados vetorial", fixed_gl)
        self.assertTrue(len(gl_issues) >= 3)

        # Invariância numérica: 1,250,307 -> 1.250.307 deve passar; se faltar 2023, deve alertar
        self.assertEqual(
            check_numeric_invariance(
                "In 2023, a total of 1,250,307 spectators attended.",
                "Em 2023, um total de 1.250.307 espectadores compareceu.",
            ),
            [],
        )
        num_err = check_numeric_invariance(
            "In 2023, a total of 1,250,307 spectators attended.",
            "Um total de 1.250.307 espectadores compareceu.",
        )
        self.assertEqual(len(num_err), 1)

        # Invariância de negação
        self.assertEqual(
            check_negation_invariance("Never commit without quorum.", "Nunca confirme uma transação sem quórum."),
            [],
        )
        neg_err = check_negation_invariance("Never commit without quorum.", "Confirme a transação com quórum.")
        self.assertEqual(len(neg_err), 1)

        # Balanço de tags HTML
        bal_fixed, bal_issues = check_and_fix_html_tag_balance("Texto com <b>negrito e <i>itálico", auto_fix=True)
        self.assertEqual(bal_fixed, "Texto com <b>negrito e <i>itálico</i></b>")
        self.assertEqual(len(bal_issues), 2)

    def test_10_typesetting_simulator_and_incremental_build_e2e(self) -> None:
        """Executa o pipeline E2E no livro de amostra: extração -> tradução -> simulação tipográfica -> build full + incremental -> audit 100."""
        sample_pdf = create_sample_book()
        test_book_id = "_test_e2e_sample"
        test_work_dir = WORK_DIR / test_book_id
        if test_work_dir.exists():
            shutil.rmtree(test_work_dir)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_pdf = Path(tmpdir) / "sample_pt_br.pdf"
            try:
                extract_pdf_project(sample_pdf, book_id=test_book_id)
                for bf in sorted((test_work_dir / "batches").glob("batch_*.json")):
                    bdata = json.loads(bf.read_text(encoding="utf-8"))
                    for blk in bdata["blocks"]:
                        src_t = blk["source_text"]
                        blk["translated_text"] = src_t.replace("Chapter 1:", "Capítulo 1:").replace("Figure 1.1:", "Figura 1.1:")
                    bf.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                all_blocks = load_all_project_blocks(test_book_id)
                sim = simulate_project_typesetting(all_blocks)
                self.assertGreater(sim["typeset_stats"]["total_blocks"], 5)

                # Build completo
                res_full = build_translated_pdf(test_book_id, output_path=out_pdf)
                self.assertFalse(res_full["incremental"])
                self.assertTrue(out_pdf.exists())

                # Build incremental da página 2
                res_inc = build_translated_pdf(test_book_id, output_path=out_pdf, only_pages=[2])
                self.assertTrue(res_inc["incremental"])
                self.assertEqual(res_inc["only_pages"], [2])

                audit = audit_project_quality(test_book_id)
                self.assertEqual(audit["status"], "PASSED")
                self.assertEqual(audit["quality_score"], 100.0)
            finally:
                if test_work_dir.exists():
                    shutil.rmtree(test_work_dir)

    def test_11_neighbor_redaction_never_erases_adjacent_identical_line(self) -> None:
        """Garante que uma linha com src == trn ('Id: C001') colada acima de uma linha traduzida ('Nome: John Doe') não some no PDF."""
        test_book_id = "_test_p198_id_c001"
        test_work_dir = WORK_DIR / test_book_id
        if test_work_dir.exists():
            shutil.rmtree(test_work_dir)

        with tempfile.TemporaryDirectory() as tmpdir:
            src_pdf = Path(tmpdir) / "box_test.pdf"
            out_pdf = Path(tmpdir) / "box_test_pt.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page(width=400, height=300)
            p1.insert_text((100, 60), "Cover Title", fontsize=18, fontname="hebo")
            p2 = doc.new_page(width=400, height=300)
            p2.draw_rect(pymupdf.Rect(145, 50, 250, 90), color=(0.8, 0.3, 0.3), fill=(0.98, 0.85, 0.85))
            p2.insert_text((152, 64), "Id: C001", fontsize=7.0, fontname="hebo")
            p2.insert_text((152, 72.4), "Name: John Doe", fontsize=7.0, fontname="hebo")
            doc.save(str(src_pdf))
            doc.close()

            try:
                extract_pdf_project(src_pdf, book_id=test_book_id)
                for bf in sorted((test_work_dir / "batches").glob("batch_*.json")):
                    bdata = json.loads(bf.read_text(encoding="utf-8"))
                    for blk in bdata["blocks"]:
                        if "Name: John Doe" in blk["source_text"]:
                            blk["translated_text"] = blk["source_text"].replace("Name: John Doe", "Nome: John Doe")
                        else:
                            blk["translated_text"] = blk["source_text"]
                    bf.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                build_translated_pdf(test_book_id, output_path=out_pdf)
                out_doc = pymupdf.open(str(out_pdf))
                p2_txt = " ".join(out_doc[1].get_text("text").split())
                out_doc.close()
                self.assertIn("Id: C001", p2_txt)
                self.assertIn("Nome: John Doe", p2_txt)
            finally:
                if test_work_dir.exists():
                    shutil.rmtree(test_work_dir)

    def test_12_vector_barrier_aware_target_rect_expansion_and_clamping(self) -> None:
        """Verifica que DIAGRAM_LABEL expande no espaço livre interno da caixa vetorial e PROSE trava antes de linha vertical."""
        doc = pymupdf.open()
        page = doc.new_page(width=500, height=400)
        # Caixa larga [80, 100, 180, 140] contendo rótulo curto 'User' em [120, 115, 140, 125]
        page.draw_rect(pymupdf.Rect(80, 100, 180, 140), color=(0, 0, 0), width=1.0)
        # Linha vertical divisória em x=172, y=[200..300] ao lado de um parágrafo estreito em [102, 210, 167, 280]
        page.draw_line((172, 200), (172, 300), color=(0, 0, 0), width=1.5)
        vec_obs = extract_page_vector_obstacles(page)

        diag_blk = {
            "id": "p001_b001",
            "type": "DIAGRAM_LABEL",
            "bbox": [120.0, 115.0, 140.0, 125.0],
            "align": "center",
            "font_size": 7.0,
            "orig_line_count": 1,
        }
        prose_blk = {
            "id": "p001_b002",
            "type": "PROSE",
            "bbox": [102.0, 210.0, 167.0, 280.0],
            "align": "left",
            "font_size": 9.0,
            "orig_line_count": 6,
        }
        all_bboxes = [diag_blk["bbox"], prose_blk["bbox"]]
        r_diag = compute_smart_target_rect(diag_blk, all_bboxes, page.rect, vector_obstacles=vec_obs)
        r_prose = compute_smart_target_rect(prose_blk, all_bboxes, page.rect, vector_obstacles=vec_obs)
        doc.close()

        # O rótulo curto 'User' (largura original 20pt) deve expandir simetricamente dentro da caixa [80..180] para > 40pt
        self.assertGreater(r_diag.width, 40.0)
        self.assertGreaterEqual(r_diag.x0, 82.0)
        self.assertLessEqual(r_diag.x1, 178.0)
        # O parágrafo estreito antes da linha vertical x=172 jamais pode ultrapassar x=170
        self.assertLessEqual(r_prose.x1, 170.0)

    def test_13_missing_rendered_block_auditor_detects_erased_text(self) -> None:
        """Verifica se scan_compiled_pdf_for_missing_rendered_blocks detecta blocos cuja bbox ficou vazia no PDF final."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_p = Path(tmpdir) / "rendered.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page(width=400, height=300)
            p1.insert_text((50, 80), "Texto presente na página", fontsize=11, fontname="helv")
            doc.save(str(pdf_p))
            doc.close()

            blocks = [
                {"id": "p001_b001", "page": 1, "bbox": [48.0, 68.0, 200.0, 85.0], "translated_text": "Texto presente na página"},
                {"id": "p001_b002", "page": 1, "bbox": [50.0, 200.0, 180.0, 215.0], "translated_text": "Bloco apagado fantasma"},
            ]
            missing = scan_compiled_pdf_for_missing_rendered_blocks(pdf_p, blocks, start_page=1)
            self.assertEqual(len(missing), 1)
            self.assertEqual(missing[0]["block_id"], "p001_b002")

    def test_14_wingdings_square_bullets_never_merge(self) -> None:
        """Garante que itens de lista iniciados pelo marcador Wingdings '¡' ('■') nunca são fundidos no mesmo parágrafo."""
        raw_lines = [
            _make_raw_line("¡ Attributes—Attributes are properties of entities (nodes) and relationships (edges).", [108.6, 360.9, 465.0, 372.7], size=10.0),
            _make_raw_line("¡ Triplets—Knowledge is represented in triplets such as customer A purchased product X.", [108.6, 375.9, 467.6, 387.7], size=10.0),
        ]
        groups = _segment_block_into_logical_paragraphs({"lines": raw_lines}, all_page_lines=raw_lines)
        self.assertEqual(len(groups), 2)

    def test_15_bilingual_vector_study_edition_build(self) -> None:
        """Verifica se build_bilingual_study_pdf gera um PDF panorâmico 100% vetorial com inglês à esquerda e PT-BR à direita."""
        with tempfile.TemporaryDirectory() as tmpdir:
            en_pdf = Path(tmpdir) / "en.pdf"
            pt_pdf = Path(tmpdir) / "pt.pdf"
            bi_pdf = Path(tmpdir) / "bi.pdf"

            d_en = pymupdf.open()
            p_en = d_en.new_page(width=400, height=600)
            p_en.insert_text((40, 100), "Retrieval Augmented Generation", fontsize=14, fontname="hebo")
            d_en.save(str(en_pdf))
            d_en.close()

            d_pt = pymupdf.open()
            p_pt = d_pt.new_page(width=400, height=600)
            p_pt.insert_text((40, 100), "Geração Aumentada por Recuperação", fontsize=14, fontname="hebo")
            d_pt.save(str(pt_pdf))
            d_pt.close()

            build_bilingual_study_pdf(en_pdf, pt_pdf, output_path=bi_pdf)
            self.assertTrue(bi_pdf.exists())
            d_bi = pymupdf.open(str(bi_pdf))
            self.assertEqual(len(d_bi), 1)
            self.assertAlmostEqual(d_bi[0].rect.width, 812.0, places=1)
            bi_text = d_bi[0].get_text("text")
            d_bi.close()
            self.assertIn("Retrieval Augmented Generation", bi_text)
            self.assertIn("Geração Aumentada por Recuperação", bi_text)

    def test_16_vector_outlined_fraction_equation_typesetting(self) -> None:
        """Verifica se blocos de equação vetorial ('vector_fraction' + 'erase_vector_drawings') cobrem as curvas originais e desenham a fração selecionável em PT-BR."""
        with tempfile.TemporaryDirectory() as tmpdir:
            doc = pymupdf.open()
            page = doc.new_page(width=480, height=300)
            # Desenha traços vetoriais simulando glifos em inglês convertidos em curvas
            page.draw_rect(pymupdf.Rect(110, 160, 440, 184), color=(0, 0, 0), fill=(0.2, 0.2, 0.2))
            archive = pymupdf.Archive()
            eq_block = {
                "id": "p120_eq01",
                "page": 120,
                "category": "MATH_BLOCK",
                "bbox": [110.0, 159.0, 442.0, 186.0],
                "redact_bbox": [110.0, 159.0, 442.0, 186.0],
                "skip_redact": True,
                "erase_vector_drawings": True,
                "source_text": "Answer faithfulness = Number of generated claims in the context / Total number of claims made in the generated response",
                "translated_text": "Fidelidade da resposta = Número de afirmações geradas presentes no contexto / Número total de afirmações feitas na resposta gerada",
                "vector_fraction": {
                    "lhs": "Fidelidade da resposta =",
                    "numerator": "Número de afirmações geradas presentes no contexto",
                    "denominator": "Número total de afirmações feitas na resposta gerada",
                    "font_size": 9.5,
                },
            }
            ex0, ey0, ex1, ey1 = eq_block["bbox"]
            page.draw_rect(pymupdf.Rect(ex0 - 6.0, ey0 - 4.0, ex1 + 6.0, ey1 + 4.0), color=(1, 1, 1), fill=(1, 1, 1))
            res = typeset_block_on_page(page, eq_block, pymupdf.Rect(eq_block["bbox"]), archive)
            self.assertEqual(res["tier"], 1)
            txt = " ".join(page.get_text("text").split())
            doc.close()
            self.assertIn("Fidelidade da resposta =", txt)
            self.assertIn("Número de afirmações geradas presentes no contexto", txt)
            self.assertIn("Número total de afirmações feitas na resposta gerada", txt)

    def test_17_toc_dingbat_squares_preserve_gold_color_and_small_size(self) -> None:
        """Garante que os separadores '■' (3.5pt ZapfDingbats #d2b581) do Sumário nunca viram <sup>■</sup> preto."""
        from src.pdf_typesetter import prepare_block_html

        raw_lines = [
            {
                "bbox": [193.6, 388.6, 398.9, 400.4],
                "spans": [
                    {
                        "text": "LLMs are not trained for facts\u2002 6\xa0\xa0",
                        "bbox": [193.6, 388.6, 323.5, 400.4],
                        "size": 10.0,
                        "font": "NewBaskervilleStd-Italic",
                        "color": 0x231F20,
                        "flags": 2,
                        "origin": [193.6, 398.0],
                    },
                    {
                        "text": "■",
                        "bbox": [323.9, 392.7, 326.6, 396.2],
                        "size": 3.5,
                        "font": "ZapfDingbats",
                        "color": 0xD2B581,
                        "flags": 0,
                        "origin": [323.9, 395.5],
                    },
                    {
                        "text": "\xa0\xa0What is RAG?\u2002 8",
                        "bbox": [326.6, 388.6, 398.9, 400.4],
                        "size": 10.0,
                        "font": "NewBaskervilleStd-Italic",
                        "color": 0x231F20,
                        "flags": 2,
                        "origin": [326.6, 398.0],
                    },
                ],
            }
        ]
        groups = _segment_block_into_logical_paragraphs({"lines": raw_lines}, all_page_lines=raw_lines)
        self.assertEqual(len(groups), 1)
        # Simula prepare_block_html com um bloco legado que continha <sup>■</sup>
        legacy_blk = {
            "id": "p007_b009",
            "source_text": "LLMs are not trained for facts 6 <sup>■</sup> What is RAG? 8",
            "translated_text": "LLMs não são treinados para fatos 6 <sup>■</sup> O que é RAG? 8",
            "italic": True,
        }
        html_out = prepare_block_html(legacy_blk)
        self.assertNotIn("<sup>■</sup>", html_out)
        self.assertIn("color:#d2b581;font-size:4.5pt", html_out)

    def test_18_auto_detect_vector_outlined_fraction_equations(self) -> None:
        """Verifica se detect_vector_outlined_equations_on_page detecta e faz OCR em 3 faixas de equações em curvas vetoriais."""
        from src.pdf_extractor import detect_vector_outlined_equations_on_page

        rag_pdf = Path("A Simple Guide to Retrieval Augmented Generation (Abhinav Kimothi) (z-library.sk, 1lib.sk, z-lib.sk) (1).pdf")
        if rag_pdf.exists():
            doc = pymupdf.open(str(rag_pdf))
            eqs = detect_vector_outlined_equations_on_page(doc[119], 120)
            doc.close()
            self.assertEqual(len(eqs), 2)
            self.assertEqual(eqs[0]["vector_fraction"]["lhs"], "Answer faithfulness =")
            self.assertIn("Number of generated claims", eqs[0]["vector_fraction"]["numerator"])
            self.assertIn("Total number of claims", eqs[0]["vector_fraction"]["denominator"])

    def test_19_hybrid_vector_overlapped_image_regions_marked_erase_only(self) -> None:
        """Verifica se mark_hybrid_vector_overlapped_regions marca regiões da imagem cobertas por texto vetorial do PDF como erase_only."""
        from src.image_pipeline import mark_hybrid_vector_overlapped_regions

        regions = [
            {"region_id": "r01", "bbox": [50, 1000, 780, 1080], "source_text": "Information Integration", "skip_region": False},
            {"region_id": "r02", "bbox": [180, 1160, 815, 1248], "source_text": "When were the ChatGPT app...", "skip_region": False},
        ]
        # Imagem 1847x1911 exibida em Rect(57.0, 53.9, 461.1, 472.0) na página 132
        page_img_rect = pymupdf.Rect(57.0, 53.9, 461.1, 472.0)
        # Bloco vetorial do PDF ('Information integration') em [68.8, 272.0, 200.2, 288.7]
        page_text_rects = [pymupdf.Rect(68.8, 272.0, 200.2, 288.7)]
        marked = mark_hybrid_vector_overlapped_regions(regions, (1847, 1911), page_img_rect, page_text_rects)
        self.assertEqual(marked, 1)
        self.assertTrue(regions[0].get("erase_only"))
        self.assertFalse(regions[1].get("erase_only", False))

    def test_20_merge_ocr_regions_inside_closed_boxes(self) -> None:
        """Verifica se merge_ocr_regions_inside_closed_boxes funde palavras fragmentadas pelo OCR dentro de um retângulo fechado."""
        import numpy as np
        from PIL import Image, ImageDraw
        from src.image_pipeline import merge_ocr_regions_inside_closed_boxes

        img = Image.new("RGB", (600, 300), (255, 255, 255))
        drw = ImageDraw.Draw(img)
        # Caixa azul clara com borda preta fechada [60, 50, 520, 160]
        drw.rectangle([60, 50, 520, 160], fill=(220, 235, 246), outline=(10, 10, 10), width=3)
        img_np = np.array(img)
        fragmented_regions = [
            {"region_id": "r01", "source_text": "Who", "bbox": [90, 75, 140, 100], "rotation": 0, "skip_region": True, "bg_color": "#dcebf6"},
            {"region_id": "r02", "source_text": "was", "bbox": [150, 75, 200, 100], "rotation": 0, "skip_region": True, "bg_color": "#dcebf6"},
            {"region_id": "r03", "source_text": "awarded", "bbox": [210, 75, 310, 100], "rotation": 0, "skip_region": True, "bg_color": "#dcebf6"},
            {"region_id": "r04", "source_text": "literature?", "bbox": [90, 115, 210, 140], "rotation": 0, "skip_region": True, "bg_color": "#dcebf6"},
        ]
        merged = merge_ocr_regions_inside_closed_boxes(img_np, fragmented_regions)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["source_text"], "Who was awarded literature?")
        self.assertEqual(merged[0]["line_count"], 2)
        self.assertFalse(merged[0]["skip_region"])

    def test_21_inline_multicolor_spans_in_image_editor(self) -> None:
        """Verifica se _parse_colored_segments e _fit_and_draw_region_text suportam tags <span style='color:#HEX'> em imagens."""
        from PIL import Image, ImageDraw
        from src.image_editor import _fit_and_draw_region_text, _parse_colored_segments

        segs = _parse_colored_segments(
            'Em <span style="color:#56833c">18 de maio</span> e <span style="color:#c0942e">1º de março</span>.',
            (20, 20, 20),
        )
        self.assertEqual(len(segs), 5)
        self.assertEqual(segs[1], ("18 de maio", (0x56, 0x83, 0x3C)))
        self.assertEqual(segs[3], ("1º de março", (0xC0, 0x94, 0x2E)))

        canvas = Image.new("RGB", (500, 120), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        reg = {
            "bbox": [20, 20, 480, 90],
            "translated_text": '<span style="color:#5b8e3e">18 de maio</span> e <span style="color:#c0942e">1º de março.</span>',
            "line_count": 1,
            "font_category": "serif",
            "bold": True,
            "align": "center",
            "fg_color": "#111111",
            "bg_color": "#ffffff",
        }
        _fit_and_draw_region_text(canvas, draw, reg)

    def test_22_typesetting_guided_auto_tightener(self) -> None:
        """Verifica se auto_tighten_over_compressed_text compacta expressões longas em PT-BR quando excedem max_chars."""
        from src.verifier import auto_tighten_over_compressed_text

        raw = "Componente de armazenamento: busca por meio de bancos na base de conhecimento"
        tightened, applied = auto_tighten_over_compressed_text(raw, max_chars=52)
        self.assertLess(len(tightened), len(raw))
        self.assertGreaterEqual(len(applied), 2)
        self.assertIn("Armazenamento:", tightened)
        self.assertIn("via", tightened)

    def test_23_cross_reference_consistency_checker(self) -> None:
        """Verifica se check_cross_reference_consistency valida referências a Figura, Tabela, Seção e Listagem."""
        from src.verifier import check_cross_reference_consistency

        ok_issues = check_cross_reference_consistency(
            "As shown in figure 5.7 and table 5.1 in section 8.5.2.",
            "Como mostrado na figura 5.7 e na tabela 5.1 na seção 8.5.2.",
        )
        self.assertEqual(ok_issues, [])

        bad_issues = check_cross_reference_consistency(
            "As shown in figure 5.7 and table 5.1.",
            "Como mostrado na figura 5.8 e na tabela 5.1.",
        )
        self.assertEqual(len(bad_issues), 1)
        self.assertIn("figure 5.7", bad_issues[0].lower())

    def test_24_pt_br_syllabic_soft_hyphenation_improves_fit(self) -> None:
        """Verifica se a hifenização silábica PT-BR (&shy;) separa corretamente sílabas, ignora siglas/CamelCase e melhora o Auto-Fit no PyMuPDF."""
        from src.pt_hyphenator import hyphenate_pt_br_word, insert_pt_br_soft_hyphens_in_html, syllabify_pt_br

        self.assertEqual(syllabify_pt_br("armazenamento"), ["ar", "ma", "ze", "na", "men", "to"])
        self.assertEqual(syllabify_pt_br("infraestrutura"), ["in", "fra", "es", "tru", "tu", "ra"])
        self.assertEqual(hyphenate_pt_br_word("ChatGPT"), "ChatGPT")
        self.assertEqual(hyphenate_pt_br_word("DataFrameLoader"), "DataFrameLoader")
        self.assertEqual(hyphenate_pt_br_word("TRANSFORMER"), "TRANSFORMER")

        # Não deve hifenizar dentro de <code> nem em URLs
        h_in = 'O processamento de <code class="code-inline">armazenamento_vetorial</code> em https://infraestrutura.org/processamento funciona.'
        h_out = insert_pt_br_soft_hyphens_in_html(h_in)
        self.assertIn("pro\u00adces\u00adsa\u00admento", h_out)
        self.assertIn('<code class="code-inline">armazenamento_vetorial</code>', h_out)
        self.assertIn("https://infraestrutura.org/processamento", h_out)

    def test_25_auto_color_word_clustering_in_closed_boxes(self) -> None:
        """Verifica se merge_ocr_regions_inside_closed_boxes envolve automaticamente palavras coloridas (ΔRGB >= 55) em <span style='color:#HEX'>."""
        import numpy as np
        from PIL import Image, ImageDraw
        from src.image_pipeline import merge_ocr_regions_inside_closed_boxes

        img = Image.new("RGB", (600, 260), (255, 255, 255))
        drw = ImageDraw.Draw(img)
        drw.rectangle([50, 40, 540, 170], fill=(251, 229, 214), outline=(10, 10, 10), width=3)
        img_np = np.array(img)
        regs = [
            {"region_id": "r01", "source_text": "Games", "bbox": [80, 70, 150, 95], "rotation": 0, "fg_color": "#141414", "bg_color": "#fbe5d6"},
            {"region_id": "r02", "source_text": "returned", "bbox": [160, 70, 260, 95], "rotation": 0, "fg_color": "#141414", "bg_color": "#fbe5d6"},
            {"region_id": "r03", "source_text": "to", "bbox": [270, 70, 300, 95], "rotation": 0, "fg_color": "#141414", "bg_color": "#fbe5d6"},
            {"region_id": "r04", "source_text": "New", "bbox": [310, 70, 360, 95], "rotation": 0, "fg_color": "#c22026", "bg_color": "#fbe5d6"},
            {"region_id": "r05", "source_text": "York,", "bbox": [370, 70, 430, 95], "rotation": 0, "fg_color": "#c22127", "bg_color": "#fbe5d6"},
            {"region_id": "r06", "source_text": "birthplace", "bbox": [80, 110, 200, 135], "rotation": 0, "fg_color": "#141414", "bg_color": "#fbe5d6"},
        ]
        merged = merge_ocr_regions_inside_closed_boxes(img_np, regs)
        self.assertEqual(len(merged), 1)
        self.assertIn('<span style="color:#c22026">New York,</span>', merged[0]["source_text"])
        self.assertNotIn('<span style="color:#141414">', merged[0]["source_text"])

    def test_26_semantic_hyperlink_reanchoring(self) -> None:
        """Verifica se reanchor_page_hyperlinks desloca o retângulo clicável do link para a nova posição exata da URL em PT-BR."""
        from src.pdf_builder import reanchor_page_hyperlinks

        doc = pymupdf.open()
        page = doc.new_page(width=500, height=200)
        uri = "https://arxiv.org/pdf/2309.0143"
        # Insere a URL traduzida deslocada à direita (x ≈ 156)
        page.insert_text((40, 100), f"Fonte completa do artigo: {uri}", fontsize=10, fontname="helv")
        # Link originalmente ancorado na posição antiga do inglês (x = 80..180)
        page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(80, 90, 180, 105), "uri": uri})
        # Recarrega o PDF da memória para materializar o xref da anotação de link (como num PDF real em disco)
        pdf_bytes = doc.tobytes()
        doc.close()

        doc2 = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        page2 = doc2[0]
        reanchored = reanchor_page_hyperlinks(page2)
        self.assertEqual(reanchored, 1)
        new_from = pymupdf.Rect(page2.get_links()[0]["from"])
        url_hits = page2.search_for(uri)
        doc2.close()
        self.assertTrue(len(url_hits) >= 1)
        self.assertAlmostEqual(new_from.x0, url_hits[0].x0, delta=2.0)

    def test_27_alphabetical_pt_br_index_sorter(self) -> None:
        """Verifica se o reordenador de índice coloca termos traduzidos em ordem A–Z PT-BR (incluindo acentos e subentradas)."""
        from src.index_sorter import pt_br_bucket_letter, reflow_sorted_index_into_blocks, sort_index_entries_pt_br

        raw_entries = [
            {"text": "recuperação de informação\u2003 45", "source_text": "information retrieval 45", "subs": [
                {"text": "vetorial\u2003 48", "source_text": "vector 48"},
                {"text": "booleana\u2003 46", "source_text": "boolean 46"},
            ]},
            {"text": "árvore de decisão\u2003 12", "source_text": "decision tree 12", "subs": []},
            {"text": "base de conhecimento\u2003 33", "source_text": "knowledge base 33", "subs": []},
            {"text": "acurácia\u2003 91", "source_text": "accuracy 91", "subs": []},
        ]
        sorted_e = sort_index_entries_pt_br(raw_entries)
        self.assertEqual([pt_br_bucket_letter(e["text"]) for e in sorted_e], ["A", "A", "B", "R"])
        self.assertEqual(sorted_e[0]["text"], "acurácia\u2003 91")
        self.assertEqual(sorted_e[1]["text"], "árvore de decisão\u2003 12")
        self.assertEqual(sorted_e[2]["text"], "base de conhecimento\u2003 33")
        # Subentradas também ordenadas alfabeticamente
        self.assertEqual(sorted_e[3]["subs"][0]["text"], "booleana\u2003 46")
        self.assertEqual(sorted_e[3]["subs"][1]["text"], "vetorial\u2003 48")

        tpl = {
            249: {
                "headers_footers": [],
                "left_x0": 66.0, "right_x0": 279.0, "col_width": 195.0,
                "y_start": 60.0, "y_end": 580.0,
                "body_x0_min": 62.0, "body_y0_min": 56.0, "body_x1_max": 475.0, "body_y1_max": 584.0,
            }
        }
        reflowed, overflow = reflow_sorted_index_into_blocks(sorted_e, tpl, [249])
        self.assertEqual(overflow, 0)
        texts = [b["translated_text"] for b in reflowed[249]]
        self.assertIn("[REDACT_ONLY]", texts)
        self.assertIn("A", texts)
        self.assertIn("B", texts)
        self.assertIn("R", texts)

    def test_28_mixed_vector_equation_detector_preserves_summation_symbol(self) -> None:
        """Verifica se detect_vector_outlined_equations_on_page detecta equações vetoriais com somatório (∑) sem apagar o operador central."""
        from src.pdf_extractor import detect_vector_outlined_equations_on_page

        rag_pdf = Path("A Simple Guide to Retrieval Augmented Generation (Abhinav Kimothi) (z-library.sk, 1lib.sk, z-lib.sk) (1).pdf")
        if rag_pdf.exists():
            doc = pymupdf.open(str(rag_pdf))
            eqs_121 = detect_vector_outlined_equations_on_page(doc[120], 121)
            doc.close()
            self.assertEqual(len(eqs_121), 2)
            self.assertIn("Answer relevance", eqs_121[0]["source_text"])
            self.assertIn("Similarity", eqs_121[1]["source_text"])
            # Garante que os erase_rects ficam estritamente à esquerda e à direita do somatório (x=225..237)
            self.assertLess(eqs_121[0]["erase_rect"][2], 213.0)
            self.assertGreater(eqs_121[1]["erase_rect"][0], 237.0)

    def test_29_global_tm_cache_shared_across_books(self) -> None:
        """Verifica se load_tm_cache herda entradas do global_tm_cache.json e dá prioridade ao cache específico do livro."""
        from src.pdf_extractor import load_tm_cache

        global_path = WORK_DIR / "global_tm_cache.json"
        existed = global_path.exists()
        orig_backup = global_path.read_text(encoding="utf-8") if existed else None
        book_tm_path = WORK_DIR / "tm_my_custom_ai_book.json"
        try:
            global_path.write_text(
                json.dumps({"Knowledge base": "Base de conhecimento", "Retriever": "Recuperador"}, ensure_ascii=False),
                encoding="utf-8",
            )
            book_tm_path.write_text(
                json.dumps({"Retriever": "Recuperador personalizado"}, ensure_ascii=False),
                encoding="utf-8",
            )
            tm = load_tm_cache("my_custom_ai_book", include_global=True)
            self.assertEqual(tm.get("Knowledge base"), "Base de conhecimento")
            self.assertEqual(tm.get("Retriever"), "Recuperador personalizado")
        finally:
            if book_tm_path.exists():
                book_tm_path.unlink()
            if existed and orig_backup is not None:
                global_path.write_text(orig_backup, encoding="utf-8")
            elif global_path.exists():
                global_path.unlink()

    def test_30_strict_neighbor_y_clamping_and_circular_arc(self) -> None:
        """Verifica se compute_smart_target_rect trava target_y1 antes do bloco inferior e se circular_arc renderiza 360°."""
        from src.pdf_typesetter import compute_smart_target_rect, typeset_block_on_page
        from src.font_manager import get_font_archive

        doc = pymupdf.open()
        page = doc.new_page(width=400, height=400)
        b_top = {
            "id": "p001_b001",
            "type": "PROSE",
            "bbox": [50.0, 100.0, 200.0, 130.0],
            "font_size": 10.0,
            "orig_line_count": 3,
            "align": "left",
        }
        b_bot = [50.0, 131.0, 200.0, 160.0]
        t_rect = compute_smart_target_rect(b_top, [b_top["bbox"], b_bot], page.rect)
        self.assertLessEqual(t_rect.y1, 130.6)
        self.assertTrue(b_top.get("_has_bottom_peer"))

        arc_blk = {
            "id": "p001_arc",
            "type": "DIAGRAM_LABEL",
            "bbox": [150.0, 150.0, 250.0, 250.0],
            "font_size": 12.0,
            "color": "#f16a4b",
            "source_text": "RAG development framework",
            "translated_text": "RAG • Framework de desenvolvimento",
            "circular_arc": {
                "cx": 200.0,
                "cy": 200.0,
                "radius": 34.0,
                "start_angle_deg": -108.0,
                "span_angle_deg": 330.0,
                "font_size": 11.5,
            },
        }
        res = typeset_block_on_page(page, arc_blk, pymupdf.Rect(150, 150, 250, 250), get_font_archive())
        self.assertEqual(res["tier"], 1)
        rendered_txt = page.get_text("text")
        self.assertIn("R", rendered_txt)
        self.assertIn("F", rendered_txt)
        doc.close()

    def test_31_auto_detect_inline_vector_underlines_and_strikethroughs(self) -> None:
        """Verifica se annotate_inline_vector_underlines_and_strikethroughs envolve blocos com linha vetorial em <u> e <s>."""
        from src.pdf_extractor import annotate_inline_vector_underlines_and_strikethroughs

        doc = pymupdf.open()
        page = doc.new_page(width=400, height=300)
        # Linha de sublinhado na base de b1 (y=109.5) e linha de tachado no centro de b2 (y=155.0)
        page.draw_line(pymupdf.Point(50.0, 109.5), pymupdf.Point(140.0, 109.5), color=(0.04, 0.31, 0.61), width=0.8)
        page.draw_line(pymupdf.Point(50.0, 155.0), pymupdf.Point(140.0, 155.0), color=(0, 0, 0), width=0.8)
        blocks = [
            {"id": "b1", "page": 1, "orig_line_count": 1, "bbox": [50.0, 100.0, 140.0, 110.0], "source_text": "by 50%"},
            {"id": "b2", "page": 1, "orig_line_count": 1, "bbox": [50.0, 150.0, 140.0, 160.0], "source_text": "Quick response"},
        ]
        cnt = annotate_inline_vector_underlines_and_strikethroughs(page, blocks)
        doc.close()
        self.assertEqual(cnt, 2)
        self.assertEqual(blocks[0]["source_text"], "<u>by 50%</u>")
        self.assertEqual(blocks[1]["source_text"], "<s>Quick response</s>")

    def test_32_dropcap_scale_lock_and_compiled_glyph_overlap_scanner(self) -> None:
        """Verifica se sync_dropcap_paragraph_scales iguala a fonte ao lado da capitular e se scan_compiled_pdf_for_glyph_overlaps detecta sobreposições."""
        from src.pdf_typesetter import sync_dropcap_paragraph_scales
        from src.verifier import scan_compiled_pdf_for_glyph_overlaps

        page_blocks = [
            {"id": "dc", "bbox": [31.0, 116.0, 44.0, 166.0], "font_size": 50.9, "translated_text": "S"},
            {"id": "ind", "bbox": [46.0, 121.0, 300.0, 160.0], "font_size": 10.2, "translated_text": "e você quiser usar"},
            {"id": "cont", "bbox": [34.0, 162.0, 300.0, 255.0], "font_size": 11.5, "translated_text": "ele e pode inventar"},
        ]
        synced = sync_dropcap_paragraph_scales(page_blocks)
        self.assertEqual(synced, 1)
        self.assertEqual(page_blocks[1]["font_size"], 10.2)
        self.assertEqual(page_blocks[2]["font_size"], 10.2)

        tmp_pdf = WORK_DIR / "_test_glyph_overlap.pdf"
        doc = pymupdf.open()
        p = doc.new_page(width=300, height=200)
        p.insert_text(pymupdf.Point(50, 80), "Linha superior colidindo", fontsize=11)
        p.insert_text(pymupdf.Point(50, 82), "Linha inferior sobreposta", fontsize=11)
        doc.save(str(tmp_pdf))
        doc.close()
        try:
            ovs = scan_compiled_pdf_for_glyph_overlaps(tmp_pdf)
            self.assertGreaterEqual(len(ovs), 1)
            self.assertEqual(ovs[0]["page"], 1)
        finally:
            if tmp_pdf.exists():
                tmp_pdf.unlink()

    def test_33_bundled_fonts_portability(self) -> None:
        """Verifica se todas as fontes de PILLOW_FONTS resolvem prioritariamente para a pasta local assets/fonts/ do repositório."""
        from src.config import BUNDLED_FONTS_DIR, PILLOW_FONTS

        self.assertTrue(BUNDLED_FONTS_DIR.exists())
        ttf_count = len(list(BUNDLED_FONTS_DIR.glob("*.ttf")))
        self.assertGreaterEqual(ttf_count, 29)
        for cat, styles in PILLOW_FONTS.items():
            for style_name, fpath in styles.items():
                p = Path(fpath)
                self.assertTrue(p.exists(), f"Fonte ausente para {cat}.{style_name}: {fpath}")
                self.assertEqual(p.parent.resolve(), BUNDLED_FONTS_DIR.resolve())

    def test_34_publisher_profile_auto_detection(self) -> None:
        """Verifica se detect_publisher_profile identifica automaticamente Manning, O'Reilly e Academic."""
        from src.publisher_profiles import detect_publisher_profile, list_publisher_profiles, load_publisher_profile

        profs = list_publisher_profiles()
        self.assertIn("manning", profs)
        self.assertIn("oreilly", profs)
        self.assertIn("academic", profs)

        doc_m = pymupdf.open()
        p_m = doc_m.new_page()
        p_m.insert_text(pymupdf.Point(50, 50), "Manning Publications Co. Shelter Island NY", fontsize=11)
        prof_m = detect_publisher_profile(doc_m)
        doc_m.close()
        self.assertEqual(prof_m["profile_id"], "manning")
        self.assertEqual(prof_m["palette"]["index_letter_header_color"], "#476b85")

        doc_o = pymupdf.open()
        p_o = doc_o.new_page()
        p_o.insert_text(pymupdf.Point(50, 50), "Published by O'Reilly Media, Inc., Sebastopol, CA", fontsize=11)
        prof_o = detect_publisher_profile(doc_o)
        doc_o.close()
        self.assertEqual(prof_o["profile_id"], "oreilly")
        self.assertIsNotNone(load_publisher_profile("academic"))

    def test_35_modular_tm_store_and_vector_math_exports(self) -> None:
        """Verifica se os módulos desacoplados src.tm_store e src.vector_math_detector funcionam e mantêm compatibilidade."""
        from src.tm_store import is_synthetic_test_stem, load_tm_cache, update_tm_cache
        from src.vector_math_detector import (
            annotate_inline_vector_underlines_and_strikethroughs,
            detect_vector_outlined_equations_on_page,
        )

        self.assertTrue(is_synthetic_test_stem("_test_sample_book"))
        self.assertFalse(is_synthetic_test_stem("ai_engineering"))
        self.assertTrue(callable(load_tm_cache))
        self.assertTrue(callable(update_tm_cache))
        self.assertTrue(callable(annotate_inline_vector_underlines_and_strikethroughs))
        self.assertTrue(callable(detect_vector_outlined_equations_on_page))

    def test_36_editorial_polisher_calques_and_curly_quotes(self) -> None:
        """Verifica se polish_editorial_pt_br corrige falsos cognatos ('eventually'), calques e converte aspas curvas sem tocar em tags/código."""
        from src.editorial_polisher import polish_editorial_pt_br

        src = 'The model will eventually converge, as is shown in figure 3.2 using <c id="c1">model="gpt-4"</c>.'
        raw_pt = 'O modelo irá eventualmente convergir, como é mostrado na figura 3.2 em ordem para usar <c id="c1">model="gpt-4"</c> no modo "rápido".'
        polished, notes = polish_editorial_pt_br(raw_pt, source_text=src, apply_curly_quotes=True)
        self.assertIn("com o tempo", polished)
        self.assertNotIn("eventualmente", polished)
        self.assertIn("como mostra a figura\u00a03.2", polished)
        self.assertNotIn("em ordem para", polished)
        self.assertIn('“rápido”', polished)
        # Código e atributos HTML mantêm aspas retas intactas
        self.assertIn('<c id="c1">model="gpt-4"</c>', polished)
        self.assertGreaterEqual(len(notes), 3)

    def test_37_micro_typography_nbsp_and_runt_eliminator(self) -> None:
        """Verifica se apply_micro_typography_nbsp protege 'Figura 9.4', '200 ms' e amarra a última palavra curta de parágrafos multi-linha."""
        from src.editorial_polisher import apply_micro_typography_nbsp

        txt = "Veja na Figura 9.4 e na Tabela 5.2 que a latência caiu para 200 ms no banco de dados."
        res = apply_micro_typography_nbsp(txt, prevent_runt_line=True)
        self.assertIn("Figura\u00a09.4", res)
        self.assertIn("Tabela\u00a05.2", res)
        self.assertIn("200\u00a0ms", res)
        self.assertTrue(res.endswith("de\u00a0dados."))

    def test_38_supersampled_2x_lanczos_image_text_rendering(self) -> None:
        """Verifica se _fit_and_draw_region_text renderiza com Supersampling 2x LANCZOS preservando multi-cores."""
        import numpy as np
        from PIL import Image, ImageDraw
        from src.image_editor import _fit_and_draw_region_text

        img = Image.new("RGB", (260, 90), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        reg = {
            "id": "r_ss",
            "bbox": [20, 20, 240, 70],
            "source_text": "Answer: May 18 in Athens",
            "translated_text": 'Resposta: <span style="color:#1b8a3b">18 de maio</span> em <span style="color:#d95f02">Atenas</span>',
            "fg_color": "#111111",
            "bg_color": "#ffffff",
            "bg_std": 2.0,
            "align": "center",
            "line_count": 1,
            "supersample_2x": True,
        }
        _fit_and_draw_region_text(img, draw, reg)
        arr = np.array(img)
        # Confirma que pixels não-brancos foram desenhados com suavização LANCZOS
        non_white = np.sum(np.any(arr < 245, axis=-1))
        self.assertGreater(non_white, 150)

    def test_39_cross_page_stitch_continuity_validator(self) -> None:
        """Verifica se check_cross_page_stitch_continuity detecta e remove palavras duplicadas na virada de página."""
        from src.verifier import check_cross_page_stitch_continuity

        blocks = [
            {
                "id": "p010_b015",
                "page": 10,
                "source_text": "The retrieval pipeline uses a vector",
                "translated_text": "O pipeline de recuperação utiliza um banco",
                "cross_page_stitch": {"role": "head_on_prev_page", "continues_to_block_id": "p011_b001"},
            },
            {
                "id": "p011_b001",
                "page": 11,
                "source_text": "database to store embeddings.",
                "translated_text": "banco vetorial para armazenar embeddings.",
                "cross_page_stitch": {"role": "tail_on_next_page", "continues_from_block_id": "p010_b015"},
            },
        ]
        warns = check_cross_page_stitch_continuity(blocks, auto_fix=True)
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["duplicate_boundary_word"], "banco")
        self.assertEqual(blocks[1]["translated_text"], "vetorial para armazenar embeddings.")

    def test_40_editorial_proof_sheet_generator(self) -> None:
        """Verifica se select_high_density_proof_pages e generate_editorial_proof_sheet geram proof_sheet.html e proof_sheet.md."""
        from src.proof_sheet import generate_editorial_proof_sheet, select_high_density_proof_pages

        if (WORK_DIR / "rag_guide" / "manifest.json").exists():
            pages = select_high_density_proof_pages("rag_guide", max_pages=6)
            self.assertGreaterEqual(len(pages), 4)
            self.assertIn(1, pages)
            self.assertIn(258, pages)
            res = generate_editorial_proof_sheet("rag_guide", pages=[1, 222, 226, 257, 258], dpi=110)
            self.assertTrue(Path(res["html_proof_sheet"]).exists())
            self.assertTrue(Path(res["markdown_proof_sheet"]).exists())
            self.assertEqual(res["glyph_overlaps_count"], 0)

    def test_41_typographic_dashes_and_ellipsis_polisher(self) -> None:
        """Verifica se polish_editorial_pt_br converte '--' em '—', '10-20' em '10–20' e '...' em '…' preservando ISBN e código."""
        from src.editorial_polisher import polish_editorial_pt_br

        raw = 'Veja as páginas 10-20 -- tudo funciona... exceto ISBN 978-1-63343-585-8 e <c id="c1">x--</c>.'
        pol, notes = polish_editorial_pt_br(raw)
        self.assertIn("10–20", pol)
        self.assertIn(" — ", pol)
        self.assertIn("funciona…", pol)
        self.assertIn("978-1-63343-585-8", pol)
        self.assertIn('<c id="c1">x--</c>', pol)
        self.assertGreaterEqual(len(notes), 3)

    def test_42_pdf_metadata_pt_br_title_and_lang_catalog(self) -> None:
        """Verifica se apply_pt_br_pdf_metadata atualiza o título nos metadados do PDF e grava /Lang (pt-BR) no catálogo."""
        from src.pdf_builder import apply_pt_br_pdf_metadata

        doc = pymupdf.open()
        doc.new_page()
        doc.set_metadata({"title": "A Simple Guide to Retrieval Augmented Generation", "author": "Abhinav Kimothi"})
        meta_out = apply_pt_br_pdf_metadata(doc, {"book_id": "rag_guide"})
        self.assertIn("Geração Aumentada por Recuperação", meta_out["title"])
        self.assertEqual(doc.metadata.get("title"), meta_out["title"])
        cat_lang = doc.xref_get_key(doc.pdf_catalog(), "Lang")
        self.assertIn("pt-BR", str(cat_lang))
        doc.close()

    def test_43_compiled_pdf_margin_overflow_scanner(self) -> None:
        """Verifica se scan_compiled_pdf_for_margin_overflows detecta linhas que ultrapassam a margem física da página."""
        from src.verifier import scan_compiled_pdf_for_margin_overflows

        tmp_pdf = WORK_DIR / "_test_margin_overflow.pdf"
        doc = pymupdf.open()
        p = doc.new_page(width=200, height=200)
        p.insert_text(pymupdf.Point(160, 100), "Texto longo vazando pela borda direita", fontsize=11)
        doc.save(str(tmp_pdf))
        doc.close()
        try:
            ovs = scan_compiled_pdf_for_margin_overflows(tmp_pdf, min_margin_pt=8.0)
            self.assertGreaterEqual(len(ovs), 1)
            self.assertEqual(ovs[0]["page"], 1)
        finally:
            if tmp_pdf.exists():
                tmp_pdf.unlink()

    def test_44_clickable_index_and_figure_xref_internal_links(self) -> None:
        """Verifica se activate_internal_book_links cria links internos LINK_GOTO para números do índice e 'Figura X.Y'."""
        from src.pdf_builder import activate_internal_book_links

        doc = pymupdf.open()
        # 4 páginas: pág 1 (menção a Figura 2.1), pág 2 (legenda Figura 2.1), pág 3 (conteúdo), pág 4 (Índice Remissivo)
        p1 = doc.new_page(width=400, height=400)
        p1.insert_text(pymupdf.Point(50, 100), "Como mostra a Figura 2.1, o pipeline funciona.", fontsize=10)
        p2 = doc.new_page(width=400, height=400)
        p2.insert_text(pymupdf.Point(50, 200), "Figura 2.1 Arquitetura do pipeline RAG", fontsize=9)
        doc.new_page(width=400, height=400)
        p4 = doc.new_page(width=400, height=400)
        p4.insert_text(pymupdf.Point(180, 60), "índice", fontsize=14)
        p4.insert_text(pymupdf.Point(50, 120), "Weaviate 2", fontsize=9)
        p4.insert_text(pymupdf.Point(50, 135), "acurácia 1, 3", fontsize=9)

        blocks_by_page = {
            1: [{"id": "b1", "page": 1, "bbox": [50, 90, 300, 105], "translated_text": "Como mostra a Figura 2.1, o pipeline funciona."}],
            2: [{"id": "b2", "page": 2, "bbox": [50, 190, 300, 205], "translated_text": "Figura 2.1 Arquitetura do pipeline RAG"}],
        }
        # Serializa e reabre para que page.get_links() reflita links inseridos no PyMuPDF
        stats = activate_internal_book_links(doc, blocks_by_page=blocks_by_page, page_offset=0)
        pdf_bytes = doc.tobytes()
        doc.close()

        doc2 = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        p1_links = doc2[0].get_links()
        p4_links = doc2[3].get_links()
        doc2.close()

        self.assertGreaterEqual(stats["xref_links_added"], 1)
        self.assertGreaterEqual(stats["index_links_added"], 3)
        self.assertGreaterEqual(len(p1_links), 1)
        self.assertEqual(p1_links[0]["page"], 1)  # Pág 2 (0-based = 1)
        self.assertGreaterEqual(len(p4_links), 3)

    def test_45_pdf_page_labels_roman_and_arabic_reconstruction(self) -> None:
        """Verifica se ensure_pdf_page_labels configura numeração romana para pré-texto e arábica para capítulos."""
        from src.pdf_builder import ensure_pdf_page_labels

        doc = pymupdf.open()
        for _ in range(5):
            doc.new_page()
        offset = ensure_pdf_page_labels(doc, page_offset=2)
        labels = doc.get_page_labels()
        doc.close()
        self.assertEqual(offset, 2)
        self.assertEqual(len(labels), 2)
        self.assertEqual(labels[0]["style"], "r")
        self.assertEqual(labels[1]["startpage"], 2)
        self.assertEqual(labels[1]["style"], "D")

    def test_46_terminology_harmonizer(self) -> None:
        """Verifica se analyze_terminology_consistency audita a consistência de termos técnicos recorrentes entre capítulos."""
        from src.terminology_harmonizer import analyze_terminology_consistency

        if (WORK_DIR / "rag_guide" / "manifest.json").exists():
            h_res = analyze_terminology_consistency("rag_guide", auto_harmonize=False)
            self.assertGreater(h_res["recurring_terms_analyzed"], 10)

    def test_47_sepia_comfort_reading_theme(self) -> None:
        """Verifica se apply_reading_theme_to_pdf aplica o fundo creme editorial #fbf7ef nas páginas internas."""
        from src.pdf_builder import apply_reading_theme_to_pdf

        doc = pymupdf.open()
        doc.new_page(width=200, height=200)  # Capa (preservada)
        p2 = doc.new_page(width=200, height=200)
        p2.insert_text(pymupdf.Point(40, 100), "Texto de leitura em modo sépia", fontsize=11)
        tinted = apply_reading_theme_to_pdf(doc, theme="sepia")
        self.assertEqual(tinted, 2)  # < 4 páginas pinta todas; > 3 preserva capa
        pix = doc[1].get_pixmap()
        # Pixel de fundo no canto (10, 10) deve ter tom creme quente (R > G > B >= 235)
        r, g, b = pix.pixel(10, 10)[:3]
        doc.close()
        self.assertGreater(r, b)
        self.assertGreaterEqual(b, 235)

    def test_48_single_batch_subagent_validator_check_batch(self) -> None:
        """Verifica se verify_single_batch valida e auto-corrige lusitanismos, calques e tags HTML em um lote JSON."""
        from src.verifier import verify_single_batch

        tmp_book = "_test_batch_validator"
        b_dir = WORK_DIR / tmp_book / "batches"
        b_dir.mkdir(parents=True, exist_ok=True)
        b_file = b_dir / "batch_001.json"
        b_file.write_text(
            json.dumps(
                {
                    "batch_id": 1,
                    "blocks": [
                        {
                            "id": "p001_b001",
                            "page": 1,
                            "type": "PROSE",
                            "orig_line_count": 2,
                            "target_char_budget": 120,
                            "source_text": "The user will eventually save the file as shown in figure 1.2.",
                            "translated_text": "O utilizador irá eventualmente salvar o ficheiro como é mostrado na figura 1.2 <b>importante.",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            rep = verify_single_batch(tmp_book, "batch_001.json", auto_fix=True)
            self.assertEqual(rep["status"], "PASSED")
            self.assertEqual(rep["translated_blocks"], 1)
            self.assertTrue(rep["auto_fixed_in_place"])
            updated = json.loads(b_file.read_text(encoding="utf-8"))["blocks"][0]["translated_text"]
            self.assertIn("usuário", updated)
            self.assertIn("arquivo", updated)
            self.assertIn("com o tempo", updated)
            self.assertIn("como mostra a figura\u00a01.2", updated)
            self.assertTrue(updated.endswith("</b>"))
        finally:
            import shutil
            shutil.rmtree(WORK_DIR / tmp_book, ignore_errors=True)

    def test_49_agents_md_and_editorial_rules_integrity(self) -> None:
        """Verifica se AGENTS.md, .agent/rules/editorial-pt-br.md e .agent/skills/book-translator/SKILL.md existem e estão completos."""
        from src.config import BASE_DIR

        agents_md = BASE_DIR / "AGENTS.md"
        rule_md = BASE_DIR / ".agent" / "rules" / "editorial-pt-br.md"
        skill_md = BASE_DIR / ".agent" / "skills" / "book-translator" / "SKILL.md"
        self.assertTrue(agents_md.exists())
        self.assertTrue(rule_md.exists())
        self.assertTrue(skill_md.exists())
        self.assertIn("check-batch", agents_md.read_text(encoding="utf-8"))
        self.assertIn("always_on", rule_md.read_text(encoding="utf-8"))
        self.assertIn("check-batch", skill_md.read_text(encoding="utf-8"))

    def test_50_multi_agent_editorial_workflow_syntax_and_roles(self) -> None:
        """Verifica se workflows/editorial_workflow.py possui sintaxe Python/async válida e define as 4 fases da mesa editorial."""
        import ast
        from src.config import BASE_DIR

        wf_path = BASE_DIR / "workflows" / "editorial_workflow.py"
        self.assertTrue(wf_path.exists())
        src = wf_path.read_text(encoding="utf-8")
        # Como run_workflow permite top-level await, envolvemos em async def para validar a AST
        wrapped = "async def _wf():\n" + "\n".join("    " + ln for ln in src.splitlines())
        tree = ast.parse(wrapped)
        self.assertIsNotNone(tree)
        self.assertIn("Terminology Lead", src)
        self.assertIn("Batch Translator", src)
        self.assertIn("Diagram Specialist", src)
        self.assertIn("Chief Reviewer", src)

    def test_51_pt_br_syllabic_soft_hyphenation_in_typesetter(self) -> None:
        """Verifica se o hifenizador silábico PT-BR insere soft-hyphens (\\u00ad) corretos e respeita prefixos como sub-li-nhar."""
        from src.pt_hyphenator import syllabify_pt_br, hyphenate_pt_br_word
        from src.pdf_typesetter import prepare_block_html

        self.assertEqual(syllabify_pt_br("sublinhar"), ["sub", "li", "nhar"])
        self.assertEqual(syllabify_pt_br("desenvolvimento"), ["de", "sen", "vol", "vi", "men", "to"])
        hyph = hyphenate_pt_br_word("desenvolvimento")
        self.assertIn("\u00ad", hyph)
        self.assertEqual(hyph.replace("\u00ad", ""), "desenvolvimento")

        block = {
            "id": "p001_b001",
            "type": "TABLE_CELL",
            "orig_line_count": 2,
            "align": "justify",
            "source_text": "High dimensionality preprocessing and development.",
            "translated_text": "O pré-processamento de alta dimensionalidade no desenvolvimento.",
        }
        html_out = prepare_block_html(block)
        self.assertIn("\u00ad", html_out)

    def test_52_code_comment_auditor_and_cli_flag_protection(self) -> None:
        """Verifica se extract_code_comment ignora flags CLI (--quiet) e se audit_and_fix_code_comments higieniza CODE_COMMENT."""
        from src.classifier import extract_code_comment
        from src.code_comment_translator import audit_and_fix_code_comments

        # Flags CLI e diretivas de compilador/linter jamais devem ser extraídas como comentários traduzíveis
        self.assertIsNone(extract_code_comment("!pip install bs4 --quiet"))
        self.assertIsNone(extract_code_comment("#include <vector>"))
        self.assertIsNone(extract_code_comment("x = 1  # type: ignore"))
        # Comentários reais em Python, JS e SQL devem ser extraídos
        self.assertEqual(extract_code_comment("x = 1  # Calculate cosine similarity"), ("x = 1  ", "#", "Calculate cosine similarity"))
        self.assertEqual(extract_code_comment("SELECT * FROM docs -- Filter active chunks"), ("SELECT * FROM docs ", "--", "Filter active chunks"))

        tmp_book = "_test_code_comments"
        b_dir = WORK_DIR / tmp_book / "batches"
        b_dir.mkdir(parents=True, exist_ok=True)
        b_file = b_dir / "batch_001.json"
        b_file.write_text(
            json.dumps(
                {
                    "batch_id": 1,
                    "blocks": [
                        {
                            "id": "p055_b009",
                            "page": 55,
                            "type": "CODE_COMMENT",
                            "comment_marker": "--",
                            "source_text": "quiet",
                            "translated_text": "quiet",
                        },
                        {
                            "id": "p055_b010",
                            "page": 55,
                            "type": "CODE_COMMENT",
                            "comment_marker": "#",
                            "source_text": "Save the file for the user",
                            "translated_text": "# Salva o ficheiro para o utilizador",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            rep = audit_and_fix_code_comments(tmp_book, auto_fix=True)
            self.assertEqual(rep["false_positives_neutralized_count"], 1)
            self.assertEqual(rep["duplicate_markers_stripped_count"], 1)
            blocks = json.loads(b_file.read_text(encoding="utf-8"))["blocks"]
            self.assertTrue(blocks[0].get("skip_redact"))
            self.assertEqual(blocks[1]["translated_text"], "Salva o arquivo para o usuário")
        finally:
            import shutil
            shutil.rmtree(WORK_DIR / tmp_book, ignore_errors=True)

    def test_53_canonical_title_synchronizer_across_running_headers_and_toc(self) -> None:
        """Verifica se synchronize_book_titles unifica títulos divergentes entre abertura de seção, cabeçalhos correntes e toc.json."""
        from src.title_synchronizer import synchronize_book_titles

        tmp_book = "_test_title_sync"
        p_dir = WORK_DIR / tmp_book
        b_dir = p_dir / "batches"
        b_dir.mkdir(parents=True, exist_ok=True)
        (p_dir / "toc.json").write_text(
            json.dumps(
                [
                    {
                        "index": 1,
                        "level": 2,
                        "title_en": "9.2 Design stage: Layering the RAGOps stack",
                        "title_pt_br": "9.2 Estágio de projeto: estruturando as camadas da stack de RAGOps",
                        "page": 227,
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (b_dir / "batch_001.json").write_text(
            json.dumps(
                {
                    "batch_id": 1,
                    "blocks": [
                        {
                            "id": "p227_b028",
                            "page": 227,
                            "type": "PROSE",
                            "font_size": 12.5,
                            "orig_line_count": 1,
                            "bbox": [54, 180, 320, 195],
                            "target_char_budget": 48,
                            "context_hint": {"layout_role": "heading"},
                            "source_text": "9.2 Design stage: Layering the RAGOps stack",
                            "translated_text": "9.2 Etapa de design: camadas da stack de RAGOps",
                        },
                        {
                            "id": "p235_b001",
                            "page": 235,
                            "type": "PROSE",
                            "font_size": 9.0,
                            "orig_line_count": 1,
                            "bbox": [180, 32, 420, 42],
                            "target_char_budget": 48,
                            "context_hint": {"layout_role": "running_header"},
                            "source_text": "Design stage: Layering the RAGOps stack",
                            "translated_text": "Estágio de design: estruturando a stack de RAGOps",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            rep = synchronize_book_titles(tmp_book, auto_fix=True)
            self.assertEqual(rep["running_header_updates_count"], 1)
            self.assertEqual(rep["toc_json_updates_count"], 1)
            b_after = json.loads((b_dir / "batch_001.json").read_text(encoding="utf-8"))["blocks"]
            toc_after = json.loads((p_dir / "toc.json").read_text(encoding="utf-8"))
            self.assertEqual(b_after[1]["translated_text"], "Etapa de design: camadas da stack de RAGOps")
            self.assertEqual(toc_after[0]["title_pt_br"], "9.2 Etapa de design: camadas da stack de RAGOps")
        finally:
            import shutil
            shutil.rmtree(p_dir, ignore_errors=True)

    def test_54_auto_detect_circular_arc_360_text_ring(self) -> None:
        """Verifica se detect_and_merge_circular_arc_blocks detecta e funde caracteres rotacionados em anel circular 360°."""
        import math
        from src.vector_math_detector import detect_and_merge_circular_arc_blocks

        phrase = "RAG FRAMEWORK"
        cx, cy, rad = 250.0, 300.0, 52.0
        blocks = []
        for idx, ch in enumerate(phrase):
            if not ch.strip():
                continue
            ang = math.radians(-110.0 + idx * 24.0)
            px = cx + rad * math.cos(ang)
            py = cy + rad * math.sin(ang)
            tx, ty = -math.sin(ang), math.cos(ang)
            blocks.append({
                "id": f"p001_b{idx + 1:03d}",
                "page": 1,
                "type": "DIAGRAM_LABEL",
                "source_text": ch,
                "font_size": 12.0,
                "color": "#f16a4b",
                "origin": [round(px, 2), round(py, 2)],
                "bbox": [round(px - 4, 2), round(py - 4, 2), round(px + 4, 2), round(py + 4, 2)],
                "dir": [round(tx, 4), round(ty, 4)],
            })
        merged = detect_and_merge_circular_arc_blocks(blocks)
        self.assertEqual(len(merged), 1)
        self.assertIn("circular_arc", merged[0])
        self.assertAlmostEqual(merged[0]["circular_arc"]["cx"], cx, delta=1.5)
        self.assertAlmostEqual(merged[0]["circular_arc"]["cy"], cy, delta=1.5)
        self.assertAlmostEqual(merged[0]["circular_arc"]["radius"], rad, delta=1.5)

    def test_55_vertical_rotated_text_90_270_unicode_ttf_typesetting(self) -> None:
        """Verifica se blocos verticais (rotation=90 ou dir=[0, -1]) são diagramados com fonte TTF Unicode PT-BR."""
        from src.font_manager import get_font_archive
        from src.pdf_typesetter import typeset_block_on_page

        doc = pymupdf.open()
        page = doc.new_page(width=300, height=300)
        archive = get_font_archive()
        b = {
            "id": "p001_b001",
            "page": 1,
            "type": "DIAGRAM_LABEL",
            "source_text": "Accuracy (%)",
            "translated_text": "Acurácia (%)",
            "font_category": "sans",
            "font_size": 10.0,
            "bold": True,
            "color": "#1a2b3c",
            "bbox": [30.0, 80.0, 44.0, 180.0],
            "rotation": 90,
        }
        res = typeset_block_on_page(page, b, pymupdf.Rect(b["bbox"]), archive)
        txt = page.get_text("text")
        doc.close()
        self.assertEqual(res["tier"], 1)
        self.assertIn("Acurácia", txt)

    def test_56_multi_column_reading_order_and_intra_page_stitch(self) -> None:
        """Verifica se sort_page_blocks_column_aware ordena Coluna 1 -> Coluna 2 e costura frases entre colunas."""
        from src.pdf_extractor import sort_page_blocks_column_aware, _enrich_blocks_with_context_and_cross_page_stitch

        blocks = [
            # Intercalados por Y (como saem brutos do PDF): esq topo, dir topo, esq base, dir base
            {"id": "p001_b001", "page": 1, "type": "PROSE", "orig_line_count": 3, "font_size": 10.0, "bbox": [50, 100, 250, 140], "source_text": "First paragraph in the left column."},
            {"id": "p001_b002", "page": 1, "type": "PROSE", "orig_line_count": 3, "font_size": 10.0, "bbox": [310, 102, 510, 142], "source_text": "continues smoothly at the top of the right column."},
            {"id": "p001_b003", "page": 1, "type": "PROSE", "orig_line_count": 3, "font_size": 10.0, "bbox": [50, 155, 250, 195], "source_text": "This sentence at the bottom of the left column"},
            {"id": "p001_b004", "page": 1, "type": "PROSE", "orig_line_count": 3, "font_size": 10.0, "bbox": [310, 157, 510, 197], "source_text": "Final paragraph in the right column."},
        ]
        ordered = sort_page_blocks_column_aware(blocks, page_width=560.0)
        self.assertEqual([b["column_index"] for b in ordered], [1, 1, 2, 2])
        _enrich_blocks_with_context_and_cross_page_stitch(ordered)
        self.assertTrue(ordered[1].get("cross_page_stitch", {}).get("intra_page_column_stitch"))
        self.assertEqual(ordered[1]["cross_page_stitch"]["continues_to_block_id"], ordered[2]["id"])

    def test_57_dynamic_toc_leader_dots_rebalancing(self) -> None:
        """Verifica se rebalance_toc_leader_dots ajusta a quantidade de pontos no Sumário para caber em 1 linha."""
        from src.pdf_typesetter import rebalance_toc_leader_dots

        raw_toc = "1.2 Arquitetura de Sistemas Distribuídos de Larga Escala . . . . . . . . . . . . . . . . . . 42"
        rebalanced = rebalance_toc_leader_dots(raw_toc, avail_width_pt=280.0, font_size=10.0)
        self.assertTrue(rebalanced.endswith("42"))
        self.assertLess(len(rebalanced), len(raw_toc))
        self.assertIn(". . .", rebalanced)

    def test_58_background_color_aware_redaction_fill(self) -> None:
        """Verifica se resolve_background_fill_rgb retorna a cor exata da caixa sombreada em vez de branco fixo."""
        from src.pdf_builder import resolve_background_fill_rgb

        shaded_box = (pymupdf.Rect(40, 100, 500, 220), (0.94, 0.96, 0.98))
        inner_bar = pymupdf.Rect(60, 130, 140, 132)
        outside_bar = pymupdf.Rect(60, 300, 140, 302)
        self.assertEqual(resolve_background_fill_rgb(inner_bar, [shaded_box]), (0.94, 0.96, 0.98))
        self.assertEqual(resolve_background_fill_rgb(outside_bar, [shaded_box]), (1.0, 1.0, 1.0))

    def test_59_unicode_ligature_normalization_for_latex_and_indesign_pdfs(self) -> None:
        """Verifica se normalize_extracted_pdf_ligatures converte ligaduras (ﬁ, ﬂ, ﬀ, ﬃ, ﬄ) e espaços invisíveis."""
        from src.pdf_extractor import normalize_extracted_pdf_ligatures

        raw = "The con\ufb01guration de\ufb01nition handles di\ufb00erent o\ufb04ine work\ufb02ows e\ufb03ciently\u00ad."
        clean = normalize_extracted_pdf_ligatures(raw)
        self.assertEqual(clean, "The configuration definition handles different offline workflows efficiently.")

    def test_60_auto_protect_inline_technical_tokens_in_proportional_prose(self) -> None:
        """Verifica se identificadores técnicos em fonte normal (snake_case, func(), --flag, /path) viram <c id=...>."""
        from src.pdf_extractor import auto_protect_inline_technical_tokens

        text = "Set OPENAI_API_KEY, run retrieve_chunks() with --max-tokens on /etc/hosts for chunk(s)."
        out, prot = auto_protect_inline_technical_tokens(text, {})
        self.assertIn("OPENAI_API_KEY", prot.values())
        self.assertIn("retrieve_chunks()", prot.values())
        self.assertIn("--max-tokens", prot.values())
        self.assertIn("/etc/hosts", prot.values())
        # 'chunk(s)' é plural em inglês e NÃO deve ser travado como código!
        self.assertNotIn("chunk(s)", prot.values())
        self.assertIn("chunk(s)", out)

    def test_61_sibling_diagram_and_table_box_scale_equalization(self) -> None:
        """Verifica se equalize_sibling_box_scales harmoniza a fonte entre caixas irmãs na mesma linha de diagrama."""
        from src.font_manager import get_font_archive
        from src.pdf_typesetter import equalize_sibling_box_scales

        archive = get_font_archive()
        page_rect = pymupdf.Rect(0, 0, 500, 500)
        b_short = {
            "id": "p001_b001",
            "page": 1,
            "type": "DIAGRAM_LABEL",
            "orig_line_count": 1,
            "font_category": "sans",
            "font_size": 10.0,
            "align": "center",
            "color": "#000000",
            "bbox": [40.0, 100.0, 110.0, 116.0],
            "source_text": "Load",
            "translated_text": "Carga",
        }
        b_long = {
            "id": "p001_b002",
            "page": 1,
            "type": "DIAGRAM_LABEL",
            "orig_line_count": 1,
            "font_category": "sans",
            "font_size": 10.0,
            "align": "center",
            "color": "#000000",
            "bbox": [130.0, 100.0, 200.0, 116.0],
            "source_text": "Transform",
            "translated_text": "Transformação Vetorial",
        }
        all_bboxes = [b_short["bbox"], b_long["bbox"]]
        eq_groups = equalize_sibling_box_scales([b_short, b_long], all_bboxes, page_rect, archive)
        self.assertEqual(eq_groups, 1)
        self.assertEqual(b_short["font_size"], b_long["font_size"])
        self.assertLess(b_short["font_size"], 10.0)

    def test_62_native_footnote_detection_and_idempotent_index_sort(self) -> None:
        """Verifica se notas de rodapé no pé da página viram FOOTNOTE e se sort_project_index_pt_br é idempotente."""
        from src.index_sorter import sort_project_index_pt_br
        from src.pdf_extractor import extract_pdf_project

        # 1. Testa detecção nativa de FOOTNOTE em PDF sintético
        tmp_pdf = WORK_DIR / "_test_footnote_src.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=450, height=650)
        page.insert_text(pymupdf.Point(50, 100), "This is a standard body paragraph with enough words to establish body font size.", fontsize=10.5)
        page.insert_text(pymupdf.Point(50, 560), "1 See Appendix A for implementation details of the retrieval benchmark.", fontsize=8.0)
        doc.save(str(tmp_pdf))
        doc.close()

        tmp_id = "_test_footnote_book"
        try:
            extract_pdf_project(tmp_pdf, book_id=tmp_id)
            b_data = json.loads((WORK_DIR / tmp_id / "batches" / "batch_001.json").read_text(encoding="utf-8"))
            types = [b["type"] for b in b_data["blocks"]]
            self.assertIn("FOOTNOTE", types)
        finally:
            import shutil
            if tmp_pdf.exists():
                tmp_pdf.unlink()
            shutil.rmtree(WORK_DIR / tmp_id, ignore_errors=True)

        # 2. Testa auto-ordenação + idempotência de sort_project_index_pt_br(skip_if_sorted=True) em projeto sintético isolado
        tmp_idx_id = "_test_index_idempotent"
        idx_bdir = WORK_DIR / tmp_idx_id / "batches"
        idx_bdir.mkdir(parents=True, exist_ok=True)
        (idx_bdir / "batch_001.json").write_text(
            json.dumps(
                {
                    "batch_id": 1,
                    "blocks": [
                        {"id": "p010_b001", "page": 10, "type": "PROSE", "font_size": 18.0, "bbox": [60, 60, 180, 82], "source_text": "index", "translated_text": "índice"},
                        {"id": "p010_b002", "page": 10, "type": "PROSE", "font_size": 8.5, "bbox": [60, 120, 210, 132], "source_text": "zero-shot 42", "translated_text": "zero-shot 42"},
                        {"id": "p010_b003", "page": 10, "type": "PROSE", "font_size": 8.5, "bbox": [60, 134, 210, 146], "source_text": "accuracy 12", "translated_text": "acurácia 12"},
                        {"id": "p010_b004", "page": 10, "type": "PROSE", "font_size": 8.5, "bbox": [60, 148, 210, 160], "source_text": "embeddings 20", "translated_text": "embeddings 20"},
                        {"id": "p010_b005", "page": 10, "type": "PROSE", "font_size": 8.5, "bbox": [260, 120, 410, 132], "source_text": "vectors 30", "translated_text": "vetores 30"},
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            res1 = sort_project_index_pt_br(tmp_idx_id, skip_if_sorted=True)
            self.assertEqual(res1["status"], "SORTED")
            res2 = sort_project_index_pt_br(tmp_idx_id, skip_if_sorted=True)
            self.assertEqual(res2["status"], "ALREADY_SORTED")
        finally:
            import shutil
            shutil.rmtree(WORK_DIR / tmp_idx_id, ignore_errors=True)

    def test_63_caption_prefix_collinear_merge_and_exact_layer_dedup(self) -> None:
        """Verifica se _merge_collinear_lines funde 'Figure 6.1' + texto da linha 1 (gap 8pt) e deduplica camadas exatas."""
        from src.pdf_extractor import _merge_collinear_lines

        raw_lines = [
            {"bbox": [69.0, 285.0, 105.0, 294.0], "dir": (1.0, 0.0), "spans": [{"text": "Figure 6.1", "size": 8.5, "font": "FranklinGothic-Demi", "color": 0x476B85, "flags": 16}]},
            {"bbox": [113.0, 285.0, 420.0, 294.0], "dir": (1.0, 0.0), "spans": [{"text": "The three main stages of coding an LLM.", "size": 8.5, "font": "FranklinGothic-Book", "color": 0x262626, "flags": 0}]},
            # Camada duplicada exata no mesmo bbox (ex: Pág. 345)
            {"bbox": [168.2, 386.6, 187.3, 393.6], "dir": (1.0, 0.0), "spans": [{"text": "Inputs", "size": 7.0, "font": "ArialMT", "color": 0, "flags": 0}]},
            {"bbox": [168.2, 386.6, 187.3, 393.6], "dir": (1.0, 0.0), "spans": [{"text": "Inputs", "size": 7.0, "font": "ArialMT", "color": 0, "flags": 0}]},
        ]
        merged = _merge_collinear_lines(raw_lines)
        self.assertEqual(len(merged), 2)
        cap_txt = "".join(s["text"] for s in merged[0]["spans"])
        self.assertIn("Figure 6.1", cap_txt)
        self.assertIn("The three main stages", cap_txt)

    def test_64_wingdings_pua_bullet_and_rotated_condensed_cover_ribbon(self) -> None:
        """Verifica se \\uf0a1 vira '■' e se texto BodegaSans rotacionado 45° (ex: 'DO'/'ZERO') preserva a rotação."""
        from src.font_manager import get_font_archive
        from src.pdf_typesetter import prepare_block_html, typeset_block_on_page

        html_b = prepare_block_html({"id": "b1", "type": "PROSE", "source_text": "\uf0a1Item", "translated_text": "\uf0a1Item"})
        self.assertIn("■", html_b)
        self.assertNotIn("\uf0a1", html_b)

        doc = pymupdf.open()
        page = doc.new_page(width=550, height=700)
        archive = get_font_archive()
        b_rot = {
            "id": "p001_b001",
            "page": 1,
            "type": "PROSE",
            "orig_line_count": 1,
            "orig_font_name": "BodegaSans-Light",
            "font_category": "sans",
            "font_size": 24.0,
            "color": "#ffffff",
            "bbox": [477.5, 5.8, 526.2, 54.5],
            "dir": [0.7071, 0.7071],
            "origin": [485.0, 20.0],
            "source_text": "FROM",
            "translated_text": "DO",
        }
        typeset_block_on_page(page, b_rot, pymupdf.Rect(b_rot["bbox"]), archive)
        d_out = page.get_text("dict")
        dirs = [ln["dir"] for bl in d_out["blocks"] if bl["type"] == 0 for ln in bl["lines"]]
        doc.close()
        self.assertTrue(any(abs(d[0] - 0.707) < 0.05 and abs(d[1] - 0.707) < 0.05 for d in dirs))

    def test_65_terminology_harmonizer_protects_abbrevs_and_split_lines(self) -> None:
        """Verifica se analyze_terminology_consistency nunca escolhe 'Entr.' como canônico nem quebra rótulos empilhados."""
        from src.terminology_harmonizer import _is_fragment_or_abbrev

        self.assertTrue(_is_fragment_or_abbrev("Entr."))
        self.assertTrue(_is_fragment_or_abbrev("de instruções"))
        self.assertTrue(_is_fragment_or_abbrev("a cada it."))
        self.assertFalse(_is_fragment_or_abbrev("Entradas"))
        self.assertFalse(_is_fragment_or_abbrev("Classificador"))

    def test_66_detect_index_pages_ignores_front_matter_toc_index_entry(self) -> None:
        """Verifica se detect_index_pages ignora a entrada 'index 337' do Sumário na pág. 12 e só detecta o Índice final."""
        from src.index_sorter import detect_index_pages

        blocks = [
            # Página 12 (Sumário com linha 'index' em 10.98pt e colunas de apêndice)
            {"id": "p012_b001", "page": 12, "font_size": 10.98, "bbox": [103.7, 53.5, 153.2, 64.5], "source_text": "appendix A", "translated_text": "apêndice A"},
            {"id": "p012_b002", "page": 12, "font_size": 10.98, "bbox": [165.2, 53.5, 295.9, 64.5], "source_text": "Introduction to PyTorch", "translated_text": "Introdução ao PyTorch"},
            {"id": "p012_b003", "page": 12, "font_size": 10.98, "bbox": [104.2, 67.5, 153.2, 78.5], "source_text": "appendix B", "translated_text": "apêndice B"},
            {"id": "p012_b004", "page": 12, "font_size": 10.98, "bbox": [165.2, 67.5, 323.2, 78.5], "source_text": "References", "translated_text": "Referências"},
            {"id": "p012_b005", "page": 12, "font_size": 10.98, "bbox": [165.2, 130.5, 188.6, 141.5], "source_text": "index", "translated_text": "índice"},
            # Páginas intermediárias do livro
            *[
                {"id": f"p{p:03d}_b001", "page": p, "font_size": 10.0, "bbox": [90.0, 80.0, 450.0, 120.0], "source_text": "Body text", "translated_text": "Texto"}
                for p in range(20, 45)
            ],
            # Página 359 (Índice Remissivo real com título 30pt 'index'/'índice' e 2 colunas)
            {"id": "p359_b001", "page": 359, "font_size": 30.0, "bbox": [410.0, 142.7, 474.2, 172.7], "source_text": "index", "translated_text": "índice"},
            {"id": "p359_b002", "page": 359, "font_size": 8.8, "bbox": [66.2, 214.7, 200.0, 226.1], "source_text": "attention 50", "translated_text": "atenção 50"},
            {"id": "p359_b003", "page": 359, "font_size": 8.8, "bbox": [66.2, 228.0, 200.0, 239.0], "source_text": "batches 35", "translated_text": "lotes 35"},
            {"id": "p359_b004", "page": 359, "font_size": 8.8, "bbox": [276.2, 214.7, 420.0, 226.1], "source_text": "layers 99", "translated_text": "camadas 99"},
            {"id": "p359_b005", "page": 359, "font_size": 8.8, "bbox": [276.2, 228.0, 420.0, 239.0], "source_text": "weights 64", "translated_text": "pesos 64"},
        ]
        detected = detect_index_pages(blocks)
        self.assertEqual(detected, [359])
        self.assertNotIn(12, detected)

    def test_67_toc_large_chapter_number_split_and_inline_page_number_merge(self) -> None:
        """Verifica se números de capítulo 27pt no Sumário são separados do título 13pt e números de página inline são unidos com \\u2003."""
        from src.pdf_extractor import _merge_collinear_lines, _segment_block_into_logical_paragraphs

        raw_lines = [
            # Front-matter com páginas romanas inline
            {"bbox": [150.2, 279.6, 175.3, 289.1], "dir": (1.0, 0.0), "spans": [{"text": "preface", "size": 9.5, "font": "NewBaskerville-Italic", "color": 0x262626, "flags": 2, "bbox": [150.2, 279.6, 175.3, 289.1]}]},
            {"bbox": [184.8, 279.6, 191.7, 289.1], "dir": (1.0, 0.0), "spans": [{"text": "xi", "size": 9.5, "font": "NewBaskerville-Italic", "color": 0x262626, "flags": 2, "bbox": [184.8, 279.6, 191.7, 289.1]}]},
            {"bbox": [150.2, 291.1, 213.7, 300.6], "dir": (1.0, 0.0), "spans": [{"text": "acknowledgments", "size": 9.5, "font": "NewBaskerville-Italic", "color": 0x262626, "flags": 2, "bbox": [150.2, 291.1, 213.7, 300.6]}]},
            {"bbox": [223.2, 291.1, 235.5, 300.6], "dir": (1.0, 0.0), "spans": [{"text": "xiii", "size": 9.5, "font": "NewBaskerville-Italic", "color": 0x262626, "flags": 2, "bbox": [223.2, 291.1, 235.5, 300.6]}]},
            # Título de capítulo com número decorativo 27pt + título 13pt + página inline '1'
            {
                "bbox": [114.3, 343.2, 333.0, 370.2],
                "dir": (1.0, 0.0),
                "spans": [
                    {"text": "1 ", "size": 27.0, "font": "NewBaskerville-Italic", "color": 0xB3B3B3, "flags": 2, "bbox": [114.3, 343.2, 127.8, 370.2]},
                    {"text": "Understanding large language models", "size": 13.0, "font": "NewBaskerville-Italic", "color": 0x476B85, "flags": 2, "bbox": [138.2, 345.9, 333.0, 358.9]},
                ],
            },
            {"bbox": [346.0, 345.9, 352.5, 358.9], "dir": (1.0, 0.0), "spans": [{"text": "1", "size": 13.0, "font": "NewBaskerville-Italic", "color": 0x476B85, "flags": 2, "bbox": [346.0, 345.9, 352.5, 358.9]}]},
        ]
        merged = _merge_collinear_lines(raw_lines)
        # O '1' de 27pt deve ter sido separado da linha do título 13pt (para que y1 do título seja 358.9, não 370.2!)
        chap_title_ln = [ln for ln in merged if "Understanding" in "".join(s["text"] for s in ln["spans"])][0]
        self.assertLess(chap_title_ln["bbox"][3], 360.0)
        self.assertIn("\u20031", "".join(s["text"] for s in chap_title_ln["spans"]))

        # E as duas linhas de front-matter com páginas romanas inline ('preface\u2003xi', 'acknowledgments\u2003xiii')
        # jamais podem ser fundidas em um único bloco de 2 linhas!
        groups = _segment_block_into_logical_paragraphs({"lines": merged}, all_page_lines=merged)
        preface_grp = [g for g in groups if any("preface" in ln["text"] for ln in g)][0]
        self.assertEqual(len(preface_grp), 1)
        self.assertIn("\u2003xi", preface_grp[0]["text"])

    def test_68_diagram_box_obstacle_filtering_and_centered_label_expansion(self) -> None:
        """Verifica se extract_page_vector_obstacles ignora linhas diagonais abertas e expande rótulos centralizados em caixas."""
        doc = pymupdf.open()
        page = doc.new_page(width=500, height=400)
        # Caixa de diagrama preenchida [200, 220, 345, 277]
        page.draw_rect(pymupdf.Rect(200, 220, 345, 277), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
        # Linha de chamada diagonal aberta ('fill=None') cruzando de x=160,y=235 até x=223,y=267
        page.draw_line(pymupdf.Point(160, 235), pymupdf.Point(223, 267), color=(0, 0, 0), width=1.0)
        obs = extract_page_vector_obstacles(page)

        # A linha diagonal aberta não deve criar uma parede vertical falsa em x=223
        self.assertFalse(any(abs(o.x0 - 222.0) <= 2.0 and abs(o.x1 - 223.5) <= 2.0 for o in obs))

        blk = {
            "id": "p025_b009",
            "type": "DIAGRAM_LABEL",
            "bbox": [239.0, 263.0, 286.0, 270.0],
            "align": "left",
            "font_size": 7.0,
            "orig_line_count": 1,
            "source_text": "Deep learning",
            "translated_text": "Aprendizado profundo",
        }
        tr = compute_smart_target_rect(blk, [blk["bbox"]], page.rect, vector_obstacles=obs)
        doc.close()
        self.assertGreater(tr.width, 80.0)

    def test_69_classifier_skips_unicode_minus_numeric_matrices_and_keeps_display_titles_prose(self) -> None:
        """Verifica se classify_block retorna SKIP para matrizes numéricas com '−' (\\u2212) e PROSE para títulos >= 16.5pt."""
        from src.classifier import classify_block

        spans_num = [{"text": "−0.1690 1.3010 −0.1606 −1.1481", "size": 7.5, "font": "ArialMT", "flags": 0}]
        self.assertEqual(classify_block(spans_num, "−0.1690 1.3010 −0.1606 −1.1481", in_vector_drawing_region=True), "SKIP")

        spans_title = [{"text": "Coding attention mechanisms", "size": 30.0, "font": "NewBaskerville-Italic", "flags": 2}]
        self.assertEqual(classify_block(spans_title, "Coding attention mechanisms", in_vector_drawing_region=True), "PROSE")

    def test_70_first_line_indented_body_paragraph_never_classified_as_center(self) -> None:
        """Verifica se _detect_alignment e compute_smart_target_rect jamais classificam parágrafos recuados em 12pt como 'center'."""
        from src.pdf_extractor import _detect_alignment

        lines = [
            {"bbox": [114.18, 439.5, 474.38, 449.5], "text": "What sets this book apart is its comprehensive coverage of the entire process of", "size": 10.0},
            {"bbox": [102.18, 452.5, 474.36, 462.5], "text": "building LLMs, from working with datasets to implementing the model architecture,", "size": 10.0},
            {"bbox": [102.18, 465.5, 474.47, 475.5], "text": "pretraining on unlabeled data, and fine-tuning for specific tasks. As of this writing, no", "size": 10.0},
        ]
        align, indent = _detect_alignment(lines, [102.18, 439.5, 474.47, 475.5], in_diagram=False)
        self.assertEqual(align, "justify")
        self.assertAlmostEqual(indent, 12.0, delta=0.5)

        # Safeguard em compute_smart_target_rect para blocos legados com align='center' e width > 280pt
        legacy_blk = {
            "id": "p017_b007",
            "type": "PROSE",
            "bbox": [102.18, 439.5, 474.47, 475.5],
            "align": "center",
            "font_size": 10.0,
            "orig_line_count": 3,
            "first_line_indent": 0.0,
        }
        compute_smart_target_rect(legacy_blk, [legacy_blk["bbox"]], pymupdf.Rect(0, 0, 522, 666))
        self.assertEqual(legacy_blk["align"], "justify")
        self.assertEqual(legacy_blk["first_line_indent"], 12.0)

    def test_71_text_overlaid_on_raster_image_clamps_horizontal_expansion(self) -> None:
        """Verifica se blocos de texto sobrepostos a capturas de tela (_in_raster_image=True) travam a expansão horizontal em x1 + 1.5pt."""
        blk = {
            "id": "p279_b006",
            "type": "DIAGRAM_LABEL",
            "bbox": [235.97, 194.68, 344.5, 204.2],
            "align": "left",
            "font_size": 8.0,
            "orig_line_count": 1,
            "_in_raster_image": True,
            "source_text": "Select GPU instead of TPU or CPU",
            "translated_text": "Selecione GPU em vez de TPU/CPU",
        }
        tr = compute_smart_target_rect(blk, [blk["bbox"]], pymupdf.Rect(0, 0, 522, 666))
        self.assertLessEqual(tr.x1, 344.5 + 1.51)

    def test_72_vector_outlined_plot_labels_auto_detection(self) -> None:
        """Verifica se detect_vector_outlined_equations_on_page detecta rótulos horizontais e verticais (90°) desenhados como curvas vetoriais."""
        from pathlib import Path
        from src.vector_math_detector import detect_vector_outlined_equations_on_page
        from src.pdf_typesetter import typeset_block_on_page
        from src.font_manager import get_font_archive

        pdf_path = Path("Build a Large Language Model (From Scratch) (Sebastian Raschka) (Z-Library).pdf")
        if pdf_path.exists():
            with pymupdf.open(str(pdf_path)) as doc:
                page = doc[220]  # Página 221 (1-based) — Figure 6.17
                blocks = detect_vector_outlined_equations_on_page(page, page_num=221, seq_start=50)
            detected_texts = [b["source_text"] for b in blocks if b.get("type") == "DIAGRAM_LABEL"]
            self.assertTrue(any("Examples seen" in t for t in detected_texts))
            self.assertTrue(any("Training accuracy" in t for t in detected_texts))
            self.assertTrue(any("Validation accuracy" in t for t in detected_texts))
            self.assertTrue(any("Epochs" in t for t in detected_texts))
            self.assertTrue(any("Accuracy" in t for t in detected_texts))
            rot_blocks = [b for b in blocks if "Accuracy" in b.get("source_text", "") and b.get("rotation") == 90]
            self.assertEqual(len(rot_blocks), 1)

        # Valida também a reconstrução vetorial determinística (independente do PDF local) com rótulo vertical 90°
        with pymupdf.open() as synth_doc:
            spage = synth_doc.new_page(width=400, height=300)
            spage.draw_rect(pymupdf.Rect(80, 50, 320, 220), color=(0, 0, 0), width=1.0)
            rot_blk = {
                "id": "p001_eq050",
                "page": 1,
                "type": "DIAGRAM_LABEL",
                "source_text": "Accuracy",
                "translated_text": "Acurácia",
                "bbox": [60.0, 110.0, 70.0, 160.0],
                "redact_bbox": [60.0, 110.0, 70.0, 160.0],
                "font_category": "sans",
                "font_size": 7.0,
                "bold": False,
                "italic": False,
                "color": "#000000",
                "align": "center",
                "orig_line_count": 1,
                "rotation": 90,
                "dir": [0.0, -1.0],
                "skip_redact": True,
                "erase_vector_drawings": True,
            }
            res = typeset_block_on_page(spage, rot_blk, pymupdf.Rect(rot_blk["bbox"]), get_font_archive())
            self.assertEqual(res["tier"], 1)
            extracted_txt = spage.get_text("text")
            self.assertIn("Acurácia", extracted_txt)
            self.assertTrue(len(spage.get_drawings()) >= 1)

    def test_73_runt_tail_nbsp_preserves_trailing_space_before_inline_code_tag(self) -> None:
        """Verifica se apply_micro_typography_nbsp(..., prevent_runt_line=True) preserva o espaço antes de <code class=\"code-inline\">."""
        from src.pdf_typesetter import prepare_block_html

        blk = {
            "id": "p221_b006",
            "type": "PROSE",
            "orig_line_count": 2,
            "align": "justify",
            "protected_tokens": {"c1": "eval_iter=5"},
            "source_text": 'Figure 6.17 graphs the resulting accuracy. Importantly, we previously set <c id="c1">eval_iter=5</c>',
            "translated_text": 'A figura 6.17 mostra a acurácia resultante. Vale notar que definimos antes <c id="c1">eval_iter=5</c>',
        }
        html_out = prepare_block_html(blk)
        self.assertIn('antes <code class="code-inline">eval_iter=5</code>', html_out)

    def test_74_cli_help_and_all_subparser_helps_never_crash_argparse(self) -> None:
        """Verifica se 'traduz-livro --help' executa com código 0 sem erro de formatação '% d' no argparse."""
        import subprocess
        import sys

        res = subprocess.run(
            [sys.executable, "cli.py", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("check-code-comments", res.stdout)

    def test_75_architectural_hardening_span_color_nesting_and_protected_token_restore(self) -> None:
        """Verifica reordenação de <span style=\"color:...\"> interno a <b>/<i> e auto-restauração de tokens curtos (<m id=\"m1\">n</m>)."""
        from src.pdf_typesetter import prepare_block_html
        from src.verifier import check_and_fix_html_tag_balance, check_cross_page_stitch_continuity

        # 1. Reordenação automática de <span style="color:..."> para dentro de <b>/<i> (Regra 2.2 AGENTS.md)
        fixed_html, issues = check_and_fix_html_tag_balance('<span style="color:#0a509c"><b>em 50%</b></span>', auto_fix=True)
        self.assertEqual(fixed_html, '<b><span style="color:#0a509c">em 50%</span></b>')
        self.assertTrue(len(issues) >= 1)

        # 2. Restauração de token matemático curto ('n') omitido na tradução mesmo quando a letra 'n' ocorre nas palavras do texto
        blk = {
            "id": "p010_b001",
            "type": "PROSE",
            "orig_line_count": 1,
            "align": "left",
            "protected_tokens": {"m1": "n"},
            "source_text": 'Where <m id="m1">n</m> is the sequence length.',
            "translated_text": "Onde temos o comprimento da sequência.",
        }
        rendered = prepare_block_html(blk)
        self.assertIn('<span class="math-inline">n</span>', rendered)

        # 3. check_cross_page_stitch_continuity aceita role='sentence_start_on_prev_page' emitido pelo pdf_extractor
        blocks = [
            {
                "id": "p001_b010",
                "translated_text": "Este modelo processa grandes volumes de dados",
                "cross_page_stitch": {"role": "sentence_start_on_prev_page", "continues_to_block_id": "p002_b001"},
            },
            {
                "id": "p002_b001",
                "translated_text": "dados brutos durante o pré-treinamento.",
            },
        ]
        stitch_warns = check_cross_page_stitch_continuity(blocks, auto_fix=True)
        self.assertEqual(len(stitch_warns), 1)
        self.assertEqual(blocks[1]["translated_text"], "brutos durante o pré-treinamento.")

    def test_76_coderabbit_review_fixes_closed_path_walls_centered_peer_split_and_index_runs(self) -> None:
        """Valida as correções apontadas pelo CodeRabbit: paredes de contorno fechado, divisão de espaço entre blocos centralizados e runs de índice."""
        from src.index_sorter import detect_index_pages

        # 1. Dois blocos PROSE centralizados na mesma linha jamais devem receber o mesmo espaço livre completo e se sobrepor
        b1 = {"id": "b1", "type": "PROSE", "bbox": [100.0, 100.0, 180.0, 112.0], "align": "center", "font_size": 10.0, "orig_line_count": 1}
        b2 = {"id": "b2", "type": "PROSE", "bbox": [220.0, 100.0, 300.0, 112.0], "align": "center", "font_size": 10.0, "orig_line_count": 1}
        all_bb = [b1["bbox"], b2["bbox"]]
        r1 = compute_smart_target_rect(b1, all_bb, pymupdf.Rect(0, 0, 500, 400))
        r2 = compute_smart_target_rect(b2, all_bb, pymupdf.Rect(0, 0, 500, 400))
        self.assertLessEqual(r1.x1, r2.x0)

        # 2. Bloco PROSE 1-linha de 10pt respeita parede vetorial à direita (has_vec_right_wall) mesmo com font_size > 9.2
        b_prose = {"id": "bp", "type": "PROSE", "bbox": [100.0, 100.0, 180.0, 112.0], "align": "left", "font_size": 10.0, "orig_line_count": 1}
        wall = [pymupdf.Rect(200.0, 90.0, 201.0, 130.0)]
        r_prose = compute_smart_target_rect(b_prose, [b_prose["bbox"]], pymupdf.Rect(0, 0, 500, 400), vector_obstacles=wall)
        self.assertLessEqual(r_prose.x1, 200.0)

        # 3. detect_index_pages preserva múltiplas sequências contíguas (>= 2 páginas) mesmo se houver lacuna de 3 páginas no índice
        idx_blocks = []
        for pno in (12, 355, 356, 360, 361):
            idx_blocks.append({"page": pno, "bbox": [200.0, 30.0, 260.0, 42.0], "font_size": 18.0, "source_text": "Index", "translated_text": "Índice"})
            for k in range(6):
                idx_blocks.append({"page": pno, "bbox": [70.0, 60.0 + k * 12, 180.0, 70.0 + k * 12], "font_size": 8.0, "source_text": f"term {k}, {k}"})
                idx_blocks.append({"page": pno, "bbox": [260.0, 60.0 + k * 12, 370.0, 70.0 + k * 12], "font_size": 8.0, "source_text": f"other {k}, {k}"})
        detected_idx = detect_index_pages(idx_blocks)
        self.assertEqual(detected_idx, [355, 356, 360, 361])

    def test_77_bullet_start_re_pua_square_and_inline_mono_line_metrics(self) -> None:
        """Verifica se BULLET_START_RE reconhece '\\uf0a1'/'■' sem espaço e _line_metrics mantém o tamanho 10pt em linhas com Courier 8.8pt."""
        from src.pdf_extractor import BULLET_START_RE, _line_metrics, _merge_collinear_lines

        self.assertIsNotNone(BULLET_START_RE.match("■“Layer Normalization” (2016)"))
        self.assertIsNotNone(BULLET_START_RE.match("\uf0a1First hidden layer—2 inputs"))

        # Linha com 'forward' em Courier 8.8pt e ' method.' em NewBaskerville 10.0pt deve manter size=10.0pt
        mixed_line = {
            "bbox": [102.18, 66.57, 178.52, 76.53],
            "spans": [
                {"text": "forward", "size": 8.8, "font": "Courier", "flags": 0, "color": 0, "bbox": [102.18, 66.57, 142.0, 76.53]},
                {"text": " method.", "size": 10.0, "font": "NewBaskerville-Roman", "flags": 4, "color": 0, "bbox": [142.0, 66.57, 178.52, 76.53]},
            ],
        }
        m = _line_metrics(mixed_line)
        self.assertAlmostEqual(m["size"], 10.0, places=1)
        self.assertEqual(m["category"], "serif")

        # Anotação lateral em fonte sans (8.5pt, 'calculated') jamais deve fundir colinearmente com linha de código mono ('else:')
        raw_lns = [
            {"bbox": [67.8, 392.68, 103.3, 403.22], "dir": (1.0, 0.0), "spans": [{"text": "calculated", "size": 8.5, "font": "ArialMT", "flags": 0, "color": 0, "bbox": [67.8, 392.68, 103.3, 403.22]}]},
            {"bbox": [107.0, 392.68, 134.5, 403.22], "dir": (1.0, 0.0), "spans": [{"text": "else:", "size": 8.5, "font": "Courier", "flags": 0, "color": 0, "bbox": [107.0, 392.68, 134.5, 403.22]}]},
        ]
        merged_lns = _merge_collinear_lines(raw_lns)
        self.assertEqual(len(merged_lns), 2)

    def test_78_layout_doctor_diagnoses_and_heals_structural_anomalies(self) -> None:
        """Verifica se diagnose_and_heal_project_layout (traduz-livro doctor --apply) autocorrige prosa centralizada, bullets fundidos, números do Sumário e caudas duplicadas."""
        import shutil
        from src.config import WORK_DIR
        from src.layout_doctor import diagnose_and_heal_project_layout

        tmp_book = "_test_doctor_tmp"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        bdir.mkdir(parents=True, exist_ok=True)
        (pdir / "manifest.json").write_text(
            json.dumps({"book_id": tmp_book, "source_pdf": "nonexistent.pdf", "total_pages": 30}, ensure_ascii=False),
            encoding="utf-8",
        )
        bfile = bdir / "batch_001.json"
        bfile.write_text(
            json.dumps(
                {
                    "batch_id": 1,
                    "blocks": [
                        # 1. Cabeçalho de Sumário na página 2 + entrada de Sumário que perdeu o número de página '18'
                        {
                            "id": "p002_b001",
                            "page": 2,
                            "type": "PROSE",
                            "bbox": [300.0, 90.0, 450.0, 120.0],
                            "font_size": 24.0,
                            "orig_line_count": 1,
                            "source_text": "contents",
                            "translated_text": "sumário",
                        },
                        {
                            "id": "p002_b002",
                            "page": 2,
                            "type": "PROSE",
                            "bbox": [114.0, 150.0, 320.0, 160.0],
                            "font_size": 10.0,
                            "orig_line_count": 1,
                            "source_text": "2.1 Understanding word embeddings\u200318",
                            "translated_text": "2.1 Entendendo embeddings de palavras",
                        },
                        # 2. Parágrafo de corpo largo classificado erroneamente como 'center' na página 5
                        {
                            "id": "p005_b001",
                            "page": 5,
                            "type": "PROSE",
                            "bbox": [102.0, 400.0, 474.0, 440.0],
                            "font_size": 10.0,
                            "orig_line_count": 3,
                            "align": "center",
                            "first_line_indent": 0.0,
                            "source_text": "What sets this book apart is its comprehensive coverage of the entire process.",
                            "translated_text": "O diferencial deste livro é a cobertura completa de todo o processo.",
                        },
                        # 3. Marcador ■ fundido no meio do bloco na página 8
                        {
                            "id": "p008_b001",
                            "page": 8,
                            "type": "PROSE",
                            "bbox": [108.0, 200.0, 450.0, 230.0],
                            "font_size": 10.0,
                            "orig_line_count": 2,
                            "align": "justify",
                            "source_text": "■ First layer ■ Second layer",
                            "translated_text": '<span style="color:#cca659">■</span> Primeira camada <span style="color:#cca659">■</span> Segunda camada',
                        },
                        # 4. Parágrafo dividido com cauda duplicada ('método forward.') na página 12
                        {
                            "id": "p012_b001",
                            "page": 12,
                            "type": "PROSE",
                            "bbox": [102.0, 53.0, 474.0, 63.0],
                            "font_size": 10.0,
                            "orig_line_count": 1,
                            "source_text": "calling each layer individually in the NeuralNetwork",
                            "translated_text": "chamar cada camada individualmente no método forward.",
                        },
                        {
                            "id": "p012_b002",
                            "page": 12,
                            "type": "PROSE",
                            "bbox": [102.0, 66.0, 180.0, 76.0],
                            "font_size": 10.0,
                            "orig_line_count": 1,
                            "source_text": "forward method.",
                            "translated_text": "método forward.",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            rep = diagnose_and_heal_project_layout(tmp_book, auto_fix=True)
            self.assertEqual(rep["status"], "HEALED")
            self.assertEqual(len(rep["toc_page_number_fixes"]), 1)
            self.assertEqual(len(rep["centered_prose_fixes"]), 1)
            self.assertEqual(len(rep["mid_block_bullet_fixes"]), 1)
            self.assertEqual(len(rep["duplicate_split_tail_fixes"]), 1)

            healed_blocks = {b["id"]: b for b in json.loads(bfile.read_text(encoding="utf-8"))["blocks"]}
            self.assertTrue(healed_blocks["p002_b002"]["translated_text"].endswith("\u200318"))
            self.assertEqual(healed_blocks["p005_b001"]["align"], "justify")
            self.assertIn("<br><span", healed_blocks["p008_b001"]["translated_text"])
            self.assertEqual(healed_blocks["p012_b002"]["translated_text"], "[REDACT_ONLY]")
        finally:
            shutil.rmtree(pdir, ignore_errors=True)

    def test_79_six_phase_multi_agent_editorial_workflow_roles(self) -> None:
        """Verifica se workflows/editorial_workflow.py define os 6 agentes especializados (incluindo Vector Chart Inspector e Structure & Layout Doctor)."""
        from src.config import BASE_DIR

        wf_src = (BASE_DIR / "workflows" / "editorial_workflow.py").read_text(encoding="utf-8")
        self.assertIn("Vector Chart & Hybrid Inspector", wf_src)
        self.assertIn("Structure & Layout Doctor", wf_src)
        self.assertIn("Stratified Visual QA Reviewer", wf_src)
        self.assertIn("doctor", wf_src)
        self.assertIn("--stratified", wf_src)

    def test_80_glued_words_and_tag_spacing_auto_fix(self) -> None:
        """Verifica se fix_glued_words_and_tag_spacing separa tags <c>/<m> coladas ('antes<c id=\"c1\">') e palavras coladas ('MuskallaEngenheiro')."""
        from src.editorial_polisher import fix_glued_words_and_tag_spacing

        fixed1, notes1 = fix_glued_words_and_tag_spacing('Vale notar que definimos antes<c id="c1">eval_iter=5</c>para o treino.')
        self.assertEqual(fixed1, 'Vale notar que definimos antes <c id="c1">eval_iter=5</c> para o treino.')
        self.assertTrue(len(notes1) >= 2)

        fixed2, notes2 = fix_glued_words_and_tag_spacing("—Benjamin MuskallaEngenheiro Sênior, GitHub e PyTorch")
        self.assertEqual(fixed2, "—Benjamin Muskalla, Engenheiro Sênior, GitHub e PyTorch")
        self.assertTrue(len(notes2) >= 1)

    def test_81_preflight_merges_mid_sentence_split_paragraphs(self) -> None:
        """Verifica se diagnose_and_heal_project_layout(..., preflight=True, auto_fix=True) funde parágrafos divididos por código inline antes da tradução."""
        import shutil
        from src.config import WORK_DIR
        from src.layout_doctor import diagnose_and_heal_project_layout

        tmp_book = "_test_preflight_tmp"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        bdir.mkdir(parents=True, exist_ok=True)
        (pdir / "manifest.json").write_text(
            json.dumps({"book_id": tmp_book, "source_pdf": "nonexistent.pdf", "total_pages": 30}, ensure_ascii=False),
            encoding="utf-8",
        )
        bfile = bdir / "batch_001.json"
        bfile.write_text(
            json.dumps(
                {
                    "batch_id": 1,
                    "blocks": [
                        {
                            "id": "p010_b001",
                            "page": 10,
                            "type": "PROSE",
                            "bbox": [102.0, 294.0, 465.0, 343.0],
                            "font_size": 10.0,
                            "orig_line_count": 4,
                            "source_char_count": 65,
                            "target_char_budget": 70,
                            "protected_tokens": {"c1": "replace_linear_"},
                            "source_text": 'To apply LoRA, we introduce a <c id="c1">replace_linear_</c>',
                            "translated_text": None,
                        },
                        {
                            "id": "p010_b002",
                            "page": 10,
                            "type": "PROSE",
                            "bbox": [102.0, 346.0, 465.0, 369.0],
                            "font_size": 10.0,
                            "orig_line_count": 2,
                            "source_char_count": 40,
                            "target_char_budget": 44,
                            "protected_tokens": {"c1": "with_lora"},
                            "source_text": '<c id="c1">with_lora</c> function in our model.',
                            "translated_text": None,
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            rep = diagnose_and_heal_project_layout(tmp_book, auto_fix=True, preflight=True)
            self.assertEqual(len(rep["preflight_merged_splits"]), 1)
            blocks = json.loads(bfile.read_text(encoding="utf-8"))["blocks"]
            self.assertIn('<c id="c2">with_lora</c>', blocks[0]["source_text"])
            self.assertEqual(blocks[0]["orig_line_count"], 6)
            self.assertEqual(blocks[1]["translated_text"], "[REDACT_ONLY]")
        finally:
            shutil.rmtree(pdir, ignore_errors=True)

    def test_82_english_word_leak_guard_and_internal_pdf_links_validator(self) -> None:
        """Verifica se check_english_word_leaks_in_pt_br auto-corrige 'figure 6.17' e detecta stopwords em inglês, e verify_internal_pdf_links valida links."""
        from src.verifier import check_english_word_leaks_in_pt_br, verify_internal_pdf_links

        fixed, issues = check_english_word_leaks_in_pt_br(
            "As shown in figure 6.17 and table 2.1.",
            "Como vemos na figure 6.17 e na table 2.1.",
            auto_fix=True,
        )
        self.assertIn("figura\u00a06.17", fixed)
        self.assertIn("tabela\u00a02.1", fixed)
        self.assertTrue(len(issues) >= 1)

        _, leak_issues = check_english_word_leaks_in_pt_br(
            "The model processes the input between the layers.",
            "O modelo processa the input between the camadas.",
            auto_fix=False,
        )
        self.assertTrue(any("vazamento de palavras funcionais em inglês" in msg for msg in leak_issues))

        with pymupdf.open() as doc:
            doc.new_page(width=400, height=400)
            doc.new_page(width=400, height=400)
            doc[0].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(50, 50, 150, 70), "page": 1})
            doc.set_toc([[1, "Capítulo 1", 1], [1, "Capítulo 2", 2]])
            tmp_pdf = Path("/tmp/_test_links_valid.pdf")
            doc.save(str(tmp_pdf))
        try:
            lnk_rep = verify_internal_pdf_links(tmp_pdf)
            self.assertEqual(lnk_rep["total_internal_links"], 1)
            self.assertEqual(len(lnk_rep["broken_internal_links"]), 0)
            self.assertEqual(lnk_rep["total_toc_bookmarks"], 2)
            self.assertEqual(len(lnk_rep["broken_toc_bookmarks"]), 0)
        finally:
            tmp_pdf.unlink(missing_ok=True)

    def test_83_check_batch_real_typeset_simulator_detects_over_compression(self) -> None:
        """Verifica se verify_single_batch executa o simulador tipográfico PyMuPDF em memória e reporta over_compressed_blocks + recommended_max_chars."""
        from src.config import WORK_DIR
        from src.verifier import verify_single_batch

        tmp_book = "_test_check_batch_sim_83"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        bdir.mkdir(parents=True, exist_ok=True)
        bfile = bdir / "batch_001.json"
        bfile.write_text(
            json.dumps(
                {
                    "batch_id": 1,
                    "blocks": [
                        {
                            "id": "p001_b001",
                            "page": 1,
                            "type": "DIAGRAM_LABEL",
                            "bbox": [100.0, 100.0, 145.0, 112.0],
                            "font_size": 9.0,
                            "font_category": "sans",
                            "align": "center",
                            "orig_line_count": 1,
                            "source_char_count": 6,
                            "target_char_budget": 10,
                            "protected_tokens": {},
                            "source_text": "Output",
                            "translated_text": "Saída extremamente longa e verbosa que não cabe na caixa estreita",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            rep = verify_single_batch(tmp_book, "batch_001.json", auto_fix=False)
            self.assertEqual(rep["status"], "PASSED")
            self.assertIn("typeset_stats", rep)
            self.assertEqual(rep["typeset_stats"]["total_blocks"], 1)
            self.assertGreaterEqual(rep["over_compressed_count"], 1)
            oc = rep["over_compressed_blocks"][0]
            self.assertEqual(oc["id"], "p001_b001")
            self.assertIn("recommended_max_chars", oc)
            self.assertLess(oc["scale"], 0.85)
        finally:
            shutil.rmtree(pdir, ignore_errors=True)

    def test_84_visual_diff_auditor_detects_untouched_figure_and_passes_translated(self) -> None:
        """Verifica se run_full_book_visual_diff_audit detecta página com figura vetorial intocada e não sinaliza página com figura traduzida."""
        from src.config import WORK_DIR
        from src.visual_diff_auditor import run_full_book_visual_diff_audit

        tmp_book = "_test_visual_diff_84"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        bdir.mkdir(parents=True, exist_ok=True)
        orig_pdf = pdir / "orig.pdf"
        trans_pdf = pdir / "trans.pdf"

        def _make_pdf(path: Path, translate_p2: bool) -> None:
            with pymupdf.open() as doc:
                # Página 1: figura vetorial (gráfico com eixos, ticks e curva) acima de "Figure 1.1" — idêntica nos dois PDFs
                doc.new_page(width=500, height=700)
                doc[0].draw_rect(pymupdf.Rect(80, 120, 420, 320), color=(0, 0, 0), width=1.5)
                for tick_x in range(110, 400, 35):
                    doc[0].draw_line(pymupdf.Point(tick_x, 315), pymupdf.Point(tick_x, 325), color=(0, 0, 0), width=1.0)
                for grid_y in (160, 200, 240, 280):
                    doc[0].draw_line(pymupdf.Point(85, grid_y), pymupdf.Point(415, grid_y), color=(0.5, 0.5, 0.5), width=0.8)
                doc[0].draw_line(pymupdf.Point(100, 220), pymupdf.Point(400, 220), color=(0.1, 0.2, 0.7), width=2.0)
                doc[0].insert_text(pymupdf.Point(150, 200), "Training Loss", fontsize=12)
                doc[0].insert_text(pymupdf.Point(80, 350), "Figure 1.1 Untouched vector chart", fontsize=10)

                # Página 2: figura vetorial acima de "Figure 1.2" — modificada no traduzido
                doc.new_page(width=500, height=700)
                doc[1].draw_rect(pymupdf.Rect(80, 120, 420, 320), color=(0, 0, 0), width=1.5)
                for tick_x in range(110, 400, 35):
                    doc[1].draw_line(pymupdf.Point(tick_x, 315), pymupdf.Point(tick_x, 325), color=(0, 0, 0), width=1.0)
                for grid_y in (160, 200, 240, 280):
                    doc[1].draw_line(pymupdf.Point(85, grid_y), pymupdf.Point(415, grid_y), color=(0.5, 0.5, 0.5), width=0.8)
                if translate_p2:
                    doc[1].draw_rect(pymupdf.Rect(110, 160, 390, 260), color=(0, 0, 0), fill=(0.92, 0.96, 1.0))
                    doc[1].insert_text(pymupdf.Point(140, 210), "Perda de Treinamento (PT-BR)", fontsize=13)
                    doc[1].insert_text(pymupdf.Point(80, 350), "Figura 1.2 Gráfico traduzido", fontsize=10)
                else:
                    doc[1].insert_text(pymupdf.Point(140, 210), "Training Loss (EN)", fontsize=13)
                    doc[1].insert_text(pymupdf.Point(80, 350), "Figure 1.2 Original chart", fontsize=10)
                doc.save(str(path))

        try:
            _make_pdf(orig_pdf, translate_p2=False)
            _make_pdf(trans_pdf, translate_p2=True)
            (pdir / "manifest.json").write_text(
                json.dumps({"book_id": tmp_book, "source_pdf": str(orig_pdf)}, ensure_ascii=False),
                encoding="utf-8",
            )
            (bdir / "batch_001.json").write_text(
                json.dumps({"batch_id": 1, "blocks": []}, ensure_ascii=False),
                encoding="utf-8",
            )

            rep = run_full_book_visual_diff_audit(tmp_book, translated_pdf_path=trans_pdf, dpi=72)
            self.assertEqual(rep["pages_scanned"], 2)
            flagged_pages = [item["page"] for item in rep["untouched_figure_pages"]]
            self.assertIn(1, flagged_pages)
            self.assertNotIn(2, flagged_pages)
        finally:
            shutil.rmtree(pdir, ignore_errors=True)

    def test_85_cross_batch_context_and_domain_glossary_extraction(self) -> None:
        """Verifica se _extract_candidate_terms extrai siglas/itálicos de domínio e se extract_pdf_project gera batch_context (prev_batch_tail, next_batch_head, domain_terms_in_batch)."""
        from src.config import WORK_DIR
        from src.pdf_extractor import _extract_candidate_terms, extract_pdf_project

        sample_blocks = [
            {
                "type": "PROSE",
                "source_text": "A Large Language Model (LLM) relies on <i>backpropagation</i> and <i>backpropagation</i> during training.",
            },
            {
                "type": "PROSE",
                "source_text": "In finance, <b>discounted cash flow</b> and <b>discounted cash flow</b> measure valuation.",
            },
        ]
        terms = _extract_candidate_terms(sample_blocks, top_n=20)
        term_names = [t["term_en"] for t in terms]
        self.assertIn("Large Language Model (LLM)", term_names)
        self.assertIn("backpropagation", term_names)
        self.assertIn("discounted cash flow", term_names)

        # Cria um PDF de 6 páginas com texto suficiente para gerar >= 2 lotes e valida batch_context
        tmp_book = "_test_batch_ctx_85"
        tmp_pdf = Path("/tmp/_test_batch_ctx_85.pdf")
        pdir = WORK_DIR / tmp_book
        try:
            with pymupdf.open() as doc:
                for p in range(1, 7):
                    doc.new_page(width=595, height=842)
                    y = 70
                    for para in range(6):
                        txt = (
                            f"Page {p} paragraph {para}: Large Language Model (LLM) systems use gradient descent "
                            f"and attention mechanisms to learn contextual token embeddings across long sequences."
                        )
                        doc[p - 1].insert_textbox(pymupdf.Rect(60, y, 535, y + 80), txt, fontsize=10)
                        y += 105
                doc.save(str(tmp_pdf))

            manifest = extract_pdf_project(tmp_pdf, book_id=tmp_book)
            self.assertGreaterEqual(manifest["total_batches"], 1)
            b1 = json.loads((pdir / "batches" / "batch_001.json").read_text(encoding="utf-8"))
            self.assertIn("batch_context", b1)
            self.assertIn("prev_batch_tail", b1["batch_context"])
            self.assertIn("next_batch_head", b1["batch_context"])
            self.assertIn("domain_terms_in_batch", b1["batch_context"])
            self.assertEqual(b1["batch_context"]["prev_batch_tail"], [])
            self.assertTrue(any("LLM" in t or "gradient descent" in t for t in b1["batch_context"]["domain_terms_in_batch"]))
        finally:
            tmp_pdf.unlink(missing_ok=True)
            shutil.rmtree(pdir, ignore_errors=True)

    def test_86_toc_dot_leader_right_aligned_page_numbers(self) -> None:
        """Verifica se _try_typeset_toc_dot_leader_block renderiza números de página do Sumário alinhados à margem direita com pontilhados em grade."""
        from src.font_manager import get_font_archive
        from src.pdf_typesetter import typeset_block_on_page

        archive = get_font_archive()
        with pymupdf.open() as doc:
            page = doc.new_page(width=540, height=780)
            b1 = {
                "id": "p006_b001",
                "page": 6,
                "type": "PROSE",
                "bbox": [131.0, 240.0, 468.0, 250.0],
                "font_category": "serif",
                "font_size": 10.0,
                "bold": False,
                "italic": False,
                "color": "#000000",
                "align": "left",
                "line_height": 1.2,
                "orig_line_count": 1,
                "protected_tokens": {},
                "source_text": "GPT series . . . . . . . .\u20038",
                "translated_text": "Série GPT . . . . . . . .\u20038",
            }
            b2 = {
                "id": "p006_b002",
                "page": 6,
                "type": "PROSE",
                "bbox": [131.0, 254.0, 468.0, 264.0],
                "font_category": "serif",
                "font_size": 10.0,
                "bold": False,
                "italic": False,
                "color": "#000000",
                "align": "left",
                "line_height": 1.2,
                "orig_line_count": 1,
                "protected_tokens": {},
                "source_text": "Deep learning models .\u200314",
                "translated_text": "Modelos de aprendizado profundo .\u200314",
            }
            typeset_block_on_page(page, b1, pymupdf.Rect(131.0, 239.5, 480.0, 253.0), archive)
            typeset_block_on_page(page, b2, pymupdf.Rect(131.0, 253.5, 480.0, 267.0), archive)

            words = page.get_text("words")
            num_8 = [w for w in words if w[4] == "8"]
            num_14 = [w for w in words if w[4] == "14"]
            self.assertTrue(num_8 and num_14)
            # Ambos os números de página devem estar cravados perto da margem direita (468.0), nunca no meio da linha
            self.assertGreater(num_8[0][2], 455.0)
            self.assertGreater(num_14[0][2], 455.0)
            self.assertLess(abs(num_8[0][2] - num_14[0][2]), 3.0)

    def test_87_incremental_build_preserves_original_page_labels(self) -> None:
        """Verifica se ensure_pdf_page_labels restaura source_page_labels fielmente sem deslocamento após insert_pdf/delete_page."""
        from src.pdf_builder import ensure_pdf_page_labels

        expected_labels = [
            {"startpage": 0, "prefix": "Cover", "firstpagenum": 1},
            {"startpage": 1, "prefix": "", "firstpagenum": 1, "style": "r"},
            {"startpage": 4, "prefix": "", "firstpagenum": 1, "style": "D"},
        ]
        with pymupdf.open() as src_doc, pymupdf.open() as out_doc:
            for _ in range(6):
                src_doc.new_page(width=400, height=500)
                out_doc.new_page(width=400, height=500)
            src_doc.set_page_labels(expected_labels)
            # Simula substituição incremental da pág. 1 que deslocaria labels no PyMuPDF
            out_doc.insert_pdf(src_doc, from_page=0, to_page=0, start_at=0)
            out_doc.delete_page(1)
            ensure_pdf_page_labels(out_doc, source_page_labels=src_doc.get_page_labels())
            self.assertEqual(out_doc.get_page_labels(), expected_labels)

    def test_88_classifier_protects_control_char_math_and_doctor_flags_untranslated_cover(self) -> None:
        """Verifica se classify_block protege equações com glifos de controle e se layout_doctor sinaliza capa não traduzida."""
        from src.classifier import classify_block
        from src.config import WORK_DIR
        from src.layout_doctor import diagnose_and_heal_project_layout

        spans = [{"font": "CMSY10", "size": 10.0, "flags": 0, "text": "\x14S_{t+1} + D_{t+1}"}]
        self.assertEqual(classify_block(spans, "\x14S_{t+1} + D_{t+1}"), "MATH_BLOCK")
        alg_spans = [{"font": "CMMI10", "size": 10.0, "flags": 0, "text": "1 + r_{f,t}"}]
        self.assertEqual(classify_block(alg_spans, "1 + r_{f,t}"), "MATH_BLOCK")

        tmp_book = "_test_doctor_cover_88"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        idir = pdir / "images"
        bdir.mkdir(parents=True, exist_ok=True)
        idir.mkdir(parents=True, exist_ok=True)
        try:
            (pdir / "manifest.json").write_text(
                json.dumps({"book_id": tmp_book, "source_pdf": "/tmp/_nonexistent.pdf"}),
                encoding="utf-8",
            )
            (bdir / "batch_001.json").write_text(json.dumps({"batch_id": 1, "blocks": []}), encoding="utf-8")
            (idir / "images_manifest.json").write_text(
                json.dumps({
                    "book_id": tmp_book,
                    "images": [
                        {
                            "xref": 99,
                            "pages": [1],
                            "is_cover_candidate": True,
                            "has_translatable_text": True,
                            "translated_file": "translated_xref_99.png",
                            "regions": [{"region_id": "r01", "source_text": "Title", "translated_text": None}],
                        }
                    ],
                }),
                encoding="utf-8",
            )
            rep = diagnose_and_heal_project_layout(tmp_book, auto_fix=False)
            self.assertTrue(rep["untranslated_cover"])
            self.assertGreaterEqual(rep["untranslated_image_regions_count"], 1)
            self.assertEqual(rep["status"], "NEEDS_ATTENTION")
        finally:
            shutil.rmtree(pdir, ignore_errors=True)

    def test_89_fraction_bar_not_tagged_as_strikethrough_and_pua_math_protected(self) -> None:
        """Verifica se annotate_inline_vector_underlines_and_strikethroughs ignora barras de fração de equações (X.Y) e se classify_block protege PUA F8E0-F8FF."""
        from src.classifier import classify_block
        from src.vector_math_detector import annotate_inline_vector_underlines_and_strikethroughs

        with pymupdf.open() as doc:
            page = doc.new_page(width=540, height=780)
            page.insert_text(pymupdf.Point(210, 154), "achieved model FLOPs per second", fontsize=10)
            page.draw_line(pymupdf.Point(188, 159), pymupdf.Point(385, 159), color=(0, 0, 0), width=0.6)
            page.insert_text(pymupdf.Point(188, 169), "theoretical peak hardware FLOPs per second", fontsize=10)
            page.insert_text(pymupdf.Point(450, 162), "(2.27)", fontsize=10)

            page_blocks = [
                {
                    "id": "p074_b004",
                    "page": 74,
                    "type": "PROSE",
                    "orig_line_count": 1,
                    "bbox": [210.0, 145.0, 363.0, 156.5],
                    "source_text": "achieved model FLOPs per second",
                },
                {
                    "id": "p074_b005",
                    "page": 74,
                    "type": "PROSE",
                    "orig_line_count": 1,
                    "bbox": [188.0, 154.0, 389.0, 171.0],
                    "source_text": "theoretical peak hardware FLOPs per second",
                },
            ]
            tagged = annotate_inline_vector_underlines_and_strikethroughs(page, page_blocks)
            self.assertEqual(tagged, 0)
            self.assertNotIn("<s>", page_blocks[1]["source_text"])
            self.assertNotIn("<u>", page_blocks[0]["source_text"])

        pua_spans = [{"font": "CMEX10", "size": 10.0, "flags": 0, "text": "\uf8f1Number of supported claims"}]
        self.assertEqual(classify_block(pua_spans, "\uf8f1Number of supported claims"), "MATH_BLOCK")

    def test_90_find_tables_column_isolation_and_typesetter_clamp(self) -> None:
        """Verifica se extract_page_table_regions isola colunas de tabela, _merge_collinear_lines respeita fronteiras de coluna e compute_smart_target_rect trava target_x1."""
        from src.extractor_geometry import _merge_collinear_lines, extract_page_table_regions
        from src.pdf_typesetter import compute_smart_target_rect

        with pymupdf.open() as doc:
            page = doc.new_page(width=540, height=780)
            # Desenha grade explícita de tabela 3 colunas x 3 linhas
            xs = [60.0, 200.0, 340.0, 480.0]
            ys = [100.0, 125.0, 155.0, 185.0]
            for y in ys:
                page.draw_line(pymupdf.Point(xs[0], y), pymupdf.Point(xs[-1], y), color=(0, 0, 0), width=0.8)
            for x in xs:
                page.draw_line(pymupdf.Point(x, ys[0]), pymupdf.Point(x, ys[-1]), color=(0, 0, 0), width=0.8)
            page.insert_text(pymupdf.Point(66, 117), "Model", fontsize=9)
            page.insert_text(pymupdf.Point(206, 117), "Strengths", fontsize=9)
            page.insert_text(pymupdf.Point(346, 117), "Limits", fontsize=9)
            page.insert_text(pymupdf.Point(66, 145), "FinBERT", fontsize=9)
            page.insert_text(pymupdf.Point(206, 145), "Fast encoder", fontsize=9)
            page.insert_text(pymupdf.Point(346, 145), "Short context", fontsize=9)
            page.insert_text(pymupdf.Point(66, 175), "FinGPT", fontsize=9)
            page.insert_text(pymupdf.Point(206, 175), "Open pipelines", fontsize=9)
            page.insert_text(pymupdf.Point(346, 175), "Needs tuning", fontsize=9)
            pdf_bytes = doc.tobytes()

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc2:
            page = doc2[0]
            tregs = extract_page_table_regions(page)
            self.assertEqual(len(tregs), 1)
            self.assertEqual(tregs[0]["col_count"], 3)

            # Duas palavras justificadas na mesma coluna 1 (gap 18pt) DEVEM fundir; coluna 2 (x=346) NÃO pode fundir com coluna 1
            raw_lines = [
                {"bbox": [206.0, 136.0, 240.0, 146.0], "spans": [{"text": "Fast", "font": "Times-Roman", "size": 9.0, "flags": 0, "color": 0}]},
                {"bbox": [258.0, 136.0, 310.0, 146.0], "spans": [{"text": "encoder", "font": "Times-Roman", "size": 9.0, "flags": 0, "color": 0}]},
                {"bbox": [346.0, 136.0, 410.0, 146.0], "spans": [{"text": "Short context", "font": "Times-Roman", "size": 9.0, "flags": 0, "color": 0}]},
            ]
            merged = _merge_collinear_lines(raw_lines, table_regions=tregs)
            self.assertEqual(len(merged), 2)
            self.assertIn("Fast", "".join(s["text"] for s in merged[0]["spans"]))
            self.assertIn("encoder", "".join(s["text"] for s in merged[0]["spans"]))

            # compute_smart_target_rect deve travar target_x1 dentro de table_col_bounds[1] - 2.5
            blk = {
                "id": "p001_b001",
                "type": "PROSE",
                "bbox": [206.0, 136.0, 310.0, 146.0],
                "font_size": 9.0,
                "align": "left",
                "orig_line_count": 1,
                "table_col_bounds": [200.0, 340.0],
            }
            tr = compute_smart_target_rect(blk, [blk["bbox"]], page.rect)
            self.assertLessEqual(tr.x1, 338.0)

    def test_91_layout_vision_smart_trigger_and_formula_zone_protection(self) -> None:
        """Verifica se page_needs_vision_layout ignora texto puro, ativa em páginas com equação (2.27) e se is_rect_in_vision_formula protege zonas isolate_formula."""
        from src.layout_vision import is_rect_in_vision_formula, page_needs_vision_layout

        with pymupdf.open() as doc:
            p_plain = doc.new_page(width=540, height=780)
            p_plain.insert_text(pymupdf.Point(72, 120), "This is a simple plain text page without equations or tables.", fontsize=10)
            self.assertFalse(page_needs_vision_layout(p_plain))

            p_eq = doc.new_page(width=540, height=780)
            p_eq.insert_text(pymupdf.Point(180, 200), "MFU = achieved / peak", fontsize=10)
            p_eq.insert_text(pymupdf.Point(450, 200), "(2.27)", fontsize=10)
            self.assertTrue(page_needs_vision_layout(p_eq))

        zones = [{"label": "isolate_formula", "score": 0.88, "bbox": [150.0, 140.0, 410.0, 175.0]}]
        self.assertTrue(is_rect_in_vision_formula(pymupdf.Rect(188.0, 146.0, 385.0, 170.0), zones))
        self.assertFalse(is_rect_in_vision_formula(pymupdf.Rect(72.0, 300.0, 468.0, 340.0), zones))

    def test_92_image_pipeline_interior_liberation_and_phrase_merging(self) -> None:
        """Verifica se compute_structural_border_mask libera o interior de caixas pastel conectadas por setas (mesmo com halos JPEG) e preserva spans cromáticos."""
        import numpy as np
        from src.image_pipeline import _crosses_structural_barrier, _finalize_segment, compute_structural_border_mask

        # Desenha caixa lavanda conectada por seta a outra caixa + 2px de halo claro interno (simulando artefato JPEG)
        img = np.full((300, 600, 3), 255, dtype=np.uint8)
        img[140:220, 180:420] = [222, 225, 242]  # fundo lavanda #dee1f2
        img[140:142, 180:420] = [30, 30, 30]     # borda superior
        img[218:220, 180:420] = [30, 30, 30]     # borda inferior
        img[140:220, 180:182] = [30, 30, 30]     # borda esquerda
        img[140:220, 418:420] = [30, 30, 30]     # borda direita
        img[40:140, 299:302] = [30, 30, 30]      # seta conectando ao topo (componente único)
        img[175:177, 260:262] = [245, 248, 250]  # micro-halo JPEG dentro da caixa

        sm, _ = compute_structural_border_mask(img)
        # Borda externa precisa estar protegida, mas o miolo (x=210..390, y=160..200) precisa estar LIVRE!
        self.assertTrue(bool(sm[140, 250]))
        self.assertLess(float(sm[160:200, 210:390].mean()), 0.02)
        # Parede direcional vertical não pode acusar falso positivo por causa da borda horizontal no fundo da caixa
        self.assertFalse(_crosses_structural_barrier(sm, 265, 195, 275, 219, direction="vertical"))

        # _finalize_segment deve fundir frase com palavra roxa destacada usando <span style="color:#HEX">
        seg = _finalize_segment([
            {"text": "Split", "x1": 10, "y1": 10, "x2": 40, "y2": 24, "fg_color": "#444444", "bg_color": "#ffffff"},
            {"text": "into", "x1": 45, "y1": 10, "x2": 72, "y2": 24, "fg_color": "#484848", "bg_color": "#ffffff"},
            {"text": "tokens", "x1": 78, "y1": 10, "x2": 122, "y2": 24, "fg_color": "#9703cb", "bg_color": "#ffffff"},
        ])
        self.assertIn("Split into", seg["text"])
        self.assertIn('<span style="color:#9703cb">tokens</span>', seg["text"])

    def test_93_image_editor_midpoint_smart_anchor_contrast_and_span_wrap(self) -> None:
        """Verifica divisão por midpoint entre rótulos vizinhos, ancoragem inteligente perto de obstáculos ①/[1,394], contraste e quebra segura de <span>."""
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from src.font_manager import get_pillow_font_path
        from src.image_editor import (
            _compute_barrier_safe_bounds,
            _ensure_contrasting_rgb,
            _wrap_text_to_pixel_width,
        )

        # 1. Três cabeçalhos adjacentes (Camada de entrada / Camada oculta / Camada de saída): midpoint impede sobreposição
        regs = [
            {"bbox": [140, 10, 190, 50]},
            {"bbox": [268, 10, 332, 50]},
            {"bbox": [403, 10, 467, 50]},
        ]
        blank = np.full((100, 600, 3), 255, dtype=np.uint8)
        b_left = _compute_barrier_safe_bounds(regs[0]["bbox"], (600, 100), None, regs, erased_img_np=blank, bg_rgb=(255, 255, 255))
        b_mid = _compute_barrier_safe_bounds(regs[1]["bbox"], (600, 100), None, regs, erased_img_np=blank, bg_rgb=(255, 255, 255))
        b_right = _compute_barrier_safe_bounds(regs[2]["bbox"], (600, 100), None, regs, erased_img_np=blank, bg_rgb=(255, 255, 255))
        self.assertLess(b_left[1], b_mid[0])
        self.assertLess(b_mid[1], b_right[0])

        # 2. Obstáculo à esquerda (círculo ① a 3px de x1=40) -> ancora LEFT sem invadir ①
        with_badge = np.full((100, 400, 3), 255, dtype=np.uint8)
        with_badge[10:34, 14:37] = [25, 25, 25]
        sx1, sx2, align_l = _compute_barrier_safe_bounds([40, 10, 190, 32], (400, 100), None, [], erased_img_np=with_badge, bg_rgb=(255, 255, 255))
        self.assertEqual(align_l, "left")
        self.assertGreaterEqual(sx1, 40)
        self.assertGreater(sx2, 200)

        # 3. Obstáculo à direita (caixa [1,394] a 3px de x2=330) -> ancora RIGHT sem invadir [1,394]
        with_rbox = np.full((100, 450, 3), 255, dtype=np.uint8)
        with_rbox[10:36, 333:390] = [235, 160, 160]
        rx1, rx2, align_r = _compute_barrier_safe_bounds([180, 12, 330, 34], (450, 100), None, [], erased_img_np=with_rbox, bg_rgb=(255, 255, 255))
        self.assertEqual(align_r, "right")
        self.assertLessEqual(rx2, 330)
        self.assertLess(rx1, 165)

        # 4. Contraste mínimo (branco sobre menta claro vira preto legível) e wrap atômico de <span>
        self.assertEqual(_ensure_contrasting_rgb((244, 250, 250), (212, 237, 235)), (20, 20, 20))
        im = Image.new("RGB", (200, 80), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        font = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 14)
        wrapped = _wrap_text_to_pixel_width(dr, '<span style="color:#141414">Classificação de Texto</span>', font, 95, 2)
        self.assertGreaterEqual(len(wrapped), 2)
        for ln in wrapped:
            self.assertEqual(ln.count("<span"), ln.count("</span>"))

    def test_94_single_column_tall_page_index_sorter(self) -> None:
        """Verifica detecção automática de índice em 1 coluna (padrão O'Reilly 612x792), preservação de subentradas e apagamento até a altura real."""
        from src.index_sorter import _parse_two_column_index_entries, reflow_sorted_index_into_blocks, sort_index_entries_pt_br

        blocks_by_page = {
            537: [
                {"id": "p537_b001", "page": 537, "font_size": 22.0, "bbox": [77.0, 73.0, 155.0, 106.0], "source_text": "Index", "translated_text": "Índice"},
                {"id": "p537_b002", "page": 537, "font_size": 10.5, "bbox": [77.0, 192.0, 210.0, 208.0], "source_text": "agents", "translated_text": "agentes"},
                {"id": "p537_b003", "page": 537, "font_size": 10.5, "bbox": [107.0, 219.0, 380.0, 235.0], "source_text": "ReAct", "translated_text": "ReAct no LangChain"},
                {"id": "p537_b004", "page": 537, "font_size": 10.5, "bbox": [77.0, 687.0, 413.0, 704.0], "source_text": "Annoy", "translated_text": "Annoy, busca vetorial"},
            ],
        }
        entries, tpls = _parse_two_column_index_entries(blocks_by_page, [537], page_rects={537: (612.0, 792.0)})
        self.assertEqual(tpls[537]["num_cols"], 1)
        self.assertGreater(tpls[537]["body_y1_max"], 710.0)
        self.assertEqual(len(entries), 2)
        self.assertEqual(len(entries[0]["subs"]), 1)

        sorted_e = sort_index_entries_pt_br(entries)
        reflowed, ov = reflow_sorted_index_into_blocks(sorted_e, tpls, [537])
        self.assertEqual(ov, 0)
        wipe = [b for b in reflowed[537] if b.get("translated_text") == "[REDACT_ONLY]"][0]
        self.assertGreater(wipe["bbox"][3], 710.0)

    def test_95_table_row_preservation_and_lowercase_text_immunity(self) -> None:
        """Verifica que tabelas de 4 linhas com divisórias horizontais jamais colapsam em 1 região e letras minúsculas coloridas jamais são mascaradas como tracejado/legenda."""
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from src.font_manager import get_pillow_font_path
        from src.image_pipeline import (
            _has_internal_divider_line,
            compute_structural_border_mask,
            merge_ocr_regions_inside_closed_boxes,
        )

        # 1. Tabela 4 linhas (Text / Document #1 / Document #2 / Document #3) com bordas pretas de 2px
        img = np.full((240, 320, 3), 255, dtype=np.uint8)
        img[40:180, 60:240] = [255, 255, 255]
        img[40:42, 60:240] = [20, 20, 20]
        img[75:77, 60:240] = [20, 20, 20]
        img[110:112, 60:240] = [20, 20, 20]
        img[145:147, 60:240] = [20, 20, 20]
        img[178:180, 60:240] = [20, 20, 20]
        img[40:180, 60:62] = [20, 20, 20]
        img[40:180, 238:240] = [20, 20, 20]

        sm, _ = compute_structural_border_mask(img)
        self.assertTrue(_has_internal_divider_line(img, sm, 66, 45, 234, 174, axis="horizontal"))

        fake_regs = [
            {"region_id": "r01", "source_text": "Text", "bbox": [125, 50, 165, 66], "rotation": 0, "fg_color": "#000000", "bg_color": "#ffffff"},
            {"region_id": "r02", "source_text": "Document #1", "bbox": [95, 85, 195, 101], "rotation": 0, "fg_color": "#333333", "bg_color": "#ffffff"},
            {"region_id": "r03", "source_text": "Document #2", "bbox": [95, 120, 195, 136], "rotation": 0, "fg_color": "#333333", "bg_color": "#ffffff"},
            {"region_id": "r04", "source_text": "Document #3", "bbox": [95, 155, 195, 171], "rotation": 0, "fg_color": "#333333", "bg_color": "#ffffff"},
        ]
        out_regs = merge_ocr_regions_inside_closed_boxes(img, fake_regs, structural_mask=sm)
        self.assertEqual(len(out_regs), 4)

        # 2. Letras minúsculas azuis alinhadas ('Document #68') NÃO podem ser marcadas em structural_mask!
        txt_img = Image.new("RGB", (260, 80), (255, 255, 255))
        dr = ImageDraw.Draw(txt_img)
        font = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 13)
        dr.text((20, 30), "2- Document #68", fill=(2, 110, 187), font=font)
        # Adiciona um quadrado sólido colorido de legenda real (14x14) que DEVE ser protegido
        dr.rectangle([200, 30, 214, 44], fill=(220, 90, 90))
        arr_t = np.array(txt_img)
        sm_t, _ = compute_structural_border_mask(arr_t)
        self.assertEqual(int(sm_t[28:50, 18:150].sum()), 0)
        self.assertGreater(float(sm_t[30:44, 200:214].mean()), 0.80)

    def test_96_graphic_bar_preservation_shield_and_trim(self) -> None:
        """Verifica que barras gráficas azuis adjacentes a 'Results 2' são aparadas no OCR e jamais apagadas por _surgical_erase_region."""
        import numpy as np
        from src.image_editor import _surgical_erase_region
        from src.image_pipeline import _trim_graphic_bar_from_word_bbox

        img = np.full((120, 360, 3), 255, dtype=np.uint8)
        # Barra azul sólida (130x28) em x=140..270, y=40..68 com borda escura
        img[40:68, 140:270] = [42, 124, 199]
        img[40:42, 140:270] = [25, 25, 25]
        img[66:68, 140:270] = [25, 25, 25]
        img[40:68, 140:142] = [25, 25, 25]
        img[40:68, 268:270] = [25, 25, 25]
        # Dígito '2' pequeno à esquerda da barra (x=122..133, y=44..64)
        img[44:48, 122:133] = [30, 90, 170]
        img[52:56, 122:133] = [30, 90, 170]
        img[60:64, 122:133] = [30, 90, 170]

        # 1. _trim_graphic_bar_from_word_bbox deve descartar o dígito '2' que engoliu a barra azul
        self.assertIsNone(_trim_graphic_bar_from_word_bbox(img, 120, 38, 272, 70, "2"))

        # 2. Mesmo se uma região antiga cobrir a barra azul, _surgical_erase_region jamais pode pintar a barra de branco!
        img_copy = img.copy()
        reg = {
            "bbox": [118, 38, 272, 70],
            "bg_color": "#ffffff",
            "bg_std": 0.0,
            "bg_type": "solid",
        }
        _surgical_erase_region(img_copy, reg, structural_mask=None)
        bar_interior = img_copy[44:64, 146:264]
        # O interior da barra azul deve permanecer azul (distância < 10 de [42, 124, 199])
        blue_dist = float(np.mean(np.linalg.norm(bar_interior.astype(np.float32) - np.array([42, 124, 199], dtype=np.float32), axis=2)))
        self.assertLess(blue_dist, 10.0)

        # 3. Quebra automática de parágrafos longos com '\n' explícito e achatamento de <span> aninhado
        from PIL import Image, ImageDraw, ImageFont
        from src.font_manager import get_pillow_font_path
        from src.image_editor import _normalize_word_color_spans, _wrap_text_to_pixel_width
        im = Image.new("RGB", (300, 120), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        font = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 14)
        wrapped_p = _wrap_text_to_pixel_width(
            dr,
            "P: Roger tem cinco bolas de tenis e compra mais dois tubos cheios.\nR: A resposta e 11.",
            font,
            180,
            2,
        )
        self.assertGreaterEqual(len(wrapped_p), 3)
        flat = _normalize_word_color_spans('<span style="color:#024e4e"><span style="color:#171717">Sentimento:</span></span>')
        self.assertNotIn("#024e4e", flat)
        self.assertEqual(flat.count("<span"), flat.count("</span>"))

    def test_97_rapidocr_hybrid_benchmark_diagram(self) -> None:
        """Benchmark sintético realista (tabela, caixa laranja CoT, célula dividida cinza+azul e barra azul) via RapidOCR híbrido."""
        from PIL import Image, ImageDraw, ImageFont
        from src.font_manager import get_pillow_font_path
        from src.image_pipeline import _detect_text_regions_ocr, get_rapidocr_engine

        if get_rapidocr_engine() is None:
            self.skipTest("rapidocr-onnxruntime não instalado no ambiente")

        img = Image.new("RGB", (760, 420), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        font_r = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 18)
        font_b = ImageFont.truetype(get_pillow_font_path(category="sans", bold=True, condensed=False), 18)

        # (a) Caixa de busca superior
        dr.rounded_rectangle([30, 24, 210, 68], radius=8, fill=(255, 255, 255), outline=(25, 25, 25), width=2)
        dr.text((52, 35), "Search query", fill=(20, 20, 20), font=font_r)

        # (b) Tabela de 4 linhas com divisórias horizontais
        tx1, ty1, tx2 = 30, 100, 260
        row_h = 36
        rows = [("Text", font_b), ("Document #1", font_r), ("Document #2", font_r), ("Document #3", font_r)]
        dr.rectangle([tx1, ty1, tx2, ty1 + row_h * 4], fill=(255, 255, 255), outline=(25, 25, 25), width=2)
        for idx, (label, fnt) in enumerate(rows):
            ry = ty1 + idx * row_h
            if idx > 0:
                dr.line([(tx1, ry), (tx2, ry)], fill=(25, 25, 25), width=2)
            dr.text((tx1 + 24, ry + 8), label, fill=(20, 20, 20), font=fnt)

        # (c) Caixa laranja estilo Chain-of-Thought (#facb93)
        dr.rounded_rectangle([310, 24, 710, 124], radius=10, fill=(250, 203, 147), outline=(140, 90, 40), width=2)
        dr.text((334, 44), "Reasoning process", fill=(25, 25, 25), font=font_b)
        dr.text((334, 78), "Step by step answer", fill=(25, 25, 25), font=font_r)

        # (d) Célula dividida cinza (#e6e6e6) + azul (#b2d4eb) com 'Precision @ | 1'
        dr.rectangle([310, 175, 455, 215], fill=(230, 230, 230), outline=(25, 25, 25), width=2)
        dr.rectangle([455, 175, 495, 215], fill=(178, 212, 235), outline=(25, 25, 25), width=2)
        dr.text((324, 184), "Precision @", fill=(20, 20, 20), font=font_r)
        dr.text((469, 184), "1", fill=(20, 20, 20), font=font_b)

        # (e) Rótulo 'Results' ao lado de barra gráfica azul sólida
        dr.text((310, 278), "Results", fill=(25, 25, 25), font=font_b)
        dr.rectangle([415, 272, 620, 306], fill=(42, 124, 199), outline=(25, 25, 25), width=2)

        regs = _detect_text_regions_ocr(img, is_cover=False, ocr_engine="auto")
        texts = [r["source_text"] for r in regs]
        joined_lower = " | ".join(t.lower() for t in texts)

        for expected in ("search", "document #1", "document #2", "document #3", "reasoning", "precision", "results"):
            self.assertIn(expected, joined_lower, f"Rótulo '{expected}' não detectado: {texts}")

        # Células da tabela não podem colapsar em uma única região
        doc_regs = [r for r in regs if "document #" in r["source_text"].lower()]
        self.assertGreaterEqual(len(doc_regs), 3, f"Células da tabela colapsaram: {texts}")

        # 'Results' não pode invadir a barra azul (x=415..620)
        res_reg = next(r for r in regs if "results" in r["source_text"].lower())
        self.assertLessEqual(res_reg["bbox"][2], 418)

        # 'Precision @' deve amostrar fundo cinza claro (#e6e6e6), nunca borda escura
        prec_reg = next(r for r in regs if "precision" in r["source_text"].lower())
        hex_bg = prec_reg["bg_color"].lstrip("#")
        rgb_bg = tuple(int(hex_bg[i:i + 2], 16) for i in (0, 2, 4))
        self.assertGreater(sum(rgb_bg) / 3.0, 205.0, f"Fundo cinza contaminado por borda: {prec_reg}")
        self.assertLess(float(prec_reg.get("bg_std", 99.0)), 15.0)

        # Caixa laranja CoT deve amostrar fundo alaranjado (R > G > B)
        cot_reg = next(r for r in regs if "reasoning" in r["source_text"].lower())
        hex_cot = cot_reg["bg_color"].lstrip("#")
        rc, gc, bc = (int(hex_cot[i:i + 2], 16) for i in (0, 2, 4))
        self.assertTrue(rc > gc > bc and rc > 220, f"Fundo laranja incorreto: {cot_reg}")

    def test_98_interior_box_color_sampling_and_safe_erase(self) -> None:
        """Verifica que _sample_region_colors amostra a moda interior da célula cinza (ignora borda preta) e _surgical_erase_region preserva bordas com pad_e=3."""
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from src.font_manager import get_pillow_font_path
        from src.image_editor import _surgical_erase_region
        from src.image_pipeline import _sample_region_colors, compute_structural_border_mask

        pil = Image.new("RGB", (260, 90), (255, 255, 255))
        dr = ImageDraw.Draw(pil)
        font = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 16)
        # Célula cinza #e6e6e6 com borda preta de 2px em x=20..180, y=24..56
        dr.rectangle([20, 24, 180, 56], fill=(230, 230, 230), outline=(15, 15, 15), width=2)
        dr.text((28, 30), "Precision @", fill=(18, 18, 18), font=font)
        arr = np.array(pil)
        sm, _ = compute_structural_border_mask(arr)

        # Bbox propositalmente justo tocando a borda superior/inferior/esquerda da célula
        tight_bbox = [21, 25, 130, 55]
        colors = _sample_region_colors(arr, tight_bbox, structural_mask=sm)
        hex_bg = colors["bg_color"].lstrip("#")
        rgb_bg = tuple(int(hex_bg[i:i + 2], 16) for i in (0, 2, 4))
        self.assertGreater(sum(rgb_bg) / 3.0, 210.0, f"Amostragem contaminada pela borda: {colors}")
        self.assertLess(colors["bg_std"], 15.0)

        # Apagamento cirúrgico com structural_mask deve limpar o texto e manter intacta a borda preta em y=24 e y=56
        erased = arr.copy()
        _surgical_erase_region(
            erased,
            {
                "bbox": [24, 28, 130, 52],
                "bg_color": colors["bg_color"],
                "bg_std": colors["bg_std"],
                "bg_type": colors["bg_type"],
            },
            structural_mask=sm,
        )
        # Borda superior preta (y=24..25) preservada
        top_border_lum = float(erased[24:26, 30:120].mean())
        self.assertLess(top_border_lum, 60.0)
        # Interior apagado para o cinza uniforme (~230)
        interior_lum = float(erased[30:50, 28:125].mean())
        self.assertGreater(interior_lum, 215.0)

    def test_99_image_auditor_check_images_gate(self) -> None:
        """Verifica que `check-images` (`audit_project_images`) detecta as 5 classes de erro sem falsos positivos em placeholders e quebras de linha."""
        import json
        import shutil
        from src.config import WORK_DIR
        from src.image_auditor import audit_project_images

        book_id = "__test_check_images_99__"
        proj_dir = WORK_DIR / book_id
        if proj_dir.exists():
            shutil.rmtree(proj_dir)
        try:
            (proj_dir / "images").mkdir(parents=True, exist_ok=True)
            manifest = {
                "book_id": book_id,
                "total_images": 1,
                "images": [
                    {
                        "xref": 9901,
                        "pages": [42],
                        "original_file": "orig_xref_9901.png",
                        "translated_file": "trans_xref_9901.png",
                        "regions": [
                            {"region_id": "r01", "source_text": "Sentence window", "translated_text": "Janela de sentences"},
                            {"region_id": "r02", "source_text": "Recall", "translated_text": "Revocação Revocação"},
                            {"region_id": "r03", "source_text": "Chunk 15", "translated_text": "Vetor do chunk 3"},
                            {
                                "region_id": "r04",
                                "source_text": "Sentiment",
                                "translated_text": '<span style="color:#111"><span style="color:#222">Sentimento</span></span>',
                            },
                            {
                                "region_id": "r05",
                                "source_text": "Stack of Transformer blocks",
                                "translated_text": None,
                                "skip_region": True,
                            },
                            # Controles legítimos (NÃO podem gerar falso positivo!)
                            {
                                "region_id": "r06",
                                "source_text": "Start of output\nOutput\nEnd of output",
                                "translated_text": "Início da saída\nSaída\nFim da saída",
                            },
                            {
                                "region_id": "r07",
                                "source_text": "Following documents: [DOCUMENTS]",
                                "translated_text": "Seguintes documentos:\n[DOCUMENTS]",
                            },
                        ],
                    }
                ],
            }
            (proj_dir / "images" / "images_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

            rep = audit_project_images(book_id, scan_rendered=False)
            self.assertEqual(rep["status"], "FAILED")
            self.assertEqual(rep["counts"]["mixed_english"], 1)
            self.assertEqual(rep["counts"]["duplicate_words"], 1)
            self.assertEqual(rep["counts"]["number_mismatches"], 1)
            self.assertEqual(rep["counts"]["span_markup"], 1)
            self.assertEqual(rep["counts"]["suspicious_skips"], 1)
            self.assertEqual(rep["hard_errors_count"], 4)
            self.assertEqual(rep["warnings_count"], 1)
        finally:
            if proj_dir.exists():
                shutil.rmtree(proj_dir)

    def test_100_duplicate_word_gate_and_glossary_diagram_injection(self) -> None:
        """Verifica detecção de palavra duplicada em `check-batch` e injeção automática de `glossary_hints` em `images_manifest.json`."""
        import json
        import shutil
        from src.config import WORK_DIR
        from src.image_pipeline import inject_glossary_into_images_manifest
        from src.verifier import verify_single_batch

        book_id = "__test_dup_glossary_100__"
        proj_dir = WORK_DIR / book_id
        if proj_dir.exists():
            shutil.rmtree(proj_dir)
        try:
            (proj_dir / "batches").mkdir(parents=True, exist_ok=True)
            (proj_dir / "images").mkdir(parents=True, exist_ok=True)
            (proj_dir / "glossary.json").write_text(
                json.dumps(
                    {
                        "mean average precision": "precisão média média (MAP)",
                        "dense retrieval": "recuperação densa",
                        "reranker": "reordenador",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            batch_path = proj_dir / "batches" / "batch_001.json"
            batch_path.write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "role": "body",
                                "source_text": "Mean average precision measures ranking quality.",
                                "translated_text": "A precisão média média (MAP) mede a qualidade do ranqueamento.",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            res = verify_single_batch(book_id, "batch_001.json", auto_fix=False)
            self.assertTrue(res.get("duplicate_word_warnings"), f"Esperava aviso de palavra duplicada: {res}")
            self.assertEqual(res["duplicate_word_warnings"][0]["word"].lower(), "média")

            # Injeção de glossário nos diagramas
            img_manifest_path = proj_dir / "images" / "images_manifest.json"
            img_manifest_path.write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "total_images": 1,
                        "images": [
                            {
                                "xref": 1001,
                                "pages": [10],
                                "regions": [
                                    {"region_id": "r01", "source_text": "Dense retrieval pipeline", "translated_text": None},
                                    {"region_id": "r02", "source_text": "Reranker step", "translated_text": None},
                                ],
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            injected = inject_glossary_into_images_manifest(book_id)
            self.assertEqual(injected, 1)
            updated = json.loads(img_manifest_path.read_text(encoding="utf-8"))
            hints = updated["images"][0].get("glossary_hints", {})
            self.assertEqual(hints.get("dense retrieval"), "recuperação densa")
            self.assertEqual(hints.get("reranker"), "reordenador")
        finally:
            if proj_dir.exists():
                shutil.rmtree(proj_dir)

    def test_101_container_box_anchoring_and_icon_exclusion(self) -> None:
        """Verifica ancoragem por contorno real da caixa fechada (`container_box`) excluindo ícone interno (lupa) e centralizando PT-BR no miolo livre."""
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from src.font_manager import get_pillow_font_path
        from src.image_editor import _fit_and_draw_region_text, _surgical_erase_region
        from src.image_pipeline import _detect_text_regions_ocr, compute_structural_border_mask

        img = Image.new("RGB", (320, 120), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        font = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 18)

        # Caixa fechada larga [20, 24, 290, 82] com ícone escuro (lupa) à esquerda em x=34..62
        dr.rectangle([20, 24, 290, 82], fill=(255, 255, 255), outline=(20, 20, 20), width=2)
        dr.ellipse([34, 38, 56, 60], outline=(35, 35, 35), width=3)
        dr.line([(53, 57), (64, 68)], fill=(35, 35, 35), width=3)
        # Texto curto 'Query' deslocado à esquerda da área livre
        dr.text((92, 42), "Query", fill=(20, 20, 20), font=font)

        regs = _detect_text_regions_ocr(img, is_cover=False, ocr_engine="auto")
        q_reg = next((r for r in regs if "query" in r["source_text"].lower()), None)
        self.assertIsNotNone(q_reg, f"Rótulo 'Query' não detectado: {regs}")
        cbox = q_reg.get("container_box")
        self.assertIsNotNone(cbox, f"Esperava container_box anexado: {q_reg}")
        # Deve excluir o ícone da lupa (x<=64) e alcançar a parede direita (~285)
        self.assertGreaterEqual(cbox[0], 62, f"container_box invadiu o ícone à esquerda: {cbox}")
        self.assertGreaterEqual(cbox[2], 275, f"container_box não alcançou a parede direita: {cbox}")

        # Ao renderizar texto PT-BR maior, deve centralizar no miolo livre [cbox[0]..cbox[2]] sem encostar na lupa
        arr = np.array(img)
        sm, _ = compute_structural_border_mask(arr)
        q_reg["translated_text"] = "Consulta técnica"
        _surgical_erase_region(arr, q_reg, structural_mask=sm)
        out_pil = Image.fromarray(arr)
        out_draw = ImageDraw.Draw(out_pil)
        drawn = _fit_and_draw_region_text(out_pil, out_draw, q_reg, structural_mask=sm, all_regions=regs, erased_img_np=arr)
        self.assertIsNotNone(drawn)
        self.assertGreaterEqual(drawn[0], cbox[0] - 2, f"Texto renderizado invadiu a lupa: drawn={drawn}, cbox={cbox}")
        self.assertLessEqual(drawn[2], cbox[2] + 2, f"Texto renderizado invadiu borda direita: drawn={drawn}, cbox={cbox}")
        drawn_cx = (drawn[0] + drawn[2]) / 2.0
        box_cx = (cbox[0] + cbox[2]) / 2.0
        self.assertLess(abs(drawn_cx - box_cx), 10.0, f"Texto não centralizado na container_box: drawn_cx={drawn_cx}, box_cx={box_cx}")

    def test_102_inline_multicolor_spans_and_bold_stroke_detection(self) -> None:
        """Verifica detecção automática de `<span style=\"color:#HEX\">` em rótulos bicolores e negrito físico via `distanceTransform`."""
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from src.font_manager import get_pillow_font_path
        from src.image_pipeline import _detect_bold_stroke, _detect_inline_word_colors

        # 1. Rótulo bicolor: '1-' preto + 'Document #40' azul vibrante
        img = Image.new("RGB", (320, 60), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        f_reg = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 18)
        f_bld = ImageFont.truetype(get_pillow_font_path(category="sans", bold=True, condensed=False), 18)
        dr.text((16, 18), "1- ", fill=(20, 20, 20), font=f_reg)
        w_pref = int(dr.textlength("1- ", font=f_reg))
        dr.text((16 + w_pref, 18), "Document #40", fill=(2, 110, 187), font=f_reg)
        arr = np.array(img)

        styled = _detect_inline_word_colors(arr, [14, 14, 210, 44], "1- Document #40", "#141414", "#ffffff")
        self.assertIn("<span style=\"color:#", styled)
        self.assertIn("Document #40</span>", styled)
        self.assertTrue(styled.startswith("1- <span"), f"Prefixo '1-' não deveria ser colorido: {styled}")

        # 2. Detecção física de negrito (Regular vs Bold)
        im_r = Image.new("RGB", (220, 60), (255, 255, 255))
        ImageDraw.Draw(im_r).text((16, 16), "Results", fill=(20, 20, 20), font=f_reg)
        im_b = Image.new("RGB", (220, 60), (255, 255, 255))
        ImageDraw.Draw(im_b).text((16, 16), "Results", fill=(20, 20, 20), font=f_bld)
        self.assertFalse(_detect_bold_stroke(np.array(im_r), [12, 12, 130, 44], "Results", "#ffffff", False))
        self.assertTrue(_detect_bold_stroke(np.array(im_b), [12, 12, 130, 44], "Results", "#ffffff", False))

    def test_103_rapidocr_vertical_90_and_rendered_auditor_orange_box(self) -> None:
        """Verifica detecção de eixo vertical 90° e varredura pós-renderização via RapidOCR em caixa laranja."""
        import json
        import shutil
        from PIL import Image, ImageDraw, ImageFont
        from src.config import WORK_DIR
        from src.font_manager import get_pillow_font_path
        from src.image_auditor import audit_project_images
        from src.image_pipeline import _detect_text_regions_ocr, get_rapidocr_engine

        if get_rapidocr_engine() is None:
            self.skipTest("rapidocr-onnxruntime não instalado no ambiente")

        # (a) Gráfico com rótulo vertical 90° na margem esquerda
        chart = Image.new("RGB", (480, 320), (255, 255, 255))
        dr = ImageDraw.Draw(chart)
        font = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 18)
        dr.text((160, 14), "Model Accuracy", fill=(20, 20, 20), font=font)
        # Renderiza 'Generation Quality' rotacionado 90° anti-horário na margem esquerda
        lbl_canvas = Image.new("RGB", (240, 34), (255, 255, 255))
        ImageDraw.Draw(lbl_canvas).text((10, 6), "Generation Quality", fill=(20, 20, 20), font=font)
        chart.paste(lbl_canvas.rotate(90, expand=True), (14, 40))

        regs = _detect_text_regions_ocr(chart, is_cover=False, ocr_engine="auto")
        v_regs = [r for r in regs if int(r.get("rotation", 0)) == 90]
        self.assertTrue(
            any("generation" in r["source_text"].lower() or "quality" in r["source_text"].lower() for r in v_regs),
            f"Rótulo vertical 90° não detectado: {regs}",
        )

        # (b) Auditor pós-renderização (`check-images`) com RapidOCR capturando inglês esquecido em caixa laranja
        book_id = "__test_rapidocr_auditor_103__"
        proj_dir = WORK_DIR / book_id
        if proj_dir.exists():
            shutil.rmtree(proj_dir)
        try:
            img_dir = proj_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            orange_fig = Image.new("RGB", (520, 160), (255, 255, 255))
            od = ImageDraw.Draw(orange_fig)
            od.rounded_rectangle([20, 20, 500, 140], radius=10, fill=(250, 203, 147), outline=(140, 90, 40), width=2)
            od.text((38, 42), "Reasoning process for search results", fill=(25, 25, 25), font=font)
            od.text((38, 84), "Relevant documents in training language", fill=(25, 25, 25), font=font)
            orange_fig.save(img_dir / "translated_xref_103.png")

            manifest = {
                "book_id": book_id,
                "total_images": 1,
                "images": [
                    {
                        "xref": 103,
                        "pages": [99],
                        "has_translatable_text": True,
                        "original_file": "orig_xref_103.png",
                        "translated_file": "translated_xref_103.png",
                        "regions": [],
                    }
                ],
            }
            (img_dir / "images_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

            rep = audit_project_images(book_id, scan_rendered=True, ocr_engine="auto")
            self.assertEqual(rep.get("ocr_engine_used"), "rapidocr")
            self.assertEqual(rep["counts"]["rendered_english"], 1, f"RapidOCR não detectou inglês na caixa laranja: {rep}")
        finally:
            if proj_dir.exists():
                shutil.rmtree(proj_dir)

    def test_104_pyphen_pt_br_dictionary_and_prefix_override(self) -> None:
        """Verifica hifenização oficial PT-BR via `pyphen` com preservação da exceção de prefixo fechado `sub-li-nhar` e proteção de termos técnicos."""
        from src.pt_hyphenator import hyphenate_pt_br_word, syllabify_pt_br

        self.assertEqual(syllabify_pt_br("hiperparâmetro"), ["hi", "per", "pa", "râ", "me", "tro"])
        self.assertEqual(syllabify_pt_br("transferência"), ["trans", "fe", "rên", "cia"])
        self.assertEqual(syllabify_pt_br("sublinhar"), ["sub", "li", "nhar"])
        self.assertEqual(hyphenate_pt_br_word("embeddings"), "embeddings")

    def test_105_spylls_pt_br_offline_spellchecker_in_gates(self) -> None:
        """Verifica o revisor ortográfico offline PT-BR (`spylls` + Hunspell `pt_BR`) sem falsos positivos em termos técnicos e integrado ao `check-batch`."""
        import json
        import shutil
        from src.config import WORK_DIR
        from src.pt_spellchecker import check_pt_br_spelling, get_pt_br_spellchecker
        from src.verifier import verify_single_batch

        if get_pt_br_spellchecker() is None:
            self.skipTest("Dicionário Hunspell pt_BR não instalado no ambiente")

        flagged = check_pt_br_spelling(
            'A precisao e a alucinaçao em <c id="c1">my_weird_var</c> usando fine-tuning e embeddings de tokenização no computadorr.',
            source_text="Precision and hallucination in my_weird_var using fine-tuning and tokenization embeddings.",
        )
        flagged_low = {w.lower() for w in flagged}
        self.assertIn("precisao", flagged_low)
        self.assertIn("alucinaçao", flagged_low)
        self.assertIn("computadorr", flagged_low)
        self.assertNotIn("my_weird_var", flagged_low)
        self.assertNotIn("fine-tuning", flagged_low)
        self.assertNotIn("embeddings", flagged_low)
        self.assertNotIn("tokenização", flagged_low)

        book_id = "__test_spellcheck_105__"
        proj_dir = WORK_DIR / book_id
        if proj_dir.exists():
            shutil.rmtree(proj_dir)
        try:
            (proj_dir / "batches").mkdir(parents=True, exist_ok=True)
            (proj_dir / "batches" / "batch_001.json").write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": "We evaluate precision and configuration carefully.",
                                "translated_text": "Avaliamos a precisao e a configuraçao com cuidado.",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            res = verify_single_batch(book_id, "batch_001.json", auto_fix=False)
            self.assertGreaterEqual(res.get("spelling_warnings_count", 0), 1)
            bad_words = {w.lower() for w in res["spelling_warnings"][0]["words"]}
            self.assertIn("precisao", bad_words)
            self.assertIn("configuraçao", bad_words)
        finally:
            if proj_dir.exists():
                shutil.rmtree(proj_dir)

    def test_106_rapidfuzz_fuzzy_tm_and_similar_term_clusters(self) -> None:
        """Verifica busca fuzzy paramétrica (`FuzzyTMIndex` com `rapidfuzz`) e agrupamento de termos semelhantes no harmonizador."""
        import json
        import shutil
        from src.config import WORK_DIR
        from src.terminology_harmonizer import analyze_terminology_consistency
        from src.tm_store import FuzzyTMIndex

        tm = {
            "Figure 8-19 shows how dense retrieval ranks relevant documents.": "A Figura 8-19 mostra como a recuperação densa ranqueia documentos relevantes.",
            "This chapter introduces transformer attention mechanisms.": "Este capítulo apresenta os mecanismos de atenção de transformers.",
        }
        idx = FuzzyTMIndex(tm)
        hit_param = idx.lookup("Figure 8-20 shows how dense retrieval ranks relevant documents.", min_score=86.0)
        self.assertIsNotNone(hit_param)
        self.assertGreaterEqual(hit_param["score"], 95.0)
        self.assertIn("recuperação densa", hit_param["suggested_translation"])

        hit_fuzzy = idx.lookup("This chapter introduces transformer attention mechanism.", min_score=86.0)
        self.assertIsNotNone(hit_fuzzy)
        self.assertGreaterEqual(hit_fuzzy["score"], 90.0)

        # Harmonizador detectando termos parecidos com traduções divergentes
        book_id = "__test_similar_terms_106__"
        proj_dir = WORK_DIR / book_id
        if proj_dir.exists():
            shutil.rmtree(proj_dir)
        try:
            (proj_dir / "batches").mkdir(parents=True, exist_ok=True)
            (proj_dir / "batches" / "batch_001.json").write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {"id": "p001_b001", "page": 1, "bbox": [10, 10, 120, 25], "source_text": "Attention layer", "translated_text": "Camada de atenção"},
                            {"id": "p001_b002", "page": 2, "bbox": [10, 10, 120, 25], "source_text": "Attention layers", "translated_text": "Blocos de foco"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rep = analyze_terminology_consistency(book_id, auto_harmonize=False)
            self.assertGreaterEqual(rep.get("similar_term_clusters_count", 0), 1, f"Esperava cluster de termos similares: {rep}")
        finally:
            if proj_dir.exists():
                shutil.rmtree(proj_dir)

    def test_107_bilinear_gradient_coons_patch_inpaint(self) -> None:
        """Verifica reconstrução quase sem erro (< 3 RGB) de fundo em degradê 2D via Coons-patch bilinear em NumPy."""
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from src.font_manager import get_pillow_font_path
        from src.image_editor import _surgical_erase_region

        h, w = 140, 320
        u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        c00 = np.array([30.0, 90.0, 180.0], dtype=np.float32)
        c10 = np.array([210.0, 150.0, 80.0], dtype=np.float32)
        c01 = np.array([60.0, 160.0, 140.0], dtype=np.float32)
        c11 = np.array([240.0, 210.0, 130.0], dtype=np.float32)
        gt = np.clip(
            np.rint((1 - u) * (1 - v) * c00 + u * (1 - v) * c10 + (1 - u) * v * c01 + u * v * c11),
            0,
            255,
        ).astype(np.uint8)

        pil = Image.fromarray(gt.copy())
        dr = ImageDraw.Draw(pil)
        font = ImageFont.truetype(get_pillow_font_path(category="sans", bold=True, condensed=False), 24)
        dr.text((55, 52), "Gradient Title", fill=(15, 15, 15), font=font)
        erased = np.array(pil)

        _surgical_erase_region(
            erased,
            {"bbox": [52, 48, 255, 86], "bg_color": "#808080", "bg_std": 45.0, "bg_type": "gradient"},
            structural_mask=None,
        )
        err = float(np.mean(np.abs(erased[48:86, 52:255].astype(np.float32) - gt[48:86, 52:255].astype(np.float32))))
        self.assertLess(err, 3.0, f"Erro médio do inpainting bilinear alto demais: {err}")

    def test_108_coderabbit_hardening_fixes(self) -> None:
        """Regressão para os achados major e minor do CodeRabbit (anel uniforme, eixo 90° isolado, spans, milhares, spellchecker, glossário, TM e audit)."""
        import json
        import shutil
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from src.config import WORK_DIR
        from src.font_manager import get_pillow_font_path
        from src.image_auditor import _check_manifest_region_issues, audit_project_images
        from src.image_pipeline import _detect_text_regions_ocr, _sample_region_colors, inject_glossary_into_images_manifest
        from src.pt_hyphenator import syllabify_pt_br
        from src.pt_spellchecker import check_pt_br_spelling, get_pt_br_spellchecker
        from src.tm_store import FuzzyTMIndex
        from src.verifier import audit_project_quality, verify_single_batch

        # 1. Anel externo branco uniforme nunca deve ser substituído por tinta preta densa
        canvas = np.full((80, 120, 3), 255, dtype=np.uint8)
        canvas[24:46, 30:74] = 10  # bloco preto denso (>60% do bbox) cercado por branco puro
        cols = _sample_region_colors(canvas, [28, 22, 76, 48], structural_mask=None)
        bg_hex = cols["bg_color"].lstrip("#")
        bg_lum = sum(int(bg_hex[i:i + 2], 16) for i in (0, 2, 4)) / 3.0
        self.assertGreater(bg_lum, 230.0, f"Anel branco uniforme foi sobrescrito por tinta: {cols}")

        # 2. Eixo Y vertical (90°) detectado mesmo sem nenhum texto horizontal na figura
        v_only = Image.new("RGB", (320, 280), (255, 255, 255))
        font = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 18)
        lbl = Image.new("RGB", (180, 34), (255, 255, 255))
        ImageDraw.Draw(lbl).text((8, 6), "Probability", fill=(20, 20, 20), font=font)
        v_only.paste(lbl.rotate(90, expand=True), (14, 45))
        v_regs = _detect_text_regions_ocr(v_only, is_cover=False, ocr_engine="auto")
        self.assertTrue(any(int(r.get("rotation", 0)) == 90 for r in v_regs), f"Eixo Y 90° isolado não detectado: {v_regs}")

        # 3. `image_auditor`: ordem de <span>, proteção de <c> no mixed_english, milhares 1,000 <-> 1000 e book_id inexistente -> ERROR
        iss_span = _check_manifest_region_issues(1, [1], {"region_id": "r01", "source_text": "Output", "translated_text": "</span>Saída<span>"})
        self.assertEqual(len(iss_span["span_markup"]), 1)
        iss_code = _check_manifest_region_issues(1, [1], {"region_id": "r02", "source_text": "Pass model.input", "translated_text": "Passe <c id=\"c1\">model.input</c>"})
        self.assertEqual(len(iss_code["mixed_english"]), 0)
        iss_num = _check_manifest_region_issues(1, [1], {"region_id": "r03", "source_text": "Total 1,000 tokens", "translated_text": "Total de 1000 tokens"})
        self.assertEqual(len(iss_num["number_mismatches"]), 0)
        self.assertEqual(audit_project_images("__nonexistent_book_108__", scan_rendered=False)["status"], "ERROR")

        # 4. Hifenização completa sem cortar sílaba de 1 letra ('a-ba-ca-te')
        self.assertEqual(syllabify_pt_br("abacate"), ["a", "ba", "ca", "te"])

        # 5. Spellchecker não isenta erro com prefixo técnico ('tokenizassão') nem erro após '\n' ('Título\nInformassão')
        if get_pt_br_spellchecker() is not None:
            bad = {w.lower() for w in check_pt_br_spelling("A tokenizassão falhou.\nTítulo\nInformassão incorreta.")}
            self.assertIn("tokenizassão", bad)
            self.assertIn("informassão", bad)

        # 6. `FuzzyTMIndex.lookup` respeita min_score=99.5 mesmo no acerto paramétrico
        ftm = FuzzyTMIndex({"Figure 8-19 shows dense retrieval.": "A Figura 8-19 mostra recuperação densa."})
        self.assertIsNone(ftm.lookup("Figure 8-20 shows dense retrieval.", min_score=99.5))
        self.assertIsNotNone(ftm.lookup("Figure 8-20 shows dense retrieval.", min_score=86.0))

        # 7. Glossário com pontuação final + limpeza de hints obsoletos + <c>foo foo</c> + propagação de falha de imagem no `audit`
        book_id = "__test_coderabbit_108__"
        proj_dir = WORK_DIR / book_id
        if proj_dir.exists():
            shutil.rmtree(proj_dir)
        try:
            (proj_dir / "batches").mkdir(parents=True, exist_ok=True)
            (proj_dir / "images").mkdir(parents=True, exist_ok=True)
            sample_pdf = proj_dir / "mini.pdf"
            doc = pymupdf.open()
            p = doc.new_page(width=400, height=300)
            p.insert_text((40, 60), "Hello world.", fontsize=12)
            doc.save(str(sample_pdf))
            doc.close()

            (proj_dir / "manifest.json").write_text(json.dumps({"book_id": book_id, "source_pdf": str(sample_pdf)}), encoding="utf-8")
            (proj_dir / "glossary.json").write_text(
                json.dumps({"Large Language Model (LLM)": "Modelo de Linguagem Grande (LLM)"}, ensure_ascii=False),
                encoding="utf-8",
            )
            img_manifest_path = proj_dir / "images" / "images_manifest.json"
            img_manifest_path.write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "total_images": 1,
                        "images": [
                            {
                                "xref": 108,
                                "pages": [1],
                                "regions": [
                                    {"region_id": "r01", "source_text": "Architecture of Large Language Model (LLM)", "translated_text": "Arquitetura de sentences"}
                                ],
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            self.assertEqual(inject_glossary_into_images_manifest(book_id), 1)
            m_after = json.loads(img_manifest_path.read_text(encoding="utf-8"))
            self.assertIn("Large Language Model (LLM)", m_after["images"][0].get("glossary_hints", {}))
            # Glossário vazio deve remover hints antigos
            (proj_dir / "glossary.json").write_text("{}", encoding="utf-8")
            self.assertEqual(inject_glossary_into_images_manifest(book_id), 0)
            m_cleared = json.loads(img_manifest_path.read_text(encoding="utf-8"))
            self.assertNotIn("glossary_hints", m_cleared["images"][0])

            # Código `<c>foo foo</c>` não gera duplicate_word_warnings
            (proj_dir / "batches" / "batch_001.json").write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "bbox": [40, 48, 220, 68],
                                "font_size": 12.0,
                                "source_text": 'Use <c id="c1">foo foo</c> safely.',
                                "translated_text": 'Use <c id="c1">foo foo</c> com segurança.',
                                "protected_tokens": {"c1": "foo foo"},
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            b_res = verify_single_batch(book_id, "batch_001.json", auto_fix=False)
            self.assertEqual(b_res["duplicate_word_warnings_count"], 0)

            # `audit` propaga falha de imagem (`mixed_english` em r01 -> status FAILED e quality_score < 100)
            aud = audit_project_quality(book_id)
            self.assertEqual(aud["image_quality_qa"]["status"], "FAILED")
            self.assertEqual(aud["status"], "FAILED")
            self.assertLess(aud["quality_score"], 100.0)
        finally:
            if proj_dir.exists():
                shutil.rmtree(proj_dir)

    def test_109_rapidocr_vertical_divider_split_and_ocr_error_reporting(self) -> None:
        """Verifica separação de células adjacentes com divisória vertical e registro explícito de `ocr_errors` em imagem corrompida."""
        import json
        import shutil
        from PIL import Image, ImageDraw, ImageFont
        from src.config import WORK_DIR
        from src.font_manager import get_pillow_font_path
        from src.image_auditor import audit_project_images
        from src.image_pipeline import _detect_text_regions_ocr

        # (a) Duas células adjacentes separadas por linha vertical preta fina: 'Input | Output'
        img = Image.new("RGB", (340, 100), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        font = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 18)
        dr.rectangle([20, 24, 300, 72], fill=(255, 255, 255), outline=(15, 15, 15), width=2)
        dr.line([(160, 24), (160, 72)], fill=(15, 15, 15), width=2)
        dr.text((58, 38), "Input", fill=(20, 20, 20), font=font)
        dr.text((196, 38), "Output", fill=(20, 20, 20), font=font)
        regs = _detect_text_regions_ocr(img, is_cover=False, ocr_engine="auto")
        # Nenhuma região pode conter 'input' e 'output' fundidos atravessando a divisória x=160
        self.assertFalse(
            any("input" in r["source_text"].lower() and "output" in r["source_text"].lower() for r in regs),
            f"Divisória vertical atravessada: {regs}",
        )

        # (b) Imagem corrompida deve aparecer em `ocr_errors` e falhar o check-images (nunca passar silenciosamente)
        book_id = "__test_ocr_err_109__"
        proj_dir = WORK_DIR / book_id
        if proj_dir.exists():
            shutil.rmtree(proj_dir)
        try:
            img_dir = proj_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            (img_dir / "translated_xref_109.png").write_bytes(b"NOT_A_VALID_PNG_FILE")
            (img_dir / "images_manifest.json").write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "total_images": 1,
                        "images": [
                            {
                                "xref": 109,
                                "pages": [1],
                                "has_translatable_text": True,
                                "original_file": "orig_xref_109.png",
                                "translated_file": "translated_xref_109.png",
                                "regions": [],
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rep = audit_project_images(book_id, scan_rendered=True, ocr_engine="auto")
            self.assertEqual(rep["counts"]["ocr_errors"], 1)
            self.assertEqual(rep["status"], "FAILED")
        finally:
            if proj_dir.exists():
                shutil.rmtree(proj_dir)

    def test_110_multi_publisher_e2e_pipeline(self) -> None:
        """Benchmark E2E multi-editora (O'Reilly tabela+diagrama, Manning código+callout, Acadêmico fórmula+índice): extract -> translate -> render -> build -> audit PASSED 100.0."""
        import io
        import json
        import shutil
        from PIL import Image, ImageDraw, ImageFont
        from src.config import WORK_DIR
        from src.font_manager import get_pillow_font_path
        from src.image_auditor import audit_project_images
        from src.image_editor import render_translated_images
        from src.image_pipeline import extract_pdf_images
        from src.verifier import audit_project_quality, verify_single_batch

        book_id = "__test_multi_pub_e2e_110__"
        proj_dir = WORK_DIR / book_id
        if proj_dir.exists():
            shutil.rmtree(proj_dir)
        tmp_dir = Path(tempfile.mkdtemp(prefix="traduz_e2e_110_"))
        try:
            src_pdf = tmp_dir / "multi_publisher_sample.pdf"
            out_pdf = tmp_dir / "multi_publisher_sample_pt_br.pdf"

            # Cria diagrama raster colorido embutido na página 1 (estilo O'Reilly)
            diag = Image.new("RGB", (440, 140), (255, 255, 255))
            dd = ImageDraw.Draw(diag)
            dfont = ImageFont.truetype(get_pillow_font_path(category="sans", bold=False, condensed=False), 18)
            dd.rounded_rectangle([20, 35, 195, 95], radius=8, fill=(230, 230, 230), outline=(25, 25, 25), width=2)
            dd.text((48, 54), "Search query", fill=(20, 20, 20), font=dfont)
            dd.rounded_rectangle([245, 35, 420, 95], radius=8, fill=(178, 212, 235), outline=(25, 25, 25), width=2)
            dd.text((296, 54), "Results", fill=(20, 20, 20), font=dfont)
            buf = io.BytesIO()
            diag.save(buf, format="PNG")
            diag_bytes = buf.getvalue()

            doc = pymupdf.open()
            # Página 1: O'Reilly (título, prosa, tabela simples e diagrama raster)
            p1 = doc.new_page(width=595, height=792)
            p1.insert_text((54, 72), "Chapter 1. Semantic Search", fontsize=18, fontname="helv")
            p1.insert_text((54, 110), "Dense retrieval converts queries and documents into vectors.", fontsize=11, fontname="helv")
            p1.insert_image(pymupdf.Rect(70, 150, 480, 280), stream=diag_bytes)

            # Página 2: Manning (seção, nota de callout e bloco de código)
            p2 = doc.new_page(width=595, height=792)
            p2.insert_text((54, 72), "1.2 Pipeline Configuration", fontsize=15, fontname="helv")
            p2.insert_text((54, 108), "Always validate batch outputs before building the final book.", fontsize=11, fontname="helv")
            p2.insert_text((62, 154), "def run_search(query):", fontsize=10, fontname="cour")
            p2.insert_text((62, 170), "    # Return top matching documents", fontsize=10, fontname="cour")
            p2.insert_text((62, 186), "    return query.strip()", fontsize=10, fontname="cour")

            # Página 3: Acadêmico (seção teórica)
            p3 = doc.new_page(width=595, height=792)
            p3.insert_text((54, 72), "2. Evaluation Metrics", fontsize=15, fontname="helv")
            p3.insert_text((54, 108), "Mean average precision summarizes ranking quality across queries.", fontsize=11, fontname="helv")
            doc.save(str(src_pdf))
            doc.close()

            extract_pdf_project(src_pdf, book_id=book_id, use_vision=False)
            extract_pdf_images(src_pdf, book_id=book_id)

            # Traduz todos os lotes de texto
            translations = {
                "Chapter 1. Semantic Search": "Capítulo 1. Busca Semântica",
                "Dense retrieval converts queries and documents into vectors.": "A recuperação densa converte consultas e documentos em vetores.",
                "1.2 Pipeline Configuration": "1.2 Configuração do Pipeline",
                "Always validate batch outputs before building the final book.": "Valide sempre os lotes antes de compilar o livro final.",
                "2. Evaluation Metrics": "2. Métricas de Avaliação",
                "Mean average precision summarizes ranking quality across queries.": "A precisão média resume a qualidade do ranqueamento nas consultas.",
            }
            for bp in sorted((proj_dir / "batches").glob("batch_*.json")):
                bdata = json.loads(bp.read_text(encoding="utf-8"))
                for b in bdata.get("blocks", []):
                    src_t = (b.get("source_text") or "").strip()
                    if b.get("type") == "CODE_COMMENT":
                        b["translated_text"] = "# Retorna os principais documentos correspondentes"
                    else:
                        b["translated_text"] = translations.get(src_t, "Texto técnico traduzido com precisão.")
                bp.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")
                chk = verify_single_batch(book_id, bp.name)
                self.assertEqual(chk["status"], "PASSED", f"Lote {bp.name} falhou: {chk}")

            # Traduz regiões do diagrama raster e renderiza
            im_path = proj_dir / "images" / "images_manifest.json"
            im_data = json.loads(im_path.read_text(encoding="utf-8"))
            for img_entry in im_data.get("images", []):
                for reg in img_entry.get("regions", []):
                    st = (reg.get("source_text") or "").lower()
                    reg["translated_text"] = "Consulta de busca" if "search" in st else "Resultados"
            im_path.write_text(json.dumps(im_data, indent=2, ensure_ascii=False), encoding="utf-8")

            render_translated_images(book_id)
            img_chk = audit_project_images(book_id, scan_rendered=True, ocr_engine="auto")
            self.assertEqual(img_chk["status"], "PASSED", f"check-images falhou: {img_chk}")
            self.assertEqual(img_chk["counts"]["rendered_english"], 0)

            build_translated_pdf(book_id, output_path=out_pdf)
            self.assertTrue(out_pdf.exists())
            aud = audit_project_quality(book_id)
            self.assertEqual(aud["status"], "PASSED", f"audit E2E falhou: {aud}")
            self.assertEqual(aud["quality_score"], 100.0)
            self.assertEqual(aud["image_quality_qa"]["status"], "PASSED")
        finally:
            if proj_dir.exists():
                shutil.rmtree(proj_dir)
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
