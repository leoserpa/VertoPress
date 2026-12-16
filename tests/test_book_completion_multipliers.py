"""
Testes TDD para os 4 Multiplicadores de Acabamento de Livro Completo (Wave 8):
1. Auto-preenchimento e portão de Bookmarks (`toc.json`), coleta de headings com tags inline e sincronização de referências cruzadas de seções na prosa (`seção <i>...</i>`).
2. Preservação de frases divididas na virada de página (`cross_page_stitch`) no mesmo lote + validador/autocura de emenda gramatical (preposição de 2 letras duplicada, ponto final precoce, maiúscula indevida e discordância de gênero/número) com persistência em disco.
3. Auditor de ordenação alfabética PT-BR A-Z e localizadores de página do Índice Remissivo (`audit_project_index_order_pt_br`).
4. Build incremental automático por hash SHA-256 de página (`auto_incremental` + `--full`).
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import pymupdf

import cli
from src.certifier import certify_project
from src.config import DEFAULT_BATCH_MAX_BLOCKS, WORK_DIR
from src.extractor_enrichment import _enrich_blocks_with_context_and_cross_page_stitch, partition_and_save_batches
from src.index_sorter import audit_project_index_order_pt_br, sort_project_index_pt_br
from src.pdf_builder import load_all_project_blocks
from src.title_synchronizer import audit_toc_bookmarks, synchronize_book_titles
from src.verifier import verify_project, verify_single_batch


class BookCompletionMultipliersTests(unittest.TestCase):
    def test_01_toc_bookmarks_auto_backfill_inline_tag_headings_in_prose_xref_sync_and_certify_gate(self) -> None:
        tmp_book = "_test_toc_and_xref_sync_tmp"
        pdir = WORK_DIR / tmp_book
        shutil.rmtree(pdir, ignore_errors=True)
        with tempfile.TemporaryDirectory() as td:
            src_pdf = Path(td) / "toc_xref_src.pdf"
            out_pdf = Path(td) / "toc_xref_out.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page(width=595, height=842)
            p1.insert_text((72, 160), "AI Agents for Quantitative Finance", fontname="hebo", fontsize=22)

            p2 = doc.new_page(width=595, height=842)
            p2.insert_text((72, 100), "Chapter 1: Multi-Agent Trading Systems", fontname="hebo", fontsize=18)
            p2.insert_text((72, 150), "1.1 Building the Multi-Agent System", fontname="hebo", fontsize=14)
            p2.insert_text(
                (72, 200),
                "Each specialist writes to a distinct field in the shared portfolio state.",
                fontname="helv",
                fontsize=10.5,
            )

            p3 = doc.new_page(width=595, height=842)
            p3.insert_text(
                (72, 110),
                "The complete listing is assembled in the lab (see section Building the Multi-Agent System).",
                fontname="helv",
                fontsize=10.5,
            )
            doc.set_toc(
                [
                    [1, "Cover", 1],
                    [1, "Chapter 1: Multi-Agent Trading Systems", 2],
                    [2, "1.1 Building the Multi-Agent System", 2],
                    [1, "Appendix B: Regulatory Audit Checklist", 3],
                ]
            )
            doc.save(str(src_pdf))
            doc.close()

            try:
                with redirect_stdout(io.StringIO()):
                    cli.cmd_extract(
                        argparse.Namespace(
                            pdf_path=str(src_pdf),
                            book_id=tmp_book,
                            pages=None,
                            chapter=None,
                            vision=False,
                            no_vision=True,
                        )
                    )

                bpath = pdir / "batches" / "batch_001.json"
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                for blk in bdata["blocks"]:
                    st = blk["source_text"]
                    if "AI Agents for Quantitative Finance" in st:
                        blk["translated_text"] = "Agentes de IA para finanças quantitativas"
                    elif "Chapter 1: Multi-Agent Trading Systems" in st:
                        blk["translated_text"] = "Capítulo 1: Sistemas multiagentes de trading"
                    elif "1.1 Building the Multi-Agent System" in st:
                        # Inclui tag inline <i> no heading traduzido para provar que o coletor não descarta o título!
                        blk["translated_text"] = "1.1 Construindo o sistema <i>multiagente</i>"
                    elif "Each specialist writes" in st:
                        blk["translated_text"] = (
                            "Cada especialista grava em um campo distinto no estado compartilhado da carteira."
                        )
                    elif "The complete listing is assembled" in st:
                        # Simula referência cruzada em itálico com tradução divergente do heading real
                        blk["source_text"] = (
                            "The complete listing is assembled in the lab (see section <i>Building the Multi-Agent System</i>)."
                        )
                        blk["translated_text"] = (
                            "A listagem completa é montada no laboratório (veja a seção <i>Montando sistemas multiagentes</i>)."
                        )
                bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                sync_rep = synchronize_book_titles(tmp_book, auto_fix=True)
                self.assertGreaterEqual(sync_rep["toc_json_updates_count"], 3)
                self.assertGreaterEqual(sync_rep.get("prose_xref_updates_count", 0), 1)

                toc_after = json.loads((pdir / "toc.json").read_text(encoding="utf-8"))
                self.assertEqual(toc_after[0]["title_pt_br"], "Capa")
                self.assertEqual(toc_after[1]["title_pt_br"], "Capítulo 1: Sistemas multiagentes de trading")
                self.assertEqual(toc_after[2]["title_pt_br"], "1.1 Construindo o sistema multiagente")
                # O Apêndice B órfão permaneceu sem tradução
                self.assertFalse(toc_after[3]["title_pt_br"])

                bdata_after = json.loads(bpath.read_text(encoding="utf-8"))
                p3_prose = next(b["translated_text"] for b in bdata_after["blocks"] if b["page"] == 3)
                self.assertIn("<i>Construindo o sistema multiagente</i>", p3_prose)

                toc_qa = audit_toc_bookmarks(tmp_book)
                self.assertEqual(toc_qa["untranslated_bookmarks_count"], 1)

                # Certify deve bloquear enquanto existir favorito lateral em inglês sem tradução no toc.json
                failed_cert = certify_project(tmp_book, output_path=out_pdf, scan_rendered_images=False, generate_proofs=False)
                self.assertEqual(failed_cert["status"], "FAILED")
                self.assertIn("untranslated_toc_bookmarks", failed_cert["blocking_gates"])

                # Traduzindo o último favorito do toc.json, certify aprova com selo CERTIFIED!
                toc_after[3]["title_pt_br"] = "Apêndice B: Lista de auditoria regulatória"
                (pdir / "toc.json").write_text(json.dumps(toc_after, indent=2, ensure_ascii=False), encoding="utf-8")
                ok_cert = certify_project(tmp_book, output_path=out_pdf, scan_rendered_images=False, generate_proofs=False)
                self.assertEqual(ok_cert["status"], "CERTIFIED", f"Certificação deveria aprovar após traduzir TOC: {ok_cert}")
            finally:
                shutil.rmtree(pdir, ignore_errors=True)

    def test_02_partition_preserves_cross_page_stitch_in_same_batch(self) -> None:
        blocks = []
        # Preenche página 1 e página 2 até exatamente DEFAULT_BATCH_MAX_BLOCKS blocos
        half = DEFAULT_BATCH_MAX_BLOCKS - 2
        for idx in range(half):
            blocks.append(
                {
                    "id": f"p001_b{idx:03d}",
                    "page": 1,
                    "type": "PROSE",
                    "bbox": [70, 80 + (idx % 20) * 20, 480, 96 + (idx % 20) * 20],
                    "font_size": 10.5,
                    "orig_line_count": 1,
                    "source_text": f"Complete standalone paragraph number {idx} on page one.",
                    "translated_text": "",
                }
            )
        blocks.append(
            {
                "id": "p002_b001",
                "page": 2,
                "type": "PROSE",
                "bbox": [70, 90, 480, 110],
                "font_size": 10.5,
                "orig_line_count": 1,
                "source_text": "First paragraph on page two finishes normally.",
                "translated_text": "",
            }
        )
        blocks.append(
            {
                "id": "p002_b002",
                "page": 2,
                "type": "PROSE",
                "bbox": [70, 560, 480, 590],
                "font_size": 10.5,
                "orig_line_count": 2,
                "source_text": "The primary goal of backtesting is not immediate alpha generation, but to provide a",
                "translated_text": "",
            }
        )
        blocks.append(
            {
                "id": "p003_b001",
                "page": 3,
                "type": "PROSE",
                "bbox": [70, 80, 480, 110],
                "font_size": 10.5,
                "orig_line_count": 2,
                "source_text": "reproducible framework for evaluating risk controls across market cycles.",
                "translated_text": "",
            }
        )
        _enrich_blocks_with_context_and_cross_page_stitch(blocks)
        self.assertIn("cross_page_stitch", blocks[-2])
        self.assertEqual(blocks[-2]["cross_page_stitch"]["continues_to_block_id"], "p003_b001")

        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            meta = partition_and_save_batches(blocks, bdir, candidate_terms=[])
            # Página 2 e página 3 devem ter ficado juntas no mesmo lote por causa do cross_page_stitch ativo!
            p2_batches = [m["file"] for m in meta if 2 in m["pages"]]
            p3_batches = [m["file"] for m in meta if 3 in m["pages"]]
            self.assertEqual(p2_batches, p3_batches, f"Páginas 2 e 3 com frase dividida foram separadas: {meta}")

    def test_03_cross_page_stitch_validator_heals_2letter_dups_periods_mid_caps_and_flags_gender_mismatch(self) -> None:
        tmp_book = "_test_cross_page_stitch_qa_tmp"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        shutil.rmtree(pdir, ignore_errors=True)
        bdir.mkdir(parents=True, exist_ok=True)
        try:
            (pdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "book_id": tmp_book,
                        "source_pdf": str(pdir / "dummy.pdf"),
                        "total_pages": 8,
                        "extracted_page_range": [1, 8],
                    }
                ),
                encoding="utf-8",
            )
            batch_payload = {
                "batch_id": 1,
                "blocks": [
                    # Par 1: preposição de 2 letras ("de" + "de") repetida na virada -> autocura em disco!
                    {
                        "id": "p001_b001",
                        "page": 1,
                        "type": "PROSE",
                        "bbox": [60, 560, 480, 585],
                        "orig_line_count": 2,
                        "target_char_budget": 95,
                        "protected_tokens": {},
                        "cross_page_stitch": {
                            "role": "sentence_start_on_prev_page",
                            "continues_to_block_id": "p002_b001",
                        },
                        "source_text": "Portfolio resilience depends directly on",
                        "translated_text": "A resiliência da carteira depende diretamente de",
                    },
                    {
                        "id": "p002_b001",
                        "page": 2,
                        "type": "PROSE",
                        "bbox": [60, 80, 480, 105],
                        "orig_line_count": 2,
                        "target_char_budget": 95,
                        "protected_tokens": {},
                        "cross_page_stitch": {
                            "role": "sentence_end_on_next_page",
                            "continued_from_block_id": "p001_b001",
                        },
                        "source_text": "multiple uncorrelated liquidity sources.",
                        "translated_text": "de múltiplas fontes descorrelacionadas de liquidez.",
                    },
                    # Par 2: ponto final precoce ("oferecer um.") + maiúscula indevida ("Arcabouço") -> autocura!
                    {
                        "id": "p003_b001",
                        "page": 3,
                        "type": "PROSE",
                        "bbox": [60, 560, 480, 585],
                        "orig_line_count": 2,
                        "target_char_budget": 95,
                        "protected_tokens": {},
                        "cross_page_stitch": {
                            "role": "sentence_start_on_prev_page",
                            "continues_to_block_id": "p004_b001",
                        },
                        "source_text": "The purpose of backtesting is to offer a",
                        "translated_text": "O objetivo do backtest é oferecer um.",
                    },
                    {
                        "id": "p004_b001",
                        "page": 4,
                        "type": "PROSE",
                        "bbox": [60, 80, 480, 105],
                        "orig_line_count": 2,
                        "target_char_budget": 95,
                        "protected_tokens": {},
                        "cross_page_stitch": {
                            "role": "sentence_end_on_next_page",
                            "continued_from_block_id": "p003_b001",
                        },
                        "source_text": "reproducible framework for risk validation.",
                        "translated_text": "Arcabouço reproduzível para validação de risco.",
                    },
                    # Par 3: discordância de gênero ("um" + "estrutura") -> alerta MQM Fluency/CrossPageStitch!
                    {
                        "id": "p005_b001",
                        "page": 5,
                        "type": "PROSE",
                        "bbox": [60, 560, 480, 585],
                        "orig_line_count": 2,
                        "target_char_budget": 95,
                        "protected_tokens": {},
                        "cross_page_stitch": {
                            "role": "sentence_start_on_prev_page",
                            "continues_to_block_id": "p006_b001",
                        },
                        "source_text": "We therefore design a",
                        "translated_text": "Por isso projetamos um",
                    },
                    {
                        "id": "p006_b001",
                        "page": 6,
                        "type": "PROSE",
                        "bbox": [60, 80, 480, 105],
                        "orig_line_count": 2,
                        "target_char_budget": 95,
                        "protected_tokens": {},
                        "cross_page_stitch": {
                            "role": "sentence_end_on_next_page",
                            "continued_from_block_id": "p005_b001",
                        },
                        "source_text": "modular evaluation architecture.",
                        "translated_text": "arquitetura modular de avaliação.",
                    },
                ],
            }
            bpath = bdir / "batch_001.json"
            bpath.write_text(json.dumps(batch_payload, ensure_ascii=False, indent=2), encoding="utf-8")

            rep = verify_single_batch(tmp_book, "batch_001.json", auto_fix=True, strict=True)
            saved = json.loads(bpath.read_text(encoding="utf-8"))
            by_id = {b["id"]: b["translated_text"] for b in saved["blocks"]}

            # 1) "de" duplicado removido e gravado no disco!
            self.assertEqual(by_id["p002_b001"], "múltiplas fontes descorrelacionadas de liquidez.")
            # 2) Ponto final precoce removido e "Arcabouço" convertido para minúscula "arcabouço"!
            self.assertEqual(by_id["p003_b001"], "O objetivo do backtest é oferecer um")
            self.assertEqual(by_id["p004_b001"], "arcabouço reproduzível para validação de risco.")
            # 3) Discordância "um" + "arquitetura" enfileirada na mqm_refine_queue!
            mqm_cats = [m["mqm_category"] for m in rep["mqm_refine_queue"]]
            self.assertIn("Fluency/CrossPageStitch", mqm_cats)

            # E `verify_project` também persiste autocura de costura entre lotes distintos!
            ver_rep = verify_project(tmp_book, auto_fix_pt_br=True, render_sample_pages=False)
            self.assertGreaterEqual(len(ver_rep["cross_page_stitch_warnings"]), 1)
        finally:
            shutil.rmtree(pdir, ignore_errors=True)

    def test_04_index_order_auditor_detects_unsorted_english_order_index_and_passes_after_sort_index(self) -> None:
        tmp_book = "_test_index_auditor_tmp"
        pdir = WORK_DIR / tmp_book
        bdir = pdir / "batches"
        shutil.rmtree(pdir, ignore_errors=True)
        bdir.mkdir(parents=True, exist_ok=True)
        try:
            (pdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "book_id": tmp_book,
                        "source_pdf": str(pdir / "dummy.pdf"),
                        "total_pages": 3,
                        "extracted_page_range": [1, 3],
                    }
                ),
                encoding="utf-8",
            )
            # Página 3 é um Índice Remissivo de 2 colunas traduzido, mas ainda na ordem do inglês:
            # Equities -> Ações, Memory -> Memória, Portfolio -> Carteira, Risk -> Risco, Search tree -> Árvore de busca!
            idx_blocks = [
                {
                    "id": "p003_hdr",
                    "page": 3,
                    "type": "PROSE",
                    "bbox": [66, 70, 220, 94],
                    "font_size": 18.0,
                    "bold": True,
                    "orig_line_count": 1,
                    "source_text": "Index",
                    "translated_text": "Índice",
                },
                {
                    "id": "p003_e1",
                    "page": 3,
                    "type": "PROSE",
                    "bbox": [66, 120, 240, 132],
                    "font_size": 8.8,
                    "orig_line_count": 1,
                    "source_text": "Equities, 12, 45",
                    "translated_text": "Ações, 12, 45",
                },
                {
                    "id": "p003_e2",
                    "page": 3,
                    "type": "PROSE",
                    "bbox": [66, 140, 240, 152],
                    "font_size": 8.8,
                    "orig_line_count": 1,
                    "source_text": "Memory, 34",
                    "translated_text": "Memória, 34",
                },
                {
                    "id": "p003_e3",
                    "page": 3,
                    "type": "PROSE",
                    "bbox": [66, 160, 240, 172],
                    "font_size": 8.8,
                    "orig_line_count": 1,
                    "source_text": "Portfolio, 56",
                    "translated_text": "Carteira, 56",
                },
                {
                    "id": "p003_e4",
                    "page": 3,
                    "type": "PROSE",
                    "bbox": [280, 120, 455, 132],
                    "font_size": 8.8,
                    "orig_line_count": 1,
                    "source_text": "Risk controls, 78",
                    "translated_text": "Controles de risco, 78",
                },
                {
                    "id": "p003_e5",
                    "page": 3,
                    "type": "PROSE",
                    "bbox": [280, 140, 455, 152],
                    "font_size": 8.8,
                    "orig_line_count": 1,
                    "source_text": "Search tree, 92",
                    "translated_text": "Árvore de busca, 92",
                },
                {
                    "id": "p003_e6",
                    "page": 3,
                    "type": "PROSE",
                    "bbox": [280, 160, 455, 172],
                    "font_size": 8.8,
                    "orig_line_count": 1,
                    "source_text": "Volatility, 104",
                    "translated_text": "Volatilidade, 104",
                },
            ]
            (bdir / "batch_001.json").write_text(
                json.dumps({"batch_id": 1, "blocks": idx_blocks}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            before_qa = audit_project_index_order_pt_br(load_all_project_blocks(tmp_book))
            self.assertTrue(before_qa["has_index"])
            self.assertEqual(before_qa["status"], "UNSORTED")
            self.assertGreaterEqual(before_qa["out_of_order_count"], 2)

            sort_res = sort_project_index_pt_br(tmp_book)
            self.assertEqual(sort_res["status"], "SORTED")

            after_qa = audit_project_index_order_pt_br(load_all_project_blocks(tmp_book))
            self.assertEqual(after_qa["status"], "PASSED", f"Índice deveria aprovar após sort-index: {after_qa}")
            self.assertEqual(after_qa["out_of_order_count"], 0)
        finally:
            shutil.rmtree(pdir, ignore_errors=True)

    def test_05_auto_incremental_page_fingerprint_rebuild_recompiles_only_dirty_pages_and_respects_full_flag(self) -> None:
        tmp_book = "_test_auto_dirty_pages_tmp"
        pdir = WORK_DIR / tmp_book
        shutil.rmtree(pdir, ignore_errors=True)
        with tempfile.TemporaryDirectory() as td:
            src_pdf = Path(td) / "dirty_src.pdf"
            out_pdf = Path(td) / "dirty_out.pdf"
            doc = pymupdf.open()
            for idx, en_line in enumerate(
                [
                    "Page one introduces quantitative portfolio construction.",
                    "Page two analyzes drawdown limits across market regimes.",
                    "Page three summarizes execution slippage benchmarks.",
                ],
                start=1,
            ):
                p = doc.new_page(width=595, height=842)
                p.insert_text((72, 120), en_line, fontname="helv", fontsize=11)
            doc.save(str(src_pdf))
            doc.close()

            try:
                with redirect_stdout(io.StringIO()):
                    cli.cmd_extract(
                        argparse.Namespace(
                            pdf_path=str(src_pdf),
                            book_id=tmp_book,
                            pages=None,
                            chapter=None,
                            vision=False,
                            no_vision=True,
                        )
                    )

                bpath = pdir / "batches" / "batch_001.json"
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                pt_lines = [
                    "A página um introduz a construção quantitativa de carteiras.",
                    "A página dois analisa limites de perda em regimes de mercado.",
                    "A página três resume referenciais de custo de execução.",
                ]
                for blk, pt_txt in zip(bdata["blocks"], pt_lines):
                    blk["translated_text"] = pt_txt
                bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                # 1) Primeiro build -> completo (incremental == False), grava page_fingerprints
                b1_buf = io.StringIO()
                with redirect_stdout(b1_buf):
                    cli.cmd_build(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(out_pdf),
                            pages=None,
                            chunk_size=0,
                            bilingual=False,
                            theme=None,
                            strict=True,
                            full=False,
                        )
                    )
                b1_res = json.loads(b1_buf.getvalue())
                self.assertFalse(b1_res["incremental"])

                # 2) Segundo build sem alterações -> auto_incremental_noop (0 páginas sujas!)
                b2_buf = io.StringIO()
                with redirect_stdout(b2_buf):
                    cli.cmd_build(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(out_pdf),
                            pages=None,
                            chunk_size=0,
                            bilingual=False,
                            theme=None,
                            strict=True,
                            full=False,
                        )
                    )
                b2_res = json.loads(b2_buf.getvalue())
                self.assertTrue(b2_res["incremental"])
                self.assertTrue(b2_res.get("auto_incremental"))
                self.assertEqual(b2_res["only_pages"], [])

                # 3) Edita APENAS o texto da página 2 e roda cmd_build sem --pages -> recompila automaticamente apenas [2]!
                bdata = json.loads(bpath.read_text(encoding="utf-8"))
                for blk in bdata["blocks"]:
                    if int(blk["page"]) == 2:
                        blk["translated_text"] = "A página dois revisa limites rigorosos de drawdown institucional."
                bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

                b3_buf = io.StringIO()
                with redirect_stdout(b3_buf):
                    cli.cmd_build(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(out_pdf),
                            pages=None,
                            chunk_size=0,
                            bilingual=False,
                            theme=None,
                            strict=True,
                            full=False,
                        )
                    )
                b3_res = json.loads(b3_buf.getvalue())
                self.assertTrue(b3_res["incremental"])
                self.assertTrue(b3_res.get("auto_incremental"))
                self.assertEqual(b3_res["only_pages"], [2])

                with pymupdf.open(str(out_pdf)) as cdoc:
                    p1_txt = cdoc[0].get_text("text")
                    p2_txt = cdoc[1].get_text("text")
                    p3_txt = cdoc[2].get_text("text")
                self.assertIn("construção quantitativa", p1_txt)
                self.assertIn("drawdown institucional", p2_txt)
                self.assertIn("custo de execução", p3_txt)

                # 4) `--full` força build completo do zero mesmo sem páginas sujas
                b4_buf = io.StringIO()
                with redirect_stdout(b4_buf):
                    cli.cmd_build(
                        argparse.Namespace(
                            book_id=tmp_book,
                            output=str(out_pdf),
                            pages=None,
                            chunk_size=0,
                            bilingual=False,
                            theme=None,
                            strict=True,
                            full=True,
                        )
                    )
                b4_res = json.loads(b4_buf.getvalue())
                self.assertFalse(b4_res["incremental"])
            finally:
                shutil.rmtree(pdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
