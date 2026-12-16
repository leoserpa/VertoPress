"""Testes unitários para detecção de inglês residual via `lingua` e fluxo `vertopress fix-residual`."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf

from src.proof_sheet import select_high_density_proof_pages
from src.residual_fixer import apply_residual_queue, scan_and_extract_residual_blocks
from src.verifier import audit_project_quality, verify_single_batch
from src.verifier_linguistics import check_inline_math_invariance
from src.verifier_pdf_scans import scan_compiled_pdf_for_residual_english


class TestResidualFixer(unittest.TestCase):
    def test_lingua_detects_short_english_phrases_in_dark_and_green_boxes(self):
        """Frases curtas (3-4 palavras) em inglês sem stopwords óbvias devem ser detectadas via lingua, sem falsos positivos em PT-BR."""
        doc = pymupdf.open()
        p1 = doc.new_page(width=540, height=720)
        # Caixa escura com frase curta em inglês (4 palavras) e frase em PT-BR (mistura)
        p1.draw_rect(pymupdf.Rect(72, 60, 460, 180), fill=(0.16, 0.17, 0.21), color=None)
        white = (0.97, 0.97, 0.95)
        p1.insert_text((82, 90), '"Strong performance emerging markets",', fontname="cour", fontsize=8.5, color=white)
        p1.insert_text((82, 115), '"Forte desempenho em mercados emergentes"', fontname="cour", fontsize=8.5, color=white)

        # Página 2: 100% PT-BR + comandos shell e listas literais Python -> 0 detecções
        p2 = doc.new_page(width=540, height=720)
        p2.draw_rect(pymupdf.Rect(72, 60, 460, 180), fill=(0.16, 0.17, 0.21), color=None)
        p2.insert_text((82, 90), '"Receita subiu 6% ano contra ano",', fontname="cour", fontsize=8.5, color=white)
        p2.insert_text((82, 110), "pip install openai-agents", fontname="cour", fontsize=8.5, color=white)
        p2.insert_text((82, 130), '"Store, Apple Music, Apple Pay e nuvem.",', fontname="cour", fontsize=8.5, color=white)
        p2.draw_rect(pymupdf.Rect(72, 220, 460, 320), fill=(0.97, 0.97, 0.97), color=None)
        green = (0x50 / 255.0, 0xA1 / 255.0, 0x4F / 255.0)
        p2.insert_text((82, 250), "Passos a seguir:", fontname="cour", fontsize=8.5, color=green)
        p2.insert_text((82, 270), "['Gross Margin', 'Operating Margin', 'Net Margin']", fontname="cour", fontsize=8.5, color=green)

        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "lingua_check.pdf"
            doc.save(str(pdf_path))
            doc.close()

            res = scan_compiled_pdf_for_residual_english(pdf_path)
            self.assertIn(1, res["dark_box_pages"])
            self.assertIn(1, res["mixed_box_pages"])
            self.assertNotIn(2, res["dark_box_pages"])
            self.assertNotIn(2, res["colored_prompt_pages"])
            self.assertNotIn(2, res["mixed_box_pages"])

    def test_fix_residual_scan_extract_and_apply_closed_loop(self):
        """Valida ciclo fechado completo: scan -> --extract -> bloqueio PENDING_TRANSLATION -> tradução -> --apply -> 0 páginas residuais."""
        with tempfile.TemporaryDirectory() as td:
            tmp_work = Path(td) / "work"
            book_id = "demo_residual_book"
            proj = tmp_work / book_id
            (proj / "batches").mkdir(parents=True)
            (proj / "images").mkdir(parents=True)

            # Cria PDF fonte e PDF compilado inicial onde a caixa escura ainda ficou em inglês
            src_pdf = Path(td) / "source.pdf"
            out_pdf = Path(td) / "output_pt.pdf"

            doc = pymupdf.open()
            page = doc.new_page(width=540, height=720)
            page.insert_text((72, 70), "Here is the final response from the agent:", fontname="helv", fontsize=10.5, color=(0, 0, 0))
            page.draw_rect(pymupdf.Rect(72, 100, 468, 220), fill=(0.16, 0.17, 0.21), color=None)
            white = (0.97, 0.97, 0.95)
            page.insert_text((84, 125), "{", fontname="cour", fontsize=8.5, color=white)
            page.insert_text((84, 145), '  "summary": "The agent analyzed the portfolio and recommended defensive sectors.",', fontname="cour", fontsize=8.5, color=white)
            page.insert_text((84, 165), "}", fontname="cour", fontsize=8.5, color=white)
            doc.save(str(src_pdf))
            doc.save(str(out_pdf))
            doc.close()

            # Simula projeto já traduzido apenas na prosa principal (sem o campo JSON escuro)
            (proj / "manifest.json").write_text(
                json.dumps({"book_id": book_id, "source_pdf": str(src_pdf), "total_pages": 1}, ensure_ascii=False),
                encoding="utf-8",
            )
            (proj / "build_report.json").write_text(
                json.dumps({"output_pdf": str(out_pdf)}, ensure_ascii=False),
                encoding="utf-8",
            )
            (proj / "images_manifest.json").write_text(json.dumps({"images": []}), encoding="utf-8")
            (proj / "glossary.json").write_text(json.dumps({"terms": {}}), encoding="utf-8")
            (proj / "toc.json").write_text(json.dumps([]), encoding="utf-8")
            batch_path = proj / "batches" / "batch_001.json"
            batch_path.write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": "Here is the final response from the agent:",
                                "translated_text": "Aqui está a resposta final do agente:",
                                "orig_line_count": 1,
                                "source_char_count": 42,
                                "target_char_budget": 50,
                                "bbox": [72.0, 58.0, 320.0, 74.0],
                                "redact_bbox": [72.0, 58.0, 320.0, 74.0],
                                "font_category": "sans",
                                "orig_font_name": "Helvetica",
                                "font_size": 10.5,
                                "bold": False,
                                "italic": False,
                                "color": "#000000",
                                "align": "left",
                                "line_height": 1.2,
                                "first_line_indent": 0.0,
                                "protected_tokens": {},
                            }
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            with (
                mock.patch("src.residual_fixer.WORK_DIR", tmp_work),
                mock.patch("src.pdf_builder.WORK_DIR", tmp_work),
                mock.patch("src.verifier.WORK_DIR", tmp_work),
                mock.patch("src.image_editor.WORK_DIR", tmp_work),
                mock.patch("src.proof_sheet.WORK_DIR", tmp_work),
            ):
                # 1) Dry-run scan
                scan_dry = scan_and_extract_residual_blocks(book_id, extract=False)
                self.assertEqual(scan_dry["mode"], "scan")
                self.assertEqual(scan_dry["extractable_blocks_count"], 1)
                self.assertEqual(scan_dry["extractable_pages"], [1])
                self.assertFalse((proj / "residual_queue.json").exists())

                # 2) Extract
                ext = scan_and_extract_residual_blocks(book_id, extract=True)
                self.assertEqual(ext["mode"], "extract")
                self.assertEqual(ext["extractable_blocks_count"], 1)
                self.assertTrue((proj / "residual_queue.json").exists())

                # 3) Apply antes de traduzir deve bloquear com PENDING_TRANSLATION
                pending = apply_residual_queue(book_id, no_proof=True)
                self.assertEqual(pending["status"], "PENDING_TRANSLATION")
                self.assertEqual(pending["untranslated_count"], 1)

                # 4) Traduz o bloco enfileirado preservando tags <c>
                bdata = json.loads(batch_path.read_text(encoding="utf-8"))
                for blk in bdata["blocks"]:
                    if blk["id"].startswith("p001_r"):
                        blk["translated_text"] = (
                            '\u00a0\u00a0<c id="c1">"summary": "</c>'
                            'O agente analisou a carteira e recomendou setores defensivos.'
                            '<c id="c2">",</c>'
                        )
                batch_path.write_text(json.dumps(bdata, ensure_ascii=False, indent=2), encoding="utf-8")

                # 5) Apply pós-tradução emenda e zera o scanner de inglês residual
                applied = apply_residual_queue(book_id, no_proof=True)
                self.assertEqual(applied["status"], "APPLIED")
                self.assertEqual(applied["patched_pages"], [1])
                self.assertEqual(applied["scan_before"]["pages_count"], 1)
                self.assertEqual(applied["scan_after"]["pages_count"], 0)

    def test_inline_math_invariance_catches_translated_variables_and_missing_symbols(self):
        """check_inline_math_invariance deve alertar símbolos/variáveis matemáticas corrompidas sem falsos positivos em prosa normal."""
        src = "We compute P(A|B) and E[R_t] using risk-free rate R_f with volatility σ and sum ∑ over i."
        good_trn = "Calculamos P(A | B) e E[R_t] usando a taxa livre de risco R_f com volatilidade σ e soma ∑ sobre i."
        bad_trn = "Calculamos P(Evento|Dado) e E[Retorno] usando a taxa livre de risco R_livre com volatilidade sigma."

        self.assertEqual(check_inline_math_invariance(src, good_trn), [])
        bad_warns = check_inline_math_invariance(src, bad_trn)
        self.assertGreaterEqual(len(bad_warns), 3)
        joined = " ".join(bad_warns)
        self.assertIn("σ", joined)
        self.assertIn("∑", joined)
        self.assertIn("P(A|B)", joined)
        self.assertIn("R_f", joined)

        # Prosa normal com parênteses (ex.: f(example)) ou tags <c>/<m> não deve gerar falso positivo
        prose_src = 'See notes P(example) and <m id="m1">E[X]</m> in <c id="c1">user_id</c>.'
        prose_trn = 'Veja notas P(exemplo) e <m id="m1">E[X]</m> em <c id="c1">user_id</c>.'
        self.assertEqual(check_inline_math_invariance(prose_src, prose_trn), [])

    def test_proof_sheet_stratified_includes_mixed_box_pages_and_audit_strict_residual(self):
        """proof-sheet --stratified deve incluir mixed_box_pages automaticamente e audit --strict-residual deve bloquear."""
        with tempfile.TemporaryDirectory() as td:
            tmp_work = Path(td) / "work"
            book_id = "demo_mixed_audit"
            proj = tmp_work / book_id
            (proj / "batches").mkdir(parents=True)
            (proj / "images").mkdir(parents=True)

            src_pdf = Path(td) / "src.pdf"
            out_pdf = Path(td) / "out.pdf"
            doc = pymupdf.open()
            for idx in range(1, 5):
                pg = doc.new_page(width=540, height=720)
                pg.insert_text((72, 72), f"Page {idx} normal text", fontname="helv", fontsize=10.5)
                if idx == 3:
                    pg.draw_rect(pymupdf.Rect(72, 120, 460, 220), fill=(0.16, 0.17, 0.21), color=None)
                    white = (0.97, 0.97, 0.95)
                    pg.insert_text((82, 150), '"Strong performance emerging markets",', fontname="cour", fontsize=8.5, color=white)
                    pg.insert_text((82, 175), '"Forte desempenho em mercados emergentes"', fontname="cour", fontsize=8.5, color=white)
            doc.save(str(src_pdf))
            doc.save(str(out_pdf))
            doc.close()

            (proj / "manifest.json").write_text(
                json.dumps({"book_id": book_id, "source_pdf": str(src_pdf), "total_pages": 4, "extracted_page_range": [1, 4]}),
                encoding="utf-8",
            )
            (proj / "build_report.json").write_text(json.dumps({"output_pdf": str(out_pdf)}), encoding="utf-8")
            (proj / "images_manifest.json").write_text(json.dumps({"images": []}), encoding="utf-8")
            (proj / "glossary.json").write_text(json.dumps({"terms": {}}), encoding="utf-8")
            (proj / "toc.json").write_text(json.dumps([]), encoding="utf-8")

            batch_path = proj / "batches" / "batch_001.json"
            batch_path.write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": f"p00{i}_b001",
                                "page": i,
                                "type": "PROSE",
                                "source_text": f"Page {i} normal text with P(A|B).",
                                "translated_text": f"Texto normal da página {i} com P(A|B)." if i != 2 else f"Texto normal da página {i} com P(Evento|Dado).",
                                "orig_line_count": 1,
                                "source_char_count": 32,
                                "target_char_budget": 50,
                                "bbox": [72.0, 60.0, 320.0, 76.0],
                                "redact_bbox": [72.0, 60.0, 320.0, 76.0],
                                "font_category": "sans",
                                "orig_font_name": "Helvetica",
                                "font_size": 10.5,
                                "bold": False,
                                "italic": False,
                                "color": "#000000",
                                "align": "left",
                                "line_height": 1.2,
                                "first_line_indent": 0.0,
                                "protected_tokens": {},
                            }
                            for i in range(1, 5)
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            with (
                mock.patch("src.proof_sheet.WORK_DIR", tmp_work),
                mock.patch("src.pdf_builder.WORK_DIR", tmp_work),
                mock.patch("src.verifier.WORK_DIR", tmp_work),
                mock.patch("src.image_auditor.WORK_DIR", tmp_work),
            ):
                # 1) check-batch captura a fórmula alterada na página 2
                chk = verify_single_batch(book_id, "batch_001.json", auto_fix=False)
                self.assertEqual(chk["math_invariance_warnings_count"], 1)
                self.assertEqual(chk["math_invariance_warnings"][0]["id"], "p002_b001")

                # 2) proof-sheet --stratified puxa automaticamente a página 3 (mixed_box_pages)
                picked = select_high_density_proof_pages(book_id, max_pages=4, stratified=True, translated_pdf_path=out_pdf)
                self.assertIn(3, picked)

                # 3) audit com fail_on_mixed_boxes=False alerta mas não falha por mixed_box; True reprova
                aud_soft = audit_project_quality(book_id, strict_compiled_pdf=True, fail_on_mixed_boxes=False)
                self.assertEqual(aud_soft["compiled_pdf_qa"]["mixed_box_pages_count"], 1)
                self.assertTrue(aud_soft["compiled_pdf_qa"]["residual_english_alert"])
                self.assertIn("fix-residual", aud_soft["compiled_pdf_qa"]["recommended_action"])

                aud_strict = audit_project_quality(book_id, strict_compiled_pdf=True, fail_on_mixed_boxes=True)
                self.assertEqual(aud_strict["status"], "FAILED")

    def test_layout_doctor_preflight_does_not_merge_heading_into_lowercase_body(self):
        """doctor --preflight jamais deve fundir título em negrito/maior com parágrafo regular iniciado em minúscula."""
        from src.layout_doctor import diagnose_and_heal_project_layout

        with tempfile.TemporaryDirectory() as td:
            tmp_work = Path(td) / "work"
            book_id = "demo_heading_merge"
            proj = tmp_work / book_id
            (proj / "batches").mkdir(parents=True)
            (proj / "manifest.json").write_text(
                json.dumps({"book_id": book_id, "source_pdf": "", "total_pages": 1}),
                encoding="utf-8",
            )
            batch_path = proj / "batches" / "batch_001.json"
            batch_path.write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": "smolagents (Hugging Face): Minimalist code-first agents",
                                "translated_text": "",
                                "bbox": [72.0, 256.22, 435.32, 276.45],
                                "font_size": 14.0,
                                "bold": True,
                                "first_line_indent": 0.0,
                                "context_hint": {"layout_role": "heading"},
                            },
                            {
                                "id": "p001_b002",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": "<b>smolagents</b> is Hugging Face's lightweight framework.",
                                "translated_text": "",
                                "bbox": [72.0, 278.3, 463.1, 310.0],
                                "font_size": 10.5,
                                "bold": False,
                                "first_line_indent": 0.0,
                                "context_hint": {"layout_role": "body_prose"},
                            },
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            with mock.patch("src.layout_doctor.WORK_DIR", tmp_work):
                rep = diagnose_and_heal_project_layout(book_id, auto_fix=True, preflight=True)
                self.assertEqual(rep["preflight_merged_splits"], [])
            after = json.loads(batch_path.read_text(encoding="utf-8"))
            self.assertEqual(after["blocks"][0]["source_text"], "smolagents (Hugging Face): Minimalist code-first agents")
            self.assertEqual(after["blocks"][1]["translated_text"], "")

    def test_dark_console_output_and_page_split_json_kv_extract_prose_safely(self):
        """Caixas escuras de console ([Tool: ...] / [token usage]) e JSON KV quebrado entre páginas devem extrair prosa mantendo logs/chaves travados."""
        from collections import defaultdict
        from src.pdf_extractor import _extract_single_page_blocks

        doc = pymupdf.open()
        p1 = doc.new_page(width=540, height=720)
        p1.draw_rect(pymupdf.Rect(72, 100, 468, 280), fill=(0.16, 0.17, 0.21), color=None)
        white = (0.97, 0.97, 0.95)
        y = 120
        for line in (
            "Task: Compare Apple (AAPL) and JPMorgan (JPM) on P/E ratios...",
            "============================================================",
            "[Tool: get_stock_data] args={'ticker': 'AAPL'}",
            "[Agent Response]",
            "Summary",
            "- Apple (AAPL): price $195.30, EPS $6.67 → P/E = 29.28.",
            "- AAPL trades at ~29.3× trailing earnings; JPM at ~11.8×.",
            "[token usage] input=1,293 output=1,512 total=2,805",
        ):
            p1.insert_text((82, y), line, fontname="cour", fontsize=8.0, color=white)
            y += 14

        p2 = doc.new_page(width=540, height=720)
        p2.draw_rect(pymupdf.Rect(72, 100, 468, 220), fill=(0.16, 0.17, 0.21), color=None)
        y = 120
        for line in (
            "{",
            '  "aapl_pe": 29.28,',
            '  "memo": "Summary: Apple (AAPL) trades at a P/E of 29.28x',
            "    versus JPMorgan (JPM) at 11.79x. AAPL's higher multiple",
            "    reflects growth expectations and franchise premium; JPM's",
        ):
            p2.insert_text((82, y), line, fontname="cour", fontsize=8.0, color=white)
            y += 14

        blks1 = _extract_single_page_blocks(doc[0], 1, {}, defaultdict(int))
        texts1 = " || ".join(b["source_text"] for b in blks1)
        self.assertIn("Compare Apple", texts1)
        self.assertIn("Agent Response", texts1)
        self.assertIn("trailing earnings", texts1)
        self.assertNotIn("get_stock_data", texts1)
        self.assertNotIn("token usage", texts1)

        blks2 = _extract_single_page_blocks(doc[1], 2, {}, defaultdict(int))
        memo_blks = [b for b in blks2 if "Summary: Apple" in b["source_text"]]
        self.assertEqual(len(memo_blks), 1)
        self.assertEqual(memo_blks[0]["protected_tokens"].get("c1"), '"memo": "')
        doc.close()

    def test_green_prompt_templates_with_brackets_comparisons_and_dividers_extract_cleanly(self):
        """Templates de prompt em verde com `[2-3 sentences: ...]`, `<title>`, `>2.0`, `<1.0`, cabeçalhos ALL-CAPS e divisores `═══` devem extrair prosa preservando código/divisores."""
        from collections import defaultdict
        from src.pdf_extractor import _extract_single_page_blocks

        doc = pymupdf.open()
        p = doc.new_page(width=540, height=720)
        p.draw_rect(pymupdf.Rect(72, 60, 468, 420), fill=(0.97, 0.97, 0.97), color=None)
        green = (0x50 / 255.0, 0xA1 / 255.0, 0x4F / 255.0)
        dark = (0x38 / 255.0, 0x3A / 255.0, 0x42 / 255.0)
        y = 82
        p.insert_text((82, y), 'PROMPT = """', fontname="cour", fontsize=8.0, color=dark)
        y += 14
        for line in (
            "EXECUTIVE SUMMARY",
            "------------------------------------",
            "[2-3 sentences: what does this company do,",
            "and what is the single most important thing.]",
            "- Debt/Equity: >2.0 is high leverage territory",
            "- Current Ratio: <1.0 means liabilities exceed assets",
            "- RAW NEWS SOURCES: List every article [N] <title> -- <publisher> (<published_at>) | <sentiment>",
        ):
            p.insert_text((82, y), line, fontname="cour", fontsize=8.0, color=green)
            y += 14
        p.insert_text((82, y), '"""', fontname="cour", fontsize=8.0, color=dark)

        blks = _extract_single_page_blocks(doc[0], 1, {}, defaultdict(int))
        texts = " || ".join(b["source_text"] for b in blks)
        self.assertIn("EXECUTIVE SUMMARY", texts)
        self.assertIn("what does this company do", texts)
        self.assertIn("high leverage territory", texts)
        self.assertIn("liabilities exceed assets", texts)
        self.assertIn("RAW NEWS", texts)
        self.assertNotIn("------------------------------------", texts)
        doc.close()

    def test_dark_box_python_dicts_compact_json_and_md_blockquote_extract_safely(self):
        """Caixas escuras com dicts Python (`[{'name': ..., 'rationale': ...}]`), JSON compacto (`[{"score":7,"reasoning":"..."}]`) e citações Markdown (`> `, `###✅`) devem extrair prosa com sintaxe travada em `<c>`."""
        from collections import defaultdict
        from src.pdf_extractor import _extract_single_page_blocks

        doc = pymupdf.open()
        p = doc.new_page(width=540, height=720)
        p.draw_rect(pymupdf.Rect(72, 60, 468, 380), fill=(0.16, 0.17, 0.21), color=None)
        white = (0.97, 0.97, 0.95)
        y = 82
        for line in (
            "###✅ Bottom Line Recommendation",
            "> **AAPL appears moderately overvalued relative to the sector.**",
            "=== FNOLAgent ===",
            "Parsed 4 documents. Front bumper + headlight damage.",
            "[{'name': 'Buy NVDA Weekly Put Options', 'rationale': 'Direct single-name protection against an adverse earnings move.'},",
            '[{"score":7,"reasoning":"Protection (7/10): The 95/80 put spread provides meaningful downside protection."}]',
        ):
            p.insert_text((82, y), line, fontname="cour", fontsize=7.5, color=white)
            y += 28

        blks = _extract_single_page_blocks(doc[0], 1, {}, defaultdict(int))
        texts = " || ".join(b["source_text"] for b in blks)
        self.assertIn("Bottom Line Recommendation", texts)
        self.assertIn("AAPL appears moderately overvalued", texts)
        self.assertIn("Parsed 4 documents", texts)
        self.assertNotIn("=== FNOLAgent ===", texts)
        self.assertIn("Buy NVDA Weekly Put Options", texts)
        self.assertIn("Direct single-name protection", texts)
        self.assertIn("Protection (7/10)", texts)
        # Chaves e sintaxe de dict/JSON devem estar protegidas em protected_tokens
        all_prot_vals = [v for b in blks for v in (b.get("protected_tokens") or {}).values()]
        self.assertTrue(any("'name':" in v for v in all_prot_vals))
        self.assertTrue(any('"score":7' in v for v in all_prot_vals))
        doc.close()

    def test_lingua_extract_safety_net_promotes_dark_prose_and_locks_code_and_telemetry(self):
        """Rede de segurança lingua no extract deve promover prosa em caixa escura (protegendo CamelCase e KEY=VAL em <c>) e manter shell, código, stack traces e telemetria travados."""
        from collections import defaultdict
        from src.pdf_extractor import _extract_single_page_blocks

        doc = pymupdf.open()
        p = doc.new_page(width=540, height=720)
        p.draw_rect(pymupdf.Rect(72, 50, 468, 420), fill=(0.16, 0.17, 0.21), color=None)
        white = (0.97, 0.97, 0.95)
        y = 74
        for line in (
            "Ratios extracted for AAPL. Handing off to the ProfitabilityAgent for scoring.",
            "[~250 words synthesizing fundamentals, ending with: ACTION=BUY; CONFIDENCE=68]",
            "pip install google-genai",
            "[ ] agent:OrchestratorAgent (9665 ms)",
            "[ ] tool:financial_data_analysis (3423 ms)",
            "total cost: $0.00255 verdict distribution: {'FAIRLY_VALUED': 5}",
            "def compute_sharpe(returns): return returns.mean()",
        ):
            p.insert_text((82, y), line, fontname="cour", fontsize=7.5, color=white)
            y += 32

        blks = _extract_single_page_blocks(doc[0], 1, {}, defaultdict(int))
        texts = " || ".join(b["source_text"] for b in blks)
        # Prosa real em inglês promovida com tokens técnicos protegidos em <c>
        self.assertIn("Handing off to the", texts)
        self.assertIn("synthesizing fundamentals", texts)
        all_prot_vals = [v for b in blks for v in (b.get("protected_tokens") or {}).values()]
        self.assertIn("ProfitabilityAgent", all_prot_vals)
        self.assertIn("ACTION=BUY", all_prot_vals)
        self.assertIn("CONFIDENCE=68", all_prot_vals)
        # Comandos shell, telemetria e código Python 100% travados
        self.assertNotIn("pip install", texts)
        self.assertNotIn("OrchestratorAgent", texts)
        self.assertNotIn("financial_data_analysis", texts)
        self.assertNotIn("FAIRLY_VALUED", texts)
        self.assertNotIn("compute_sharpe", texts)
        doc.close()

    def test_detect_residual_english_segments_catches_mixed_paragraph_without_false_positives(self):
        """detect_residual_english_segments deve pegar frase inglesa dentro de parágrafo PT-BR sem falso positivo em nomes de produtos ou citações."""
        from src.lang_detector import detect_residual_english_segments, is_lingua_available

        if not is_lingua_available():
            self.skipTest("lingua-language-detector indisponível")

        mixed = (
            "A análise fundamentalista resume o cenário atual. "
            "AAPL appears moderately overvalued relative to the Technology sector. "
            "Os múltiplos sugerem margem de segurança limitada."
        )
        hit = detect_residual_english_segments(mixed)
        self.assertIsNotNone(hit)
        self.assertTrue(hit.get("segment_level"))
        self.assertIn("overvalued", hit["excerpt"])

        clean_pt = (
            "No artigo “Attention Is All You Need”, os autores usam LangGraph, LlamaIndex e OpenAI Agents SDK "
            "para coordenar fluxos com <c id=\"c1\">get_income_statement(ticker)</c>."
        )
        self.assertIsNone(detect_residual_english_segments(clean_pt))

    def test_check_batch_strict_blocks_residual_english_echo_math_and_phantom_bold(self):
        """check-batch (strict=True) deve reprovar inglês residual misto, eco EN, matemática alterada e negrito fantasma extenso."""
        from unittest.mock import patch
        from src.verifier_linguistics import check_style_fidelity

        # 1) check_style_fidelity: negrito fantasma extenso = high; itálico curto de estrangeirismo = limpo
        st_high = check_style_fidelity(
            "Keep evidence short and specific for every metric.",
            "<b>Mantenha as evidências curtas e específicas para cada métrica.</b>",
        )
        self.assertTrue(any(f["kind"] == "phantom_bold_added" and f["severity"] == "high" for f in st_high))
        self.assertEqual(
            check_style_fidelity(
                "Compare the portfolio against the benchmark.",
                "Compare a carteira em relação ao <i>benchmark</i>.",
            ),
            [],
        )

        # 2) verify_single_batch strict=True reprova e expõe blocking_reasons; strict=False permite
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "strict_batch_book"
            bdir = tmp_work / book_id / "batches"
            bdir.mkdir(parents=True)
            bpath = bdir / "batch_001.json"
            bpath.write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": "We evaluate the Sharpe ratio carefully across regimes.",
                                "translated_text": "Avaliamos o cenário atual. The consistent premium across multiples remains too high for entry.",
                            },
                            {
                                "id": "p001_b002",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": "Keep evidence short and specific for every metric.",
                                "translated_text": "<b>Mantenha as evidências curtas e específicas para cada métrica.</b>",
                            },
                            {
                                "id": "p001_b003",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": "The variance formula uses Var(X) = E[X^2] - E[X]^2.",
                                "translated_text": "A fórmula da variância usa Variância(X) = E[X^2] - E[X]^2.",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with patch("src.verifier.WORK_DIR", tmp_work):
                rep_strict = verify_single_batch(book_id, "batch_001.json", auto_fix=False, strict=True)
                self.assertEqual(rep_strict["status"], "FAILED")
                reasons = " ".join(rep_strict["blocking_reasons"])
                self.assertIn("residual_english", reasons)
                self.assertIn("phantom_bold_high", reasons)
                self.assertIn("math_invariance", reasons)

                rep_lenient = verify_single_batch(book_id, "batch_001.json", auto_fix=False, strict=False)
                self.assertEqual(rep_lenient["status"], "PASSED")

    def test_monochrome_multiparagraph_docstring_extraction_and_doctest_lock(self):
        """Docstrings multi-parágrafo monocromáticas em caixa de código devem extrair todos os parágrafos de prosa travando código e doctests."""
        from collections import defaultdict
        from src.pdf_extractor import _extract_single_page_blocks

        doc = pymupdf.open()
        p = doc.new_page(width=540, height=720)
        p.draw_rect(pymupdf.Rect(72, 100, 468, 380), fill=(0.95, 0.95, 0.95), color=None)
        black = (0.1, 0.1, 0.1)
        lines = [
            (120, "class Node:"),
            (136, '    """A node in the LATS search tree.'),
            (168, "    state is a snapshot of the market after this action was applied."),
            (180, "    value is the running average of normalized evaluator scores."),
            (212, "    >>> node.update(0.5)"),
            (244, '    """'),
            (276, "    def __init__(self, state):"),
            (290, "        self.state = state"),
        ]
        for yy, txt in lines:
            p.insert_text((82, yy), txt, fontname="cour", fontsize=8.0, color=black)

        blks = _extract_single_page_blocks(doc[0], 1, {}, defaultdict(int))
        texts = " || ".join(b["source_text"] for b in blks)
        self.assertIn("A node in the LATS search tree.", texts)
        self.assertIn("snapshot of the market after this action was applied", texts)
        self.assertNotIn("class Node:", texts)
        self.assertNotIn(">>> node.update", texts)
        self.assertNotIn("def __init__", texts)
        doc.close()

    def test_residual_candidate_block_is_publisher_agnostic(self):
        """_is_residual_candidate_block deve aceitar paletas de qualquer editora sem cores hardcoded e ignorar prosa preta proporcional."""
        from src.residual_fixer import _is_residual_candidate_block

        self.assertTrue(_is_residual_candidate_block({"font_category": "mono", "color": "#000000", "type": "PROSE"}))
        self.assertTrue(_is_residual_candidate_block({"font_category": "serif", "color": "#2e7d32", "type": "PROSE"}))
        self.assertTrue(_is_residual_candidate_block({"font_category": "sans", "color": "#0066cc", "type": "PROSE"}))
        self.assertTrue(_is_residual_candidate_block({"font_category": "sans", "color": "#d4d4d4", "type": "PROSE"}))
        self.assertTrue(_is_residual_candidate_block({"font_category": "sans", "color": "#333333", "type": "CODE_COMMENT"}))
        self.assertFalse(_is_residual_candidate_block({"font_category": "serif", "color": "#1a1a1a", "type": "PROSE"}))
        self.assertFalse(_is_residual_candidate_block({"font_category": "sans", "color": "#000000", "type": "PROSE"}))

    def test_audit_defaults_to_blocking_mixed_boxes(self):
        """audit_project_quality deve ter fail_on_mixed_boxes=True por padrão para bloquear caixas mistas EN+PT-BR."""
        import inspect

        sig = inspect.signature(audit_project_quality)
        self.assertIs(sig.parameters["fail_on_mixed_boxes"].default, True)

    def test_omission_truncation_bullets_and_acronym_guards(self):
        """check_omission_and_truncation e check_acronym_invariance devem pegar truncamento, bullets perdidos e tickers ausentes sem falso positivo em equivalentes PT-BR."""
        from src.verifier_linguistics import check_acronym_invariance, check_omission_and_truncation

        src_long = (
            "The portfolio manager reviews quarterly earnings across all holdings. "
            "Each analyst submits an independent risk score with supporting evidence. "
            "Finally, the compliance officer verifies position limits before any trade executes."
        )
        # Tradução truncada (perdeu 2 frases e > 60% do tamanho)
        om_trunc = check_omission_and_truncation(
            src_long,
            "O gestor revisa os lucros trimestrais.",
        )
        kinds_trunc = {f["kind"] for f in om_trunc}
        self.assertIn("severe_truncation", kinds_trunc)
        self.assertIn("missing_sentences", kinds_trunc)

        # Tradução completa fiel -> 0 alertas
        om_ok = check_omission_and_truncation(
            src_long,
            "O gestor de carteira revisa os resultados trimestrais de todas as posições. "
            "Cada analista envia uma nota de risco independente com evidências de apoio. "
            "Por fim, o oficial de conformidade verifica os limites antes de executar qualquer ordem.",
        )
        self.assertEqual(om_ok, [])

        # Bullets perdidos
        om_bul = check_omission_and_truncation(
            "• First item\n• Second item\n• Third item",
            "Primeiro item, segundo item e terceiro item.",
        )
        self.assertTrue(any(f["kind"] == "missing_bullets" and f["severity"] == "high" for f in om_bul))

        # Acrônimos/tickers ausentes vs. equivalentes PT-BR aceitos (AI->IA, GDP->PIB, US->EUA)
        acr_miss = check_acronym_invariance(
            "Compare EBITDA margins for AAPL and MSFT using SEC filings via REST API.",
            "Compare as margens operacionais da Apple e da Microsoft usando registros oficiais.",
        )
        self.assertTrue(acr_miss)
        self.assertIn("EBITDA", acr_miss[0]["acronyms"])
        self.assertIn("AAPL", acr_miss[0]["acronyms"])

        acr_ok = check_acronym_invariance(
            "Modern AI systems track US GDP growth and ETF flows in real time.",
            "Sistemas modernos de IA acompanham o crescimento do PIB dos EUA e fluxos de ETF em tempo real.",
        )
        self.assertEqual(acr_ok, [])
        # Título todo em maiúsculas não deve disparar falso positivo de acrônimo
        self.assertEqual(
            check_acronym_invariance("EXECUTIVE SUMMARY OF RISK CONTROLS", "RESUMO EXECUTIVO DOS CONTROLES DE RISCO"),
            [],
        )

    def test_tear_mqm_queue_and_strict_block_on_omission_and_severe_judge(self):
        """check-batch (strict=True) deve bloquear truncamento severo e divergência severa do Cross-Encoder Juiz, gerando mqm_refine_queue ordenada."""
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "tear_mqm_book"
            bdir = tmp_work / book_id / "batches"
            bdir.mkdir(parents=True)
            bpath = bdir / "batch_001.json"
            bpath.write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": (
                                    "The portfolio manager reviews quarterly earnings across all holdings. "
                                    "Each analyst submits an independent risk score with supporting evidence. "
                                    "Finally, the compliance officer verifies position limits before execution."
                                ),
                                "translated_text": "O gestor revisa os lucros.",
                            },
                            {
                                "id": "p001_b002",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": "Inspect the EBITDA ratio for NVDA before rebalancing the portfolio.",
                                "translated_text": "Inspecione a razão financeira antes de rebalancear a carteira.",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            fake_sem = [
                {
                    "block_id": "p001_b002",
                    "page": 1,
                    "score": 0.12,
                    "bi_score": 0.45,
                    "judge_score": 0.12,
                    "threshold": 0.75,
                    "severity": "high",
                    "source_preview": "Inspect the EBITDA ratio for NVDA",
                    "translated_preview": "Inspecione a razão financeira",
                }
            ]
            with patch("src.verifier.WORK_DIR", tmp_work), patch("src.semantic_qa.audit_batch_semantics", return_value=fake_sem):
                rep = verify_single_batch(book_id, "batch_001.json", auto_fix=False, strict=True)
                self.assertEqual(rep["status"], "FAILED")
                reasons = " ".join(rep["blocking_reasons"])
                self.assertIn("omission_truncation", reasons)
                self.assertIn("semantic_qa_severe", reasons)
                self.assertGreaterEqual(rep["mqm_refine_queue_count"], 3)
                cats = {item["mqm_category"] for item in rep["mqm_refine_queue"]}
                self.assertIn("Accuracy/Omission", cats)
                self.assertIn("Accuracy/Mistranslation", cats)
                self.assertIn("Terminology/Acronym", cats)
                # Itens críticos vêm primeiro na fila MQM
                self.assertEqual(rep["mqm_refine_queue"][0]["severity"], "critical")

    def test_multi_knowledge_fusion_injects_keep_in_english_and_chapter_context(self):
        """inject_batch_glossary_hints deve injetar batch_keep_in_english e batch_chapter_context filtrados por lote."""
        from src.glossary_enforcer import inject_batch_glossary_hints

        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            book_dir = work_dir / "mkf_book"
            (book_dir / "batches").mkdir(parents=True)
            (book_dir / "toc.json").write_text(
                json.dumps(
                    [
                        {"index": 0, "level": 1, "title_en": "Chapter 1: Foundations", "title_pt_br": "Capítulo 1: Fundamentos", "page": 1},
                        {"index": 1, "level": 2, "title_en": "1.2 Agent Pipelines", "title_pt_br": "1.2 Pipelines de agentes", "page": 10},
                        {"index": 2, "level": 1, "title_en": "Chapter 2: Backtesting", "title_pt_br": "Capítulo 2: Backtesting", "page": 30},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (book_dir / "glossary.json").write_text(
                json.dumps(
                    {
                        "terms": {"Sharpe ratio": "índice de Sharpe"},
                        "keep_in_english": ["pipeline", "framework", "Kubernetes"],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            bpath = book_dir / "batches" / "batch_001.json"
            bpath.write_text(
                json.dumps(
                    {
                        "batch_id": 1,
                        "blocks": [
                            {
                                "id": "p012_b001",
                                "page": 12,
                                "type": "PROSE",
                                "source_text": "This pipeline computes the Sharpe ratio inside our framework.",
                                "translated_text": None,
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            res = inject_batch_glossary_hints("mkf_book", work_dir=work_dir)
            self.assertEqual(res["batches_updated"], 1)
            saved = json.loads(bpath.read_text(encoding="utf-8"))
            self.assertEqual(saved["batch_glossary_hints"].get("Sharpe ratio"), "índice de Sharpe")
            self.assertIn("pipeline", saved["batch_keep_in_english"])
            self.assertIn("framework", saved["batch_keep_in_english"])
            self.assertNotIn("Kubernetes", saved["batch_keep_in_english"])
            self.assertEqual(saved["batch_chapter_context"]["chapter_en"], "Chapter 1: Foundations")
            self.assertEqual(saved["batch_chapter_context"]["section_pt_br"], "1.2 Pipelines de agentes")

            # Se toc.json for removido, batch_chapter_context obsoleto deve ser limpo
            (book_dir / "toc.json").unlink()
            inject_batch_glossary_hints("mkf_book", work_dir=work_dir)
            saved2 = json.loads(bpath.read_text(encoding="utf-8"))
            self.assertNotIn("batch_chapter_context", saved2)

    def test_ocr_review_fixes_docstring_parity_and_html_attr_acronym_masking(self):
        """Fechamento \"\"\" de atribuição monocromática não deve inverter paridade de docstring; atributo id=\"c1\" não deve mascarar sigla ID ausente."""
        from collections import defaultdict
        from src.pdf_extractor import _extract_single_page_blocks
        from src.verifier_linguistics import check_acronym_invariance

        # 1) Paridade de """ após VAR = """ monocromático
        doc = pymupdf.open()
        p = doc.new_page(width=540, height=720)
        p.draw_rect(pymupdf.Rect(72, 100, 468, 360), fill=(0.95, 0.95, 0.95), color=None)
        black = (0.1, 0.1, 0.1)
        for yy, txt in [
            (120, 'PROMPT = """'),
            (152, "Estimate the intrinsic value of a stock using two methods."),
            (184, '"""'),
            (216, "This line sits outside the closed triple-quoted assignment."),
        ]:
            p.insert_text((82, yy), txt, fontname="cour", fontsize=8.0, color=black)
        blks = _extract_single_page_blocks(doc[0], 1, {}, defaultdict(int))
        texts = " || ".join(b["source_text"] for b in blks)
        self.assertNotIn("Estimate the intrinsic value", texts)
        self.assertNotIn("outside the closed triple-quoted", texts)
        doc.close()

        # 2) Atributo HTML id="c1" não deve mascarar ausência da sigla ID
        acr = check_acronym_invariance(
            "Verify the customer ID before calling the internal service.",
            'Verifique o número do cliente antes de chamar <c id="c1">svc()</c>.',
        )
        self.assertTrue(acr)
        self.assertIn("ID", acr[0]["acronyms"])
        # Conteúdo interno de <c> continua sendo reconhecido como sigla preservada
        self.assertEqual(
            check_acronym_invariance(
                "Verify the customer ID before calling the internal service.",
                'Verifique o <c id="c1">ID</c> do cliente antes de chamar o serviço.',
            ),
            [],
        )

    def test_numeric_sign_scale_currency_and_long_paragraph_negation_invariance(self):
        """check_numeric_invariance e check_negation_invariance devem pegar perda de sinal '-', troca milhão/bilhão, conversão para R$ e perda de negação em parágrafos >35 palavras."""
        from src.verifier_linguistics import check_negation_invariance, check_numeric_invariance

        # Sinal negativo perdido vs preservado / intervalo legítimo 2021-2024
        self.assertTrue(
            any("Sinal negativo" in w for w in check_numeric_invariance("Max drawdown was -2.9%.", "O drawdown máximo foi de 2,9%."))
        )
        self.assertEqual(
            check_numeric_invariance("Max drawdown was -2.9% in 2021-2024.", "O drawdown máximo foi de -2,9% em 2021–2024."),
            [],
        )
        self.assertEqual(
            check_numeric_invariance("Net return was -2.9%.", "O retorno líquido ficou 2,9% negativo."),
            [],
        )
        # Hífen de marcador de lista ('- 3 key lessons') jamais deve ser confundido com número negativo '-3'
        self.assertEqual(
            check_numeric_invariance("- 3 key lessons emerge from this lab.", "• 3 lições principais emergem deste laboratório."),
            [],
        )

        # Inversão de escala (billion -> milhão) e conversão indevida de moeda ($ -> R$)
        self.assertTrue(
            any("Escala numérica invertida" in w for w in check_numeric_invariance("Position size is $5 billion.", "O tamanho da posição é US$ 5 milhões."))
        )
        self.assertTrue(
            any("Moeda original" in w for w in check_numeric_invariance("Limit is $50,000 per trade.", "O limite é de R$ 50.000 por operação."))
        )
        self.assertEqual(
            check_numeric_invariance("Limit is $50,000 per trade.", "O limite é de US$ 50.000 por operação."),
            [],
        )

        # Negação sentença-a-sentença em parágrafo longo (> 40 palavras)
        long_en = (
            "The execution engine validates portfolio constraints across every market regime during live trading sessions. "
            "Analysts must never bypass the risk limit check without written compliance approval from the committee. "
            "All audit events are persisted to durable storage for regulatory inspection at the end of each quarter."
        )
        long_pt_bad = (
            "O motor de execução valida as restrições da carteira em todos os regimes de mercado durante o pregão ao vivo. "
            "Os analistas devem contornar a verificação de limite de risco com aprovação escrita de conformidade do comitê. "
            "Todos os eventos de auditoria são gravados em armazenamento durável para inspeção regulatória ao fim de cada trimestre."
        )
        long_pt_ok = (
            "O motor de execução valida as restrições da carteira em todos os regimes de mercado durante o pregão ao vivo. "
            "Os analistas jamais devem contornar a verificação de limite de risco sem aprovação escrita de conformidade do comitê. "
            "Todos os eventos de auditoria são gravados em armazenamento durável para inspeção regulatória ao fim de cada trimestre."
        )
        self.assertTrue(check_negation_invariance(long_en, long_pt_bad))
        self.assertEqual(check_negation_invariance(long_en, long_pt_ok), [])
        # Código protegido <c>is not None</c> nunca dispara falso positivo
        self.assertEqual(
            check_negation_invariance(
                'Check whether <c id="c1">result is not None</c> after execution.',
                'Verifique se <c id="c1">result is not None</c> após a execução.',
            ),
            [],
        )

    def test_active_glossary_compliance_and_strict_numeric_negation_blocking(self):
        """check_active_glossary_compliance aceita flexões PT-BR e sinaliza desvios; check-batch strict reprova erros numéricos e de negação."""
        from unittest.mock import patch
        from src.glossary_enforcer import check_active_glossary_compliance

        glossary = {
            "terms": {
                "Sharpe ratio": "índice de Sharpe",
                "look-ahead bias": "viés de antecipação",
                "Large Language Model": "modelo de linguagem (LLM)",
            },
            "enforced_translations": {
                "vector database": {
                    "canonical_pt_br": "banco de dados vetorial",
                    "allowed_pt_br": ["banco de dados vetorial", "banco vetorial"],
                }
            },
        }
        # Flexões plurais legítimas e termos com parênteses '(LLM)' em PT-BR devem passar sem falso positivo
        self.assertEqual(
            check_active_glossary_compliance(
                "Compare Sharpe ratios, look-ahead biases, Large Language Models, and vector databases.",
                "Compare os índices de Sharpe, os vieses de antecipação, o modelo de linguagem (LLM) e os bancos de dados vetoriais.",
                glossary,
            ),
            [],
        )
        # Desvio terminológico na prosa deve ser sinalizado
        viol = check_active_glossary_compliance(
            "Eliminate look-ahead bias in the backtest.",
            "Elimine o erro de olhar para o futuro no backtest.",
            glossary,
        )
        self.assertEqual(len(viol), 1)
        self.assertEqual(viol[0]["term_en"], "look-ahead bias")

        # verify_single_batch strict=True deve bloquear erro numérico e perda de negação + incluir Glossary na fila MQM
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "strict_num_neg_book"
            bdir = tmp_work / book_id / "batches"
            bdir.mkdir(parents=True)
            (tmp_work / book_id / "glossary.json").write_text(json.dumps(glossary, ensure_ascii=False), encoding="utf-8")
            (bdir / "batch_001.json").write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "PROSE",
                                "source_text": "Never execute trades without risk approval when return is -2.9% and look-ahead bias exists.",
                                "translated_text": "Execute ordens com aprovação de risco quando o retorno for 2,9% e o erro futuro existir.",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with patch("src.verifier.WORK_DIR", tmp_work):
                rep = verify_single_batch(book_id, "batch_001.json", auto_fix=False, strict=True)
                self.assertEqual(rep["status"], "FAILED")
                reasons = " ".join(rep["blocking_reasons"])
                self.assertIn("numeric_invariance", reasons)
                self.assertIn("negation_invariance", reasons)
                self.assertEqual(rep["glossary_compliance_warnings_count"], 1)
                cats = {item["mqm_category"] for item in rep["mqm_refine_queue"]}
                self.assertIn("Terminology/Inconsistency", cats)
                self.assertIn("Accuracy/Mistranslation", cats)

    def test_image_auditor_catches_domain_agnostic_english_sign_loss_and_glossary_drift(self):
        """_check_manifest_region_issues deve detectar inglês via lingua fora da lista NLP, perda de sinal '-' e desvios de glossário/falsos cognatos."""
        from src.image_auditor import _check_manifest_region_issues

        # Frase inglesa sem nenhuma palavra da lista fixa antiga de NLP
        r_en = _check_manifest_region_issues(
            10,
            [5],
            {
                "region_id": "r1",
                "source_text": "What rebalancing action should I take?",
                "translated_text": "What rebalancing action should I take?",
            },
        )
        self.assertEqual(len(r_en["mixed_english"]), 1)

        # Perda de sinal negativo e falso cognato em rótulo de gráfico
        r_num = _check_manifest_region_issues(
            11,
            [6],
            {
                "region_id": "r2",
                "source_text": "Large portfolio drawdown: -4.5%",
                "translated_text": "Largo drawdown da carteira: 4,5%",
            },
            glossary={"terms": {"portfolio drawdown": "queda máxima da carteira"}},
        )
        self.assertEqual(len(r_num["number_mismatches"]), 1)
        ebr_flat = " ".join(w for item in r_num.get("editorial_br_warnings", []) for w in item.get("warnings", []))
        self.assertIn("Falso cognato", ebr_flat)
        self.assertIn("portfolio drawdown", ebr_flat)

    def test_preventive_inline_math_token_protection_in_extraction(self):
        """auto_protect_inline_math_tokens deve envolver Var(X), Cov(R_i, R_j), E[R_t], P(A|B) e O(n log n) em <m id='mN'> antes da proteção <c>."""
        from src.extractor_text_norm import auto_protect_inline_math_tokens, auto_protect_inline_technical_tokens

        raw = "Compute Var(X), Cov(R_i, R_j), E[R_t], P(A|B), and O(n log n) via get_metrics() for chunk(s)."
        step1, prot = auto_protect_inline_math_tokens(raw, {})
        step2, prot = auto_protect_inline_technical_tokens(step1, prot)

        m_vals = {v for k, v in prot.items() if k.startswith("m")}
        c_vals = {v for k, v in prot.items() if k.startswith("c")}
        self.assertIn("Var(X)", m_vals)
        self.assertIn("Cov(R_i, R_j)", m_vals)
        self.assertIn("E[R_t]", m_vals)
        self.assertIn("P(A|B)", m_vals)
        self.assertIn("O(n log n)", m_vals)
        self.assertIn("get_metrics()", c_vals)
        self.assertNotIn("Var(X)", c_vals)
        self.assertNotIn("R_t", c_vals)
        self.assertIn("chunk(s)", step2)

    def test_expanded_context_guarded_false_cognates_without_false_positives(self):
        """polish_editorial_pt_br deve corrigir os 9 novos falsos cognatos quando presentes no inglês e jamais alterar amigos verdadeiros."""
        from src.editorial_polisher import polish_editorial_pt_br

        cases_fix = [
            ("Assuming normal market liquidity, proceed.", "Assumindo liquidez normal de mercado, prossiga.", "Supondo"),
            ("Train on a large dataset.", "Treine em um largo conjunto de dados.", "grande"),
            ("Choose a sensible default.", "Escolha um padrão sensível.", "razoável"),
            ("Custom silicon accelerates inference.", "O silicone dedicado acelera a inferência.", "silício"),
            ("Enterprise data fabric architecture.", "Arquitetura corporativa de fábrica de dados.", "malha de dados"),
            ("Let us pretend the server failed.", "Vamos pretender que o servidor falhou.", "fingir"),
            ("Did you notice the latency spike?", "Você chegou a noticiar o pico de latência?", "notar"),
            ("Debt and equity on the balance sheet.", "Dívida e equidade no balanço patrimonial.", "patrimônio líquido"),
            ("US equities outperformed bonds.", "As equidades dos EUA superaram os títulos.", "ações"),
            ("Marketable securities regulated by the SEC.", "Seguranças negociáveis reguladas pela SEC.", "Valores mobiliários"),
        ]
        for src_en, bad_pt, expected_sub in cases_fix:
            fixed, _ = polish_editorial_pt_br(bad_pt, source_text=src_en, apply_curly_quotes=False)
            self.assertIn(expected_sub, fixed, f"Falhou para: {src_en} -> {fixed}")

        # Amigos verdadeiros no source_text NÃO devem ser alterados
        true_friends = [
            ("A wide corridor of prices.", "Um largo corredor de preços.", "largo"),
            ("Highly sensitive credentials.", "Credenciais altamente sensíveis.", "sensíveis"),
            ("Gender equity and social inclusion.", "Equidade de gênero e inclusão social.", "Equidade"),
            ("We intend to release tomorrow.", "Vamos pretender lançar amanhã.", "pretender"),
        ]
        for src_en, ok_pt, keep_word in true_friends:
            fixed, _ = polish_editorial_pt_br(ok_pt, source_text=src_en, apply_curly_quotes=False)
            self.assertIn(keep_word, fixed)

    def test_ocr_precision_review_fixes(self):
        """Valida correções do Open Code Review: -2.5M sem backtracking, -$250K detectado, CODE_COMMENT sem falso bloqueio, simetria <c> no glossário e 'em larga escala'."""
        from unittest.mock import patch
        from src.editorial_polisher import polish_editorial_pt_br
        from src.glossary_enforcer import check_active_glossary_compliance
        from src.verifier_linguistics import check_numeric_invariance

        # 1) -2.5M traduzido como -2,5 milhões não pode sofrer backtracking para '-2'
        self.assertEqual(
            check_numeric_invariance("Loss was -2.5M in Q4.", "A perda foi de -2,5 milhões no 4º tri."),
            [],
        )
        # -$250K com perda real do sinal negativo deve ser detectado
        self.assertTrue(
            any("Sinal negativo" in w for w in check_numeric_invariance("Drawdown of -$250K.", "Drawdown de US$ 250 mil."))
        )

        # 2) 'em larga escala' é colocação idiomática PT-BR e não deve virar falso cognato
        fixed_ls, notes_ls = polish_editorial_pt_br(
            "Treinamento em larga escala.",
            source_text="Large-scale training.",
            apply_curly_quotes=False,
        )
        self.assertEqual(fixed_ls, "Treinamento em larga escala.")
        self.assertFalse(any("Falso cognato" in n for n in notes_ls))

        # 3) <c id="c1">api.endpoint</c> não pode mascarar omissão de 'endpoint' na prosa, mas <code>endpoint</code> continua aceito
        gl = {"terms": {"endpoint": "endpoint"}, "keep_in_english": ["endpoint"]}
        self.assertEqual(
            len(
                check_active_glossary_compliance(
                    'Configure the endpoint via <c id="c1">api.endpoint</c>.',
                    'Configure via <c id="c1">api.endpoint</c>.',
                    gl,
                )
            ),
            1,
        )
        self.assertEqual(
            check_active_glossary_compliance(
                'Configure the endpoint via <c id="c1">api.endpoint</c>.',
                'Configure o <code>endpoint</code> via <c id="c1">api.endpoint</c>.',
                gl,
            ),
            [],
        )

        # 4) CODE_COMMENT idiomático sem 'não' literal não deve bloquear o lote
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "cc_no_block_book"
            bdir = tmp_work / book_id / "batches"
            bdir.mkdir(parents=True)
            (bdir / "batch_001.json").write_text(
                json.dumps(
                    {
                        "batch_index": 1,
                        "blocks": [
                            {
                                "id": "p001_b001",
                                "page": 1,
                                "type": "CODE_COMMENT",
                                "source_text": "# no extra params",
                                "translated_text": "# argumentos padrão apenas",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with patch("src.verifier.WORK_DIR", tmp_work):
                rep = verify_single_batch(book_id, "batch_001.json", auto_fix=False, strict=True)
                self.assertEqual(rep["status"], "PASSED")


if __name__ == "__main__":
    unittest.main()
