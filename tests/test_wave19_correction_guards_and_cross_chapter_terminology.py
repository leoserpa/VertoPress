"""
Testes TDD (Onda 19):
1. Guarda de regressão baseada no histórico de correções (`corrections.jsonl`):
   - `extract_correction_guard_rules` extrai regressões exatas de segmento, spans anotados
     em `mqm_errors` (`Terminology`/`Accuracy/Mistranslation`, `major`/`critical`) e
     substituições recorrentes (`>= 2` ocorrências) sem ruído de edições pontuais.
   - `verify_single_batch(..., strict=True)` bloqueia (`status="FAILED"`, `correction_regression=...`)
     quando a tradução exata previamente rejeitada reaparece para o mesmo `source_text`, e
     sinaliza na `mqm_refine_queue` frases proibidas recorrentes/MQM fora de `<c>`/`<m>`/`<code>`.
2. Evolução de correções (`A -> B -> C` ou reversão `A -> B -> A`) e edições puramente de
   formatação HTML não geram falsos positivos de regressão.
3. Auditoria de consistência terminológica entre capítulos (`audit_cross_chapter_terminology`):
   - Detecta mudança de variante entre capítulos (ex.: `implantação` no Cap. 1 vs `deploy` no Cap. 2)
     e inconsistência em `keep_in_english` (ex.: `pipeline` mantido no Cap. 1 e traduzido no Cap. 2).
   - Agrupa flexões de singular/plural/gênero na mesma família (`banco de dados` vs `bancos de dados`)
     para nunca gerar falso positivo.
4. Integração completa em `verify_project` e `audit_project_quality`.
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
    pdf_builder,
    quality_lab,
    terminology_harmonizer,
    title_synchronizer,
    verifier,
)
from src.font_manager import get_pillow_font_path


class Wave19CorrectionGuardsAndCrossChapterTests(unittest.TestCase):
    def test_01_correction_guard_blocks_exact_regression_and_surfaces_mqm_and_recurring_phrases(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "finance_real_book"
            pdir = tmp_work / book_id
            bdir = pdir / "batches"
            bdir.mkdir(parents=True, exist_ok=True)
            (pdir / "glossary.json").write_text(
                json.dumps({"enforced_translations": {}, "terms": {}, "keep_in_english": []}),
                encoding="utf-8",
            )

            # Histórico de correções:
            # 1) Segmento exato corrigido (rejected -> chosen)
            # 2) Erro anotado explicitamente em GEMBA-MQM (major, Terminology)
            # 3) Padrão recorrente (2x): "agente financeiro robusto" -> "agente financeiro resiliente"
            # 4) Edição pontual única sem MQM (não deve virar regra de frase)
            corrections = [
                {
                    "block_id": "p010_b001",
                    "page": 10,
                    "source_text": "The rebalancing engine executes trades at market close.",
                    "rejected": "O motor de rebalanceamento executa trocas no fechamento do mercado.",
                    "chosen": "O motor de rebalanceamento executa operações no fechamento do mercado.",
                    "origin": "approved_revision",
                    "mqm_errors": [],
                },
                {
                    "block_id": "p012_b002",
                    "page": 12,
                    "source_text": "Inspect the order book depth before routing.",
                    "rejected": "Inspecione a profundidade do livro de encomendas antes do roteamento.",
                    "chosen": "Inspecione a profundidade do livro de ofertas antes do roteamento.",
                    "origin": "cross_model_review",
                    "mqm_errors": [
                        {
                            "span": "livro de encomendas",
                            "category": "Terminology/Inconsistency",
                            "severity": "major",
                        }
                    ],
                },
                {
                    "block_id": "p015_b001",
                    "page": 15,
                    "source_text": "Build a resilient financial agent for earnings calls.",
                    "rejected": "Construa um agente financeiro robusto para teleconferências de resultados.",
                    "chosen": "Construa um agente financeiro resiliente para teleconferências de resultados.",
                    "origin": "approved_revision",
                    "mqm_errors": [],
                },
                {
                    "block_id": "p022_b003",
                    "page": 22,
                    "source_text": "A resilient financial agent logs every tool call.",
                    "rejected": "Um agente financeiro robusto registra cada chamada de ferramenta.",
                    "chosen": "Um agente financeiro resiliente registra cada chamada de ferramenta.",
                    "origin": "approved_revision",
                    "mqm_errors": [],
                },
                {
                    "block_id": "p030_b001",
                    "page": 30,
                    "source_text": "This short note explains the setup.",
                    "rejected": "Esta nota curta explica a configuração.",
                    "chosen": "Esta breve nota explica a configuração.",
                    "origin": "approved_revision",
                    "mqm_errors": [],
                },
            ]
            (pdir / "corrections.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in corrections) + "\n",
                encoding="utf-8",
            )

            rules = quality_lab.extract_correction_guard_rules(book_id, work_dir=tmp_work, include_global=True)
            self.assertGreaterEqual(len(rules["exact_regressions"]), 1)
            phrase_bads = {p["bad_phrase"].lower() for p in rules["phrase_guards"]}
            self.assertIn("livro de encomendas", phrase_bads)
            self.assertTrue(
                any("robusto" in b for b in phrase_bads),
                msg=f"Esperado padrão recorrente contendo 'robusto', obtido: {phrase_bads}",
            )
            self.assertNotIn("nota curta", phrase_bads)

            # Lote 1: repete exatamente o segmento rejeitado -> DEVE BLOQUEAR no strict=True
            batch_bad_exact = bdir / "batch_001.json"
            batch_bad_exact.write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "blocks": [
                            {
                                "id": "p050_b001",
                                "page": 50,
                                "type": "PROSE",
                                "bbox": [72, 100, 460, 124],
                                "font_size": 10.5,
                                "orig_line_count": 1,
                                "target_char_budget": 95,
                                "source_text": "The rebalancing engine executes trades at market close.",
                                "translated_text": "O motor de rebalanceamento executa trocas no fechamento do mercado.",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.object(verifier, "WORK_DIR", tmp_work),
                mock.patch.object(quality_lab, "WORK_DIR", tmp_work),
            ):
                rep_bad = verifier.verify_single_batch(book_id, "batch_001.json", auto_fix=False, strict=True)

            self.assertEqual(rep_bad["status"], "FAILED")
            self.assertTrue(any(r.startswith("correction_regression=") for r in rep_bad["blocking_reasons"]))
            self.assertGreaterEqual(rep_bad["correction_regression_warnings_count"], 1)
            self.assertTrue(
                any(item["mqm_category"] == "Accuracy/Regression" for item in rep_bad["mqm_refine_queue"])
            )

            # Lote 2: usa o termo proibido MQM em frase nova (aviso major na fila MQM, sem quebrar código <c>)
            batch_phrase = bdir / "batch_002.json"
            batch_phrase.write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "blocks": [
                            {
                                "id": "p051_b001",
                                "page": 51,
                                "type": "PROSE",
                                "bbox": [72, 100, 460, 124],
                                "font_size": 10.5,
                                "orig_line_count": 1,
                                "target_char_budget": 100,
                                "source_text": "The trading engine reads the order book every second.",
                                "translated_text": "O motor de negociação lê o livro de encomendas a cada segundo.",
                            },
                            {
                                "id": "p051_b002",
                                "page": 51,
                                "type": "PROSE",
                                "bbox": [72, 140, 460, 164],
                                "font_size": 10.5,
                                "orig_line_count": 1,
                                "target_char_budget": 100,
                                "protected_tokens": {"c1": "livro de encomendas"},
                                "source_text": "The string <c id=\"c1\">livro de encomendas</c> is a legacy key.",
                                "translated_text": "A string <c id=\"c1\">livro de encomendas</c> é uma chave legada.",
                            },
                            {
                                "id": "p051_b003",
                                "page": 51,
                                "type": "PROSE",
                                "bbox": [72, 180, 460, 204],
                                "font_size": 10.5,
                                "orig_line_count": 1,
                                "target_char_budget": 100,
                                "source_text": "A robust cache stores recent market snapshots.",
                                "translated_text": "Um cache robusto armazena capturas recentes de mercado.",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.object(verifier, "WORK_DIR", tmp_work),
                mock.patch.object(quality_lab, "WORK_DIR", tmp_work),
            ):
                rep_phrase = verifier.verify_single_batch(book_id, "batch_002.json", auto_fix=False, strict=True)

            self.assertEqual(rep_phrase["status"], "PASSED")
            self.assertEqual(rep_phrase["correction_regression_warnings_count"], 1)
            self.assertEqual(rep_phrase["correction_regression_warnings"][0]["id"], "p051_b001")
            self.assertTrue(
                any(
                    item["block_id"] == "p051_b001" and item["mqm_category"] == "Terminology/CorrectionRegression"
                    for item in rep_phrase["mqm_refine_queue"]
                )
            )

    def test_02_correction_guard_respects_reverted_choices_and_ignores_html_only_diffs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "revert_book"
            pdir = tmp_work / book_id
            pdir.mkdir(parents=True, exist_ok=True)
            corrections = [
                # Revisão 1: A -> B; Revisão 2: B -> A (reversão explícita para A)
                {
                    "block_id": "p001_b001",
                    "page": 1,
                    "source_text": "Agents coordinate portfolio risk checks.",
                    "rejected": "Agentes coordenam verificações de risco da carteira.",
                    "chosen": "Agentes coordenam checagens de risco do portfólio.",
                    "origin": "approved_revision",
                },
                {
                    "block_id": "p001_b001",
                    "page": 1,
                    "source_text": "Agents coordinate portfolio risk checks.",
                    "rejected": "Agentes coordenam checagens de risco do portfólio.",
                    "chosen": "Agentes coordenam verificações de risco da carteira.",
                    "origin": "approved_revision",
                },
                # Diferença puramente de tag HTML (mesmo texto puro)
                {
                    "block_id": "p002_b001",
                    "page": 2,
                    "source_text": "Check the latency budget.",
                    "rejected": "Verifique o <b>orçamento</b> de latência.",
                    "chosen": "Verifique o orçamento de latência.",
                    "origin": "approved_revision",
                },
            ]
            (pdir / "corrections.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in corrections) + "\n",
                encoding="utf-8",
            )

            rules = quality_lab.extract_correction_guard_rules(book_id, work_dir=tmp_work, include_global=False)
            # Reusar A (escolha mais recente) NÃO pode ser marcado como regressão
            hits_a = quality_lab.check_correction_regressions(
                "Agents coordinate portfolio risk checks.",
                "Agentes coordenam verificações de risco da carteira.",
                rules,
            )
            self.assertEqual(hits_a, [])
            # Reusar B (que foi revertido) SIM é regressão
            hits_b = quality_lab.check_correction_regressions(
                "Agents coordinate portfolio risk checks.",
                "Agentes coordenam checagens de risco do portfólio.",
                rules,
            )
            self.assertEqual(len(hits_b), 1)
            self.assertEqual(hits_b[0]["kind"], "exact_segment_regression")
            # Edição apenas de HTML não gera regressão
            hits_html = quality_lab.check_correction_regressions(
                "Check the latency budget.",
                "Verifique o orçamento de latência.",
                rules,
            )
            self.assertEqual(hits_html, [])

    def test_03_cross_chapter_terminology_audit_detects_variant_and_keep_en_drifts_without_plural_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "chapters_book"
            pdir = tmp_work / book_id
            bdir = pdir / "batches"
            bdir.mkdir(parents=True, exist_ok=True)

            (pdir / "toc.json").write_text(
                json.dumps(
                    [
                        {"level": 1, "title_en": "Chapter 1: Foundations", "title_pt_br": "Capítulo 1: Fundamentos", "page": 1},
                        {"level": 1, "title_en": "Chapter 2: Production", "title_pt_br": "Capítulo 2: Produção", "page": 10},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (pdir / "glossary.json").write_text(
                json.dumps(
                    {
                        "enforced_translations": {
                            "deployment": {
                                "canonical_pt_br": "implantação",
                                "allowed_pt_br": ["implantação", "implantações", "deploy"],
                                "forbidden_pt": {},
                            },
                            "database": {
                                "canonical_pt_br": "banco de dados",
                                "allowed_pt_br": ["banco de dados", "bancos de dados"],
                                "forbidden_pt": {},
                            },
                        },
                        "terms": {},
                        "keep_in_english": ["pipeline"],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            blocks = [
                # Capítulo 1 (páginas 1..4): usa 'implantação'/'implantações', 'banco de dados' e mantém 'pipeline'
                {"id": "p001_b001", "page": 1, "type": "PROSE", "source_text": "Plan the deployment carefully for each database.", "translated_text": "Planeje a implantação com cuidado para cada banco de dados."},
                {"id": "p002_b001", "page": 2, "type": "PROSE", "source_text": "Automated deployments reduce risk in the database.", "translated_text": "Implantações automatizadas reduzem riscos no banco de dados."},
                {"id": "p003_b001", "page": 3, "type": "PROSE", "source_text": "A reliable deployment updates the database schema.", "translated_text": "Uma implantação confiável atualiza o esquema do banco de dados."},
                {"id": "p004_b001", "page": 4, "type": "PROSE", "source_text": "The ingestion pipeline feeds the model.", "translated_text": "O pipeline de ingestão alimenta o modelo."},
                {"id": "p004_b002", "page": 4, "type": "PROSE", "source_text": "Monitor the pipeline latency continuously.", "translated_text": "Monitore a latência do pipeline continuamente."},
                # Capítulo 2 (páginas 10..13): muda para 'deploy', usa plural 'bancos de dados' (NÃO é drift!), e traduz 'pipeline'
                {"id": "p010_b001", "page": 10, "type": "PROSE", "source_text": "Run the deployment script against all databases.", "translated_text": "Execute o script de deploy em todos os bancos de dados."},
                {"id": "p011_b001", "page": 11, "type": "PROSE", "source_text": "Rollback the deployment if databases fail.", "translated_text": "Reverta o deploy se os bancos de dados falharem."},
                {"id": "p012_b001", "page": 12, "type": "PROSE", "source_text": "This deployment target connects to cloud databases.", "translated_text": "Este alvo de deploy conecta aos bancos de dados em nuvem."},
                {"id": "p013_b001", "page": 13, "type": "PROSE", "source_text": "The inference pipeline scales horizontally.", "translated_text": "A esteira de inferência escala horizontalmente."},
                {"id": "p013_b002", "page": 13, "type": "PROSE", "source_text": "Each pipeline stage emits metrics.", "translated_text": "Cada estágio da esteira emite métricas."},
            ]
            (bdir / "batch_001.json").write_text(
                json.dumps({"book_id": book_id, "blocks": blocks}, ensure_ascii=False),
                encoding="utf-8",
            )

            with (
                mock.patch.object(terminology_harmonizer, "WORK_DIR", tmp_work),
                mock.patch.object(pdf_builder, "WORK_DIR", tmp_work),
            ):
                rep = terminology_harmonizer.audit_cross_chapter_terminology(book_id, work_dir=tmp_work)

            self.assertEqual(rep["chapters_analyzed"], 2)
            variant_terms = {d["term_en"] for d in rep["variant_drifts"]}
            self.assertIn("deployment", variant_terms)
            self.assertNotIn("database", variant_terms)
            keep_terms = {d["term_en"] for d in rep["keep_in_english_drifts"]}
            self.assertIn("pipeline", keep_terms)
            self.assertEqual(rep["total_drifts_count"], 2)

    def test_04_verify_project_and_audit_report_cross_chapter_terminology_drifts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            book_id = "audit_chap_book"
            pdir = tmp_work / book_id
            bdir = pdir / "batches"
            bdir.mkdir(parents=True, exist_ok=True)
            src_pdf = pdir / "source.pdf"
            serif_ttf = get_pillow_font_path("serif")

            doc = pymupdf.open()
            for p_idx in range(2):
                pg = doc.new_page(width=540, height=792)
                pg.insert_text((72, 100), f"Chapter {p_idx + 1}", fontsize=14, fontname="fserif", fontfile=serif_ttf)
            doc.save(str(src_pdf))
            doc.close()

            (pdir / "manifest.json").write_text(
                json.dumps({"book_id": book_id, "source_pdf": str(src_pdf), "extracted_page_range": [1, 2]}),
                encoding="utf-8",
            )
            (pdir / "toc.json").write_text(
                json.dumps(
                    [
                        {"level": 1, "title_en": "Chapter 1", "title_pt_br": "Capítulo 1", "page": 1},
                        {"level": 1, "title_en": "Chapter 2", "title_pt_br": "Capítulo 2", "page": 2},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (pdir / "glossary.json").write_text(
                json.dumps(
                    {
                        "enforced_translations": {
                            "throughput": {
                                "canonical_pt_br": "vazão",
                                "allowed_pt_br": ["vazão", "throughput"],
                                "forbidden_pt": {},
                            }
                        },
                        "terms": {},
                        "keep_in_english": [],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (bdir / "batch_001.json").write_text(
                json.dumps(
                    {
                        "book_id": book_id,
                        "blocks": [
                            {"id": "p001_b001", "page": 1, "type": "PROSE", "bbox": [72, 120, 460, 140], "font_size": 10.5, "orig_line_count": 1, "source_text": "Measure throughput under load.", "translated_text": "Meça a vazão sob carga."},
                            {"id": "p001_b002", "page": 1, "type": "PROSE", "bbox": [72, 150, 460, 170], "font_size": 10.5, "orig_line_count": 1, "source_text": "Higher throughput lowers unit cost.", "translated_text": "Maior vazão reduz o custo unitário."},
                            {"id": "p002_b001", "page": 2, "type": "PROSE", "bbox": [72, 120, 460, 140], "font_size": 10.5, "orig_line_count": 1, "source_text": "Optimize throughput with batching.", "translated_text": "Otimize o throughput com agrupamento."},
                            {"id": "p002_b002", "page": 2, "type": "PROSE", "bbox": [72, 150, 460, 170], "font_size": 10.5, "orig_line_count": 1, "source_text": "Track throughput across replicas.", "translated_text": "Acompanhe o throughput entre réplicas."},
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
                mock.patch.object(terminology_harmonizer, "WORK_DIR", tmp_work),
                mock.patch.object(quality_lab, "WORK_DIR", tmp_work),
            ):
                ver = verifier.verify_project(book_id, auto_fix_pt_br=False, render_sample_pages=False)
                aud = verifier.audit_project_quality(book_id, strict_compiled_pdf=False, scan_rendered_images=False)

            self.assertIn("cross_chapter_terminology", ver)
            self.assertGreaterEqual(ver["cross_chapter_terminology"]["total_drifts_count"], 1)
            sqa = aud["semantic_and_layout_qa"]
            self.assertGreaterEqual(sqa["cross_chapter_terminology_drifts_count"], 1)
            self.assertTrue(
                any(d["term_en"] == "throughput" for d in sqa["cross_chapter_terminology_drifts_sample"])
            )


if __name__ == "__main__":
    unittest.main()
