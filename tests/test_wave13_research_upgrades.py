"""
Testes TDD da Wave 13 — 4 Técnicas de Artigos Científicos para Melhoria de Agentes de Tradução:
1. Pesquisa pré-tradução, guia de estilo por livro (`style_guide.json`) e revisão monolíngue em PT-BR
   (`proofread_queue.json`, sem vazar `source_text` mas validando portões bilíngues ao aplicar)
   [Briakou et al., WMT 2024; TransAgents, Wu et al., TACL 2025].
2. Recuperação adaptativa Top-K (K=3) da Memória de Tradução ordenada por similaridade crescente
   (o par mais próximo imediatamente antes do bloco-alvo) [Moslem et al., EAMT 2023].
3. Anotação estruturada GEMBA-MQM (`error_spans` com `span`, `category`, `severity`) e pontuação
   ponderada de penalidade por categoria, gravidade e modelo [Kocmi & Federmann, WMT 2023].
4. Reranking consciente de qualidade (Best-of-N com portões objetivos + consenso MBR via chrF++ +
   QE sem referência via ONNX opcional) integrado ao `apply_review_queue` [Freitag et al., EMNLP 2023].
"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import src.quality_lab as qlab
import src.tm_store as tm_store_mod
from src.tm_store import FuzzyTMIndex, propagate_book_tm_hints


def _make_sample_book(root: Path, book_id: str = "bk_res") -> Path:
    pdir = root / book_id
    (pdir / "batches").mkdir(parents=True, exist_ok=True)
    blocks = [
        {
            "id": "p001_b001",
            "page": 1,
            "type": "HEADING",
            "source_text": "Chapter 1: Designing Reliable Agents",
            "translated_text": "Capítulo 1: Projetando agentes confiáveis",
            "target_char_budget": 48,
            "context_hint": {"section": "Chapter 1: Designing Reliable Agents", "layout_role": "heading"},
        },
        {
            "id": "p001_b002",
            "page": 1,
            "type": "PROSE",
            "source_text": (
                "When you build a production agent, assuming that latency stays constant is dangerous. "
                "Eventually you will hit a bottleneck, so a good rule of thumb is to measure tail latency out of the box."
            ),
            "translated_text": (
                "Quando você constrói um agente em produção, é importante notar que a fim de manter a latência "
                "constante, como é mostrado na figura 1, o gargalo surge com o tempo."
            ),
            "target_char_budget": 190,
            "context_hint": {"section": "Chapter 1: Designing Reliable Agents", "layout_role": "body_prose"},
        },
        {
            "id": "p002_b001",
            "page": 2,
            "type": "PROSE",
            "source_text": 'Call <c id="c1">retry_policy(max_attempts=3)</c> to handle transient failures cleanly.',
            "translated_text": 'Chame <c id="c1">retry_policy(max_attempts=3)</c> para tratar falhas transitórias com clareza.',
            "protected_tokens": {"c1": "retry_policy(max_attempts=3)"},
            "target_char_budget": 110,
            "context_hint": {"section": "Chapter 1: Designing Reliable Agents", "layout_role": "body_prose"},
        },
    ]
    (pdir / "batches" / "batch_001.json").write_text(
        json.dumps({"batch_id": 1, "blocks": blocks}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (pdir / "glossary.json").write_text(
        json.dumps({
            "keep_in_english": ["RAG", "prompt", "embedding"],
            "enforced_translations": {"latency": "latência", "bottleneck": "gargalo"},
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (pdir / "toc.json").write_text(
        json.dumps([{"level": 1, "title_en": "Chapter 1: Designing Reliable Agents", "title_pt_br": "Capítulo 1: Projetando agentes confiáveis", "page": 1}], ensure_ascii=False),
        encoding="utf-8",
    )
    return pdir


class Wave13ResearchUpgradesTests(unittest.TestCase):
    # ------------------------------------------------------------------ 1: Briakou 2024 + TransAgents
    def test_01a_pre_translation_brief_generates_style_guide_with_address_idioms_and_chapters(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = _make_sample_book(root)
            with mock.patch.object(qlab, "WORK_DIR", root):
                res = qlab.build_pre_translation_brief("bk_res")
            sg_path = pdir / "style_guide.json"
            self.assertTrue(sg_path.is_file())
            sg = json.loads(sg_path.read_text(encoding="utf-8"))
            self.assertEqual(sg["book_id"], "bk_res")
            self.assertIn("você", sg["form_of_address"].lower())
            self.assertIn("RAG", sg["terminology_policy"]["keep_in_english"])
            self.assertEqual(sg["terminology_policy"]["enforced_translations"]["bottleneck"], "gargalo")
            detected_idioms = {it["en"].lower() for it in sg["false_cognates_and_idioms"]}
            self.assertIn("assuming that", detected_idioms)
            self.assertIn("eventually", detected_idioms)
            self.assertIn("out of the box", detected_idioms)
            self.assertIn("rule of thumb", detected_idioms)
            self.assertEqual(len(sg["chapter_briefs"]), 1)
            self.assertGreaterEqual(res["idioms_detected_count"], 3)

    def test_01b_monolingual_proofread_queue_hides_source_but_enforces_bilingual_gates_on_apply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = _make_sample_book(root)
            with mock.patch.object(qlab, "WORK_DIR", root):
                exp = qlab.export_monolingual_proofread_queue("bk_res", ["batch_001.json"])
                self.assertGreaterEqual(exp["items_count"], 2)
                qpath = pdir / "proofread_queue.json"
                qdata = json.loads(qpath.read_text(encoding="utf-8"))
                self.assertTrue(qdata["monolingual_mode"])
                for it in qdata["items"]:
                    self.assertNotIn("source_text", it, "Fila monolíngue não pode expor o original em inglês")
                # Simula revisor monolíngue: melhora p001_b002 e tenta quebrar <c> em p002_b001
                for it in qdata["items"]:
                    if it["block_id"] == "p001_b002":
                        it["suggested_translation"] = (
                            "Ao construir um agente em produção, note que para manter a latência "
                            "constante, como mostra a figura 1, o gargalo surge com o tempo."
                        )
                        it["reviewer_note"] = "Removidos calques (é importante notar que, a fim de, como é mostrado)"
                    elif it["block_id"] == "p002_b001":
                        it["suggested_translation"] = 'Chame <c id="c1">retry_policy(max_attempts=5)</c> para tratar falhas.'
                qpath.write_text(json.dumps(qdata, ensure_ascii=False, indent=2), encoding="utf-8")
                app = qlab.apply_review_queue("bk_res", review_path=qpath, recheck=False)

            self.assertEqual(app["applied_count"], 1)
            self.assertEqual(app["rejected_count"], 1)
            self.assertIn("protected_tokens_changed", app["rejected"][0]["reasons"])
            bdata = json.loads((pdir / "batches" / "batch_001.json").read_text(encoding="utf-8"))
            by_id = {b["id"]: b for b in bdata["blocks"]}
            self.assertIn("como mostra a figura 1", by_id["p001_b002"]["translated_text"])
            self.assertIn("max_attempts=3", by_id["p002_b001"]["translated_text"])

    # ------------------------------------------------------------------ 2: Moslem et al., EAMT 2023
    def test_02_fuzzy_tm_top_k_returns_ascending_examples_and_propagates_to_pending_blocks(self) -> None:
        tm = {
            "Figure 4.1 shows the training loss across epochs for model A.": "A Figura 4.1 mostra a perda de treino ao longo das épocas do modelo A.",
            "Figure 4.2 shows the training loss across epochs for model B.": "A Figura 4.2 mostra a perda de treino ao longo das épocas do modelo B.",
            "Figure 4.3 compares training loss across epochs for model C and D.": "A Figura 4.3 compara a perda de treino ao longo das épocas dos modelos C e D.",
            "Unrelated sentence about quantum chemistry experiments.": "Frase sem relação sobre experimentos de química quântica.",
        }
        idx = FuzzyTMIndex(tm)
        hits = idx.lookup_top_k("Figure 4.9 shows the training loss across epochs for model Z.", k=3, min_score=75.0)
        self.assertGreaterEqual(len(hits), 2)
        self.assertLessEqual(len(hits), 3)
        scores = [h["score"] for h in hits]
        self.assertEqual(scores, sorted(scores), f"Moslem et al. 2023 exige ordem crescente (mais parecido por último): {scores}")
        self.assertNotIn("quantum chemistry", " ".join(h["matched_source"] for h in hits))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = root / "bk_tm"
            (pdir / "batches").mkdir(parents=True)
            blocks = [
                {"id": "p001_b001", "page": 1, "type": "PROSE",
                 "source_text": "Figure 1.1 shows the validation accuracy across epochs for model A.",
                 "translated_text": "A Figura 1.1 mostra a acurácia de validação nas épocas do modelo A."},
                {"id": "p001_b002", "page": 1, "type": "PROSE",
                 "source_text": "Figure 1.2 compares the validation accuracy across epochs for model B.",
                 "translated_text": "A Figura 1.2 compara a acurácia de validação nas épocas do modelo B."},
                {"id": "p002_b001", "page": 2, "type": "PROSE",
                 "source_text": "Figure 1.5 shows the validation accuracy across epochs for model C.",
                 "translated_text": None},
            ]
            (pdir / "batches" / "batch_001.json").write_text(
                json.dumps({"batch_id": 1, "blocks": blocks}, ensure_ascii=False), encoding="utf-8"
            )
            with mock.patch.object(tm_store_mod, "WORK_DIR", root):
                res = propagate_book_tm_hints("bk_tm", include_images=False)
            self.assertGreaterEqual(res["tm_examples_injected"], 1)
            out_blks = json.loads((pdir / "batches" / "batch_001.json").read_text(encoding="utf-8"))["blocks"]
            pending = out_blks[2]
            self.assertIn("tm_examples", pending)
            self.assertGreaterEqual(len(pending["tm_examples"]), 2)
            ex_scores = [e["score"] for e in pending["tm_examples"]]
            self.assertEqual(ex_scores, sorted(ex_scores))
            self.assertIn("tm_hint", pending)

    # ------------------------------------------------------------------ 3: Kocmi & Federmann, WMT 2023 (GEMBA-MQM)
    def test_03_gemba_mqm_error_spans_weighted_penalty_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = _make_sample_book(root)
            reports = {"batch_001.json": {"mqm_refine_queue": [
                {"block_id": "p001_b002", "severity": "major", "mqm_category": "Accuracy/Mistranslation", "detail": "calque"},
                {"block_id": "p002_b001", "severity": "minor", "mqm_category": "Style/Unnatural", "detail": "ritmo"},
            ]}}
            with mock.patch.object(qlab, "WORK_DIR", root):
                qlab.export_review_queue("bk_res", ["batch_001.json"], reports=reports, translator_model="flash", reviewer_model="pro")
                qpath = pdir / "review_queue.json"
                q = json.loads(qpath.read_text(encoding="utf-8"))
                self.assertEqual(q["translator_model"], "flash")
                self.assertEqual(q["reviewer_model"], "pro")
                q["items"][0]["error_spans"] = [
                    {"span": "como é mostrado", "category": "Style/Unnatural", "severity": "minor", "comment": "calque"},
                    {"span": "manter a latência", "category": "Accuracy/Mistranslation", "severity": "major", "comment": "sentido"},
                ]
                q["items"][0]["suggested_translation"] = (
                    "Ao criar um agente em produção, supor que a latência fica constante é perigoso. "
                    "Com o tempo surge um gargalo; uma boa regra prática é medir a latência de cauda."
                )
                q["items"][1]["error_spans"] = []
                qpath.write_text(json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")

                app = qlab.apply_review_queue("bk_res", recheck=False)
                mqm_rep = qlab.summarize_mqm_review_scores("bk_res", save_report=True)

            self.assertEqual(app["applied_count"], 1)
            self.assertEqual(mqm_rep["total_penalty"], 6)  # 1 minor (1) + 1 major (5)
            self.assertEqual(mqm_rep["by_severity"]["minor"], 1)
            self.assertEqual(mqm_rep["by_severity"]["major"], 1)
            self.assertEqual(mqm_rep["by_category"]["Accuracy/Mistranslation"], 1)
            self.assertEqual(mqm_rep["by_category"]["Style/Unnatural"], 1)
            self.assertEqual(mqm_rep["translator_model"], "flash")
            self.assertEqual(mqm_rep["reviewer_model"], "pro")
            self.assertTrue((pdir / "mqm_report.json").is_file())
            corr = [json.loads(ln) for ln in (pdir / "corrections.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(corr[-1]["mqm_errors"]), 2)

    # ------------------------------------------------------------------ 4: Freitag et al., EMNLP 2023 (Best-of-N QE + MBR)
    def test_04a_best_of_n_reranking_rejects_broken_candidate_and_picks_mbr_qe_winner(self) -> None:
        src = 'Call <c id="c1">run(steps=5)</c> when the model does not converge.'
        cands = [
            # 0: quebra token protegido <c> e perde negação -> tem que ficar em último
            'Chame <c id="c1">start(steps=9)</c> quando o modelo converge.',
            # 1: ok, mas prolixo demais (estoura orçamento)
            'Você deve efetuar a chamada da função <c id="c1">run(steps=5)</c> no momento em que o modelo não consegue atingir convergência.',
            # 2 e 3: fiéis, concisos e próximos entre si (alto consenso MBR)
            'Chame <c id="c1">run(steps=5)</c> quando o modelo não convergir.',
            'Chame <c id="c1">run(steps=5)</c> quando o modelo não converge.',
        ]
        # Testa modo determinístico (MBR + portões + orçamento) sem depender de pesos ONNX
        res_mbr = qlab.rerank_translation_candidates(
            src,
            cands,
            protected_tokens={"c1": "run(steps=5)"},
            target_char_budget=70,
            use_semantic=False,
        )
        self.assertTrue(res_mbr["best_passed_gates"])
        self.assertIn(res_mbr["best_index"], (2, 3))
        self.assertEqual(res_mbr["ranked_candidates"][-1]["index"], 0)
        self.assertIn("protected_tokens", res_mbr["ranked_candidates"][-1]["gate_failures"])

        # Testa modo QE sem referência (com score_translation_pairs e judge_translation_pairs mockados)
        with mock.patch("src.semantic_qa.score_translation_pairs", return_value=[0.90, 0.72, 0.85, 0.94]), \
                mock.patch("src.semantic_qa.judge_translation_pairs", return_value=[0.95, 0.65, 0.82, 0.96]):
            res_qe = qlab.rerank_translation_candidates(
                src,
                cands,
                protected_tokens={"c1": "run(steps=5)"},
                target_char_budget=70,
                use_semantic=True,
            )
        self.assertTrue(res_qe["used_semantic_qe"])
        self.assertEqual(res_qe["best_index"], 3, "Candidato 0 tem QE alto mockado mas falhou nos portões; vencedor deve ser 3")

    def test_04b_apply_review_queue_auto_selects_best_of_n_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = _make_sample_book(root)
            reports = {"batch_001.json": {"mqm_refine_queue": [
                {"block_id": "p002_b001", "severity": "minor", "mqm_category": "Fluency/Style", "detail": "melhorar clareza"},
            ]}}
            with mock.patch.object(qlab, "WORK_DIR", root):
                qlab.export_review_queue("bk_res", ["batch_001.json"], reports=reports)
                qpath = pdir / "review_queue.json"
                q = json.loads(qpath.read_text(encoding="utf-8"))
                q["items"][0]["suggested_translation"] = None
                q["items"][0]["candidates"] = [
                    'Chame <c id="c1">retry_policy(max_attempts=9)</c> para tratar falhas.',  # inválido (<c> alterado)
                    'Use <c id="c1">retry_policy(max_attempts=3)</c> para lidar com falhas temporárias.',
                    'Use <c id="c1">retry_policy(max_attempts=3)</c> para tratar falhas temporárias com clareza.',
                ]
                qpath.write_text(json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")
                with mock.patch("src.semantic_qa.score_translation_pairs", return_value=[0.70, 0.50, 0.95, 0.80]), \
                        mock.patch("src.semantic_qa.judge_translation_pairs", return_value=[0.70, 0.50, 0.97, 0.80]):
                    app = qlab.apply_review_queue("bk_res", recheck=False)

            self.assertEqual(app["applied_count"], 1)
            bdata = json.loads((pdir / "batches" / "batch_001.json").read_text(encoding="utf-8"))
            by_id = {b["id"]: b for b in bdata["blocks"]}
            self.assertEqual(
                by_id["p002_b001"]["translated_text"],
                'Use <c id="c1">retry_policy(max_attempts=3)</c> para lidar com falhas temporárias.',
            )

    def test_04c_quality_lab_cli_new_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_sample_book(root)
            with mock.patch.object(qlab, "WORK_DIR", root), redirect_stdout(io.StringIO()) as buf:
                rc = qlab.main(["research-brief", "bk_res"])
            self.assertEqual(rc, 0)
            self.assertIn("style_guide", json.loads(buf.getvalue()))

            with redirect_stdout(io.StringIO()) as buf2:
                rc2 = qlab.main([
                    "rerank-candidates",
                    "--source", "The model converges in 10 epochs.",
                    "--candidates", "O modelo converge em 10 épocas.", "O modelo converge em 5 épocas.",
                    "--no-semantic",
                ])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["best_translation"], "O modelo converge em 10 épocas.")


if __name__ == "__main__":
    unittest.main()
