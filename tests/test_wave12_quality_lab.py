"""
Testes TDD do Laboratório de Qualidade de Tradução (`src/quality_lab.py`, Wave 12):
1. Registro automático de correções (`corrections.jsonl`) quando um bloco já aprovado muda de tradução.
2. Exportação das correções como pares de preferência (formato DPO: `prompt`, `chosen`, `rejected`).
3. Métrica chrF++ (Popović 2015/2017) implementada localmente, sem dependências pesadas.
4. Benchmark Gold: montagem do conjunto (casos difíceis primeiro, sem vazar a referência) e nota automática
   com portões objetivos (tokens protegidos, números, eco em inglês, HTML) e detecção de regressão.
5. Revisão cruzada entre modelos: exportação da fila `review_queue.json` e aplicação validada das sugestões.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cli
import src.quality_lab as qlab
import src.tm_store as tm_store_mod
from src.tm_store import propagate_book_tm_hints, record_approved_batch_to_book_tm


def _write_batch(pdir: Path, name: str, blocks: list) -> Path:
    (pdir / "batches").mkdir(parents=True, exist_ok=True)
    bp = pdir / "batches" / name
    bp.write_text(json.dumps({"batch_index": 1, "blocks": blocks}, ensure_ascii=False, indent=2), encoding="utf-8")
    return bp


class QualityLabTests(unittest.TestCase):
    # ------------------------------------------------------------------ 1
    def test_01_corrections_logged_only_when_approved_block_changes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bk").mkdir()
            blk = {"id": "p004_b002", "page": 4, "type": "PROSE",
                   "source_text": "The agent eventually converges.",
                   "translated_text": "O agente eventualmente converge."}
            with mock.patch.object(tm_store_mod, "WORK_DIR", root), mock.patch.object(qlab, "WORK_DIR", root):
                record_approved_batch_to_book_tm("bk", [dict(blk)])
                record_approved_batch_to_book_tm("bk", [dict(blk)])
                self.assertFalse((root / "bk" / "corrections.jsonl").exists())
                fixed = {**blk, "translated_text": "Com o tempo, o agente converge."}
                record_approved_batch_to_book_tm("bk", [fixed])
                propagate_book_tm_hints("bk")
            lines = (root / "bk" / "corrections.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["block_id"], "p004_b002")
            self.assertEqual(rec["rejected"], "O agente eventualmente converge.")
            self.assertEqual(rec["chosen"], "Com o tempo, o agente converge.")
            self.assertEqual(rec["origin"], "approved_revision")
            tm_data = json.loads((root / "bk" / "book_tm.json").read_text(encoding="utf-8"))
            self.assertEqual(tm_data["block_map"]["p004_b002"], "Com o tempo, o agente converge.")

    # ------------------------------------------------------------------ 2
    def test_02_export_corrections_as_deduplicated_preference_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for book in ("a", "b"):
                (root / book).mkdir()
            rec = {"block_id": "p1_b1", "page": 1, "source_text": "Assuming that x holds.",
                   "rejected": "Assumindo que x vale.", "chosen": "Supondo que x vale.", "origin": "approved_revision"}
            with mock.patch.object(qlab, "WORK_DIR", root):
                qlab.append_correction_records("a", [rec, rec])
                qlab.append_correction_records("b", [{**rec, "block_id": "p9_b9"}])
                out = root / "pairs.jsonl"
                res = qlab.export_corrections_dataset(out)
            self.assertEqual(res["pairs_count"], 1)
            pair = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(pair["chosen"], "Supondo que x vale.")
            self.assertEqual(pair["rejected"], "Assumindo que x vale.")
            self.assertIn("Assuming that x holds.", pair["prompt"])

    # ------------------------------------------------------------------ 3
    def test_03_chrf_plus_plus_metric_bounds(self) -> None:
        self.assertAlmostEqual(qlab.chrf_pp("O agente converge rápido.", "O agente converge rápido."), 100.0, places=4)
        self.assertLess(qlab.chrf_pp("xyz qwv", "O agente converge rápido."), 5.0)
        mid = qlab.chrf_pp("O agente converge devagar.", "O agente converge rápido.")
        self.assertTrue(30.0 < mid < 95.0, mid)
        self.assertEqual(qlab.chrf_pp("", ""), 100.0)
        self.assertEqual(qlab.chrf_pp("", "algo"), 0.0)

    # ------------------------------------------------------------------ 4
    def _make_book(self, root: Path) -> None:
        pdir = root / "bk"
        _write_batch(pdir, "batch_001.json", [
            {"id": "p001_b001", "page": 1, "type": "PROSE",
             "source_text": 'Call <c id="c1">run()</c> to start the agent loop now.',
             "translated_text": 'Chame <c id="c1">run()</c> para iniciar o laço do agente agora.',
             "protected_tokens": {"c1": "run()"}, "target_char_budget": 60},
            {"id": "p001_b002", "page": 1, "type": "HEADING",
             "source_text": "Risk management basics", "translated_text": "Fundamentos de gestão de risco"},
            {"id": "p001_b003", "page": 1, "type": "CODE_BLOCK",
             "source_text": "x = compute(1, 2)", "translated_text": "x = compute(1, 2)"},
            {"id": "p001_b004", "page": 1, "type": "PROSE",
             "source_text": "Watermark text here please ignore", "translated_text": "[REMOVE_WATERMARK]"},
            {"id": "p002_b001", "page": 2, "type": "PROSE",
             "source_text": "The portfolio lost 12.5% in 2022 because of rates.",
             "translated_text": "A carteira perdeu 12,5% em 2022 por causa dos juros."},
        ])
        qlab_records = [{"block_id": "p002_b001", "page": 2,
                         "source_text": "The portfolio lost 12.5% in 2022 because of rates.",
                         "rejected": "O portfólio perdeu 12,5% em 2022 devido às taxas.",
                         "chosen": "A carteira perdeu 12,5% em 2022 por causa dos juros.",
                         "origin": "approved_revision"}]
        with mock.patch.object(qlab, "WORK_DIR", root):
            qlab.append_correction_records("bk", qlab_records)

    def test_04a_gold_benchmark_prioritizes_hard_cases_and_hides_references(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_book(root)
            out = root / "gold"
            with mock.patch.object(qlab, "WORK_DIR", root):
                res = qlab.build_gold_benchmark(out, book_ids=["bk"], max_segments=10, seed=7)
            self.assertEqual(res["segments_count"], 3)
            refs = [json.loads(ln) for ln in (out / "gold_references.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(refs[0]["id"], "bk::p002_b001")
            self.assertTrue(refs[0]["hard_case"])
            self.assertNotIn("bk::p001_b003", {r["id"] for r in refs})
            gold_batch = json.loads((out / "gold_batch.json").read_text(encoding="utf-8"))
            raw = json.dumps(gold_batch, ensure_ascii=False)
            self.assertNotIn("laço do agente", raw, "A referência vazou para o lote a traduzir")
            self.assertTrue(all(b["translated_text"] is None for b in gold_batch["blocks"]))

    def test_04b_score_benchmark_gates_and_regression(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_book(root)
            out = root / "gold"
            with mock.patch.object(qlab, "WORK_DIR", root):
                qlab.build_gold_benchmark(out, book_ids=["bk"], max_segments=10, seed=7)
            refs = {json.loads(ln)["id"]: json.loads(ln) for ln in
                    (out / "gold_references.jsonl").read_text(encoding="utf-8").splitlines()}

            perfect = json.loads((out / "gold_batch.json").read_text(encoding="utf-8"))
            for b in perfect["blocks"]:
                b["translated_text"] = refs[b["id"]]["reference"]
            perfect_path = root / "cand_perfect.json"
            perfect_path.write_text(json.dumps(perfect, ensure_ascii=False), encoding="utf-8")
            rep_ok = qlab.score_benchmark(out, perfect_path, semantic=False)
            self.assertAlmostEqual(rep_ok["chrf_pp"], 100.0, places=3)
            self.assertEqual(rep_ok["hard_gate_pass_rate"], 1.0)
            self.assertEqual(rep_ok["missing_count"], 0)

            bad = json.loads((out / "gold_batch.json").read_text(encoding="utf-8"))
            for b in bad["blocks"]:
                if b["id"] == "bk::p001_b001":
                    b["translated_text"] = 'Chame <c id="c1">start()</c> para iniciar o laço do agente agora.'
                elif b["id"] == "bk::p002_b001":
                    b["translated_text"] = "A carteira perdeu 15% em 2021 por causa dos juros."
                else:
                    b["translated_text"] = None
            bad_path = root / "cand_bad.json"
            bad_path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
            rep_bad = qlab.score_benchmark(out, bad_path, baseline_path=out / "benchmark_report.json",
                                           semantic=False, report_path=root / "bad_report.json")
            self.assertEqual(rep_bad["missing_count"], 1)
            self.assertEqual(rep_bad["gate_failures"]["protected_tokens"], 1)
            self.assertEqual(rep_bad["gate_failures"]["numbers"], 1)
            self.assertTrue(rep_bad["regression"]["is_regression"])
            self.assertLess(rep_bad["chrf_pp"], rep_ok["chrf_pp"])

    # ------------------------------------------------------------------ 5
    def test_05a_export_review_queue_from_mqm_items(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_book(root)
            reports = {"batch_001.json": {"mqm_refine_queue": [
                {"block_id": "p002_b001", "severity": "major", "mqm_category": "Accuracy/Mistranslation",
                 "detail": "Sentido divergente"},
            ]}}
            with mock.patch.object(qlab, "WORK_DIR", root):
                res = qlab.export_review_queue("bk", ["batch_001.json"], reports=reports)
            self.assertEqual(res["items_count"], 1)
            queue = json.loads((root / "bk" / "review_queue.json").read_text(encoding="utf-8"))
            item = queue["items"][0]
            self.assertEqual(item["block_id"], "p002_b001")
            self.assertEqual(item["current_translation"], "A carteira perdeu 12,5% em 2022 por causa dos juros.")
            self.assertIsNone(item["suggested_translation"])
            self.assertTrue(queue["reviewer_rules"])

    def test_05b_apply_review_queue_validates_suggestions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_book(root)
            reports = {"batch_001.json": {"mqm_refine_queue": [
                {"block_id": "p001_b001", "severity": "minor", "mqm_category": "Fluency/Style", "detail": "x"},
                {"block_id": "p001_b002", "severity": "minor", "mqm_category": "Fluency/Style", "detail": "y"},
                {"block_id": "p002_b001", "severity": "major", "mqm_category": "Accuracy", "detail": "z"},
            ]}}
            with mock.patch.object(qlab, "WORK_DIR", root):
                qlab.export_review_queue("bk", ["batch_001.json"], reports=reports)
                qpath = root / "bk" / "review_queue.json"
                queue = json.loads(qpath.read_text(encoding="utf-8"))
                for it in queue["items"]:
                    if it["block_id"] == "p001_b001":
                        it["suggested_translation"] = 'Chame <c id="c1">start()</c> para iniciar o agente.'
                    elif it["block_id"] == "p001_b002":
                        it["suggested_translation"] = "Noções básicas de gestão de risco"
                    else:
                        it["suggested_translation"] = "A carteira caiu 12,5% em 2022 por causa dos juros."
                qpath.write_text(json.dumps(queue, ensure_ascii=False), encoding="utf-8")
                res = qlab.apply_review_queue("bk", recheck=False)
            self.assertEqual(res["applied_count"], 2)
            self.assertEqual(res["rejected_count"], 1)
            self.assertIn("protected_tokens_changed", res["rejected"][0]["reasons"])
            bdata = json.loads((root / "bk" / "batches" / "batch_001.json").read_text(encoding="utf-8"))
            by_id = {b["id"]: b for b in bdata["blocks"]}
            self.assertEqual(by_id["p001_b002"]["translated_text"], "Noções básicas de gestão de risco")
            self.assertIn('<c id="c1">run()</c>', by_id["p001_b001"]["translated_text"])
            corr = [json.loads(ln) for ln in (root / "bk" / "corrections.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sum(1 for c in corr if c["origin"] == "cross_model_review"), 2)

    def test_05c_check_batch_cli_dispatches_review_flags(self) -> None:
        with mock.patch.object(qlab, "export_review_queue", return_value={"items_count": 0}) as m_exp, \
                mock.patch.object(qlab, "apply_review_queue", return_value={"applied_count": 0}) as m_app:
            with redirect_stdout(io.StringIO()):
                cli.cmd_check_batch(argparse.Namespace(book_id="bk", batch_files=["batch_001.json"],
                                                       no_fix=False, lenient=False,
                                                       export_review=True, apply_review=False))
                cli.cmd_check_batch(argparse.Namespace(book_id="bk", batch_files=["batch_001.json"],
                                                       no_fix=False, lenient=False,
                                                       export_review=False, apply_review=True))
        m_exp.assert_called_once()
        m_app.assert_called_once()

    def test_05d_module_cli_benchmark_build(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_book(root)
            with mock.patch.object(qlab, "WORK_DIR", root), redirect_stdout(io.StringIO()) as buf:
                rc = qlab.main(["benchmark-build", "--books", "bk", "--out", str(root / "g"), "--max", "5"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["segments_count"], 3)


if __name__ == "__main__":
    unittest.main()
