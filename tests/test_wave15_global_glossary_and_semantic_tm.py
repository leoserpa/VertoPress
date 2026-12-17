"""
Testes TDD (Onda 15):
1. `sync_global_glossary` consolida termos canônicos, `keep_in_english`, `terms`/`book_terms` e
   `recurring_structural_labels` de projetos reais ignorando livros sintéticos de teste.
2. `build_or_load_glossary` semeia novos livros reais a partir de `global_glossary.json`,
   respeitando regras locais existentes e ignorando livros sintéticos.
3. `rerank_tm_candidates` reutiliza cache de embeddings para evitar recodificação ONNX repetida.
4. `lookup_top_k(..., use_semantic=True)` e `propagate_book_tm_hints(..., use_semantic=True)`
   injetam paráfrases semânticas em `tm_examples` e `tm_hint` (`origin="book_tm_semantic"`).
5. `cli.cmd_sync_tm` consolida a TM global e inclui estatísticas de `global_glossary` no JSON.
"""
import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cli
from src import config as cfg
from src import glossary_enforcer, semantic_qa, tm_store


class Wave15GlobalGlossaryAndSemanticTMTests(unittest.TestCase):
    def test_01_sync_global_glossary_consolidates_real_books_and_skips_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)

            for bname, canon_rag, extra_term in (
                ("book_alpha", "Geração Aumentada por Recuperação (RAG)", "agent loop"),
                ("book_beta", "geração aumentada por recuperação", "agent loop"),
                ("book_gamma", "geração aumentada por recuperação", "multi-agent"),
            ):
                bdir = tmp_work / bname
                bdir.mkdir(parents=True, exist_ok=True)
                (bdir / "glossary.json").write_text(
                    json.dumps(
                        {
                            "enforced_translations": {
                                "retrieval-augmented generation": {
                                    "canonical_pt_br": canon_rag,
                                    "allowed_pt_br": [canon_rag],
                                    "forbidden_pt": {"geração incrementada": canon_rag},
                                },
                                extra_term: {
                                    "canonical_pt_br": "laço de agente" if extra_term == "agent loop" else "multiagente",
                                    "allowed_pt_br": ["laço de agente"] if extra_term == "agent loop" else ["multiagente"],
                                    "forbidden_pt": {},
                                },
                            },
                            "keep_in_english": ["LangGraph", "pipeline"],
                            "terms": {"context window": "janela de contexto"},
                            "book_terms": {"evals": "avaliações"},
                            "recurring_structural_labels": [
                                {"source_label": "Key Takeaway:", "occurrences": 4, "canonical_pt_br": "Lição principal:"}
                            ],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            # Livro sintético não pode poluir o glossário global
            synth_dir = tmp_work / "_test_noise"
            synth_dir.mkdir(parents=True, exist_ok=True)
            (synth_dir / "glossary.json").write_text(
                json.dumps(
                    {
                        "enforced_translations": {
                            "bogus synthetic term": {
                                "canonical_pt_br": "termo sintético espúrio",
                                "allowed_pt_br": ["termo sintético espúrio"],
                                "forbidden_pt": {},
                            }
                        },
                        "keep_in_english": ["SYNTHETIC_TOKEN_XYZ"],
                        "terms": {"bogus key": "valor falso"},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            stats = glossary_enforcer.sync_global_glossary(work_dir=tmp_work)
            gg_path = tmp_work / "global_glossary.json"
            self.assertTrue(gg_path.is_file(), "sync_global_glossary deve criar global_glossary.json")
            self.assertEqual(stats["books_scanned"], 3)

            gg = json.loads(gg_path.read_text(encoding="utf-8"))
            enf = gg["enforced_translations"]
            self.assertIn("agent loop", enf)
            self.assertIn("multi-agent", enf)
            self.assertNotIn("bogus synthetic term", enf)
            # Voto majoritário vence canonical_pt_br e ambas variantes permanecem permitidas
            rag_rule = enf["retrieval-augmented generation"]
            self.assertEqual(rag_rule["canonical_pt_br"], "geração aumentada por recuperação")
            self.assertIn("Geração Aumentada por Recuperação (RAG)", rag_rule["allowed_pt_br"])
            self.assertIn("geração aumentada por recuperação", rag_rule["allowed_pt_br"])

            self.assertIn("LangGraph", gg["keep_in_english"])
            self.assertNotIn("SYNTHETIC_TOKEN_XYZ", gg["keep_in_english"])
            self.assertEqual(gg["terms"].get("context window"), "janela de contexto")
            self.assertEqual(gg["terms"].get("evals"), "avaliações")
            self.assertNotIn("bogus key", gg["terms"])
            self.assertEqual(gg["structural_labels"].get("Key Takeaway:"), "Lição principal:")

    def test_02_build_or_load_glossary_seeds_from_global_glossary_for_real_books_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            (tmp_work / "global_glossary.json").write_text(
                json.dumps(
                    {
                        "locale": "pt-BR",
                        "enforced_translations": {
                            "agentic coding": {
                                "canonical_pt_br": "programação agêntica",
                                "allowed_pt_br": ["programação agêntica"],
                                "forbidden_pt": {},
                            },
                            "subagent": {
                                "canonical_pt_br": "subagente",
                                "allowed_pt_br": ["subagente"],
                                "forbidden_pt": {},
                            },
                        },
                        "keep_in_english": ["LangGraph"],
                        "terms": {"memory layer": "camada de memória"},
                        "structural_labels": {"Key Takeaway:": "Lição principal:"},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            real_dir = tmp_work / "new_real_book"
            real_dir.mkdir(parents=True, exist_ok=True)
            # Regra local já existente deve prevalecer sobre a regra global para o mesmo termo
            (real_dir / "glossary.json").write_text(
                json.dumps(
                    {
                        "enforced_translations": {
                            "subagent": {
                                "canonical_pt_br": "agente auxiliar",
                                "allowed_pt_br": ["agente auxiliar"],
                                "forbidden_pt": {},
                            }
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            blocks = [{"type": "PROSE", "source_text": "Key Takeaway:"} for _ in range(3)]
            loaded = glossary_enforcer.build_or_load_glossary(real_dir, all_blocks=blocks)
            self.assertIn("agentic coding", loaded["enforced_translations"])
            self.assertEqual(loaded["enforced_translations"]["subagent"]["canonical_pt_br"], "agente auxiliar")
            self.assertIn("LangGraph", loaded["keep_in_english"])
            self.assertEqual(loaded["terms"]["memory layer"], "camada de memória")
            self.assertEqual(loaded["recurring_structural_labels"][0]["canonical_pt_br"], "Lição principal:")

            synth_dir = tmp_work / "_test_synth_book"
            synth_dir.mkdir(parents=True, exist_ok=True)
            synth_loaded = glossary_enforcer.build_or_load_glossary(synth_dir)
            self.assertNotIn("agentic coding", synth_loaded["enforced_translations"])
            self.assertNotIn("LangGraph", synth_loaded["keep_in_english"])

    def test_03_rerank_tm_candidates_uses_embedding_cache_to_avoid_reencoding(self):
        encoded_calls = []

        def fake_encode(texts, prefix="query: ", batch_size=16):
            encoded_calls.append(list(texts))
            vecs = []
            for t in texts:
                low = t.lower()
                if "latency" in low or "cache" in low:
                    v = np.array([0.92, 0.39, 0.0, 0.0], dtype=np.float32)
                else:
                    v = np.array([0.0, 0.1, 0.99, 0.0], dtype=np.float32)
                v = v / np.linalg.norm(v)
                vecs.append(v)
            return np.vstack(vecs)

        cands = [
            ("To reduce latency in production, cache frequent queries in memory.", "Para reduzir a latência em produção, mantenha consultas frequentes em cache na memória."),
            ("Unrelated chapter summary about static HTML rendering.", "Resumo não relacionado sobre renderização estática."),
        ]
        emb_cache = {}
        with mock.patch.object(semantic_qa, "_load_runtime", return_value=True), \
             mock.patch.object(semantic_qa, "encode_texts", side_effect=fake_encode):
            r1 = semantic_qa.rerank_tm_candidates(
                "For lower production latency, store frequent queries in an in-memory cache.",
                cands,
                min_cosine=0.84,
                embedding_cache=emb_cache,
            )
            self.assertIsNotNone(r1)
            self.assertEqual(r1["match_type"], "semantic")
            calls_after_first = len(encoded_calls)
            encoded_calls.clear()

            r2 = semantic_qa.rerank_tm_candidates(
                "Lower production latency requires caching frequent user queries in memory.",
                cands,
                min_cosine=0.84,
                embedding_cache=emb_cache,
            )
            self.assertIsNotNone(r2)
            # Na segunda chamada apenas a query nova é codificada (1 item, não os candidatos cacheados)
            self.assertGreaterEqual(calls_after_first, 2)
            self.assertEqual(len(encoded_calls), 1)
            self.assertEqual(len(encoded_calls[0]), 1)

    def test_04_lookup_top_k_and_propagate_book_tm_hints_inject_semantic_paraphrase(self):
        para_src = "To reduce latency in production, cache frequent queries in memory."
        para_trn = "Para reduzir a latência em produção, mantenha consultas frequentes em cache na memória."
        query_src = "For lower production latency, store frequent queries in an in-memory cache."

        idx = tm_store.FuzzyTMIndex({para_src: para_trn})
        self.assertEqual(idx.lookup_top_k(query_src, k=3, min_score=80.0, use_semantic=False), [])

        sem_result = {
            "matched_source": para_src,
            "suggested_translation": para_trn,
            "score": 91.2,
            "match_type": "semantic",
        }
        with mock.patch("src.semantic_qa.is_semantic_qa_available", return_value=True), \
             mock.patch("src.semantic_qa.rerank_tm_candidates", return_value=sem_result):
            top_sem = idx.lookup_top_k(query_src, k=3, min_score=80.0, use_semantic=True)
            self.assertEqual(len(top_sem), 1)
            self.assertEqual(top_sem[0]["match_type"], "semantic")
            self.assertAlmostEqual(top_sem[0]["score"], 91.2, places=1)

            with tempfile.TemporaryDirectory() as tmp:
                tmp_work = Path(tmp)
                book_id = "sem_tm_book"
                pdir = tmp_work / book_id
                bdir = pdir / "batches"
                bdir.mkdir(parents=True, exist_ok=True)
                (pdir / "book_tm.json").write_text(
                    json.dumps({"exact_map": {para_src: para_trn}, "plain_map": {}}, ensure_ascii=False),
                    encoding="utf-8",
                )
                (bdir / "batch_001.json").write_text(
                    json.dumps(
                        {
                            "book_id": book_id,
                            "blocks": [
                                {"id": "p1_b001", "page": 1, "type": "PROSE", "source_text": query_src, "translated_text": ""}
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                with mock.patch.object(tm_store, "WORK_DIR", tmp_work):
                    res = tm_store.propagate_book_tm_hints(book_id, include_images=False, use_semantic=True)
                self.assertEqual(res["semantic_hints_injected"], 1)
                b_after = json.loads((bdir / "batch_001.json").read_text(encoding="utf-8"))
                blk = b_after["blocks"][0]
                self.assertEqual(blk["tm_hint"]["origin"], "book_tm_semantic")
                self.assertEqual(blk["tm_examples"][0]["origin"], "book_tm_semantic")

    def test_05_cmd_sync_tm_outputs_global_glossary_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_work = Path(tmp)
            bdir = tmp_work / "real_book_one"
            bdir.mkdir(parents=True, exist_ok=True)
            (bdir / "glossary.json").write_text(
                json.dumps(
                    {
                        "enforced_translations": {
                            "guardrail": {"canonical_pt_br": "guardrail", "allowed_pt_br": ["guardrail"], "forbidden_pt": {}}
                        },
                        "keep_in_english": ["guardrail"],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (tmp_work / "tm_real_book_one.json").write_text(
                json.dumps({"Hello world": "Olá, mundo"}, ensure_ascii=False),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with mock.patch.object(cfg, "WORK_DIR", tmp_work), \
                 mock.patch.object(tm_store, "WORK_DIR", tmp_work), \
                 redirect_stdout(buf):
                cli.cmd_sync_tm(argparse.Namespace(book_id=None, autofill_exact=False, no_images=False))
            out = json.loads(buf.getvalue())
            self.assertEqual(out["global_tm_entries"], 1)
            self.assertIn("global_glossary", out)
            self.assertEqual(out["global_glossary"]["books_scanned"], 1)
            self.assertTrue((tmp_work / "global_glossary.json").is_file())


if __name__ == "__main__":
    unittest.main()
