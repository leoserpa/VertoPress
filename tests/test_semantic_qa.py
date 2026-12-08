import unittest
from unittest.mock import patch

from src import semantic_qa


class TestSemanticQA(unittest.TestCase):
    def test_graceful_fallback_when_model_unavailable(self) -> None:
        with (
            patch.object(semantic_qa, "_load_runtime", return_value=False),
            patch.object(semantic_qa, "_load_judge_runtime", return_value=False),
        ):
            self.assertFalse(semantic_qa.is_semantic_qa_available())
            self.assertFalse(semantic_qa.is_cross_encoder_judge_available())
            self.assertIsNone(semantic_qa.score_translation_pairs([("Hello world", "Olá mundo")]))
            self.assertIsNone(semantic_qa.judge_translation_pairs([("Hello world", "Olá mundo")]))
            self.assertEqual(
                semantic_qa.audit_batch_semantics(
                    [
                        {
                            "id": "p001_b001",
                            "page": 1,
                            "type": "PROSE",
                            "source_text": "Machine learning systems require monitoring in production.",
                            "translated_text": "Sistemas de machine learning.",
                        }
                    ]
                ),
                [],
            )

    def test_real_onnx_model_separates_ok_from_omission_and_mismatch(self) -> None:
        if not semantic_qa.is_semantic_qa_available():
            self.skipTest("Modelo ONNX opcional assets/models/bilingual_qa não instalado.")

        pairs = [
            (
                "Machine learning models in production require continuous monitoring and evaluation.",
                "Modelos de machine learning em produção exigem monitoramento e avaliação contínuos.",
            ),
            (
                "Machine learning models in production require continuous monitoring and evaluation.",
                "Modelos de machine learning.",
            ),
            (
                "Machine learning models in production require continuous monitoring and evaluation.",
                "A receita de bolo de chocolate leva ovos, açúcar e farinha de trigo.",
            ),
        ]
        scores = semantic_qa.score_translation_pairs(pairs)
        self.assertIsNotNone(scores)
        assert scores is not None
        self.assertGreater(scores[0], 0.80)
        self.assertLess(scores[1], 0.68)
        self.assertLess(scores[2], 0.55)

    def test_audit_batch_semantics_flags_only_omission_block(self) -> None:
        if not semantic_qa.is_semantic_qa_available():
            self.skipTest("Modelo ONNX opcional assets/models/bilingual_qa não instalado.")

        blocks = [
            {
                "id": "p001_b001",
                "page": 1,
                "type": "PROSE",
                "source_text": "Feature engineering transforms raw data into informative signals for models.",
                "translated_text": "A engenharia de atributos transforma dados brutos em sinais informativos para os modelos.",
            },
            {
                "id": "p001_b002",
                "page": 1,
                "type": "PROSE",
                "source_text": "Data distribution shifts can silently degrade model performance over time in production.",
                "translated_text": "Dados em produção.",
            },
            {
                "id": "p001_b003",
                "page": 1,
                "type": "CODE_BLOCK",
                "source_text": "def train_model(x, y): return fit(x, y)",
                "translated_text": "def train_model(x, y): return fit(x, y)",
            },
        ]
        warnings = semantic_qa.audit_batch_semantics(blocks)
        ids = [w["block_id"] for w in warnings]
        self.assertEqual(ids, ["p001_b002"])
        self.assertEqual(warnings[0]["severity"], "high")

    def test_cross_encoder_judge_catches_negation_drop_in_cascade(self) -> None:
        if not semantic_qa.is_cross_encoder_judge_available():
            self.skipTest("Modelo ONNX opcional assets/models/cross_encoder_qa não instalado.")

        blocks = [
            {
                "id": "p002_b001",
                "page": 2,
                "type": "PROSE",
                "source_text": "You should not ignore data drift in production systems.",
                "translated_text": "Você não deve ignorar o desvio de dados em sistemas de produção.",
            },
            {
                "id": "p002_b002",
                "page": 2,
                "type": "PROSE",
                "source_text": "You should not ignore data drift in production systems.",
                "translated_text": "Você deve ignorar o desvio de dados em sistemas de produção.",
            },
        ]
        warnings = semantic_qa.audit_batch_semantics(blocks)
        ids = [w["block_id"] for w in warnings]
        self.assertEqual(ids, ["p002_b002"])
        self.assertIsNotNone(warnings[0].get("judge_score"))
        self.assertLess(warnings[0]["judge_score"], 0.75)


if __name__ == "__main__":
    unittest.main()
