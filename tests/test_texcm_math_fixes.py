import unittest

from src.classifier import classify_block
from src.math_protector import (
    decode_math_font_text,
    decode_texcm_math_font_text,
    is_texcm_math_font,
)
from src.pdf_extractor import _extract_math_block_prose_labels


class TestTeXCMMathFixes(unittest.TestCase):
    def test_decode_texcm_math_fonts(self):
        self.assertTrue(is_texcm_math_font("ABCDEF+TeXCMMathsSymbols"))
        self.assertTrue(is_texcm_math_font("TeXCMMathsExtension"))
        self.assertFalse(is_texcm_math_font("TimesNewRoman"))

        self.assertEqual(
            decode_texcm_math_font_text("TeXCMMathsSymbols", "ð Þ ¼ þ 6¼ \x02 \x03 \x04 \x05"),
            "( ) = + ≠ − × ≥ ≈",
        )
        self.assertEqual(
            decode_texcm_math_font_text("TeXCMMathsExtension", "P X p ."),
            "∑ ∑ √ /",
        )
        self.assertEqual(
            decode_texcm_math_font_text("TeXCMMathsItalic", "2:02 ; ="),
            "2.02 , /",
        )
        self.assertEqual(
            decode_texcm_math_font_text("TeXCMRoman", "\x01Y \x02Y"),
            "Y Y",
        )
        # Fontes normais nunca devem ser alteradas
        self.assertEqual(
            decode_math_font_text("TimesLTStd-Roman", "2:02 P X"),
            "2:02 P X",
        )

    def test_classifier_preserves_decoded_table_fractions_and_math_fragments(self):
        # Fração de tabela após decodificação TeXCM (990,000 = 2.02%) -> SKIP (não redigir)
        self.assertEqual(
            classify_block([{"font": "Times", "text": "990, 000 = 2.02%", "flags": 0}], "990, 000 = 2.02%"),
            "SKIP",
        )
        # Somatório e expoentes isolados -> MATH_BLOCK / SKIP
        self.assertEqual(
            classify_block([{"font": "TeXCMMathsExtension", "text": "∑n", "flags": 0}], "∑n"),
            "MATH_BLOCK",
        )
        self.assertEqual(
            classify_block([{"font": "TeXCMMathsSymbols", "text": ")^2", "flags": 0}], ")^2"),
            "SKIP",
        )
        self.assertEqual(
            classify_block([{"font": "Times", "text": "n", "flags": 2}], "n"),
            "SKIP",
        )
        # Micro-variáveis de equação ('Yt', 'Yc', 'var' em itálico) -> MATH_BLOCK
        self.assertEqual(
            classify_block([{"font": "Times", "text": "Yt", "flags": 2, "size": 7.5}], "Yt"),
            "MATH_BLOCK",
        )
        self.assertEqual(
            classify_block([{"font": "Times", "text": "var", "flags": 2, "size": 9.5}], "var"),
            "MATH_BLOCK",
        )
        # Expressão com operador asterisco Unicode (U+2217) -> MATH_BLOCK
        self.assertEqual(
            classify_block([{"font": "Times", "text": "n2 ∗n∗var Y", "flags": 0}], "n2 ∗n∗var Y"),
            "MATH_BLOCK",
        )

    def test_classifier_allows_prose_with_decoded_minus_sign(self):
        txt = ", so the T value will be close to 1 or close to −1,"
        self.assertEqual(
            classify_block([{"font": "TimesLTStd-Roman", "text": txt, "flags": 0}], txt),
            "PROSE",
        )

    def test_math_block_hybrid_extracts_prose_with_parentheses_but_skips_math_calls(self):
        group = [
            {
                "bbox": [59.8, 458.3, 370.0, 469.6],
                "dir": [1.0, 0.0],
                "spans": [
                    {
                        "text": "● Compute the metric (the average):",
                        "bbox": [59.8, 458.3, 210.0, 469.6],
                        "font": "TimesLTStd-Roman",
                        "size": 10.0,
                        "flags": 0,
                        "color": 0,
                    },
                    {
                        "text": "var(Y) = 1/n",
                        "bbox": [215.0, 458.3, 280.0, 469.6],
                        "font": "TimesLTStd-Italic",
                        "size": 10.0,
                        "flags": 2,
                        "color": 0,
                    },
                ],
            }
        ]
        extracted, _ = _extract_math_block_prose_labels(group, page_num=211, seq=1, tm_cache={})
        self.assertEqual(len(extracted), 1)
        self.assertIn("Compute the metric (the average):", extracted[0]["source_text"])


if __name__ == "__main__":
    unittest.main()
