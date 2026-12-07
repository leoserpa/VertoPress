"""Testes unitários para as 5 melhorias de precisão e inteligência editorial do motor."""
import unittest
import cv2
import numpy as np

from src.editorial_polisher import polish_editorial_pt_br
from src.glossary_enforcer import extract_recurring_structural_labels
from src.image_inpaint import _compute_outside_white_bg_mask, _surgical_erase_region
from src.image_pipeline import is_pure_console_or_code_output_region


class TestPrecisionIntelligenceUpgrades(unittest.TestCase):
    def test_pure_console_and_dataframe_regions_auto_skipped(self):
        self.assertTrue(is_pure_console_or_code_output_region("https://api.example.com/data?limit=10"))
        self.assertTrue(is_pure_console_or_code_output_region("&limit=10&format=json"))
        self.assertTrue(is_pure_console_or_code_output_region("Name: count, dtype: int64"))
        self.assertTrue(is_pure_console_or_code_output_region('{"status": "success", "count": 10}'))
        self.assertTrue(is_pure_console_or_code_output_region('INFO: HTTP Request: POST https://api.openai.com/v1/chat'))
        self.assertTrue(is_pure_console_or_code_output_region("False False False"))
        self.assertTrue(is_pure_console_or_code_output_region("play_id inning_number pitcher_name"))
        self.assertTrue(is_pure_console_or_code_output_region("title\ntext"))
        self.assertTrue(is_pure_console_or_code_output_region("rental_count bigint"))
        # Rótulos normais em inglês NÃO devem ser marcados como skip_region
        self.assertFalse(is_pure_console_or_code_output_region("Query Parameters"))
        self.assertFalse(is_pure_console_or_code_output_region("AI coding companions"))
        self.assertFalse(is_pure_console_or_code_output_region("Extract"))

    def test_outside_white_bg_mask_protects_colored_circle_border(self):
        # Cria imagem 120x120 branca com círculo azul sólido no centro e "texto" branco dentro do círculo
        img = np.full((120, 120, 3), 255, dtype=np.uint8)
        circle_rgb = (140, 160, 200)
        cv2.circle(img, (60, 60), 42, circle_rgb, -1)
        # Simula texto branco no interior do círculo (longe da borda)
        img[56:64, 42:78] = (255, 255, 255)

        roi = img[10:110, 10:110]
        outside_mask = _compute_outside_white_bg_mask(roi, np.array(circle_rgb, dtype=np.float32))
        self.assertIsNotNone(outside_mask)
        # Cantos brancos externos devem estar protegidos (True)
        self.assertTrue(bool(outside_mask[0, 0]))
        self.assertTrue(bool(outside_mask[99, 99]))
        # Texto branco interno ao círculo NÃO deve estar na máscara externa (False)
        self.assertFalse(bool(outside_mask[50, 50]))

        # Ao apagar a região com _surgical_erase_region, os cantos brancos externos permanecem brancos
        # e o texto interno é substituído pela cor do círculo
        reg = {
            "bbox": [12, 12, 108, 108],
            "bg_color": "#8ca0c8",
            "bg_std": 5.0,
            "bg_type": "solid",
        }
        _surgical_erase_region(img, reg)
        # Canto branco fora do círculo permanece branco intacto
        self.assertEqual(tuple(int(c) for c in img[12, 12]), (255, 255, 255))
        # Texto interno apagado para a cor do círculo
        self.assertEqual(tuple(int(c) for c in img[60, 60]), circle_rgb)

    def test_complex_art_inpaint_preserves_unrelated_background_pixels(self):
        # Fundo complexo com gradiente + linha de ilustração vermelha + texto preto no centro
        img = np.zeros((100, 140, 3), dtype=np.uint8)
        for x in range(140):
            img[:, x] = (180 + (x % 60), 190, 200)
        # Traço ilustrativo vermelho distante do texto preto
        img[15:25, 20:120] = (220, 40, 40)
        # Texto preto pequeno no centro
        img[50:58, 45:95] = (15, 15, 15)
        reg = {
            "bbox": [12, 12, 128, 88],
            "bg_color": "#c8bec8",
            "fg_color": "#0f0f0f",
            "bg_std": 35.0,
            "bg_type": "complex_art",
        }
        _surgical_erase_region(img, reg)
        # O traço vermelho ilustrativo deve permanecer preservado (R > 180, G < 90)
        self.assertGreater(int(img[20, 70, 0]), 180)
        self.assertLess(int(img[20, 70, 1]), 90)
        # O texto preto no centro deve ter sido apagado (luminância > 120)
        self.assertGreater(int(img[54, 70].mean()), 120)

    def test_extract_recurring_structural_labels_detects_repeated_callouts(self):
        blocks = [
            {"type": "PROSE", "source_text": "TRY IT NOW"},
            {"type": "PROSE", "source_text": "TRY IT NOW"},
            {"type": "PROSE", "source_text": "TRY IT NOW"},
            {"type": "PROSE", "source_text": "Key Takeaway:"},
            {"type": "PROSE", "source_text": "Key Takeaway:"},
            {"type": "PROSE", "source_text": "Key Takeaway:"},
            {"type": "PROSE", "source_text": "Unique sentence appearing once."},
            {"type": "PROSE", "source_text": "Figure 1.1"},
            {"type": "PROSE", "source_text": "Figure 1.1"},
            {"type": "PROSE", "source_text": "Figure 1.1"},
            {"type": "CODE", "source_text": "rows = []"},
            {"type": "CODE", "source_text": "rows = []"},
            {"type": "CODE", "source_text": "rows = []"},
        ]
        recurring = extract_recurring_structural_labels(blocks, min_count=3)
        labels = [item["source_label"] for item in recurring]
        self.assertIn("TRY IT NOW", labels)
        self.assertIn("Key Takeaway:", labels)
        self.assertNotIn("Unique sentence appearing once.", labels)
        self.assertNotIn("Figure 1.1", labels)
        self.assertNotIn("rows = []", labels)

    def test_editorial_polisher_fixes_comprehensive_and_library_false_cognates(self):
        p1, notes1 = polish_editorial_pt_br(
            "Este é um guia compreensivo.",
            source_text="This is a comprehensive guide.",
        )
        self.assertIn("abrangente", p1)
        self.assertTrue(notes1)

        p2, notes2 = polish_editorial_pt_br(
            "Importe a livraria pandas para análise de dados.",
            source_text="Import the pandas library for data analysis.",
        )
        self.assertIn("biblioteca", p2)
        self.assertTrue(notes2)

        # Não altera se a origem em inglês realmente fala de bookstore
        p3, _ = polish_editorial_pt_br(
            "Compre o livro em uma livraria local.",
            source_text="Buy the book at a local bookstore.",
        )
        self.assertIn("livraria", p3)


if __name__ == "__main__":
    unittest.main()
