# ADR-009: Ignorar `/ActualText` corrompido na extração PDF e travas anti-sobreposição/anti-colapso em screenshots de UI

- **Status**: Accepted
- **Data**: 2026-11-27

## Contexto

Na tradução de livros técnicos da editora Apress/Springer (ex.: *Databricks Data Intelligence Platform*, 482 páginas) e diagramas contendo capturas de tela de interfaces web de alta resolução (1100–1700 px), foram identificados quatro defeitos sistêmicos severos:

1. **Tags `/ActualText` quebradas em PDFs Apress/Springer**:
   - Cabeçalhos correntes em versalete (`ABOUT THE AUTHORS`, `TABLE OF CONTENTS`, `CHAPTER 2 GENERATIVE AI...`) possuíam `/Span<</ActualText(A)>>BDC (ABOU)Tj`, fazendo `page.get_text("dict")` extrair apenas letras soltas (`A`, `t t`, `A t`) e redigir apenas esses 5 px — deixando fragmentos em inglês (`BOU HE HORS`, `ON DATABR KS: FOUN ATIONS...`) intactos em ~471 páginas.
   - Pontilhados de Sumário (`.......`) estavam envoltos em `/ActualText(\x08)`, ocultando o span de pontos do `bbox` de redação e fazendo o título traduzido em PT-BR colidir com os pontilhados originais.
   - Títulos de seção (`Pre-Training`, `Conclusion`, `Recursive Chunking`) possuíam `/ActualText(\x07)` (BEL), levando `classifier.py` a classificá-los erroneamente como `MATH_BLOCK` e pulá-los.
2. **Fusão de linhas consecutivas de Sumário**: `_segment_block_into_logical_paragraphs` só dividia entradas terminadas em `\u2002`/`\u2003`/`\s{2,}<num>`, fundindo linhas terminadas em pontilhados `........ 28` em blocos multi-linha e impedindo o disparo de `_try_typeset_toc_dot_leader_block`.
3. **Falso positivo de `compute_structural_border_mask` em letras negrito de alta resolução**: a heurística de selos circulares escuros (`cw >= 15 and ch >= 15 and mean_lum < 125.0 and fill_ratio >= 0.68`) classificava letras escuras negrito (`a`, `e`, `n`, `d`, `o`, títulos de UI) como bordas estruturais intocáveis, fazendo `_surgical_erase_region` deixar o texto inglês sob a tradução em PT-BR.
4. **Colapso de cartões e widgets de UI**: `merge_ocr_regions_inside_closed_boxes` e a fusão vertical de linhas fundiam títulos de cartão + descrições + botões azuis (`Build`) ou títulos de seção + rótulos de campo (`Index structure` + `Name`), destruindo ícones e botões.

## Decisão

1. **Extração e auditoria com `TEXT_IGNORE_ACTUALTEXT`** (`src/config.py`, `src/pdf_extractor.py`, `src/pdf_builder.py`, `src/verifier.py`, `src/layout_doctor.py`, `src/vector_math_detector.py`, `src/image_pipeline.py`):
   - Centralizar `PDF_EXTRACT_TEXT_FLAGS = pymupdf.TEXTFLAGS_TEXT | TEXT_IGNORE_ACTUALTEXT` e `PDF_DICT_TEXT_FLAGS` em `src/config.py` e aplicá-los em todas as leituras de texto de extração, compilação e auditoria.
   - Normalizar cabeçalhos correntes em versalete (`y0 < 85`, `size <= 11.8`) com capitalização interna corrompida (`abouT The auThors`, `Table of ConTenTs`) para maiúsculas (`_normalize_broken_smallcaps_line`).
   - Impedir `classifier.py` de classificar prosa com `\x07`/`\x08` isolados como `MATH_BLOCK` quando houver palavras alfabéticas de 4+ letras.
   - Dividir automaticamente linhas de Sumário terminadas em `(?:\.\s*){3,}\s*(?:\d+|[ivxlcdm]{1,6})` em `_segment_block_into_logical_paragraphs` (`src/extractor_geometry.py`).
   - Incluir linhas puramente pontilhadas (`[\.\s]{5,}`) no detector de colisões `scan_compiled_pdf_for_glyph_overlaps` (`src/verifier.py`).
2. **Proteção geométrica estrita de `structural_mask` e apagamento interno garantido** (`src/image_pipeline.py`, `src/image_editor.py`):
   - Para selos circulares escuros (`①`/`②`), exigir circularidade (`>= 0.78`), solidez (`>= 0.90`), proporção quase quadrada (`|cw - ch| <= 3`) e isolamento horizontal (`< 2` vizinhos de mesma altura na mesma linha).
   - Em `_surgical_erase_region`, proteger dentro de `sm_roi` apenas componentes conectados às bordas da ROI ou quadrados coloridos saturados (`sat >= 32`), garantindo que nenhum glifo escuro flutuante sobreviva ao apagamento.
3. **Travas anti-colapso de cartões e formulários de UI** (`src/image_pipeline.py`):
   - Na fusão vertical de linhas, exigir `bg_diff <= 38`, `abs(last_h - cand_h) <= max(min_h * 0.25, 5)`, `v_gap <= max(min_h * 0.55, 11)` e alinhamento consistente.
   - Em `merge_ocr_regions_inside_closed_boxes`, bloquear fusão quando houver cores de fundo distintas (`max_bg_diff > 35`), alturas de fonte discrepantes (`ratio > 1.38`), regiões multi-linha desalinhadas com botões/títulos, ou widgets coloridos sólidos (`sat >= 38`, `area >= 350`) no interior da caixa.

## Consequências

- Elimina 100% dos cabeçalhos truncados, colisões de pontilhados no Sumário e títulos de seção omitidos em livros Apress/Springer.
- Elimina fantasmas de texto inglês sob traduções PT-BR e preserva ícones e botões em capturas de tela de interfaces web.
- Coberto por 7 testes de regressão dedicados em `tests/test_apress_and_ui_image_fixes.py`.
