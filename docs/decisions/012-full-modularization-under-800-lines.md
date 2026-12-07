# ADR-012: Modularização completa dos 6 módulos acima de 1.000 linhas com fachadas retrocompatíveis

- **Status**: Accepted
- **Data**: 2026-11-27

## Contexto

Mesmo após extrair `image_structural_mask.py` e `image_region_merger.py` no `ADR-011`, seis arquivos em `src/` ainda ultrapassavam 1.000 linhas (`verifier.py` com 1.513, `pdf_typesetter.py` com 1.289, `pdf_builder.py` com 1.155, `extractor_geometry.py` com 1.108, `image_editor.py` com 1.106 e `image_pipeline.py` com 1.041). Misturar responsabilidades distintas (por exemplo, regras linguísticas PT-BR junto com scanners geométricos de PDF compilado, ou inpainting de pixels junto com composição tipográfica Pillow) dificultava manutenção e testes isolados.

## Decisão

Estender o padrão de fachada retrocompatível estabelecido no `ADR-002` a todos os seis módulos longos, garantindo que **nenhum arquivo em `src/` ultrapasse 800 linhas** e que todas as importações existentes continuem funcionando sem alterações nos chamadores:

1. **`src/verifier.py` (`1.513` → `593` linhas)**:
   - Extraído `src/verifier_linguistics.py` (`426` linhas): linter PT-BR, balanço HTML, invariância numérica e de negação, vazamento intra-frase, referências cruzadas, continuidade entre páginas e auto-enxugamento.
   - Extraído `src/verifier_pdf_scans.py` (`529` linhas): scanners determinísticos de PDF compilado (links internos, colisões de layout/glifos, invasão de margem, cabeçalhos/títulos e vazamento de inglês).
2. **`src/pdf_typesetter.py` (`1.289` → `789` linhas)**:
   - Extraído `src/typesetter_geometry.py` (`521` linhas): rebalanceamento de pontilhados do Sumário, preparo de HTML inline, extração de obstáculos vetoriais, sincronização de drop-cap e cálculo de retângulo-alvo (`compute_smart_target_rect`).
3. **`src/pdf_builder.py` (`1.155` → `615` linhas)**:
   - Extraído `src/pdf_postprocess.py` (`563` linhas): metadados PT-BR, `/PageLabels`, ativação/reancoragem de links internos e externos, temas de leitura, remoção de sublinhados/pílulas inline, cor de fundo e edição bilíngue lado a lado.
4. **`src/extractor_geometry.py` (`1.108` → `759` linhas)**:
   - Extraído `src/extractor_tables.py` (`386` linhas): detecção de tabelas (incluindo *booktabs* e `colspan`), métricas de linha, bullets vetoriais, regiões de diagrama e divisão de sobrescritos.
5. **`src/image_editor.py` (`1.106` → `763` linhas)**:
   - Extraído `src/image_inpaint.py` (`364` linhas): cálculo de contraste/luminância, parser de spans coloridos, inpainting bilinear Coons-patch, cura de tinta fantasma (`_heal_floating_ghost_ink`) e apagamento cirúrgico (`_surgical_erase_region`).
6. **`src/image_pipeline.py` (`1.041` → `665` linhas)**:
   - Extraído `src/image_ocr_rapid.py` (`402` linhas): motor neural híbrido RapidOCR (`get_rapidocr_engine`, `_detect_lines_rapidocr`), detecção física de negrito (`_detect_bold_stroke`) e coloração inline (`_detect_inline_word_colors`).

## Consequências

- O maior arquivo de `src/` cai de `1.513` para `789` linhas (`37` módulos coesos em `src/`).
- Zero quebras de API: todas as funções permanecem reexportadas nas fachadas originais e os `126` testes automatizados continuam aprovados sem alterações.
- Sem ciclos de importação (por exemplo, `equalize_sibling_box_scales` foi mantida junto a `typeset_block_on_page` em `pdf_typesetter.py`).
