# ADR-011: Modularização do pipeline de imagens, polaridade de banners escuros, renderização paralela e subcomando `refresh`

- **Status**: Accepted
- **Data**: 2026-11-27

## Contexto

Com a consolidação dos portões do `ADR-010`, quatro gargalos de manutenção e operação continuavam abertos no motor:

1. **Monólito em `src/image_pipeline.py` (`1.873` linhas)**: máscara estrutural, amostragem de cor, classificação de imagem, OCR neural e agrupamento de caixas fechadas viviam no mesmo arquivo, dificultando ajustes localizados sem efeitos colaterais entre capturas de UI e diagramas de arquitetura.
2. **Inversão de polaridade em banners escuros**: em `_sample_region_colors`, faixas escuras uniformes com texto branco em caixa alta (ex.: banners verde-petróleo `#034852` da pág. 311) acionavam o fallback `p75_inner` (`p75_lum > 165`), trocando o fundo escuro pela cor clara do texto.
3. **Renderização e compilação lentas em livros de 400–800 páginas**: `render_translated_images` processava imagens em série, `build` completo não tinha suporte a checkpoints por blocos de páginas e revisões pontuais exigiam encadear 4 comandos manuais (`render-images`, `build`, `proof-sheet`, `audit`).
4. **Cobertura de editoras**: `profiles/` cobria Manning, O'Reilly, Apress e Academic, mas ainda não possuía perfis dedicados para Packt e Pragmatic Programmers.

## Decisão

1. **Separação em submódulos com fachada compatível** (`src/image_structural_mask.py`, `src/image_region_merger.py`, `src/image_pipeline.py`):
   - Extrair `compute_structural_border_mask`, `_sample_region_colors`, barreiras estruturais e o novo classificador geométrico `classify_diagram_image_kind` (`ui_screenshot`, `chart_plot`, `architecture_diagram`) para `src/image_structural_mask.py`.
   - Extrair `_find_leaf_closed_boxes`, `attach_container_boxes_to_regions`, `merge_ocr_regions_inside_closed_boxes`, `mark_hybrid_vector_overlapped_regions` e `_finalize_segment` para `src/image_region_merger.py`.
   - Manter `src/image_pipeline.py` como fachada reexportando todos os símbolos públicos/internos existentes.
   - Em `merge_ocr_regions_inside_closed_boxes`, preservar regiões separadas quando `image_kind == "ui_screenshot"`.
2. **Guarda de polaridade para texto claro em fundo escuro uniforme** (`src/image_structural_mask.py`):
   - Em `_sample_region_colors`, adicionar `is_light_ink_on_uniform_dark` (`bg_std < 12`, `bg_lum_ring < 125`, `mode_lum < 135`, `ring_vs_mode < 35`) para impedir que o percentil 75 das letras brancas sobrescreva um fundo escuro sólido.
3. **Paralelismo em `render-images`, build em blocos (`--chunk-size`) e subcomando `refresh`** (`src/image_editor.py`, `cli.py`):
   - Paralelizar `render_translated_images` com `ThreadPoolExecutor(max_workers=min(4, cpu_count))` e `OMP_THREAD_LIMIT=1` quando houver 4 ou mais imagens (evitando deadlock OpenMP por `fork()`).
   - Adicionar `--chunk-size N` ao `traduz-livro build` para compilar livros longos em blocos incrementais com salvamento intermediário e consolidação do `build_report.json` ao final.
   - Adicionar o 21.º subcomando `traduz-livro refresh <book_id> --pages LISTA [--strict]` unificando `render-images --pages`, `build --pages`, `proof-sheet --pages` e auditoria focada de colisões/margens/cabeçalhos.
4. **Novos perfis editoriais** (`profiles/packt.json`, `profiles/pragprog.json`):
   - Ampliar a detecção automática de editoras para 6 perfis.

## Consequências

- `src/image_pipeline.py` cai de `1.873` para `1.029` linhas sem quebrar nenhuma importação existente (`30` módulos em `src/`).
- Banners escuros com texto branco preservam `bg_color` escuro e `fg_color` claro já na extração.
- Revisões pontuais passam a rodar em um único comando (`refresh --pages`) em segundos.
- Coberto pelos testes em `tests/test_golden_regression_suite.py` (`126` testes no total).
