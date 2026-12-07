# ADR-010: Portão bloqueante pós-build no `audit`, detecção de tabelas *booktabs*, integridade visual de UI e fluxo `canary`

- **Status**: Accepted
- **Data**: 2026-11-27

## Contexto

Mesmo após as correções do `ADR-009` no extrator e no inpainting, uma análise pós-incidente do livro de 482 páginas *Databricks Data Intelligence Platform* (Apress/Springer) revelou lacunas estruturais nos portões de qualidade e na ergonomia do pipeline:

1. **`audit` não bloqueava defeitos no PDF final compilado**: `audit_project_quality` validava apenas os JSONs e o simulador tipográfico, sem acionar `scan_compiled_pdf_for_glyph_overlaps`, `scan_compiled_pdf_for_margin_overflows` nem verificar cabeçalhos correntes mutilados (`BOU HE HORS`) ou títulos curtos não traduzidos (`Pre-Training`, `Conclusion`, `What Is Ray?`) — estes últimos escapavam do detector de prosa por terem menos de 3 stopwords inglesas.
2. **Colapso de colunas em tabelas com células mescladas ou *booktabs***: em `extract_page_table_regions`, o cálculo de `col_bounds` usava `idx % col_count` sobre `tbl.cells`. Em qualquer tabela com célula mesclada (`colspan`/`None`, como a Tabela 9-1 da pág. 223), todas as linhas subsequentes sofriam deslocamento de coluna, expandindo todas as `col_bounds` para a largura inteira da tabela e fundindo texto de colunas vizinhas.
3. **Sem auditoria automática de tinta fantasma ou perda de botões/faixas coloridas em imagens**: o `check-images` dependia apenas de OCR pós-renderização, que não detecta letras remanescentes atrás do PT-BR nem banners/botões coloridos destruídos (como faixas verde-petróleo invertidas ou botões azuis apagados).
4. **Build incremental (`--pages`) lento e ausência de validação canário pré-escala**: `cmd_build` rodava `render_translated_images` e `verify_project` no livro inteiro mesmo com `--pages`, e não havia comando dedicado para validar uma amostra estratificada de 5–6 páginas antes de traduzir centenas de páginas.
5. **Perfil editorial Apress/Springer ausente**: `profiles/` continha apenas `manning`, `oreilly` e `academic`.

## Decisão

1. **Portão pós-build bloqueante unificado no `audit`** (`src/verifier.py`, `cli.py`):
   - Adicionar `scan_compiled_pdf_for_heading_and_header_defects(source_pdf, compiled_pdf)` para detecção diferencial de cabeçalhos mutilados por `/ActualText`, cabeçalhos em inglês e títulos curtos não traduzidos.
   - Integrar `compiled_pdf_qa` (`glyph_overlaps`, `margin_overflows`, `broken_running_headers`, `untranslated_headings`) diretamente em `audit_project_quality`, penalizando o `quality_score` e marcando `status = "FAILED"` diante de qualquer defeito rígido; adicionar `--strict` (exit code `1`), `--scan-images` e `--skip-compiled-pdf` em `traduz-livro audit`.
2. **Detecção robusta de colunas em tabelas com `colspan` e *booktabs*** (`src/extractor_geometry.py`):
   - Extrair `col_bounds` via `tbl.rows` (mediana de `(x0, x1)` por coluna, ignorando células `colspan > 65%` e fundindo sub-colunas fantasma `< 18pt`), com fallback para `page.find_tables(horizontal_strategy="lines", vertical_strategy="text")` quando houver `>= 2` réguas horizontais largas.
3. **Preflight de saúde da extração** (`src/pdf_extractor.py`):
   - Registrar `extraction_health` em `manifest.json` alertando taxa anômala de `MATH_BLOCK` (`> 5%` com `>= 5` blocos) e presença de `/ActualText` divergente.
4. **Cura pós-apagamento de tinta fantasma e integridade visual de widgets de UI** (`src/image_editor.py`, `src/image_auditor.py`):
   - Adicionar `_heal_floating_ghost_ink` ao final de `_surgical_erase_region` para limpar qualquer componente escuro flutuante de baixa saturação desconectado das bordas da ROI.
   - Adicionar `check_rendered_image_visual_integrity` em `audit_project_images` (puro OpenCV/NumPy, custo zero de IA/OCR) para flagrar `ui_widget_loss` quando botões/faixas coloridas sólidas (`core_fill >= 0.72`) perdem `>= 50%` da saturação original.
5. **Perfil `profiles/apress.json`, `--pages` realmente rápido e subcomando `canary`** (`profiles/apress.json`, `src/publisher_profiles.py`, `src/pdf_builder.py`, `src/image_editor.py`, `cli.py`):
   - Adicionar `profiles/apress.json` e usar `PDF_EXTRACT_TEXT_FLAGS` em `detect_publisher_profile`.
   - Suportar `only_pages` em `render_translated_images`, pular varreduras globais em `cmd_build --pages`, permitir `only_pages` mesmo sem PDF prévio e adicionar `write_build_report=False` para previews.
   - Criar o 20.º subcomando da CLI `traduz-livro canary <book_id>` para validar em segundos uma amostra estratificada com `canary_preview.pdf`, `proof_sheet.html` e portões automáticos antes da tradução em escala.

## Consequências

- `audit --strict` passa a funcionar como portão único bloqueante de release/CI sobre o PDF compilado.
- Tabelas *booktabs* e com células mescladas preservam colunas separadas já na extração inicial.
- Rebuilds pontuais com `build --pages` caem de >2 minutos para ~10 segundos em livros de ~500 páginas.
- Coberto pela suíte de integração *Golden Fixtures* em `tests/test_golden_regression_suite.py` (`123` testes no total).
