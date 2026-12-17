# 📖 Referência Técnica — CLI `traduz-livro`, Esquemas JSON e Regras HTML

> **Idioma / Language:** **🇧🇷 Português (PT-BR)** | **[🇺🇸 English](../en/reference.md)**  
> **Quadrante Diátaxis:** *Reference (Orientado à Informação)* — Especificação técnica dos **25 subcomandos da CLI**, argumentos, esquemas JSON, perfis editoriais, marcação HTML suportada pelo motor PyMuPDF e os **52 módulos em `src/`**. Para o racional arquitetural, veja os [ADRs em `docs/decisions/`](../decisions/README.md).

---

## 1. Referência Completa de Comandos da CLI (`traduz-livro`)

Ponto de entrada: `.venv/bin/traduz-livro <subcomando> [opções]` (ou `.venv/bin/python cli.py <subcomando> [opções]`).  
Todos os comandos emitem saída estruturada em **JSON UTF-8** na saída padrão (`stdout`).

| Subcomando | Sintaxe e Argumentos | Descrição Técnica |
| :--- | :--- | :--- |
| **`chapters`** | `traduz-livro chapters <pdf_path>` | Lê a árvore de Bookmarks/TOC nível 1 do PDF e retorna cada capítulo com `chapter_index`, `title`, `start_page`, `end_page` e `page_count`. |
| **`extract`** | `traduz-livro extract <pdf_path> [--book-id ID] [--pages X-Y] [--chapter Q] [--vision \| --no-vision]` | Desmonta o PDF em `work/<book_id>/`, detecta o perfil da editora, audita 100% da prosa fonte contra vazamentos não extraídos (`scan_source_pdf_for_unextracted_prose`), executa automaticamente `doctor --preflight --apply` e injeta `glossary_hints` em lotes e `images_manifest.json`. |
| **`download-models`** | `traduz-livro download-models` | Baixa o modelo visual leve `DocLayout-YOLO DocStructBench` (~40 MB, ONNX CPU) para `assets/models/` para detecção automática de `isolate_formula`, tabelas e figuras. |
| **`status`** | `traduz-livro status <book_id>` | Retorna a contagem e porcentagem de blocos de texto (`text_blocks`) e regiões de imagens (`image_regions`) traduzidos por lote. |
| **`check-batch`** | `traduz-livro check-batch <book_id> <batch_files...> [--no-fix] [--lenient] [--export-review \| --apply-review]` | Com `--export-review`, gera `work/<book_id>/review_queue.json` com os blocos da fila MQM para revisão por um segundo modelo; com `--apply-review`, aplica só as sugestões que passam nos portões objetivos, registra cada uma em `corrections.jsonl` e revalida os lotes. Sem essas opções: valida um ou mais arquivos `batch_NNN.json`. Verifica blocos não traduzidos, aplica o linter Anti-Lusitanismo (PT-PT $\rightarrow$ PT-BR), glossário canônico e encolhimento editorial automático de blocos comprimidos (`Style/OverCompressed` quando `scale < 0,78`), detecta palavras consecutivas duplicadas (`duplicate_word_warnings`), valida tags `<c>`, `<m>` e HTML e grava pares aprovados na TM viva intra-livro (`work/<book_id>/book_tm.json`). Retorna `"status": "PASSED"` ou `"FAILED"`. |
| **`check-code-comments`** | `traduz-livro check-code-comments <book_id> [--apply]` | Audita todos os blocos `CODE_COMMENT`, corrigindo artefatos de comentários, preservando tokens técnicos e garantindo concisão horizontal. |
| **`check-images`** | `traduz-livro check-images <book_id> [--no-ocr-scan] [--inject-glossary] [--ocr-engine {auto,rapidocr,tesseract}]` | Audita diagramas rasterizados em `images_manifest.json` e imagens renderizadas: inglês misturado, palavras duplicadas, números divergentes, tags `<span>` aninhadas/desbalanceadas, `skip_region` suspeitos e inglês residual pós-render via RapidOCR (com fallback Tesseract); com `--inject-glossary`, grava `glossary_hints` a partir de `glossary.json`. |
| **`sync-titles`** | `traduz-livro sync-titles <book_id> [--apply]` | Sincroniza títulos canônicos entre `toc.json` (auto-preenchendo favoritos laterais vazios a partir dos headings traduzidos), títulos de abertura (inclusive com tags inline), cabeçalhos correntes e referências cruzadas de seções/capítulos dentro da prosa (`seção <i>...</i>` / `“...”`). |
| **`doctor`** | `traduz-livro doctor <book_id> [--apply] [--preflight]` | Doutor Estrutural e de Layout Pré-Build: audita e autocorrige parágrafos de corpo classificados como `center`, marcadores `■`/`\uf0a1` fundidos no meio de parágrafos, números de página omitidos no Sumário, caudas duplicadas em blocos divididos e textos sobrepostos a capturas de tela (`hybrid_screenshot_callouts`); com `--preflight`, funde parágrafos divididos por código inline antes da tradução. |
| **`visual-audit`** | `traduz-livro visual-audit <book_id> [--pdf PATH] [--pages LISTA] [--dpi 72]` | Auditor Visual Pixel-Diff 100% offline: varre todas as páginas comparando original vs. traduzido para detectar figuras vetoriais/raster intocadas (`untouched_figure_pages`) e colisões de texto novo com traços vetoriais (`stroke_collision_alerts`). |
| **`harmonize-terms`** | `traduz-livro harmonize-terms <book_id> [--apply] [--inject-batch-hints]` | Analisa termos curtos repetidos (`1..4` palavras, $\le 42$ caracteres) cruzando lotes vetoriais (`batches/batch_*.json`) e regiões de diagramas raster (`images_manifest.json`) e harmoniza variações pela tradução canônica majoritária. |
| **`term-fix`** | `traduz-livro term-fix <book_id> [--rule "errado -> correto"] [--rules-file PATH] [--apply]` | Corrige termos inconsistentes em lotes JSON, Sumário (`toc.json`) e diagramas (`images_manifest.json`) sem retraduzir o livro. |
| **`render-images`** | `traduz-livro render-images <book_id> [--pages LISTA] [--sync-clones]` | Aplica inpainting adaptativo e renderiza a tipografia em PT-BR com supersampling LANCZOS $2\times$ e loop fechado de autocura geométrica contra sobreposição entre regiões e obstáculos (até 4 passes em memória). |
| **`sort-index`** | `traduz-livro sort-index <book_id> [--pages X-Y]` | Detecta (ou recebe via `--pages`) as páginas de Índice Remissivo de 2 colunas no final do livro, reagrupa entradas principais e subentradas pela ordem alfabética A–Z em PT-BR e redistribui nas colunas mantendo margens espelhadas. |
| **`build`** | `traduz-livro build <book_id> [--output PATH] [--pages LISTA] [--chunk-size N] [--bilingual] [--theme {default,sepia}] [--full] [--optimize-existing] [--strict]` | Compilação endurecida com rebuild incremental automático por hash SHA-256 de página (`page_fingerprints`; `--full` força recompilação integral e `--optimize-existing` compacta sem perda um PDF já compilado via `subset_fonts` + `garbage=4`): sincroniza clones (`image_sha256`), aplica `doctor`, `harmonize-terms`, `sync-titles` e `sort-index` antes de renderizar PNGs, compila o PDF vetorial desduplicado e executa `post_build_qa`; com `--strict`, sai com código `1` se houver defeitos. |
| **`patch-pages`** | `traduz-livro patch-pages <book_id> --pages LISTA [--pdf PATH] [--no-proof]` | Re-renderiza, recompila e emenda atomicamente apenas as páginas indicadas no PDF final já compilado, preservando TOC e metadados. |
| **`refresh`** | `traduz-livro refresh <book_id> --pages LISTA [--output PATH] [--strict]` | Ciclo rápido de revisão pontual: encadeia `render-images --pages`, `build --pages`, `proof-sheet --pages` e auditoria de colisões/margens/cabeçalhos apenas nas páginas modificadas. |
| **`fix-residual`** | `traduz-livro fix-residual <book_id> [--pages LISTA] [--pdf PATH] [--extract \| --apply] [--no-proof]` | Ciclo fechado pós-build contra inglês residual e caixas mistas EN/PT-BR: varre o PDF compilado (heurística + `lingua-language-detector`), extrai blocos faltantes nos `batches/batch_*.json` e `residual_queue.json` (`--extract`), valida com `check-batch`, aplica emenda atômica (`--apply`) e reescaneia o antes $\rightarrow$ depois. |
| **`certify`** | `traduz-livro certify <book_id> [--output PATH] [--no-ocr-scan] [--allow-residual] [--no-build] [--no-proof] [--report-only]` | Certificador editorial fechado em comando único: executa autocura completa, `check-batch` estrito em 100% dos lotes (consolidando `mqm_refine_queue`), portão de favoritos `toc.json` (`untranslated_toc_bookmarks`) e ordenação A-Z do Índice Remissivo (`unsorted_or_corrupted_index`), diagramas + `check-images`, `build`, `fix-residual` e `audit --strict`, gravando `work/<book_id>/certification_report.json`. |
| **`verify`** | `traduz-livro verify <book_id>` | Executa verificação de cobertura, tags protegidas e regras PT-BR, salvando relatório em `work/<book_id>/verification_report.json` e provas PNG de amostra. |
| **`audit`** | `traduz-livro audit <book_id> [--strict] [--strict-residual] [--scan-images] [--skip-compiled-pdf]` | Executa a Auditoria Editorial 10/10 e portão bloqueante pós-build: simulador tipográfico (`Tier 1/2/3` e compressão severa `< 0,65`), invariância numérica/negação/matemática, colisões de caixas, integridade visual de widgets de UI (`ui_widget_loss`) e varredura do PDF compilado (`glyph_overlaps`, `margin_overflows`, `stroke_crossings`, `math_zone_pixel_damages`, cabeçalhos mutilados, títulos curtos não traduzidos e caixas mistas EN/PT-BR). Com `--strict`, sai com código `1` se falhar. |
| **`canary`** | `traduz-livro canary <book_id> [--pages LISTA] [--max-pages 6] [--strict]` | Validação canário pré-escala: seleciona amostra estratificada, compila `canary_preview.pdf` em segundos (sem sobrescrever `build_report.json`), executa os portões de layout/cabeçalhos e gera `proof_sheet.html` antes da tradução em massa. |
| **`proof-sheet`** | `traduz-livro proof-sheet <book_id> [--pdf PATH] [--pages LISTA] [--max-pages N]` | Renderiza comparativos lado a lado (EN vs. PT-BR) a 150 DPI, audita colisões reais de glifos (`glyph_overlaps`) e invasões de margem (`margin_bleeds`) no PDF compilado e gera `work/<book_id>/proofs/proof_sheet.html` e `.md`. |
| **`merge`** | `traduz-livro merge <book_ids...> [--output PATH] [--full-book]` | Combina múltiplos subprojetos em `work/` em um único arquivo PDF consolidado. |
| **`sync-tm`** | `traduz-livro sync-tm [--book-id ID] [--autofill-exact] [--no-images]` | Sem `--book-id`, consolida todos os pares traduzidos de projetos reais em `work/global_tm_cache.json` e o glossário compartilhado em `work/global_glossary.json`. Com `--book-id`, propaga dicas exatas/fuzzy e paráfrases semânticas (`tm_hint` / `tm_examples`) e autopreenchimento exato opcional (`--autofill-exact`) da TM viva intra-livro (`work/<book_id>/book_tm.json`) para lotes pendentes e `images_manifest.json`. |

---

## 2. Esquema dos Arquivos JSON de Trabalho (`work/<book_id>/`)

### 2.1. Lote de Tradução (`batches/batch_NNN.json`)

```json
{
  "batch_id": 1,
  "locale": "pt-BR",
  "instructions": "Traduza cada 'source_text' para Português do Brasil (PT-BR)...",
  "blocks": [
    {
      "id": "p025_b006",
      "page": 25,
      "type": "DIAGRAM_LABEL",
      "source_text": "Large language models",
      "translated_text": "Grandes modelos de linguagem",
      "orig_line_count": 1,
      "source_char_count": 21,
      "target_char_budget": 23,
      "bbox": [215.79, 237.21, 294.61, 244.24],
      "redact_bbox": [215.79, 237.21, 294.61, 244.24],
      "font_category": "sans",
      "orig_font_name": "Arial-BoldMT-Bold",
      "font_size": 7.03,
      "bold": true,
      "italic": false,
      "color": "#000000",
      "align": "center",
      "line_height": 1.2,
      "first_line_indent": 0.0,
      "dir": [1.0, 0.0],
      "origin": [215.79, 242.8],
      "protected_tokens": {}
    }
  ]
}
```

#### Campos Especiais de Controle de Bloco
- `"type"`: `"PROSE"` | `"DIAGRAM_LABEL"` | `"CODE_COMMENT"` | `"FOOTNOTE"` | `"TABLE_CELL"`.
- `"translated_text"`:
  - Texto traduzido em PT-BR;
  - `"[REDACT_ONLY]"`: Apaga os glifos originais da `"redact_bbox"` sem inserir novo texto (usado quando um bloco dividido foi fundido ao bloco vizinho);
  - `"[REMOVE_WATERMARK]"`: Apaga marca d'água com preenchimento branco `(1, 1, 1)`.
- `"skip_redact"` (`bool`, opcional): Quando `true`, mantém os glifos originais do PDF intocados (usado para matrizes numéricas puras, tokens de exemplo em inglês dentro de caixas vetoriais fixas ou texto idêntico na capa).
- `"erase_vector_drawings"` (`bool`, opcional) e `"erase_rect"` (`[x0, y0, x1, y1]`, opcional): Apaga curvas vetoriais na região antes de desenhar o bloco (usado para equações convertidas em curvas `"vector_fraction"` e limpeza de cabeçalhos antigos do Índice Remissivo).
- `"circular_arc"` (`dict`, opcional): Renderiza o texto distribuído ao longo de um arco circular de $360^\circ$ (`cx`, `cy`, `radius`, `start_angle_deg`, `span_angle_deg`, `font_size`).

---

## 3. Marcação HTML Inline Suportada pelo Motor Tipográfico

O motor `prepare_block_html` converte marcações leves para o parser HTML/CSS do PyMuPDF `page.insert_htmlbox`:

| Tag | Finalidade | Regra Obrigatória |
| :--- | :--- | :--- |
| `<c id="c1">...</c>` | Token protegido de código inline (`monospace`) | O `id` e o conteúdo interno são restaurados de `protected_tokens` e jamais devem ser traduzidos. |
| `<m id="m1">...</m>` | Token protegido de matemática inline | O `id` e o conteúdo interno jamais devem ser alterados. |
| `<b>...</b>` | Negrito inline | Pode envolver `<i>`, `<u>`, `<s>` ou `<span style="color:#HEX">`. |
| `<i>...</i>` | Itálico inline | Usado para ênfase, títulos de obras e variáveis matemáticas simples. |
| `<u>...</u>` | Sublinhado inline | Detectado automaticamente de linhas vetoriais horizontais sob palavras no PDF original. |
| `<s>...</s>` | Tachado (*strikethrough*) | Detectado automaticamente de linhas vetoriais cortando palavras ao meio no PDF original. |
| `<sup>...</sup>` / `<sub>...</sub>` | Sobrescrito e subscrito | Detectados geometricamente pela linha de base (`sp_cy`) e tamanho relativo da fonte. |
| `<span style="color:#HEX">...</span>` | Cor inline por span | **DEVE ser sempre a tag mais interna** quando combinada com `<b>`, `<i>`, `<u>` ou `<s>` (ex: `<u><b><span style="color:#0a509c">texto</span></b></u>`). |

---

## 4. Módulos Python em `src/`

| Arquivo | Responsabilidade Principal |
| :--- | :--- |
| [src/config.py](../../src/config.py) | Caminhos globais, mapeamento das 32 fontes Unicode embarcadas em `assets/fonts/` e dicionário de regras Anti-Lusitanismo (`PT_BR_REPLACEMENTS`). |
| [src/classifier.py](../../src/classifier.py) | Classificador semântico (`SKIP`, `MATH_BLOCK`, `CODE_BLOCK`, `DIAGRAM_LABEL`, `PROSE`) e extrator de comentários de código (`extract_code_comment`). |
| [src/pdf_extractor.py](../../src/pdf_extractor.py) | Orquestrador e fachada do pipeline de extração (`extract_pdf_project`), delegando normalização, geometria e enriquecimento aos submódulos coesos abaixo. |
| [src/extractor_text_norm.py](../../src/extractor_text_norm.py) | Normalização de ligaduras Unicode/PUA, proteção automática de tokens técnicos (`<c>`) e construção de HTML inline (`_build_rich_prose_payload`) e comentários de código. |
| [src/extractor_geometry.py](../../src/extractor_geometry.py) / [src/extractor_line_merge.py](../../src/extractor_line_merge.py) / [src/extractor_tables.py](../../src/extractor_tables.py) | Análise geométrica de páginas: detecção de tabelas (incluindo *booktabs*, `colspan` e corte por linhas horizontais), diagramas/bullets vetoriais, fusão colinear (`_merge_collinear_lines`), segmentação de parágrafos/TOC e ordenação de 2 colunas (`sort_page_blocks_column_aware`). |
| [src/extractor_enrichment.py](../../src/extractor_enrichment.py) | Extração de glossário de domínio (`_extract_candidate_terms`), contexto estrutural, costura semântica entre páginas/colunas (`cross_page_stitch`) e particionamento em lotes coesos que preserva frases divididas na virada de página dentro do mesmo lote. |
| [src/visual_diff_auditor.py](../../src/visual_diff_auditor.py) | Auditor visual pixel-diff 100% offline em todas as páginas (`run_full_book_visual_diff_audit`) para detectar figuras intocadas e colisões com traços vetoriais. |
| [src/pdf_typesetter.py](../../src/pdf_typesetter.py) / [src/typesetter_geometry.py](../../src/typesetter_geometry.py) / [src/typesetter_special.py](../../src/typesetter_special.py) | Cálculo de retângulo-alvo com barreiras vetoriais e filetes horizontais (`extract_page_vector_obstacles`, `compute_smart_target_rect`), preparo de HTML inline, equalizador de escala de caixas irmãs e tabelas inteiras multi-linha (`equalize_sibling_box_scales`), renderizadores especiais (TOC, arco circular, rotacionado), Auto-Fit em 3 níveis (`typeset_block_on_page`) e simulador multi-core `spawn` via `measure_htmlbox_fit`. |
| [src/pdf_builder.py](../../src/pdf_builder.py) / [src/pdf_postprocess.py](../../src/pdf_postprocess.py) | Redaction cirúrgica consciente da cor de fundo (`resolve_background_fill_rgb`), rebuild incremental automático por hash SHA-256 de página (`page_fingerprints`), salvamento sem perda com subsetting de fontes e desduplicação completa de streams (`save_optimized_pdf`, `optimize_existing_pdf_file`), substituição de imagens `xref`, metadados PT-BR, reancoragem de links, `/PageLabels`, links internos clicáveis, temas de leitura e edição bilíngue lado a lado. |
| [src/math_protector.py](../../src/math_protector.py) | Proteção cirúrgica de clusters matemáticos vetoriais inline (`∑`/`∫`/`∏`/`√`, símbolos de fontes matemáticas e frações empilhadas, excluindo grades de tabela), decodificação Adobe Symbol, recuperação de surrogates UTF-16 truncados em `/ToUnicode`, auditoria de símbolos matemáticos e guardião visual pixel-diff de zonas matemáticas travadas (`scan_compiled_pdf_for_math_zone_pixel_damage`). |
| [src/pt_hyphenator.py](../../src/pt_hyphenator.py) | Hifenizador silábico PT-BR com dicionário oficial LibreOffice (`pyphen`), exceções de prefixos fechados (`sub-li-nhar`, `ab-rup-to`) e fallback fonológico puro Python. |
| [src/pt_spellchecker.py](../../src/pt_spellchecker.py) | Revisor ortográfico PT-BR 100% offline (`spylls` + Hunspell `pt_BR`) com cache de vocabulário e whitelist automática de código (`<c>`, `<m>`), termos presentes no `source_text` e `glossary.json`. |
| [src/vector_math_detector.py](../../src/vector_math_detector.py) | Detecção de equações desenhadas em curvas vetoriais sem fonte (`detect_vector_outlined_equations_on_page`), sublinhados/tachados vetoriais e textos em arco circular $360^\circ$. |
| [src/index_sorter.py](../../src/index_sorter.py) | Detector de páginas finais de Índice Remissivo (`detect_index_pages`), reordenador alfabético A–Z em PT-BR adaptativo para 1 e 2 colunas e auditor de ordem alfabética PT-BR e localizadores (`audit_project_index_order_pt_br`). |
| [src/image_pipeline.py](../../src/image_pipeline.py) / [src/image_ocr_rapid.py](../../src/image_ocr_rapid.py) / [src/image_structural_mask.py](../../src/image_structural_mask.py) / [src/image_region_merger.py](../../src/image_region_merger.py) / [src/image_inpaint.py](../../src/image_inpaint.py) / [src/image_text_fit.py](../../src/image_text_fit.py) / [src/image_editor.py](../../src/image_editor.py) | Pipeline modular de figuras rasterizadas: detector neural **RapidOCR** (ONNX CPU, incluindo eixos 90°) + resgate Tesseract `--psm 7`, classificador `ui_screenshot`/`chart_plot`/`architecture_diagram`, guarda de polaridade para banners escuros, escudo para barras gráficas e bolinhas coloridas de legenda, ancoragem `container_box`, inpainting bilinear + cura de tinta fantasma, normalização de Dingbats e renderização paralela (`ThreadPoolExecutor`). |
| [src/image_auditor.py](../../src/image_auditor.py) | Portão determinístico `check-images` (`audit_project_images`) para inglês misturado, palavras duplicadas, números divergentes, `<span>`, `skip_region` suspeitos e inglês residual pós-renderização via RapidOCR (ou Tesseract paralelo com `OMP_THREAD_LIMIT=1`). |
| [src/layout_doctor.py](../../src/layout_doctor.py) | Doutor estrutural pré-build (`doctor --preflight` / `--apply`) para autocura de alinhamentos, bullets fundidos, números no Sumário, caudas duplicadas e callouts híbridos. |
| [src/layout_vision.py](../../src/layout_vision.py) | Detector visual opcional `DocLayout-YOLO DocStructBench` via ONNX Runtime CPU (~40 MB) para fórmulas isoladas, tabelas e figuras. |
| [src/editorial_polisher.py](../../src/editorial_polisher.py) | Polidor editorial PT-BR (regras de fluência, calques e normalização tipográfica). |
| [src/font_manager.py](../../src/font_manager.py) | Carregamento e resolução de fontes Unicode embarcadas (`Gelasio`, `Inter`, `Noto SemiCondensed`, `JetBrainsMono`, `RobotoCondensed`, `Liberation` e fallback matemático `DejaVuMathTeXGyre`) para PyMuPDF e Pillow. |
| [src/glossary_enforcer.py](../../src/glossary_enforcer.py) | Aplicação e auditoria do glossário técnico canônico por livro. |
| [src/publisher_profiles.py](../../src/publisher_profiles.py) | Detecção e carregamento dos 9 perfis declarativos de editoras em `profiles/` (Manning, O'Reilly, Apress, Packt, PragProg, No Starch, Wiley, Springer, Academic). |
| [src/tm_store.py](../../src/tm_store.py) | Memória de Tradução global (`work/global_tm_cache.json`) e TM viva intra-livro segura para concorrência (`record_approved_batch_to_book_tm` com `fcntl.flock` e `propagate_book_tm_hints`). |
| [src/code_comment_translator.py](../../src/code_comment_translator.py) | Auditoria e higienização de comentários de código (`CODE_COMMENT`). |
| [src/title_synchronizer.py](../../src/title_synchronizer.py) | Sincronização canônica de títulos entre `toc.json` (com auto-preenchimento de favoritos laterais e auditoria `audit_toc_bookmarks`), aberturas de capítulo, cabeçalhos correntes e referências cruzadas de seções na prosa. |
| [src/terminology_harmonizer.py](../../src/terminology_harmonizer.py) | Auditoria e harmonização terminológica unificada entre capítulos (`batches/batch_*.json`) e regiões de diagramas raster (`images_manifest.json`). |
| [src/verifier.py](../../src/verifier.py) / [src/verifier_linguistics.py](../../src/verifier_linguistics.py) / [src/verifier_pdf_scans.py](../../src/verifier_pdf_scans.py) / [src/proof_sheet.py](../../src/proof_sheet.py) | Validadores linguísticos PT-BR/HTML/invariância, scanners de PDF compilado (glifos, margens, cruzamento de filetes de tabela e bordas de caixas vetoriais `scan_compiled_pdf_for_stroke_and_box_crossings`, cabeçalhos/títulos, links e inglês residual com `lingua-language-detector`), validação por lote (`verify_single_batch`) e portão bloqueante pós-build (`audit_project_quality`). |
| [src/residual_fixer.py](../../src/residual_fixer.py) | Pipeline fechado `fix-residual` (`scan_and_extract_residual_blocks`, `apply_residual_queue`) que une detecção de inglês residual/caixas mistas, reextração cirúrgica para lotes, validação `check-batch` e emenda atômica pós-build. |
| [src/quality_lab.py](../../src/quality_lab.py) | Laboratório de Qualidade ([ADR-014](../decisions/014-quality-lab-benchmark-and-cross-model-review.md)): registro de correções (`corrections.jsonl`) e exportação DPO, Benchmark Gold com chrF++ e portões objetivos, pesquisa pré-tradução (`style_guide.json`), revisão monolíngue em PT-BR (`proofread_queue.json`), revisão cruzada GEMBA-MQM (`mqm_report.json`) e reranking Best-of-N (QE + MBR). Uso: `python -m src.quality_lab benchmark-build \| benchmark-score \| export-corrections \| research-brief \| proofread-export \| proofread-apply \| mqm-report \| rerank-candidates`. |
| [src/certifier.py](../../src/certifier.py) | Certificador editorial fechado em comando único (`certify_project`), encadeando autocura, `check-batch` estrito em 100% dos lotes, renderização/auditoria de diagramas, build, `fix-residual` e `audit --strict` em `certification_report.json`. |
