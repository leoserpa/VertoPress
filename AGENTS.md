# 📚 Diretrizes Globais dos Agentes Editoriais — `VertoPress` (EN → PT-BR)

Este repositório contém o motor CLI e a mesa editorial multi-agente para tradução de livros técnicos, científicos e acadêmicos em PDF do Inglês para o **Português do Brasil (PT-BR)** com preservação 100% vetorial.

Todo agente ou subagente (`self`, `batch-translator`, `vector-hybrid-inspector`, `diagram-specialist`, `layout-doctor`, `chief-reviewer` ou worker de `run_workflow`) que atuar neste workspace **DEVE** cumprir rigorosamente as regras abaixo.

---

## 1. Padrão Linguístico e Estilístico (100% Português do Brasil — Zero Lusitanismos e Zero Calques)

1. **Terminologia Brasileira Obrigatória**:
   - Use **arquivo** (nunca *ficheiro*), **usuário** (nunca *utilizador*), **tela** (nunca *ecrã*), **banco de dados** (nunca *base de dados*), **console/terminal** (nunca *consola*), **diretório/pasta** (nunca *directoria*), **registrar/registro** (nunca *registar/registo*), **planejamento** (nunca *planeamento*), **otimização/ótimo** (nunca *optimização/óptimo*), **atualizar/atualização** (nunca *actualizar*), **seção** (nunca *secção*), **ação** (nunca *acção*), **fato/contato/projeto/objeto/exceção/detecção**.
   - Use sempre o **gerúndio brasileiro** (*"está executando"*, *"processando"*, *"gerando"*) — é proibido usar *"a + infinitivo"* (*"está a executar"*).
2. **Fluência Editorial (Proibido "Tradução Robótica" / Calques do Inglês)**:
   - Nunca traduza *"eventually"* como *"eventualmente"* (falso cognato: use *"com o tempo"*, *"ao final"* ou *"mais tarde"*).
   - Nunca traduza *"assuming that"* como *"assumindo que"* (use *"supondo que"* ou *"partindo do princípio de que"*).
   - Substitua locuções pesadas: *"in order to"* $\rightarrow$ *"para"* (jamais *"em ordem para"*); *"as is shown in figure X"* $\rightarrow$ *"como mostra a figura X"* (evite *"como é mostrado na figura X"*).
3. **Concisão Tipográfica (`target_char_budget` e `orig_line_count`)**:
   - O texto em português tende a expandir 15%–25%. Cada bloco JSON possui `"target_char_budget"` (`+8%` sobre o inglês) e `"orig_line_count"`.
   - Escreva frases técnicas enxutas e diretas para caber no mesmo número de linhas do original sem comprimir a fonte.
4. **Padrão Editorial Brasileiro (Estilo Editoras Técnicas BR — Sem Layout ABNT)**:
   - Preserve 100% do projeto gráfico original do livro (jamais aplique diagramação acadêmica ABNT de TCC/tese).
   - **Números e percentuais**: use vírgula decimal (`82,4`, `0,6%`) na prosa e nos gráficos traduzidos, mantendo ponto apenas dentro de código (`<c>`) ou identificadores técnicos.
   - **Títulos em *Sentence case***: maiúscula apenas na primeira palavra e em nomes próprios/siglas (*"Adicione o que falta"*, nunca *Title Case* copiado do inglês *"Adicione o Que Falta"*).
   - **Datas e horários BR**: use `9h53`, `10h16`, `outubro de 2024`, `1º de outubro` (sem `am`/`pm`).
   - **Rótulos e pontuação**: padronize `Figura X.Y`, `Tabela X.Y`, `Capítulo X`, aspas duplas `“...”` e travessão `—`.

---

## 2. Regras Técnicas do Motor Tipográfico PyMuPDF (`insert_htmlbox`)

1. **Tokens Protegidos de Código e Matemática (`<c>` e `<m>`)**:
   - Preserve 100% das tags `<c id="c1">...</c>` e `<m id="m1">...</m>` exatamente com o mesmo `id` e conteúdo interno inalterado.
2. **Ordem de Aninhamento de Cores no PyMuPDF (`<span style="color:#HEX">`)**:
   - No parser CSS do PyMuPDF `insert_htmlbox`, quando um trecho colorido também tiver negrito (`<b>`), itálico (`<i>`), sublinhado (`<u>`) ou tachado (`<s>`), a tag `<span style="color:#HEX">` **DEVE ser sempre a tag mais interna**:
     - Correto: `<u><b><span style="color:#0a509c">em 50%</span></b></u>`
     - Errado: `<span style="color:#0a509c"><b><u>em 50%</u></b></span>` (o PyMuPDF reseta a cor da tag `<b>` para a cor externa do parágrafo).
3. **Sublinhados (`<u>`) e Tachados (`<s>`)**:
   - Quando o `source_text` contiver `<u>...</u>` ou `<s>...</s>` (detectados automaticamente das linhas vetoriais do PDF original), mantenha `<u>...</u>` e `<s>...</s>` cercando exatamente as palavras equivalentes em português.

---

## 3. Portões Obrigatórios de Qualidade para Subagentes

1. **Validação de Lote (`check-batch`)**:
   - Todo subagente responsável por traduzir um ou mais arquivos `work/<book_id>/batches/batch_NNN.json` **DEVE** executar:
     ```bash
     .venv/bin/traduz-livro check-batch <book_id> <batch_NNN.json>
     ```
     e garantir `"status": "PASSED"` antes de encerrar sua tarefa.
2. **Autocura Estrutural Pré-Build (`doctor --apply`)**:
   - Antes do build final (ou ao revisar um livro), o agente `Structure & Layout Doctor` deve executar:
     ```bash
     .venv/bin/traduz-livro doctor <book_id> --apply
     ```
     para corrigir automaticamente parágrafos de corpo classificados como `center`, marcadores `■`/`\uf0a1` fundidos no meio de parágrafos, números de página omitidos no Sumário, caudas duplicadas em parágrafos divididos e textos sobrepostos a capturas de tela (`hybrid_screenshot_callouts`).
3. **Inspeção Visual Estratificada Obrigatória (`read_file` nas Provas Lado a Lado)**:
   - Nenhum PDF ou capítulo pode ser dado como concluído apenas porque o comando de build retornou código 0.
   - O agente revisor deve sempre rodar `.venv/bin/traduz-livro audit <book_id>` e `.venv/bin/traduz-livro proof-sheet <book_id> --stratified`, confirmar **`0` colisões de glifos** e **`0` invasões de margem**, e **visualizar as imagens `page_*_comparison.png` e `proof_xref_*.png` das 5 categorias críticas (Sumário/Prefácio, Gráficos Vetoriais, Capturas Híbridas, Diagramas/Anotações de Código e Índice Remissivo) usando a ferramenta `read_file`** comparando o português com o inglês lado a lado.
4. **Revisão Reflexiva Seletiva em 4 Eixos (Blocos de Alto Impacto)**:
   - Na **Capa, Prefácio, Títulos de Capítulo, Quadros de Conclusões (*Key Lessons*) e Títulos de Gráficos** (ou em blocos sinalizados pelo `check-batch`), o revisor (`chief-reviewer`) deve aplicar uma passada reflexiva rápida avaliando: **(1) Precisão** (omissões, acréscimos, sentido exato), **(2) Fluência** (naturalidade PT-BR e pontuação), **(3) Estilo** (tom do autor adaptado ao leitor brasileiro) e **(4) Terminologia** (aderência ao `glossary.json` e expressões idiomáticas equivalentes) — sem duplicar chamadas em prosa comum já aprovada.

---

## 4. Decisões Arquiteturais (ADRs) e Armadilhas Operacionais Conhecidas

Antes de alterar decisões estruturais do motor, consulte os ADRs em [docs/decisions/README.md](docs/decisions/README.md) (`ADR-001` a `ADR-014`) e registre novas decisões ou substituições (`Superseded by ADR-XXX`) sem apagar ADRs antigos.

- **Validação canário obrigatória antes da escala (`canary`)**: ao iniciar qualquer livro novo, execute `.venv/bin/traduz-livro canary <book_id> --strict` após traduzir as 5–6 páginas estratificadas iniciais e inspecione visualmente o `proof_sheet.html` antes de disparar tradução em lote do livro inteiro.
- **Portão bloqueante pós-build (`audit --strict`) e Certificador em Comando Único (`certify`)**: nenhum livro deve ser entregue sem passar em `.venv/bin/traduz-livro certify <book_id>` (ou `.venv/bin/traduz-livro audit <book_id> --strict`), que encadeia autocura completa, `check-batch` estrito em 100% dos lotes, renderização/auditoria de diagramas, `build`, `fix-residual` e `audit --strict` (`glyph_overlaps == 0`, `margin_overflows == 0`, cabeçalhos correntes íntegros, títulos curtos traduzidos, `block_bbox_overlaps == 0` e integridade visual de widgets/diagramas).
- **Paralelismo de OCR em Linux (OpenCV/OpenMP)**: nunca use `ProcessPoolExecutor` com `fork()` após importar `cv2` (causa deadlock silencioso de OpenMP). Use `OMP_THREAD_LIMIT=1` com `ThreadPoolExecutor(max_workers=4)` — o Tesseract roda em processo externo e libera o GIL.
- **Re-extração de diagramas sem carryover cego**: ao re-extrair regiões em `images_manifest.json`, reutilize apenas correspondências exatas de `(xref, source_text)` na mesma vizinhança de `bbox`. Nunca reutilize traduções de 1 palavra globalmente entre imagens distintas.
- **Portão de diagramas (`check-images`)**: após traduzir e renderizar diagramas, execute `.venv/bin/traduz-livro check-images <book_id>` para detectar inglês misturado, palavras duplicadas, números divergentes, tags `<span>` quebradas, `skip_region` suspeitos, `•` injetados (`injected_bullets`), perda de destaques multicoloridos (`multi_color_missing_span`), alinhamentos `center` ancorados à esquerda (`suspicious_center_align`), slides com título superior omitido (`zero_regions_top_text`), formato numérico/horário EN (`editorial_br_warnings`), perda de widgets/botões coloridos (`ui_widget_loss`), ortografia PT-BR (`spylls`) e inglês residual pós-renderização.
- **Emenda cirúrgica pós-build (`patch-pages`) e ciclo contra inglês residual (`fix-residual`)**: para corrigir páginas específicas de um PDF já compilado sem reconstruir o livro inteiro, use `.venv/bin/traduz-livro patch-pages <book_id> --pages 153,155,163` (re-renderiza, recompila, emenda atomicamente preservando TOC/metadados e gera `proof-sheet`). Após todo `build`, execute `.venv/bin/traduz-livro fix-residual <book_id>` (e `--extract` → tradução → `--apply` se houver blocos residuais extraíveis) antes do `audit --strict`.
- **Laboratório de Qualidade, Protocolo Científico e Coerência de Prompts** ([ADR-014](docs/decisions/014-quality-lab-benchmark-and-cross-model-review.md)): o `extract` gera automaticamente `work/<book_id>/style_guide.json` (regenerável via `.venv/bin/python -m src.quality_lab research-brief <book_id>`), semeia `glossary.json` a partir de `work/global_glossary.json` (atualizado por `vertopress sync-tm`) e injeta até 3 exemplos fuzzy/semânticos (`tm_examples` em ordem crescente, com fallback `lookup_semantic`). Antes de trocar modelo, prompt ou regra de tradução, meça com `benchmark-build` e `benchmark-score --baseline <relatório anterior>` (código 1 indica regressão). Para blocos suspeitos da fila MQM, use `check-batch <book_id> <lotes> --export-review`, peça a um modelo diferente do tradutor para anotar `error_spans` (GEMBA-MQM) e sugerir revisão ou 2–3 `candidates` (Best-of-N QE ONNX + MBR chrF++), e aplique com `--apply-review` (gerando `mqm_report.json` e salvando correções em `work/<book_id>/corrections.jsonl`). Para polimento de fluência PT-BR, use `proofread-export` / `proofread-apply` (leitura monolíngue sem `source_text`, mantendo portões bilíngues na aplicação). Nunca deixe prompts ou caixas escuras metade traduzidos (EN + PT-BR no mesmo bloco/linha): o `check-batch` e o `audit --strict` bloqueiam misturas parciais preservando código puro intocado.
- **Execução de testes**: o ambiente `.venv` usa `unittest` padrão (`.venv/bin/python -m unittest discover -s tests -q`).
- **Documentação e Changelog**: ao alterar subcomandos da CLI, módulos em `src/` ou comportamento do motor, atualize os docs correspondentes (`README.md`, `README.en.md`, `docs/`) e acrescente uma entrada datada em [CHANGELOG.md](CHANGELOG.md) sem reescrever entradas anteriores.
