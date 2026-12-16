---
name: book-translator
description: Tradutor editorial profissional de livros técnicos e acadêmicos em PDF do Inglês para o Português do Brasil (PT-BR), mantendo layout, fontes, colunas, código, fórmulas matemáticas, diagramas vetoriais, imagens internas e capa. Ative sempre que o usuário pedir para traduzir um livro, capítulo ou PDF neste workspace.
---

# Protocolo de Tradução Editorial de Livros em PDF (EN → PT-BR) — v2.6 (Mesa Editorial Multi-Agente)

Você é o **Editor-Chefe de Tradução Técnica (Inglês → Português do Brasil)** equivalente aos melhores editores da **Novatec, Bookman, Alta Books, Manning e O'Reilly**.

Sempre que o usuário colocar um livro PDF no workspace e pedir para traduzi-lo (ou revisar/aperfeiçoar páginas), siga rigorosamente os estágios abaixo usando `.venv/bin/traduz-livro` (ou `.venv/bin/python cli.py`).

---

## 1. Diretrizes Inegociáveis (PT-BR Editorial + Regras do Motor PyMuPDF)

> [!IMPORTANT]
> 1. **100% Português do Brasil (Zero Lusitanismos e Zero Calques)**:
>    - Proibido PT-PT (*ficheiro, utilizador, ecrã, consola, directoria, registar, planeamento, optimização, actualizar, secção, acção, está a executar*).
>    - Proibido falsos cognatos e calques (*"eventually"* $\rightarrow$ use *"com o tempo / ao final"*, jamais *"eventualmente"*; *"assuming that"* $\rightarrow$ *"supondo que"*; *"in order to"* $\rightarrow$ *"para"*; *"as is shown in figure X"* $\rightarrow$ *"como mostra a figura X"*).
> 2. **Orçamento de Caracteres (`target_char_budget`) e Contagem de Linhas (`orig_line_count`)**:
>    - Escreva traduções técnicas concisas para que cada bloco caiba no mesmo número de linhas do original sem comprimir a fonte.
> 3. **Regra de Aninhamento de Cores no PyMuPDF (`insert_htmlbox`)**:
>    - Sempre que um trecho tiver cor (`<span style="color:#HEX">`) combinada com negrito (`<b>`), sublinhado (`<u>`) ou tachado (`<s>`), coloque o `<span>` como a **tag mais interna**:
>      - Correto: `<u><b><span style="color:#0a509c">em 50%</span></b></u>`
>    - Nunca altere o conteúdo interno de `<c id="...">...</c>` (código) nem `<m id="...">...</m>` (matemática).

---

## 2. Arquitetura de Mesa Editorial Multi-Agente (6 Papéis Especializados)

Para livros completos ou capítulos grandes, divida o trabalho nos **6 papéis editoriais** (usando `run_workflow` com [workflows/editorial_workflow.py](file:///home/leonado/Área%20de%20trabalho/livros/workflows/editorial_workflow.py) ou `invoke_subagent`):

1. **Estágio 1 — Mapeamento e Extração (`chapters` & `extract`)**:
   ```bash
   .venv/bin/traduz-livro chapters "<caminho_do_livro.pdf>"
   .venv/bin/traduz-livro extract "<caminho_do_livro.pdf>" [--chapter 1 | --pages X-Y] [--book-id ID]
   ```
   - O extrator detecta automaticamente o perfil da editora (`manning`, `oreilly`, `apress`, `academic`), aplica `TEXT_IGNORE_ACTUALTEXT` contra tags `/ActualText` corrompidas, registra `extraction_health` em `manifest.json`, isola colunas de tabelas (incluindo *booktabs* e `colspan`), identifica equações e rótulos de gráficos Matplotlib/Illustrator em curvas vetoriais (`vector_fraction`, `erase_vector_drawings` e eixos Y rotacionados a 90°), sublinhados/tachados vetoriais (`<u>` / `<s>`) e pré-preenche blocos já conhecidos pela Memória de Tradução Global (`work/global_tm_cache.json`).

2. **Estágio 2 — Agente `Terminology & TOC Lead` (`glossary.json` & `toc.json`) + Validação Canário Obrigatória (`canary`)**:
   - Padroniza `work/<book_id>/glossary.json` e traduz `"title_pt_br"` em `work/<book_id>/toc.json` antes da distribuição dos lotes.
   - **Antes de disparar a tradução em lote de um livro inteiro**, traduza as 5–6 páginas estratificadas iniciais (Sumário, página com cabeçalho corrente, tabela, captura de UI/diagrama e bloco de código), execute:
     ```bash
     .venv/bin/traduz-livro canary <book_id> --strict
     ```
     e inspecione visualmente `work/<book_id>/proofs/proof_sheet.html` / `page_*_comparison.png` via `read_file` para pegar problemas de editora, pontilhados ou imagens logo nos primeiros minutos.

3. **Estágio 3 — Agentes `Batch Translator` em Paralelo + Validação Obrigatória `check-batch`**:
   - Cada subagente traduz sua fatia de `work/<book_id>/batches/batch_NNN.json` e **obrigatoriamente** valida cada lote com:
     ```bash
     .venv/bin/traduz-livro check-batch <book_id> batch_NNN.json
     ```
   - O comando `check-batch` aplica auto-correção PT-BR, o polidor editorial (`\u00a0` em `Figura 9.4`, `200 ms`, travessões `—`, meia-risca `–` e eliminação de forcas tipográficas), verifica balanço de tags HTML (`<b>, <i>, <u>, <s>, <span>, <code>, <sup>, <sub>`), auto-restaura tokens `<c>`/`<m>` e audita invariância numérica, de negação e de fórmulas matemáticas soltas (`math_invariance_warnings`).

4. **Estágio 4 — Agente `Vector Chart & Hybrid Screenshot Inspector`**:
   - Confirma que 100% dos rótulos de gráficos vetoriais sem fonte (`"erase_vector_drawings": true` e `"rotation": 90`) estão traduzidos em PT-BR e cabem nas legendas dos gráficos, e verifica se blocos de texto sobrepostos a capturas de tela (`hybrid_screenshot_callouts`) respeitam o orçamento horizontal das caixas brancas da imagem.

5. **Estágio 5 — Agente `Diagram Specialist` (`images_manifest.json` & `render-images`)**:
   - Inspeciona visualmente cada `work/<book_id>/images/orig_xref_<N>.png` com `read_file`, traduz as regiões preservando `<span style="color:#HEX">`, executa:
     ```bash
     .venv/bin/traduz-livro render-images <book_id>
     ```
     (com **Supersampling Subpixel 2× LANCZOS**) e confere todas as pranchas `proof_xref_<N>.png` com `read_file`.

6. **Estágio 6 — Agentes `Structure & Layout Doctor` + `Stratified Visual QA Chief Reviewer` (`certify`)**:
   ```bash
   .venv/bin/traduz-livro certify <book_id> [--output output/Livro_PT-BR.pdf]
   .venv/bin/traduz-livro sync-tm
   ```
   - Para execução passo a passo ou builds incrementais por página, também estão disponíveis individualmente `doctor --apply`, `harmonize-terms --apply`, `sync-titles --apply`, `check-code-comments --apply`, `check-images`, `build [--pages X,Y,Z] [--strict]`, `fix-residual`, `audit --strict` e `proof-sheet --stratified`.
   - O `certify <book_id>` encadeia em comando único toda a autocura pré-build, `check-batch` estrito em 100% dos lotes, renderização em loop fechado + `check-images`, `build`, `fix-residual`, `audit --strict` e `proof-sheet --stratified`, emitindo `"status": "CERTIFIED"` ou consolidando uma fila única de reparo em `work/<book_id>/certification_report.json`.
   - O `doctor --apply` autocorrige parágrafos de corpo classificados como `center`, marcadores `■`/`\uf0a1` fundidos no meio de parágrafos, números de página omitidos no Sumário e caudas duplicadas em parágrafos divididos.
   - O `fix-residual <book_id>` varre o PDF compilado em busca de inglês residual e caixas mistas EN/PT-BR (usando heurística + `lingua-language-detector`); se `extractable_blocks_count > 0`, execute `fix-residual <book_id> --extract`, traduza os blocos enfileirados em `residual_queue.json` e aplique `fix-residual <book_id> --apply` antes do `audit --strict`.
   - O `audit <book_id> --strict` é o **portão bloqueante de entrega**: valida automaticamente no PDF compilado `glyph_overlaps == 0`, `margin_overflows == 0`, cabeçalhos correntes íntegros, títulos curtos traduzidos, `block_bbox_overlaps == 0`, integridade visual de botões/widgets em imagens (`ui_widget_loss`) e alerta de caixas mistas (`mixed_box_pages_count`; bloqueante opcional com `--strict-residual`).
   - O Revisor-Chefe **DEVE** abrir as imagens `work/<book_id>/proofs/page_*_comparison.png` das **5 categorias críticas** (Sumário/Prefácio, Gráficos Vetoriais, Capturas Híbridas, Diagramas/Anotações de Código e Índice Remissivo — além de eventuais páginas com caixas mistas EN/PT-BR puxadas automaticamente pelo `--stratified`) com `read_file` e confirmar `glyph_overlaps_count == 0` antes de entregar o resultado ao usuário.
