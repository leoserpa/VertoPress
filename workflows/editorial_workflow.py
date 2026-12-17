"""
Pipeline Multi-Agente de Mesa Editorial Blindada (6 Fases Especializadas) para `run_workflow`:
Orquestra 6 papéis especializados para evitar 100% dos defeitos visuais, estruturais e terminológicos:
  1. Terminology, Pre-Translation Research & Style Guide Lead (Glossário, Sumário e `style_guide.json`)
  2. Parallel Batch Technical Translators (Tradução de lotes com exemplos `tm_examples` Top-3 + portão check-batch)
     2b. Live Book TM Sync (propaga a Memória Viva do livro com Top-3 exemplos crescentes)
     2c. Cross-Model GEMBA-MQM & Best-of-N Reviewer (segundo modelo anota `error_spans` e propõe revisão ou `candidates` para QE + MBR)
     2d. Monolingual PT-BR Proofreader (leitura apenas do português para eliminar tradutês, com portões bilíngues na aplicação)
  3. Vector Chart & Hybrid Screenshot Inspector (Gráficos Matplotlib em curvas vetoriais + caixas sobre screenshots)
  4. Diagram & Raster Image Specialist (Tipografia Subpixel 2x LANCZOS em imagens rasterizadas)
  5. Structure & Layout Doctor (Autocura estrutural: `doctor --apply`, `harmonize-terms`, `sync-titles`, `check-code-comments`)
  6. Stratified Visual QA & Self-Healing Chief Reviewer (Inspeção visual estratificada das 5 categorias críticas + autocura incremental `build --pages`)

Como executar via ferramenta `run_workflow`:
  run_workflow(
      ScriptPath="/home/leonado/Área de trabalho/livros/workflows/editorial_workflow.py",
      Args={"book_id": "build_llm_scratch", "batch_files": ["batch_001.json", "batch_002.json"]},
      Description="Mesa Editorial Multi-Agente Blindada (6 Fases) EN -> PT-BR"
  )
"""

book_id = args.get("book_id", "rag_guide")
batch_files = args.get("batch_files", [])
skip_images = bool(args.get("skip_images", False))
# Revisão cruzada entre modelos: o revisor deve usar um modelo DIFERENTE do tradutor (um modelo tende a aprovar
# o próprio erro). Valores aceitos pelo `run_workflow`: "inherit", "flash_lite", "flash" ou "pro".
translator_model = args.get("translator_model", "inherit")
reviewer_model = args.get("reviewer_model", "pro")
skip_cross_review = bool(args.get("skip_cross_review", False))
skip_monolingual_proofread = bool(args.get("skip_monolingual_proofread", False))

# ---------------------------------------------------------------------------
# FASE 1: Pesquisa Pré-Tradução, Guia de Estilo, Glossário & Sumário (Briakou 2024 + TransAgents 2025)
# ---------------------------------------------------------------------------
phase("1. Pesquisa Pré-Tradução, Guia de Estilo, Glossário & Sumário")
term_res = await agent(
    prompt=(
        f"Você é o Editor-Chefe de Terminologia e Pesquisa Pré-Tradução da mesa editorial para o livro '{book_id}'.\n"
        f"1. Execute `.venv/bin/python -m src.quality_lab research-brief {book_id}` para gerar `work/{book_id}/style_guide.json` "
        f"(tratamento, tom, política terminológica, falsos cognatos/expressões reais do livro e resumo por lote).\n"
        f"2. Verifique `work/{book_id}/glossary.json`, `work/{book_id}/style_guide.json` e `work/{book_id}/toc.json`.\n"
        f"3. Garanta que todas as entradas de `toc.json` possuam `title_pt_br` traduzido em Português do Brasil (PT-BR) natural e conciso.\n"
        f"4. Garanta que os termos técnicos em `glossary.json` estejam padronizados em PT-BR e alinhados ao guia de estilo.\n"
        f"Retorne um resumo curto confirmando a prontidão do guia de estilo, do glossário e do sumário."
    ),
    schema={"type": "string"},
    role=f"Terminology Lead & Research ({book_id})",
)
log(f"[Fase 1] {term_res}")

# ---------------------------------------------------------------------------
# FASE 2: Tradutores Técnicos de Lotes em Paralelo (Batch Technical Translators)
# ---------------------------------------------------------------------------
if batch_files:
    phase("2. Tradução Técnica Paralela de Lotes + Portão check-batch")

    def _run_batch_translator(bfile):
        return agent(
            prompt=(
                f"Você é o Tradutor Editorial Técnico responsável pelo lote `work/{book_id}/batches/{bfile}`.\n"
                f"1. Leia `work/{book_id}/style_guide.json`, `work/{book_id}/glossary.json` e `work/{book_id}/batches/{bfile}` "
                f"(incluindo `batch_chapter_context`, `batch_keep_in_english`, `batch_glossary_hints`, `tm_examples` Top-3 em ordem crescente e `tm_hint`).\n"
                f"2. Traduza todos os blocos para Português do Brasil (PT-BR) de nível editorial, respeitando:\n"
                f"   - `target_char_budget`, `orig_line_count` e `cross_page_stitch` (continuidade gramatical na virada de página).\n"
                f"   - Preservação intocável de `<c id=\"...\">` e `<m id=\"...\">`.\n"
                f"   - Para texto colorido com negrito/sublinhado, coloque `<span style=\"color:#HEX\">` como tag MAIS INTERNA: `<u><b><span style=\"color:#0a509c\">...</span></b></u>`.\n"
                f"3. OBRIGATÓRIO: Execute `.venv/bin/vertopress check-batch {book_id} {bfile}` (que grava automaticamente os pares aprovados em `work/{book_id}/book_tm.json`) e refine todos os itens de `mqm_refine_queue` (incluindo `Style/OverCompressed` e `Fluency/CrossPageStitch`) até obter `\"status\": \"PASSED\"` e fila MQM limpa.\n"
                f"Retorne o status final do comando check-batch para `{bfile}`."
            ),
            schema={"type": "string"},
            role=f"Batch Translator ({bfile})",
            model=translator_model,
        )

    batch_results = await parallel(batch_files, _run_batch_translator)
    for br in batch_results:
        log(f"[Fase 2] {br}")

    # Propaga a Memória Viva Intra-Livro (`book_tm.json`) para lotes ainda pendentes e `images_manifest.json`
    tm_sync_res = await agent(
        prompt=(
            f"Execute `.venv/bin/vertopress sync-tm --book-id {book_id} --autofill-exact` para propagar a Memória Viva Intra-Livro (`book_tm.json`) "
            f"dos lotes recém-aprovados para quaisquer lotes pendentes e regiões idênticas em `images_manifest.json`. Retorne o resumo JSON."
        ),
        schema={"type": "string"},
        role=f"Live Book TM Sync ({book_id})",
    )
    log(f"[Fase 2b] {tm_sync_res}")

    # Revisão cruzada: um segundo modelo revisa SOMENTE os blocos que o check-batch marcou como suspeitos (fila MQM).
    # As sugestões só entram no lote se passarem nos portões objetivos (tokens <c>/<m>, números, negação,
    # inglês residual, HTML e orçamento) e cada mudança aceita vira dado em `corrections.jsonl`.
    if not skip_cross_review:
        batches_arg = " ".join(batch_files)
        cross_res = await agent(
            prompt=(
                f"Você é o Revisor Cruzado (segundo modelo, independente do tradutor) do livro '{book_id}'.\n"
                f"1. Execute `.venv/bin/vertopress check-batch {book_id} {batches_arg} --export-review`.\n"
                f"2. Abra `work/{book_id}/review_queue.json`. Para cada item, leia `source_text`, `current_translation`, "
                f"`issues`, `context_before` e `context_after`, siga `reviewer_rules`, preencha `error_spans` no padrão GEMBA-MQM "
                f"(`span`, `category`, `severity`: minor|major|critical) e preencha `suggested_translation` "
                f"(ou, em trechos críticos/títulos/quadros, forneça 2 a 3 opções em `candidates` para escolha automática via QE + MBR). "
                f"Explique cada mudança em `reviewer_note`.\n"
                f"3. Execute `.venv/bin/vertopress check-batch {book_id} {batches_arg} --apply-review` e confira `rejected`, `mqm_summary` e `batches_rechecked`.\n"
                f"Retorne o resumo JSON do apply-review."
            ),
            schema={"type": "string"},
            role=f"Cross-Model Reviewer ({book_id})",
            model=reviewer_model,
        )
        log(f"[Fase 2c] {cross_res}")

    # Revisão monolíngue em PT-BR (Etapa 4 de Briakou et al., WMT 2024): lê apenas o português sem o original
    # para eliminar tradutês e calques; ao aplicar, todos os portões bilíngues (<c>/<m>, números, negação) são exigidos.
    if not skip_monolingual_proofread:
        batches_arg = " ".join(batch_files)
        proof_res = await agent(
            prompt=(
                f"Você é o Revisor Monolíngue de Fluência PT-BR do livro '{book_id}'.\n"
                f"1. Execute `.venv/bin/python -m src.quality_lab proofread-export {book_id} --batches {batches_arg}`.\n"
                f"2. Leia `work/{book_id}/style_guide.json` e `work/{book_id}/proofread_queue.json` (apenas o texto em português, sem olhar o inglês). "
                f"Reescreva em `suggested_translation` apenas os blocos que soam traduzidos, passivos ou prolixos, mantendo tags `<c>`/`<m>`, números e orçamento.\n"
                f"3. Execute `.venv/bin/python -m src.quality_lab proofread-apply {book_id}` e retorne o resumo JSON."
            ),
            schema={"type": "string"},
            role=f"Monolingual PT-BR Proofreader ({book_id})",
            model=reviewer_model,
        )
        log(f"[Fase 2d] {proof_res}")

# ---------------------------------------------------------------------------
# FASE 3: Inspetor de Gráficos Vetoriais & Capturas Híbridas (Vector Chart & Hybrid Screenshot Inspector)
# ---------------------------------------------------------------------------
phase("3. Auditoria de Gráficos Vetoriais sem Fonte & Caixas sobre Capturas de Tela")
vec_hybrid_res = await agent(
    prompt=(
        f"Você é o Inspetor Especialista em Gráficos Vetoriais e Capturas de Tela Híbridas para o livro '{book_id}'.\n"
        f"1. Verifique todos os blocos `DIAGRAM_LABEL` com `\"erase_vector_drawings\": true` ou `\"rotation\": 90` nos lotes de `work/{book_id}/batches/` "
        f"(rótulos de gráficos Matplotlib/Illustrator exportados como curvas vetoriais, como `Examples seen`, `Training loss`, `Validation accuracy`, `Epochs`, `Accuracy`, `Loss`).\n"
        f"2. Confirme que 100% desses rótulos vetoriais estão traduzidos de forma concisa em PT-BR e cabem dentro das caixas de legenda dos gráficos.\n"
        f"3. Execute `.venv/bin/traduz-livro doctor {book_id}` e verifique `hybrid_screenshot_callouts_over_budget`: se houver qualquer texto vetorial sobreposto "
        f"a uma captura de tela (como caixas brancas de chamada sobre screenshots) que exceda o `target_char_budget`, enxugue a frase no lote JSON correspondente para não estourar a caixa branca da imagem.\n"
        f"Retorne o diagnóstico de gráficos vetoriais e capturas híbridas."
    ),
    schema={"type": "string"},
    role=f"Vector Chart & Hybrid Inspector ({book_id})",
)
log(f"[Fase 3] {vec_hybrid_res}")

# ---------------------------------------------------------------------------
# FASE 4: Especialista Visual de Figuras e Diagramas Raster (Diagram & Image Specialist)
# ---------------------------------------------------------------------------
if not skip_images:
    phase("4. Tipografia Subpixel 2x LANCZOS em Figuras e Diagramas Rasterizados")
    img_res = await agent(
        prompt=(
            f"Você é o Especialista Visual de Diagramas e Imagens para o livro '{book_id}'.\n"
            f"1. Verifique `work/{book_id}/images/images_manifest.json`.\n"
            f"2. Se houver regiões pendentes em imagens com `has_translatable_text: true`, inspecione a imagem original com `read_file`, traduza com concisão e preserve tags `<span style=\"color:#HEX\">`.\n"
            f"3. Execute `.venv/bin/traduz-livro render-images {book_id}` (que aplica Supersampling 2x LANCZOS) e inspecione visualmente as pranchas `proof_xref_*.png`.\n"
            f"Retorne o resumo das imagens processadas."
        ),
        schema={"type": "string"},
        role=f"Diagram Specialist ({book_id})",
    )
    log(f"[Fase 4] {img_res}")

# ---------------------------------------------------------------------------
# FASE 5: Doutor Estrutural e de Layout Pré-Build (Structure & Layout Doctor)
# ---------------------------------------------------------------------------
phase("5. Autocura Estrutural Pré-Build (Structure & Layout Doctor)")
doctor_res = await agent(
    prompt=(
        f"Você é o Doutor Estrutural e de Layout (`Structure & Layout Doctor`) do livro '{book_id}'.\n"
        f"Execute em sequência os 4 portões automáticos de autocura pré-build:\n"
        f"1. `.venv/bin/traduz-livro doctor {book_id} --apply` (corrige parágrafos de corpo classificados como `center`, bullets `■`/`\\uf0a1` fundidos no meio de parágrafos, números de página ausentes no Sumário e caudas duplicadas em blocos divididos)\n"
        f"2. `.venv/bin/traduz-livro harmonize-terms {book_id} --apply`\n"
        f"3. `.venv/bin/traduz-livro sync-titles {book_id} --apply`\n"
        f"4. `.venv/bin/traduz-livro check-code-comments {book_id} --apply`\n"
        f"Retorne o relatório consolidado do `doctor --apply` e a lista `recommended_stratified_proof_pages`."
    ),
    schema={"type": "string"},
    role=f"Structure & Layout Doctor ({book_id})",
)
log(f"[Fase 5] {doctor_res}")

# ---------------------------------------------------------------------------
# FASE 6: Revisor-Chefe com QA Visual Estratificado & Autocura Incremental (Stratified Visual QA Reviewer)
# ---------------------------------------------------------------------------
phase("6. Build, Proof-Sheet Estratificado nas 5 Categorias Críticas & Autocura Incremental")
review_res = await agent(
    prompt=(
        f"Você é o Revisor-Chefe com QA Visual Estratificado e Autocura Incremental (`Stratified Visual QA Reviewer`) do livro '{book_id}'.\n"
        f"Execute em sequência:\n"
        f"1. `.venv/bin/traduz-livro certify {book_id} --report-only` (executa autocura completa, `check-batch` estrito em 100% dos lotes, diagramas + `check-images`, `build`, `fix-residual`, `audit --strict` e `proof-sheet --stratified`, gravando `work/{book_id}/certification_report.json`)\n"
        f"2. Se `certification_report.json` apontar `extractable_residual_blocks_count > 0`, execute `.venv/bin/traduz-livro fix-residual {book_id} --extract`, traduza os blocos da fila `residual_queue.json` preservando `<c>`/`<m>` e finalize com `--apply`.\n"
        f"3. Se `certification_report.json` apontar lotes reprovados em `failed_batches` ou itens em `mqm_refine_queue`, corrija os blocos indicados e revalide até `.venv/bin/traduz-livro certify {book_id}` retornar `\"status\": \"CERTIFIED\"`.\n"
        f"4. `.venv/bin/traduz-livro visual-audit {book_id}` (varre 100% das páginas com pixel-diff para detectar figuras vetoriais/raster intocadas e colisões com traços)\n"
        f"5. Inspecione visualmente com `read_file` as pranchas `work/{book_id}/proofs/page_*_comparison.png` cobrindo as **5 categorias críticas de páginas** "
        f"(Sumário/Prefácio, Gráficos Vetoriais com eixos a 90°, Capturas de Tela Híbridas, Diagramas Densos/Anotações de Código e Índice Remissivo), eventuais páginas de `mixed_box_pages` e quaisquer páginas apontadas pelo `visual-audit`.\n"
        f"6. Se encontrar qualquer página com texto estourado, desalinhado, comprimido demais ou colisão de glifos, corrija o bloco no lote JSON correspondente, "
        f"execute `.venv/bin/traduz-livro build {book_id} --pages <pagina>` em 3 segundos e re-inspecione o PNG até confirmar `0` colisões e `0` invasões de margem.\n"
        f"Retorne o relatório final de aprovação editorial (nota de qualidade, colisões = 0 e caminho do PDF)."
    ),
    schema={"type": "string"},
    role=f"Stratified Visual QA Reviewer ({book_id})",
)
log(f"[Fase 6] {review_res}")
print(review_res)
