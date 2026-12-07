# ADR-004: Mesa editorial multi-agente com portões determinísticos e inspeção visual estratificada

## Status
Accepted

## Date
2026-11-23

## Context
Traduzir livros técnicos de 300 a 600 páginas em uma única chamada ou sem verificação estruturada gera degradação de consistência terminológica, quebra de tags `<c>`/`<m>`, lusitanismos (PT-PT), supercompressão de caixas e figuras esquecidas em inglês.

## Decision
Adotar uma arquitetura de arquivos intermediários resumíveis (`work/<book_id>/batches/batch_NNN.json`, `toc.json`, `glossary.json`, `images/images_manifest.json`) operada por subagentes paralelos sob portões determinísticos obrigatórios:

1. **Validação por lote (`traduz-livro check-batch`)**: verifica cobertura, tags protegidas, regras Anti-Lusitanismo (`PT_BR_REPLACEMENTS`), glossário canônico e simula a diagramação real no PyMuPDF (`Tier 1/2/3`, `min_scale`) antes de aprovar o lote.
2. **Autocura estrutural (`traduz-livro doctor --preflight` / `--apply`)**: corrige alinhamentos indevidos, marcadores fundidos, caudas duplicadas e callouts híbridos sobre capturas de tela.
3. **Higienização global**: `check-code-comments`, `sync-titles`, `harmonize-terms`, `sort-index` e memória de tradução global (`work/global_tm_cache.json` via `sync-tm`).
4. **Portões pós-compilação**: `audit` (score editorial, invariância numérica/negação, colisões), `visual-audit` (pixel-diff offline para detectar figuras intocadas e colisões com traços) e `proof-sheet` (provas lado a lado EN vs. PT-BR a 150 DPI com varredura real de colisões de glifos no PDF compilado).

## Alternatives Considered

### Tradução direta página a página via API única sem arquivos intermediários
- Prós: menos arquivos em `work/`.
- Contras: impossibilita retomada parcial, paralelismo por fatias, edição cirúrgica de uma página em <5s (`build --pages`) e auditoria reprodutível de lotes.
- Rejeitada: livros grandes exigem checkpointing granular e revisão iterativa.

### Confiar apenas no código de saída 0 do `build`
- Prós: pipeline mais rápido.
- Contras: não detecta texto fantasma em diagramas, caixas vazando de bordas ou figuras parcialmente em inglês.
- Rejeitada: a inspeção visual das provas compiladas (`page_*_comparison.png` e `proof_xref_*.png`) capturou defeitos invisíveis a métricas puramente textuais.

## Consequences
- Todo projeto pode ser retomado, auditado e recompilado incrementalmente por subconjunto de páginas (`--pages`) em poucos segundos.
- As regras de operação para agentes ficam centralizadas em `AGENTS.md`, `.agent/rules/editorial-pt-br.md` e `workflows/editorial_workflow.py`.
- A etapa de revisão visual adiciona tempo operacional, mas reduz drasticamente retrabalho após a entrega do PDF final.
