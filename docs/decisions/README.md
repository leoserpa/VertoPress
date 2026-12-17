# Architecture Decision Records (ADRs)

Este diretório registra as decisões arquiteturais relevantes do `Traduz_Livro`: o contexto, as restrições, as alternativas descartadas e as consequências de cada escolha.

## Índice de Decisões

| ADR | Título | Status | Data |
| :--- | :--- | :--- | :--- |
| [ADR-001](001-cli-only-vector-pdf-architecture.md) | Arquitetura 100% CLI com redaction vetorial PyMuPDF e Auto-Fit em 3 níveis | Accepted | 2026-11-23 |
| [ADR-002](002-modular-extractor-and-doclayout-vision.md) | Extrator modular em fachada com `PyMuPDF.find_tables()` e `DocLayout-YOLO` ONNX CPU | Accepted | 2026-11-23 |
| [ADR-003](003-raster-diagram-ocr-and-graphic-shield.md) | Pipeline de diagramas rasterizados com OCR 2× LANCZOS, máscara morfológica e escudo de barras gráficas | Accepted | 2026-11-26 |
| [ADR-004](004-multi-agent-batch-gates-and-visual-qa.md) | Mesa editorial multi-agente com portões determinísticos e inspeção visual estratificada | Accepted | 2026-11-23 |
| [ADR-005](005-adaptive-index-sorting-1col-and-2col.md) | Reordenador adaptativo de Índice Remissivo A–Z para layouts de 1 e 2 colunas | Accepted | 2026-11-26 |
| [ADR-006](006-gpl-3-0-license.md) | Adoção da licença GNU GPL-3.0 para distribuição pública | Accepted | 2026-11-23 |
| [ADR-007](007-rapidocr-neural-diagram-ocr-and-image-gates.md) | Detector neural RapidOCR (ONNX CPU), amostragem de fundo interior e portão editorial `check-images` | Accepted | 2026-11-26 |
| [ADR-008](008-lightweight-editorial-libraries-and-bilinear-inpaint.md) | Pacote editorial leve em CPU (`pyphen`, `spylls`, `rapidfuzz`) e inpainting bilinear em NumPy | Accepted | 2026-11-26 |
| [ADR-009](009-ignore-actualtext-and-ui-screenshot-guards.md) | Ignorar `/ActualText` corrompido na extração PDF e travas anti-sobreposição/anti-colapso em screenshots de UI | Accepted | 2026-11-27 |
| [ADR-010](010-blocking-release-gates-booktabs-and-canary-workflow.md) | Portão bloqueante pós-build no `audit`, detecção de tabelas *booktabs*, integridade visual de UI e fluxo `canary` | Accepted | 2026-11-27 |
| [ADR-011](011-modular-image-pipeline-parallel-render-and-refresh-cli.md) | Modularização do pipeline de imagens, polaridade de banners escuros, renderização paralela e subcomando `refresh` | Accepted | 2026-11-27 |
| [ADR-012](012-full-modularization-under-800-lines.md) | Modularização completa dos 6 módulos acima de 1.000 linhas com fachadas retrocompatíveis | Accepted | 2026-11-27 |
| [ADR-013](013-inline-math-protection-and-simulator-perf.md) | Proteção cirúrgica de matemática inline, fallback `DejaVuMathTeXGyre` e simulador multi-core com `Story.fit_scale` | Accepted | 2026-12-03 |
| [ADR-014](014-quality-lab-benchmark-and-cross-model-review.md) | Laboratório de Qualidade: benchmark com nota (chrF++ e portões objetivos), revisão cruzada entre modelos e registro de correções | Accepted | 2026-12-17 |

## Verificação de Drift da Documentação

Para verificar se um documento ficou desatualizado em relação ao módulo que descreve, compare o histórico de commits no Git em vez de confiar apenas na leitura do texto:

```bash
code=$(git log -1 --format=%H -- src/image_pipeline.py)
doc=$(git log -1 --format=%H -- docs/decisions/003-raster-diagram-ocr-and-graphic-shield.md)
if [ "$code" = "$doc" ]; then echo "current: changed together"
elif git merge-base --is-ancestor "$doc" "$code"; then echo "stale: code changed after the doc"
elif git merge-base --is-ancestor "$code" "$doc"; then echo "current: doc changed after the code"
else echo "can't tell"; fi
```

Ao revisar um ADR antigo cuja decisão foi substituída, crie um novo ADR referenciando o anterior (`Superseded by ADR-XXX`) em vez de apagar o registro histórico.
