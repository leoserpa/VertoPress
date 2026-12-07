# ADR-002: Extrator modular em fachada com `PyMuPDF.find_tables()` e `DocLayout-YOLO` ONNX CPU

## Status
Accepted

## Date
2026-11-23

## Context
O extrator original (`src/pdf_extractor.py`) concentrava normalização Unicode, análise geométrica de colunas/diagramas, classificação de blocos, extração de glossário e particionamento em lotes em um único arquivo extenso. Em livros técnicos densos, dois problemas persistiam:
- Células adjacentes em tabelas densas ocasionalmente eram fundidas horizontalmente ou sofriam vazamento de texto entre colunas.
- Equações isoladas, figuras vetoriais complexas e regiões de layout fora do padrão eram difíceis de distinguir apenas por heurística de fonte/bbox.

## Decision
1. Modularizar `src/pdf_extractor.py` como fachada retrocompatível delegando para submódulos de responsabilidade única:
   - `src/extractor_text_norm.py`: normalização de ligaduras/PUA, proteção de tokens `<c>`/`<m>` e construção de HTML inline.
   - `src/extractor_geometry.py`: detecção de diagramas/bullets vetoriais, fusão colinear, segmentação lógica de parágrafos e ordenação multi-coluna.
   - `src/extractor_enrichment.py`: extração de glossário de domínio (`_extract_candidate_terms`), costura entre colunas/páginas e geração de `batch_context` (`prev_batch_tail`, `next_batch_head`).
2. Usar `PyMuPDF.find_tables()` para isolar colunas e limites horizontais reais de células de tabelas.
3. Integrar `DocLayout-YOLO DocStructBench` via ONNX Runtime em CPU (`src/layout_vision.py`, modelo ~40 MB baixado opcionalmente via `traduz-livro download-models`) com acionamento seletivo (`--vision` / `--no-vision`) para sinalizar fórmulas isoladas, figuras e tabelas.

## Alternatives Considered

### Manter o extrator monolítico
- Prós: nenhuma refatoração imediata.
- Contras: alto risco de regressão ao corrigir bugs de geometria, tabelas ou normalização de texto no mesmo módulo.
- Rejeitada: a fachada preserva compatibilidade de imports enquanto isola testes unitários por responsabilidade.

### Substituir a extração vetorial por pipeline GPU completo (Marker / Surya / PaddleOCR)
- Prós: boa segmentação visual em PDFs escaneados.
- Contras: exige GPU ou vários GB de pesos, perde coordenadas vetoriais exatas e atributos de fonte do PDF nativo, e é lento em livros de 500–600 páginas.
- Rejeitada: livros técnicos digitais já contêm texto e geometria vetorial precisos; a visão computacional leve entra apenas como sinal auxiliar opcional.

## Consequences
- `src/pdf_extractor.py` caiu para ~16 KB atuando como orquestrador limpo, mantendo compatibilidade com os testes e o `cli.py`.
- A extração funciona 100% offline mesmo sem o modelo ONNX baixado (fallback determinístico automático).
- O uso de `find_tables()` reduz vazamentos horizontais em tabelas densas, complementado pela autocura de `src/layout_doctor.py`.
