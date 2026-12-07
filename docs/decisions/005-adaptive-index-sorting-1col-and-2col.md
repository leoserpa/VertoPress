# ADR-005: Reordenador adaptativo de Índice Remissivo A–Z para layouts de 1 e 2 colunas

## Status
Accepted

## Date
2026-11-26

## Context
Ao traduzir um livro técnico do inglês para o português, o Índice Remissivo (*Index*) no final do volume perde a ordem alfabética (ex.: *"attention"* vira *"atenção"*, *"weights"* vira *"pesos"*). A implementação inicial de `src/index_sorter.py` assumia páginas de 2 colunas com altura útil limitada a `592.0pt` (padrão Manning), o que falhava em livros O'Reilly de página alta (`612×792pt`) com índice em 1 coluna: o apagamento terminava antes do rodapé e deixava entradas antigas em inglês no terço inferior da página.

## Decision
Atualizar `src/index_sorter.py` com detecção adaptativa de geometria de índice:
1. Detectar automaticamente a sequência contígua final de páginas de índice (`detect_index_pages`), evitando falsos positivos no Sumário inicial.
2. Auto-detectar `num_cols=1` vs. `num_cols=2` a partir da distribuição horizontal das entradas e da largura real da página (`page_rects`).
3. Remover o teto fixo `min(592.0, ...)` no apagamento (`[REDACT_ONLY]`), calculando `body_y1_max` pela altura real do conteúdo da página.
4. Reordenar entradas principais e subentradas hierarquicamente de A a Z seguindo collation PT-BR (ignorando acentos/pontuação inicial) e re-diagramar com `0` overflow.

## Alternatives Considered

### Manter o Índice Remissivo na ordem alfabética original em inglês
- Prós: nenhuma re-paginação do índice.
- Contras: inútil para o leitor brasileiro procurar termos em português por ordem alfabética.
- Rejeitada: foge do padrão editorial de livros publicados no Brasil.

### Exigir número de colunas via flag manual obrigatória na CLI
- Prós: lógica mais curta.
- Contras: propenso a erro operacional em cada editora nova e quebra a execução automática no `build`.
- Rejeitada: a detecção automática por geometria funciona tanto para Manning (2 colunas) quanto para O'Reilly (1 coluna alta), mantendo `--pages` opcional para override manual.

## Consequences
- Validado em livro O'Reilly completo de 598 páginas (*Hands-On Large Language Models*, 447 entradas principais + 323 subentradas em índice de 1 coluna, `0` overflow) e em livros de 2 colunas.
- Coberto pelo teste de regressão `test_94_single_column_tall_page_index_sorter` em `tests/test_regression_suite.py`.
