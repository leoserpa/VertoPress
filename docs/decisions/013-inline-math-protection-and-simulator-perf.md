# ADR-013: Proteção cirúrgica de matemática inline, fallback `DejaVuMathTeXGyre` e simulador multi-core com `Story.fit_scale`

## Status
Accepted

## Date
2026-12-03

## Context
Ao traduzir livros técnicos de Machine Learning, Estatística e Bancos Vetoriais (Manning, O'Reilly), três classes de defeitos e gargalos apareceram de forma recorrente:
1. **Perda e corrupção de símbolos matemáticos inline**: operadores grandes (`∑`, `∏`, `∫`, `√`), frações empilhadas com barra horizontal e fontes com CMaps `/ToUnicode` que truncam pares substitutos UTF-16BE (ex.: `<1459>< d835>` em `Symbola`) geravam `U+FFFD` ou eram apagados por redactions retangulares vizinhas. Além disso, `Gelasio` não contém glifos gregos/matemáticos (`ϵ`, `∈`, `≤`, `≥`, `∞`).
2. **Falsos positivos de bordas de tabela**: bordas horizontais de grade de tabela podiam ser confundidas com barras de fração, e células de linhas adjacentes podiam ser fundidas quando não se verificavam filetes horizontais.
3. **Custo de CPU no `audit`**: `simulate_project_typesetting` consumia `60.99s` (72,8% de `83.79s`) em um livro de 306 páginas porque `page.insert_htmlbox` criava PDFs/XObjects temporários descartados logo depois, e varreduras pós-build alocavam >1,5M de objetos `pymupdf.Rect` em loops internos.

## Decision
1. **Novo módulo `src/math_protector.py`**:
   - Subtrai retângulos de clusters matemáticos inline antes de `page.add_redact_annot`, ignorando bordas horizontais que tocam linhas verticais de grade ou se conectam ponta a ponta a bordas colineares de tabela.
   - Recupera spans `U+FFFD` gerados por surrogates UTF-16 truncados via tabela `post` da fonte TrueType embutida, exigindo `/Encoding /Identity-H`, ausência de `/CIDToGIDMap` não-identitário e resolução unânime de todos os CIDs truncados sem colisão entre subsets.
2. **Fallback matemático embarcado**: incluir `assets/fonts/DejaVuMathTeXGyre.ttf` (`32` fontes em `assets/fonts/`) e adicionar `LiberationSerif, DejaVuMath` ao CSS de `get_htmlbox_css`.
3. **Simulador sem gravação de PDF + multi-core `spawn`**: adicionar `measure_htmlbox_fit` (`pymupdf.Story.fit_scale` direto via `measure_only=True`) em `src/pdf_typesetter.py`, paralelizando páginas com `ProcessPoolExecutor(mp_context=spawn)` quando há `>= 16` páginas, e trocar `pymupdf.Rect` por tuplas `float` nos loops internos de `src/verifier_pdf_scans.py`.

## Alternatives Considered

### Renderizar fórmulas inline como imagens rasterizadas
- **Prós:** preserva visualmente qualquer fonte matemática.
- **Contras:** quebra a natureza 100% vetorial do PDF e impede tradução de prosa mista ao redor da fórmula.
- **Rejeitada:** subtração vetorial de retângulos + fallback `DejaVuMath` preserva nitidez vetorial e texto pesquisável.

### Paralelizar varreduras do `verifier` com `ThreadPoolExecutor` ou `fork()`
- **Prós:** menor custo de inicialização que `spawn`.
- **Contras:** `ThreadPoolExecutor` piorou o tempo (`9.46s` → `11.33s`) por contenção no GIL do PyMuPDF; `fork()` após `cv2` causa deadlock de OpenMP em Linux.
- **Rejeitada:** `ProcessPoolExecutor` com `spawn` (no simulador) e tuplas `float` (nas varreduras) entregam ganho real sem risco de deadlock.

## Consequences
- `simulate_project_typesetting` caiu de `60.99s` para `17.30s` (`3,5x` mais rápido) e o `audit` completo de `83.79s` para `~34–36s` (`2,3x` mais rápido) mantendo métricas 100% idênticas.
- O repositório passa a contar com `41` módulos em `src/`, `32` fontes em `assets/fonts/` e `166` testes automatizados de regressão.
