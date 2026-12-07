# ADR-003: Pipeline de diagramas rasterizados com OCR 2× LANCZOS, máscara morfológica e escudo de barras gráficas

## Status
Accepted

## Date
2026-11-26

## Context
Muitos livros técnicos (ex.: *Hands-On Large Language Models*, 288 imagens rasterizadas) embutem diagramas em PNG/JPEG de baixa ou média resolução (600 px de largura). Durante a tradução real de livros completos, o pipeline rasterizado enfrentou falhas recorrentes:
- Tesseract em 600 px perdia palavras curtas (`a`, `in`, `to`), rótulos condensados e tokens com `@`/`#` (`Precision @ 2`, `Precision @ k`).
- Caixas fechadas colapsavam tabelas de 4 linhas em uma única região (escrevendo texto por cima das divisórias pretas) e fundiam títulos acima com legendas abaixo de matrizes 3×3 coloridas (apagando as matrizes).
- Letras minúsculas coloridas encostadas (`ocu`, `me`, `cu`, `nt`) eram confundidas com tracejados (`small_dots`) ou quadradinhos de legenda, deixando fantasmas em inglês sobre o texto traduzido.
- Barras gráficas coloridas ao lado de dígitos (`Results 2 [barra azul]`) eram engolidas pelo bbox do OCR e apagadas de branco.
- Agrupamento horizontal global por faixa Y fazia palavras de um lado do diagrama sequestrarem palavras de frases do outro lado (dividindo `Search` + `query`, `Code` + `generation`).
- Parágrafos traduzidos com `\n` explícito não quebravam linhas longas à largura da caixa, e tags `<span>` aninhadas podiam ser renderizadas literalmente.

## Decision
Implementar um pipeline determinístico de detecção, apagamento e composição em `src/image_pipeline.py` e `src/image_editor.py`:

1. **OCR multi-passe com upscaling 2× LANCZOS**: amplia diagramas `< 1100 px` em 2× antes do Tesseract (passes `clean_psm11`, `orig_psm3`, `inv_psm11`), com substituição inteligente de fragmentos pequenos por palavras completas no dedupe entre passes.
2. **Máscara estrutural morfológica precisa (`compute_structural_border_mask`)**:
   - Aplica `MORPH_CLOSE (7×7)` + `erode (5×5)` para proteger bordas de caixas e setas liberando o miolo sólido colorido.
   - Protege quadrados de legenda apenas com preenchimento sólido e núcleo uniforme (`fill_ratio >= 0.80`, `core_fill >= 0.82`) e selos escuros `①`/`②`.
   - Restringe candidatos a linhas tracejadas estritamente a traços finos (`ch <= 4` horizontal ou `cw <= 4` vertical), nunca capturando letras minúsculas.
3. **Encadeamento horizontal local e preservação de tabelas/matrizes**:
   - Encadeia palavras esquerda→direita apenas com vizinhos imediatos na mesma linha de base.
   - `_has_internal_divider_line` + redução de `bh >= 18` em `merge_ocr_regions_inside_closed_boxes` bloqueiam colapso de linhas de tabela.
   - Guarda de vão gráfico (`>= max(avg_h * 1.8, 28px)`) impede fundir texto acima e abaixo de matrizes/ícones internos.
4. **Corte e escudo de barras gráficas sólidas**:
   - `_trim_graphic_bar_from_word_bbox` e `_surgical_erase_region` protegem apenas barras retangulares sólidas saturadas (`fill >= 0.80`, `core_fill >= 0.85`, `med_sat >= 38`, variância espacial por canal `core_std < 32`), preservando barras de gráfico sem proteger letras encostadas.
5. **Composição anti-colisão e auditoria pós-renderização**:
   - `_compute_barrier_safe_bounds` usa varredura de pixels pós-apagamento, divisão por ponto médio entre rótulos vizinhos e ancoragem inteligente (`left`/`right`/`center`).
   - `_wrap_text_to_pixel_width` quebra cada parágrafo longo mesmo com `\n` explícito; `_normalize_word_color_spans` achata eventuais `<span>` aninhados.
   - `render_translated_images` deduplica regiões sobrepostas (`>= 45%`) e reporta alertas de `region_overlap`, `obstacle_collision`, `table_divider_collapse` e `bar_erasure`.

## Alternatives Considered

### Regenerar diagramas inteiros com modelos generativos de imagem (diffusion / VLM edit)
- Prós: lida com fundos artísticos arbitrários.
- Contras: introduz alucinações tipográficas, distorce setas/números técnicos, tem custo elevado por imagem (288 figuras por livro) e não é determinístico.
- Rejeitada: diagramas técnicos exigem fidelidade exata a números, fórmulas e topologia de setas.

### Deixar diagramas rasterizados sem tradução
- Prós: zero esforço de OCR/inpainting.
- Contras: compromete a leitura em livros fortemente visuais onde conceitos centrais estão nas figuras.
- Rejeitada: apenas exemplos literais de tokenização em inglês e logs de terminal permanecem no original (padrão editorial técnico).

## Consequences
- Os bugs críticos acima passaram a ser cobertos por testes determinísticos de regressão (`test_92`, `test_93`, `test_95`, `test_96` em `tests/test_regression_suite.py`).
- **Armadilha conhecida de paralelismo em Linux**: executar `ProcessPoolExecutor` com `fork()` após importar `cv2`/OpenMP causa deadlock silencioso. Para OCR paralelo em lote, deve-se usar `OMP_THREAD_LIMIT=1` com `ThreadPoolExecutor` (o Tesseract roda em subprocesso externo e libera o GIL).
- **Armadilha conhecida de carryover**: nunca reutilizar traduções de 1 palavra de forma global entre diagramas diferentes durante re-extração (causa desvios semânticos como `Search → Sistema`); reutilizar apenas correspondência exata dentro do mesmo `xref` e vizinhança de `bbox`.
