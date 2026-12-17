# 🧠 Explicação e Arquitetura — Como Funciona o Motor `Traduz_Livro`

> **Idioma / Language:** **🇧🇷 Português (PT-BR)** | **[🇺🇸 English](../en/explanation.md)**  
> **Quadrante Diátaxis:** *Explanation (Orientado à Compreensão)* — Uma discussão aprofundada sobre as decisões arquiteturais, os algoritmos geométricos e os portões de qualidade que permitem traduzir livros técnicos em PDF sem perder a qualidade vetorial de gráfica.

---

## 1. Por que Traduzir PDFs Técnicos é Difícil?

Um arquivo PDF **não é** um documento estruturado como HTML, Markdown ou DOCX. Um PDF é uma sequência de instruções de desenho em coordenadas absolutas $(x, y)$:
- Parágrafos não existem nativamente: cada linha (ou até cada palavra/sílaba com kerning) é emitida separadamente.
- O texto em **Português do Brasil é 15% a 25% mais longo** que o equivalente em Inglês técnico (*"Fine-tuning"* $\rightarrow$ *"Ajuste fino"*, *"Byte pair encoding"* $\rightarrow$ *"Codificação por pares de bytes"*).
- Diagramas técnicos misturam **formas vetoriais** (caixas arredondadas, setas, linhas de chamada, chaves) com **rótulos de texto vetorial** posicionados a poucos pontos das bordas da caixa.
- Ferramentas comuns de tradução de PDF cometem dois erros fatais:
  1. **Achatam a página em imagem** (destruindo a nitidez vetorial e a seleção de texto), ou
  2. **Apagam retângulos brancos opacos** por cima da página (apagando bordas de caixas de diagramas, fundos cinzas/coloridos de tabelas zebradas e números de seção vizinhos) e inserem texto que transborda ou encolhe de forma ilegível.

O **`Traduz_Livro`** foi projetado para resolver esses problemas na raiz por meio de uma arquitetura **100% vetorial, cirúrgica e determinística**.

---

## 2. Visão Geral do Pipeline Vetorial

```mermaid
flowchart TD
    A["PDF Original em Inglês"] --> B["1. Extrator Geométrico (src/pdf_extractor.py)"]
    A --> C["2. Pipeline OCR de Imagens (src/image_pipeline.py)"]
    B --> D["Lotes JSON + TOC + Glossário + TM Global"]
    C --> E["images_manifest.json"]
    D --> F["3. Mesa Editorial Multi-Agente + check-batch"]
    E --> G["4. Inpainting & Supersampling 2x (src/image_editor.py)"]
    F --> H["5. Higienização: sync-titles + harmonize-terms + sort-index"]
    G --> I["6. Construtor Vetorial & Auto-Fit 3 Níveis (src/pdf_builder.py + src/pdf_typesetter.py)"]
    H --> I
    I --> J["7. Portão Zero-Defect: audit + proof-sheet (0 colisões de glifos)"]
    J --> K["PDF Final PT-BR + Edição Bilíngue Lado a Lado"]
```

---

## 3. Os Cinco Pilares Arquiteturais

### 3.1. Extração Colinear, Costura de Sumário e Ordem de Leitura em 2 Colunas

Em [src/pdf_extractor.py](../../src/pdf_extractor.py), a extração passa por quatro estágios geométricos antes de gerar os blocos JSON:
1. **Normalização de Ligaturas e Glifos PUA**: Converte ligaturas tipográficas (`ﬁ`, `ﬂ`, `ﬀ`) e códigos da *Private Use Area* de fontes Symbol/Wingdings (`\uf0a1` $\rightarrow$ `■`, `\uf061` $\rightarrow$ `α`, `\uf077` $\rightarrow$ `ω`) para Unicode padrão.
2. **Separação de Capitulares/Números Decorativos e Fusão Colinear (`_merge_collinear_lines`)**:
   - Separa automaticamente letras capitulares (*Drop-Caps*) e números grandes de capítulos no Sumário (`27pt` ao lado de títulos de `13pt`), impedindo que a altura vertical do número grande invada e apague a linha `1.1`, `2.1`, `3.1` imediatamente abaixo.
   - Une números de página inline no Sumário (`gap <= 16pt`, separados por `\u2003`) e subseções nível 3 separadas por marcadores dourados `■` (`\u2002`), garantindo que títulos de 1 ou 2 linhas fluam junto com seus números de página.
3. **Teorema da Quebra de Linha e Continuação de Células (`_segment_block_into_logical_paragraphs`)**:
   - Reconstrói parágrafos multi-linha distinguindo quebras naturais de linha de entradas estruturadas de Sumário/Índice Remissivo.
   - Suporta variações de topo de linha (`v_gap >= -4.8pt`) causadas por sobrescritos matemáticos inline (`x^(2)`, `q^(2)`), evitando que anotações de diagramas com fórmulas sejam partidas ao meio.
4. **Detector Universal de 2 Colunas (`sort_page_blocks_column_aware`)**:
   - Quando detecta layout multi-coluna (comum em artigos acadêmicos, livros Springer/MIT Press e Índices Remissivos), ordena os blocos estritamente por coluna (Coluna 1 topo $\rightarrow$ base, depois Coluna 2 topo $\rightarrow$ base) e costura frases divididas entre colunas (`intra_page_column_stitch`) e entre páginas (`cross_page_stitch`).
5. **Extração Cirúrgica de Prompts de Agentes e Saídas Markdown em Caixas de Código**:
   - Em [src/classifier.py](../../src/classifier.py) e [src/pdf_extractor.py](../../src/pdf_extractor.py), saídas Markdown de agentes (`### Título`, `**negrito**`) e instruções multi-linha de prompts em linguagem natural pintadas com cor cromática uniforme de string literal (ex.: `#50a14f` dentro de `"""..."""`) são separadas de atribuições e código executável (`_split_code_box_prompt_groups`, `_is_colored_prompt_prose_block`), com chamadas de ferramentas e identificadores inline protegidos automaticamente em tags `<c id="cN">` (`_protect_prompt_inline_code_tokens`), mantendo JSON (`{...}`), SQL e código real 100% travados como `CODE_BLOCK`.

---

### 3.2. Redaction Cirúrgica sem Apagar Gráficos Vetoriais nem Fundos Coloridos

Em [src/pdf_builder.py](../../src/pdf_builder.py), a remoção do texto original em inglês **nunca** desenha caixas brancas cegas sobre a página:
- As anotações de redaction usam `fill=None` combinadas com:
  - `images=pymupdf.PDF_REDACT_IMAGE_NONE` (preserva 100% das imagens rasterizadas por baixo do texto);
  - `graphics=pymupdf.PDF_REDACT_LINE_ART_NONE` (preserva 100% das caixas vetoriais, setas, bordas de tabelas e fundos coloridos).
- Além disso, o retângulo de redaction sofre um recuo vertical de segurança (`v_inset = 1.2pt`), garantindo que a remoção de uma linha jamais corte ascendentes ou descendentes de uma linha não traduzida (`SKIP`, código ou matemática) colada acima ou abaixo.

---

### 3.3. Expansão Consciente de Barreiras Vetoriais (`compute_smart_target_rect`)

Para que a tradução em PT-BR (15%–25% mais longa) caiba na mesma fonte de `100%` sem diminuir a letra desnecessariamente:
1. **`extract_page_vector_obstacles(page)`** ([src/pdf_typesetter.py](../../src/pdf_typesetter.py#L166-L239)) analisa `page.get_drawings()` e extrai as paredes verticais reais das caixas de diagramas e linhas divisórias de tabelas, **filtrando**:
   - Linhas de chamada diagonais abertas (`fill=None` sem primitivas retangulares `'re'`), que antes criavam paredes verticais falsas nos cantos de seu bounding box;
   - Patches internos sem borda (`stroke=None`) da mesma cor da caixa externa.
2. **`compute_smart_target_rect`** mede a distância livre real até as paredes esquerda (`free_left_vec`) e direita (`free_right_vec`) da caixa vetorial e até os blocos de texto vizinhos (`all_page_bboxes` filtrada sem sub-blocos internos):
   - Rótulos de 1 a 3 linhas posicionados com margens simétricas dentro de uma caixa vetorial são automaticamente centralizados e expandem simetricamente até `1.5pt` antes das paredes da caixa;
   - Cabeçalhos correntes (*running headers*) centralizados e títulos display alinhados à direita (`30pt`) expandem para o espaço em branco livre da página, mantendo **100% do tamanho da fonte original**.

---

### 3.4. Motor Tipográfico Auto-Fit em 3 Níveis + Hifenização Silábica PT-BR

Após calcular o `target_rect` ideal, `typeset_block_on_page` ([src/pdf_typesetter.py](../../src/pdf_typesetter.py#L554-L915)) aplica hifenização silábica fonológica PT-BR (`&shy;` via [src/pt_hyphenator.py](../../src/pt_hyphenator.py)) e tenta três níveis progressivos:
- **Nível 1 (Tier 1 — Fonte Principal em 95%–100%)**: Usa as famílias principais embarcadas (`Gelasio` para serif, `Inter` para sans-serif, `JetBrainsMono` para código) com `scale_low=0.95`. Em livros técnicos completos como *Build a Large Language Model (From Scratch)*, **93,0% de todos os blocos do livro** são diagramados diretamente no Nível 1.
- **Nível 2 (Tier 2 — Variante SemiCondensed em 90%–100%)**: Se o texto expandiu além da largura da fonte normal, alterna para `NotoSerif-SemiCondensed` ou `NotoSans-SemiCondensed`, ganhando ~14% de capacidade horizontal sem reduzir a altura da letra.
- **Nível 3 (Tier 3 — Escala Contínua Garantida)**: Caso a caixa seja extremamente restrita, reduz suavemente a escala (`scale_low=0.0`) garantindo **zero truncamento de texto**.

---

### 3.5. Portão de Qualidade *Zero-Defect Publisher Gate*

Nenhuma página depende de "confiança cega" no código de saída do compilador. O módulo [src/verifier.py](../../src/verifier.py) e o gerador de provas [src/proof_sheet.py](../../src/proof_sheet.py) inspecionam o **PDF final já compilado**:
1. **Scanner Geométrico de Glifos (`audit_compiled_pdf_page_geometry`)**: Extrai as coordenadas reais dos glifos renderizados no PDF final e verifica se há interseção entre linhas (`glyph_overlaps == 0`) ou invasão de margens (`margin_bleeds == 0`).
2. **Scanner de Blocos Fantasmas (`scan_compiled_pdf_for_missing_rendered_blocks`)**: Confirma que todo bloco traduzido possui glifos efetivamente desenhados dentro de sua região no PDF final.
3. **Inspeção Visual Lado a Lado (`page_*_comparison.png`)**: Renderiza o PDF original em inglês e o PDF traduzido em PT-BR lado a lado a 150 DPI para verificação visual humana e por agentes multimodais.

---

### 3.6. Pipeline de Diagramas Rasterizados e Escudo Anti-Apagamento

Em [src/image_pipeline.py](../../src/image_pipeline.py), [src/image_editor.py](../../src/image_editor.py) e [src/image_auditor.py](../../src/image_auditor.py) (ver [ADR-003](../decisions/003-raster-diagram-ocr-and-graphic-shield.md) e [ADR-007](../decisions/007-rapidocr-neural-diagram-ocr-and-image-gates.md)):
- **Detector neural híbrido RapidOCR (ONNX CPU) e fallback $2\times$ LANCZOS**: diagramas internos, eixos verticais 90° e a varredura pós-renderização do `check-images` usam DBNet + SVTR (`rapidocr-onnxruntime`) com resgate de espaços via Tesseract `--psm 7` em linhas inglesas coladas, mantendo fallback automático para o pipeline Tesseract multi-passe $2\times$ LANCZOS em capas ou ambientes sem o pacote.
- **Ancoragem por contorno (`container_box`), cores inline e proteção de tabelas/matrizes/barras**: `attach_container_boxes_to_regions` ancora regiões de ocupante único no miolo livre da célula fechada descontando ícones internos (como lupas); `_detect_inline_word_colors` preserva trechos bicolores via `<span style="color:#HEX">` e `_detect_bold_stroke` mede espessura real de haste (`distanceTransform` 3×); `_sample_region_colors` extrai a moda interior da célula excluindo bordas (`structural_mask`); `_has_internal_divider_line`, `bh >= 18` e a guarda de vão gráfico (`>= 28px`) preservam linhas de tabela e matrizes 3×3; `_trim_graphic_bar_from_word_bbox` e `_surgical_erase_region` (`pad_e=3` seguro) protegem barras sólidas saturadas (`fill >= 0.80`, `core_fill >= 0.85`, `med_sat >= 38`, `core_std < 32`).
- **Glossário nos diagramas e auditoria `check-images`**: `inject_glossary_into_images_manifest` grava `glossary_hints` em `images_manifest.json`, `render_translated_images` reporta `region_overlap`, `obstacle_collision`, `table_divider_collapse` e `bar_erasure`, e `check-images` audita inglês misturado, palavras duplicadas, números divergentes, `<span>`, `skip_region` suspeitos e inglês residual pós-renderização.

---

## 4. Decisões Arquiteturais (ADRs)

O contexto detalhado, as alternativas descartadas e as consequências de cada escolha estrutural estão registrados em [docs/decisions/](../decisions/README.md):
- [ADR-001: Arquitetura 100% CLI, redaction vetorial e Auto-Fit em 3 níveis](../decisions/001-cli-only-vector-pdf-architecture.md)
- [ADR-002: Extrator modular com `PyMuPDF.find_tables()` e `DocLayout-YOLO` ONNX CPU](../decisions/002-modular-extractor-and-doclayout-vision.md)
- [ADR-003: Pipeline de diagramas rasterizados com OCR 2× e escudo de barras gráficas](../decisions/003-raster-diagram-ocr-and-graphic-shield.md)
- [ADR-004: Mesa editorial multi-agente com portões determinísticos e inspeção visual](../decisions/004-multi-agent-batch-gates-and-visual-qa.md)
- [ADR-005: Reordenador adaptativo de Índice Remissivo A–Z (1 e 2 colunas)](../decisions/005-adaptive-index-sorting-1col-and-2col.md)
- [ADR-006: Adoção da licença GNU GPL-3.0](../decisions/006-gpl-3-0-license.md)
- [ADR-007: Detector neural RapidOCR (ONNX CPU), amostragem de fundo interior e portão editorial `check-images`](../decisions/007-rapidocr-neural-diagram-ocr-and-image-gates.md)
- [ADR-008: Pacote editorial leve em CPU (`pyphen`, `spylls`, `rapidfuzz`) e inpainting bilinear em NumPy](../decisions/008-lightweight-editorial-libraries-and-bilinear-inpaint.md)
- [ADR-009: Ignorar `/ActualText` corrompido na extração PDF e travas anti-sobreposição/anti-colapso em screenshots de UI](../decisions/009-ignore-actualtext-and-ui-screenshot-guards.md)
- [ADR-010: Portão bloqueante pós-build no `audit`, detecção de tabelas *booktabs*, integridade visual de UI e fluxo `canary`](../decisions/010-blocking-release-gates-booktabs-and-canary-workflow.md)
- [ADR-011: Modularização do pipeline de imagens, polaridade de banners escuros, renderização paralela e subcomando `refresh`](../decisions/011-modular-image-pipeline-parallel-render-and-refresh-cli.md)
- [ADR-012: Modularização completa dos 6 módulos acima de 1.000 linhas com fachadas retrocompatíveis](../decisions/012-full-modularization-under-800-lines.md)
- [ADR-013: Proteção cirúrgica de matemática inline, fallback `DejaVuMathTeXGyre` e simulador multi-core com `Story.fit_scale`](../decisions/013-inline-math-protection-and-simulator-perf.md)
- [ADR-014: Laboratório de Qualidade com benchmark, revisão cruzada entre modelos e registro de correções](../decisions/014-quality-lab-benchmark-and-cross-model-review.md)
