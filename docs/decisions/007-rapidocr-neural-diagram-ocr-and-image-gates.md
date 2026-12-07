# ADR-007: Detector neural RapidOCR (ONNX CPU), amostragem de fundo interior e portão editorial `check-images`

## Status
Accepted (estende [ADR-003](003-raster-diagram-ocr-and-graphic-shield.md))

## Date
2026-11-26

## Context
Após o endurecimento do pipeline Tesseract 2× LANCZOS descrito no [ADR-003](003-raster-diagram-ocr-and-graphic-shield.md), a auditoria visual de 288 diagramas de *Hands-On Large Language Models* mostrou limitações estruturais que o Tesseract não consegue eliminar sozinho:
1. **Baixa revocação em diagramas densos e caixas coloridas**: caixas laranja de Chain-of-Thought, tabelas em tons pastel azul/lilás e células cinza-claro com rótulos curtos (`Precision @`) tinham regiões ignoradas pelo Tesseract em diagramas de 600–900 px.
2. **Contaminação de cor de fundo por bordas pretas**: quando o bbox do OCR encostava na borda de 2 px de uma célula cinza (`#e6e6e6`), a amostragem por mediana de contorno capturava pixels da borda escura (`#6a747c`) em vez da cor do miolo, pintando retângulos escuros durante o apagamento.
3. **Ausência de portão determinístico dedicado a diagramas**: erros de revisão em `images_manifest.json` (inglês misturado em frases PT-BR como `"Janela de sentences"`, palavras duplicadas consecutivas como `"Revocação Revocação"`, divergência numérica, `<span>` aninhados, `skip_region=True` sobre rótulos traduzíveis e inglês residual pós-renderização) dependiam de revisão manual.
4. **Desalinhamento terminológico entre corpo do texto e diagramas**: os agentes tradutores de imagens não recebiam os termos canônicos de `work/<book_id>/glossary.json` no manifesto de figuras.

## Decision
Estender o pipeline de diagramas e os portões de qualidade em cinco frentes determinísticas e 100% offline:

1. **RapidOCR (`rapidocr-onnxruntime`, ONNX CPU) como detector primário de diagramas, eixos 90° e auditoria pós-render** (`src/image_pipeline.py`, `src/image_auditor.py`):
   - `get_rapidocr_engine()` inicializa em singleton preguiçoso o modelo neural leve DBNet + SVTR em CPU (sem GPU).
   - `_detect_lines_rapidocr` executa detecção de linhas em diagramas internos (`not is_cover`) e aplica **resgate híbrido de espaços** com Tesseract `--psm 7` (recorte 2× LANCZOS) apenas quando o SVTR cola palavras inglesas condensadas (ex.: `Totalnumberofrelevantdocuments` → `Total number of relevant documents`), normalizando artefatos de borda (`|`/`I`).
   - O passe 4 (eixos Y verticais rotacionados 90°) e a varredura pós-renderização do `check-images` (`--ocr-engine {auto,rapidocr,tesseract}`) também usam RapidOCR como padrão, com fallback automático para Tesseract multi-passe em capas ou se o pacote não estiver instalado.
2. **Ancoragem por contorno real da caixa (`container_box`), cores inline automáticas e negrito físico** (`src/image_pipeline.py`, `src/image_editor.py`):
   - `attach_container_boxes_to_regions` identifica retângulos-folha fechados em `structural_mask` com ocupante único, apara ícones internos (como lupa à esquerda de `Query`) e grava `container_box: [ux1, uy1, ux2, uy2]`, permitindo que `_compute_barrier_safe_bounds` e `_fit_and_draw_region_text` centralizem o texto PT-BR no miolo real da caixa (horizontal e verticalmente).
   - `_detect_inline_word_colors` detecta palavras ou trechos com cor de destaque diferente na mesma linha (ex.: `1- <span style="color:#026ebb">Document #40</span>`) e `_detect_bold_stroke` mede espessura real de haste via `cv2.distanceTransform` (3×) compensado para descendentes.
   - `_sample_region_colors` quantiza o interior do bbox excluindo `structural_mask` (moda interior `>= 48%`, `std < 14.0`), e `_surgical_erase_region` usa `pad_e = 3` seguro junto a bordas protegidas.
3. **Novo subcomando `check-images` e módulo `src/image_auditor.py`** (`cli.py`, `src/verifier.py`):
   - `audit_project_images` valida 6 classes de falha: `mixed_english` (ignorando placeholders `[UPPER]`), `duplicate_words` (mesma linha), `number_mismatches`, `span_markup`, `suspicious_skips` e `rendered_english` (RapidOCR em CPU ou Tesseract paralelo com `OMP_THREAD_LIMIT=1`).
   - Integrado em `audit` (`image_quality_qa` no `audit_report.json`) sem quebrar o tempo de execução (`scan_rendered=False` no `audit`; varredura OCR completa via `traduz-livro check-images <book_id>`).
4. **Injeção automática de glossário nos diagramas e guarda de duplicação em `check-batch`** (`src/image_pipeline.py`, `src/verifier.py`):
   - `inject_glossary_into_images_manifest` cruza `work/<book_id>/glossary.json` (`enforced_translations`, `mandatory_pt_br_terms` e dicionários planos) com o texto OCR de cada imagem e grava `glossary_hints` em `images_manifest.json` durante `extract` ou sob demanda (`check-images --inject-glossary`).
   - `verify_single_batch` adiciona `duplicate_word_warnings` para detectar palavras repetidas na mesma linha (`"precisão média média"`).
5. **Suíte de benchmark sintético e regressão** (`tests/test_regression_suite.py`, `test_97`–`test_103`).

## Alternatives Considered

### EasyOCR / PaddleOCR completo com PyTorch
- Prós: boa revocação em cenas naturais.
- Contras: instala centenas de megabytes de dependências (PyTorch/PaddlePaddle), inicialização lenta em CPU e conflitos de bibliotecas C++/CUDA.
- Rejeitada: `rapidocr-onnxruntime` entrega os mesmos pesos PP-OCRv4 em ~15 MB sobre ONNX Runtime CPU, já usado pelo `DocLayout-YOLO` no projeto.

### Usar APIs externas de visão/OCR em nuvem (Google Vision, OpenAI Vision)
- Prós: boa leitura de texto condensado.
- Contras: viola o requisito de execução 100% local/offline, adiciona custo variável por página e latência de rede.
- Rejeitada.

## Consequences
- A revocação de texto em diagramas técnicos com caixas coloridas, células divididas e tabelas aumentou para ~100% mantendo execução local em CPU (~1–2,5 s/figura) e preservando compatibilidade retroativa caso `rapidocr-onnxruntime` não esteja instalado.
- O número de subcomandos da CLI sobe para **19**, o de módulos em `src/` para **27** (`src/image_auditor.py`) e a suíte automatizada para **103 testes**.
- `rapidocr-onnxruntime>=1.4.0` entra em `requirements.txt` e `pyproject.toml`.
