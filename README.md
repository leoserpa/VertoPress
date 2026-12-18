<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/vertopress-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/vertopress-logo-light.svg" />
    <img alt="VertoPress — Vector PDF Translation Engine" src="assets/brand/vertopress-logo-light.svg" width="760" />
  </picture>
</p>

# VertoPress — Motor CLI Editorial para Tradução Vetorial de Livros Técnicos em PDF (EN → PT-BR)

> *(Anteriormente `Traduz_Livro` — o comando legado `.venv/bin/traduz-livro` continua funcionando como alias retrocompatível de `.venv/bin/vertopress`.)*

> **Idioma / Language:** **Português (PT-BR)** | **[English](README.en.md)**  
> **Licença:** [GNU AGPL-3.0](LICENSE)

Motor **100% via linha de comando (CLI)** para traduzir livros técnicos, científicos e acadêmicos em PDF do Inglês para o **Português do Brasil (PT-BR)** preservando o layout vetorial original: diagramas vetoriais, equações matemáticas, blocos de código, tabelas multi-coluna, sumário interativo (Bookmarks/TOC), índice remissivo A–Z, imagens rasterizadas internas e capas.

---

## Mapa da Documentação

| Seção | Português (PT-BR) | English (EN) | Objetivo |
| :--- | :--- | :--- | :--- |
| **1. Tutorial** *(Diátaxis)* | [Tutorial Passo a Passo](docs/pt-br/tutorial.md) | [Step-by-Step Tutorial](docs/en/tutorial.md) | Traduzir o primeiro capítulo ou livro em PDF do zero até a auditoria visual. |
| **2. Guias Práticos** *(Diátaxis)* | [Guias Práticos (How-To)](docs/pt-br/how-to-guides.md) | [How-To Guides](docs/en/how-to-guides.md) | Mesa multi-agente paralela, build incremental por páginas (`--pages`), edição bilíngue, índice A–Z e ajustes de diagramas. |
| **3. Referência Técnica** *(Diátaxis)* | [Referência da CLI e JSONs](docs/pt-br/reference.md) | [CLI & Schema Reference](docs/en/reference.md) | Especificação dos **25 subcomandos da CLI**, esquemas JSON, regras HTML do PyMuPDF e os **52 módulos em `src/`**. |
| **4. Arquitetura** *(Diátaxis)* | [Arquitetura e Explicação](docs/pt-br/explanation.md) | [Architecture & Explanation](docs/en/explanation.md) | Algoritmos de extração colinear, redaction vetorial, barreiras, Auto-Fit em 3 níveis e pipeline de diagramas. |
| **5. Decisões (ADRs)** | [Índice de ADRs (`ADR-001`–`ADR-014`)](docs/decisions/README.md) | [ADR Index (`ADR-001`–`ADR-014`)](docs/decisions/README.md) | Contexto, trade-offs e alternativas rejeitadas das principais decisões arquiteturais. |
| **6. Histórico** | [CHANGELOG.md](CHANGELOG.md) | [CHANGELOG.md](CHANGELOG.md) | Registro datado de recursos, mudanças e correções. |

---

## Início Rápido

```bash
# 1. Instalar dependências de sistema (Ubuntu/Debian: Tesseract OCR + dicionário ortográfico Hunspell PT-BR)
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-por hunspell-pt-br
# (Em macOS/Windows, copie pt_BR.dic e pt_BR.aff para assets/dictionaries/ para ativar a revisão ortográfica offline)

# 2. Criar ambiente virtual, instalar dependências Python e registrar o comando `traduz-livro`
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .

# 3. Baixar TODOS os modelos leves ONNX INT8 CPU (DocLayout-YOLO + os 5 modelos neurais da Release, zero PyTorch)
.venv/bin/vertopress download-models
# (Ou apenas o DocLayout-YOLO: `.venv/bin/vertopress download-models --core-only`)

# 4. Listar capítulos do PDF original
.venv/bin/traduz-livro chapters "meu_livro.pdf"

# 5. Extrair projeto completo (texto, tabelas, diagramas, TOC, glossário e imagens)
.venv/bin/traduz-livro extract "meu_livro.pdf" --book-id meu_livro

# 6. Rodar pré-flight estrutural, validar lotes traduzidos e acompanhar progresso
.venv/bin/traduz-livro doctor meu_livro --preflight --apply
.venv/bin/traduz-livro check-batch meu_livro batch_001.json
.venv/bin/traduz-livro status meu_livro

# 7. Compilar PDF final em PT-BR (ou recompilar páginas específicas incrementalmente)
.venv/bin/traduz-livro build meu_livro --output output/Meu_Livro_PT-BR.pdf
.venv/bin/traduz-livro build meu_livro --output output/Meu_Livro_PT-BR.pdf --pages 9,10,11,12,25,30

# 8. Validar amostra canário pré-escala e auditar qualidade editorial, diagramas, pixel-diff e provas (EN vs. PT-BR)
.venv/bin/traduz-livro canary meu_livro --strict
.venv/bin/traduz-livro check-images meu_livro
.venv/bin/traduz-livro audit meu_livro --strict
.venv/bin/traduz-livro visual-audit meu_livro --pdf output/Meu_Livro_PT-BR.pdf
.venv/bin/traduz-livro proof-sheet meu_livro --pdf output/Meu_Livro_PT-BR.pdf

# 9. Executar a suíte completa de testes automatizados de regressão
.venv/bin/python -m unittest discover -s tests -q
```

---

## Visão Geral da Arquitetura

```mermaid
flowchart LR
    A["PDF Original (EN)"] --> B["Extrator Modular & OCR 2x"]
    B --> C["Lotes JSON + TOC + Glossário"]
    C --> D["Mesa Multi-Agente + check-batch + doctor"]
    D --> E["Auto-Fit 3 Níveis + Escudo de Diagramas"]
    E --> F["audit + visual-audit + proof-sheet"]
    F --> G["PDF PT-BR + Edição Bilíngue"]
```

- **Tipografia vetorial com Auto-Fit em 3 níveis** ([src/pdf_typesetter.py](src/pdf_typesetter.py), [src/pt_hyphenator.py](src/pt_hyphenator.py), [ADR-001](docs/decisions/001-cli-only-vector-pdf-architecture.md), [ADR-008](docs/decisions/008-lightweight-editorial-libraries-and-bilinear-inpaint.md), [ADR-013](docs/decisions/013-inline-math-protection-and-simulator-perf.md)): redaction cirúrgica sem apagar arte vetorial (`fill=None`, `PDF_REDACT_LINE_ART_NONE`), fontes Unicode embarcadas em [assets/fonts/](assets/fonts/) (`32` arquivos, incluindo `DejaVuMathTeXGyre.ttf`), variantes `SemiCondensed` com hifenização silábica PT-BR oficial via `pyphen` (`&shy;`), detecção de paredes de caixas vetoriais e texto em arco circular ($360^\circ$) ou rotacionado.
- **Extrator modular com isolamento de tabelas e visão opcional** ([src/pdf_extractor.py](src/pdf_extractor.py), [src/layout_vision.py](src/layout_vision.py), [src/tm_store.py](src/tm_store.py), [ADR-002](docs/decisions/002-modular-extractor-and-doclayout-vision.md)): fachada sobre `extractor_text_norm.py`, `extractor_geometry.py` e `extractor_enrichment.py`, com `PyMuPDF.find_tables()`, detecção de matemática vetorial ([src/vector_math_detector.py](src/vector_math_detector.py)), Memória de Tradução Fuzzy via `rapidfuzz` (`tm_hint`) e `DocLayout-YOLO` (ONNX CPU) opcional.
- **Pipeline de diagramas rasterizados anti-colisão** ([src/image_pipeline.py](src/image_pipeline.py), [src/image_editor.py](src/image_editor.py), [src/image_auditor.py](src/image_auditor.py), [ADR-003](docs/decisions/003-raster-diagram-ocr-and-graphic-shield.md), [ADR-007](docs/decisions/007-rapidocr-neural-diagram-ocr-and-image-gates.md)): detector neural híbrido **RapidOCR** (ONNX CPU, incluindo eixos 90° e `check-images`) com resgate de espaços via Tesseract `--psm 7` e fallback multi-passe $2\times$ LANCZOS, ancoragem pelo contorno real da caixa (`container_box`), detecção automática de cores inline (`<span>`) e negrito físico, amostragem de fundo pela moda interior, inpainting bilinear Coons-patch em NumPy para degradês, proteção contra colapso de tabelas/matrizes/barras gráficas e injeção de `glossary_hints`.
- **Portões determinísticos e mesa multi-agente** ([src/verifier.py](src/verifier.py), [src/pt_spellchecker.py](src/pt_spellchecker.py), [src/layout_doctor.py](src/layout_doctor.py), [src/visual_diff_auditor.py](src/visual_diff_auditor.py), [ADR-004](docs/decisions/004-multi-agent-batch-gates-and-visual-qa.md), [ADR-008](docs/decisions/008-lightweight-editorial-libraries-and-bilinear-inpaint.md)): `check-batch` com simulador tipográfico, revisor ortográfico offline PT-BR (`spylls` + Hunspell `pt_BR`) e guarda de palavras duplicadas, `check-images`, `doctor`, `check-code-comments`, `sync-titles`, `harmonize-terms` (com clusters `rapidfuzz`), `visual-audit`, `audit` e `proof-sheet` lado a lado a 150 DPI com varredura de colisões de glifos.
- **Índice remissivo A–Z adaptativo (1 e 2 colunas)** ([src/index_sorter.py](src/index_sorter.py), [ADR-005](docs/decisions/005-adaptive-index-sorting-1col-and-2col.md)): detecta automaticamente páginas finais de índice de 1 coluna (ex.: O'Reilly `612×792pt`) ou 2 colunas (ex.: Manning), ordena entradas e subentradas em PT-BR e mantém links internos clicáveis (`LINK_GOTO`) e `/PageLabels`.

---

## Modelos ONNX INT8 (100% CPU, Zero PyTorch)

Os pesos treinados não ficam dentro do histórico do Git (estão no `.gitignore`), mas são distribuídos na **GitHub Release `v1.1.0-models`** e baixados automaticamente em um único comando:

```bash
.venv/bin/vertopress download-models
```

Com isso, qualquer instalação local passa a contar exatamente com os **mesmos 5 modelos neurais ONNX INT8** (rodando em CPU comum, sem GPU e sem PyTorch) + `DocLayout-YOLO`:

| Modelo | Tamanho (INT8) | Módulo | Função no Pipeline |
| :--- | :---: | :--- | :--- |
| **Bi-Encoder (`e5-small` destilado)** | `113 MB` | [src/semantic_qa.py](src/semantic_qa.py) | Varredura semântica rápida EN↔PT-BR no `check-batch` e busca de paráfrases na TM (`FuzzyTMIndex`). |
| **Cross-Encoder Juiz (`mmarco-mMiniLMv2`)** | `113 MB` | [src/semantic_qa.py](src/semantic_qa.py) | Segunda peneira cirúrgica para omissões, trocas de sentido e negações perdidas. |
| **Visual QA v2 (`MobileNetV3-Small`)** | `1,7 MB` | [src/visual_qa_onnx.py](src/visual_qa_onnx.py) | "Olho Mecânico" pós-build no `audit` para ranquear páginas com anomalias visuais. |
| **Classificador de Estilo (`TinyStyleCNN`)** | `170 KB` | [src/ocr_style_onnx.py](src/ocr_style_onnx.py) | Detecta **negrito** e *itálico* palavra a palavra em diagramas/gráficos rasterizados. |
| **Detector de Diagramas (`YOLO11n`)** | `2,9 MB` | [src/diagram_yolo_onnx.py](src/diagram_yolo_onnx.py) | Identifica `icon_or_symbol`, `arrow_or_connector`, `diagram_box` e `text_label` para proteger ícones contra fusão/apagamento. |

> Os notebooks reproduzíveis usados para treinar cada modelo no Google Colab Pro estão em `tools/colab/`. Caso algum modelo não esteja baixado, o motor usa *fallback* automático para heurísticas determinísticas (sem quebrar a execução, porém com menor precisão semântica/visual).

---

## Escopo Testado & Compatibilidade

> [!NOTE]
> - **Plataforma e modelos de IA testados**: até o momento, todo o fluxo multi-agente do `VertoPress` foi testado exclusivamente no **Google Antigravity** utilizando modelos **Gemini** (atualmente **Gemini 4 Hydrogen** e **Gemini 4 Neon**). O uso em outros orquestradores/IDEs ou com outros modelos pode exigir ajustes nas instruções de `AGENTS.md`.
> - **Domínio de livros testado**: até o momento, o motor foi testado e validado exclusivamente em **livros técnicos de tecnologia** (arquitetura de software, sistemas distribuídos, inteligência artificial/ML, engenharia de dados e programação). Outros gêneros (literatura, livros jurídicos/médicos ou PDFs puramente escaneados sem camada vetorial) ainda não foram validados.

---

## Estrutura do Repositório

```text
VertoPress/
├── cli.py                         # CLI unificada com 25 subcomandos (`vertopress` / `traduz-livro`)
├── pyproject.toml                 # Empacotamento PEP 621 e entrypoint CLI
├── requirements.txt               # Dependências Python (PyMuPDF>=1.25, onnxruntime, Pillow, OpenCV, RapidOCR, pyphen, rapidfuzz, spylls, pytesseract, numpy)
├── LICENSE                        # Licença GNU AGPL-3.0
├── CHANGELOG.md                   # Histórico datado de alterações
├── AGENTS.md                      # Regras obrigatórias para agentes e subagentes editoriais
├── README.md                      # Documentação principal em Português (PT-BR)
├── README.en.md                   # Documentação principal em Inglês (EN)
├── docs/
│   ├── decisions/                 # Architecture Decision Records (ADR-001 a ADR-014)
│   ├── pt-br/                     # Documentação Diátaxis em Português (tutorial, how-to, reference, explanation)
│   └── en/                        # Diátaxis documentation in English (tutorial, how-to, reference, explanation)
├── workflows/
│   └── editorial_workflow.py      # Orquestrador multi-agente (`run_workflow`)
├── assets/fonts/                  # 32 fontes livres Unicode PT-BR e Matemática embarcadas
├── profiles/                      # Perfis editoriais declarativos (Manning, O'Reilly, Apress, Packt, PragProg, No Starch, Wiley, Springer, Academic)
├── src/                           # 52 módulos Python do motor de extração, diagramação, ONNX CPU e auditoria
└── tests/                         # 370 testes automatizados de regressão e Golden Fixtures (unitários e E2E)
```

---

## Licença

Distribuído sob a licença **GNU Affero General Public License v3.0 (AGPL-3.0)** ([LICENSE](LICENSE)). Veja o histórico arquitetural em [ADR-006](docs/decisions/006-gpl-3-0-license.md).
