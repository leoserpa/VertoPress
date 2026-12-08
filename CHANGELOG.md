# Changelog

Todas as mudanças relevantes do **VertoPress** são registradas neste arquivo.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/).

## [Unreleased]

### Added
- **Extração estatística de termos compostos via `YAKE!` no glossário automático** (`src/extractor_enrichment.py`, `pyproject.toml`, `requirements.txt`, `tests/test_ocr_review_fixes.py`):
  - Adicionado `_extract_yake_keyphrases` (Python puro em CPU, zero PyTorch e fallback gracioso) para descobrir automaticamente expressões técnicas de 2–3 palavras no `glossary.json` durante o `extract` (**226 testes passando**).

### Fixed
- **Fidelidade tipográfica na raiz do motor** (`src/font_manager.py`, `src/pdf_extractor.py`, `src/extractor_geometry.py`, `src/extractor_text_norm.py`, `src/typesetter_special.py`, `src/typesetter_geometry.py`, `src/pdf_typesetter.py`, `src/image_ocr_rapid.py`, `tests/test_ocr_review_fixes.py`):
  - Fontes sans-serif modernas (`Gilroy`, `Guardian`, etc.), preservação de `align`/`bold` em display condensado, promoção seletiva de `-Medium` contrastante e `base_bold`/`base_italic` fiel em linhas mistas (`<b>Rótulo:</b> Nome`).
  - Separação automática de assinaturas itálicas após citações, guarda anti-truncamento contra overflow silencioso do MuPDF `insert_htmlbox`, folga de `6pt` em colunas de tabela, remoção de sublinhado artificial em links vermelhos O'Reilly e bloqueio de negrito falso em preposições de 1–2 letras em gráficos (**232 testes passando**).
- **Refinamentos de auditoria validados em produção** (`src/image_auditor.py`, `src/verifier_pdf_scans.py`, `tests/test_ocr_review_fixes.py`):
  - `_extract_normalized_integers` passa a extrair dígitos de horários brasileiros (`10h06`, `6h30`) em diagramas.
  - `scan_compiled_pdf_for_layout_collisions` evita falso positivo de badge em cabeçalhos de tabela brancos de 2–3 letras (`"How"`). (**228 testes passando**)
- **Robustez, concorrência e paridade de dependências (Open Code Review)** (`src/image_inpaint.py`, `src/image_inpaint_lama.py`, `src/layout_doctor.py`, `src/pdf_builder.py`, `src/image_pipeline.py`, `src/verifier.py`, `src/term_fixer.py`, `src/tm_store.py`, `src/glossary_enforcer.py`, `pyproject.toml`, `requirements.txt`, `tests/test_ocr_review_fixes.py`):
  - Acionamento automático do LaMa ONNX no caminho padrão de `complex_art` com cache de sessão thread-safe (`threading.Lock`).
  - Proteção de tokens `<c>`/`<m>`/`<code>` no `layout_doctor` e em `verifier.py`, além de fechamento seguro de handles PDF e consistência de `--pages` em `pdf_builder.py`.
  - Proteção contra regressão em `sync_duplicate_image_translations`, rejeição de regras conflitantes em `term_fixer.py` e escrita atômica JSON via `_atomic_write_json`.
  - Alinhamento de dependências (`fonttools`, `lingua-language-detector`) entre `pyproject.toml` e `requirements.txt`, com 8 novos testes de regressão (**224 testes passando**).

## [1.0.0] — 2026-12-07

### Added
- **Lançamento inicial do VertoPress sob licença GNU AGPL-3.0**:
  - Motor CLI completo com **23 subcomandos** (`vertopress`, alias `traduz-livro`) e **44 módulos** em `src/` para tradução vetorial de livros técnicos e acadêmicos em PDF (EN → PT-BR).
  - Extração cirúrgica com preservação de código (`<c>`), matemática (`<m>`), equações vetoriais, tabelas, colunas e deduplicação de blocos sobrepostos em PDFs de Google Docs.
  - Composição tipográfica adaptativa via PyMuPDF `insert_htmlbox` em 3 tiers (normal, condensada, escala controlada), hifenização PT-BR, alinhamento de Sumários em 1 ou 2 colunas e preservação de linhas divisórias horizontais.
  - Pipeline de imagens e diagramas 100% em CPU (`RapidOCR` ONNX, `DocLayout-YOLO` ONNX, inpainting cirúrgico OpenCV + fallback neural opcional `LaMa ONNX` via `download-models --with-lama`, proteção de formas coloridas e harmonização de capas por altura de linha).
  - Portões automatizados de qualidade: `canary --strict`, `check-batch` (com `lingua-language-detector` EN/PT, `spylls`/Hunspell PT-BR, glossário, auto-quebra de bullets inline e travas de Sumário), `doctor --apply`, `check-images`, `visual-audit`, `audit --strict`, `proof-sheet --stratified` e emenda cirúrgica `patch-pages`.
  - Suíte automatizada de regressão com **216 testes unitários** e workflow CI no GitHub Actions.
