# ADR-008: Pacote editorial leve em CPU (`pyphen`, `spylls`, `rapidfuzz`) e inpainting bilinear em NumPy

## Status
Accepted

## Date
2026-11-26

## Context
Após consolidar o detector neural RapidOCR e o portão `check-images` ([ADR-007](007-rapidocr-neural-diagram-ocr-and-image-gates.md)), quatro lacunas editoriais permaneciam abertas em livros longos (500–600 páginas) rodando em notebooks CPU modestos (ex.: Intel Core i3, 12 GB RAM, sem GPU):
1. **Revisão ortográfica ausente**: `check-batch` e `check-images` detectavam lusitanismos fixos e palavras duplicadas, mas não acusavam erros de digitação nem acentos esquecidos (*"precisao"*, *"alucinaçao"*, *"estrategia"*).
2. **Memória de Tradução restrita a igualdade exata**: com 28.000+ entradas em `work/global_tm_cache.json`, frases quase idênticas entre capítulos/livros (ex.: *"Figure 8-19 shows..."* vs. *"Figure 8-20 shows..."*) não recebiam sugestão, e o `harmonize-terms` não agrupava variações próximas.
3. **Hifenização por regras manuais em compostos eruditos**: o hifenizador fonológico em `src/pt_hyphenator.py` cobria ~90% do vocabulário, mas errava compostos técnicos/eruditos em colunas estreitas.
4. **Borrões em fundos com degradê**: para fundos não sólidos (`bg_std >= 26`), `cv2.inpaint(INPAINT_NS)` deixava manchas visíveis em capas e gráficos com gradiente contínuo.

## Decision
Adotar quatro extensões de baixo custo (< 10 MB no total, 100% offline em CPU, todas com fallback automático caso ausentes):

1. **Hifenização oficial `pt_BR` via `pyphen`** (`src/pt_hyphenator.py`):
   - `syllabify_pt_br` consulta preguiçosamente `pyphen.Pyphen(lang="pt_BR")` (dicionário LibreOffice), preservando a correção ortográfica explícita para prefixos fechados (`sub-li-nhar`, `sob-`, `ab-rup-to`) e mantendo as regras fonológicas em Python puro como fallback.
2. **Revisor ortográfico offline PT-BR via `spylls` + Hunspell `pt_BR`** (`src/pt_spellchecker.py`, `src/verifier.py`, `src/image_auditor.py`):
   - Carrega `/usr/share/hunspell/pt_BR.{dic,aff}` (ou `assets/dictionaries/pt_BR.{dic,aff}`) usando exclusivamente `lookup()` com cache em memória por palavra única (~2–3 s em livros de 600 páginas).
   - Isenta `<c>`, `<m>`, `<code>`, URLs, siglas, CamelCase, nomes próprios no meio da frase, termos presentes literalmente no `source_text`, vocabulário de `glossary.json` e uma allowlist compacta de neologismos técnicos PT-BR.
   - Integrado como aviso não-bloqueante (`spelling_warnings`) em `check-batch` e `check-images`.
3. **Memória de Tradução Fuzzy e agrupamento de termos via `rapidfuzz`** (`src/tm_store.py`, `src/pdf_extractor.py`, `src/terminology_harmonizer.py`):
   - `FuzzyTMIndex` normaliza números para `<N>` (acerto O(1) paramétrico) e aplica pré-filtro por buckets de comprimento (±25%) antes de `rapidfuzz.process.extractOne` (~2–3 ms/consulta sobre 28.000 entradas; fallback `difflib`).
   - `extract_pdf_project` injeta `tm_hint` (`score >= 88%`) em blocos não traduzidos; `analyze_terminology_consistency` passa a reportar `similar_term_clusters` para termos ingleses muito próximos (`>= 88%`) com traduções divergentes (`< 72%`).
4. **Inpainting de degradê bilinear Coons-patch em NumPy** (`src/image_editor.py`):
   - `_try_bilinear_gradient_inpaint` verifica suavidade das 4 bordas externas do `bbox` (`p90_step <= 9.5`, `median <= 4.5`) e reconstrói o fundo mascarado por interpolação bilinear Coons-patch em `< 2 ms` (erro médio `< 3` RGB) antes de recorrer ao `cv2.inpaint(INPAINT_NS)`.

## Alternatives Considered

### Adicionar PyTorch + `simple-lama-inpainting` ou `spaCy` grande como dependência padrão
- Prós: inpainting neural para fotos complexas e análise sintática completa.
- Contras: adiciona 2–4 GB no `.venv`, inicialização pesada e alto consumo de RAM/CPU em notebooks i3 sem GPU.
- Rejeitada: o pacote `pyphen` + `rapidfuzz` + `spylls` + Coons-patch NumPy entrega cobertura ortográfica, hifenização oficial, TM fuzzy e degradês limpos em menos de 10 MB.

### Usar `spylls.suggest()` em tempo real no `check-batch`
- Prós: gera sugestões de correção automática.
- Contras: `suggest()` em Python puro é 100× mais lento que `lookup()`, penalizando o tempo de lote em CPU.
- Rejeitada: o portão usa apenas `lookup()` com cache em memória; os agentes editoriais corrigem as palavras sinalizadas diretamente.

## Consequences
- O número de módulos em `src/` sobe para **28** (`src/pt_spellchecker.py`) e a suíte automatizada para **107 testes** (`test_104`–`test_107`).
- `pyphen>=0.16.0`, `rapidfuzz>=3.9.0` e `spylls>=0.1.7` entram em `requirements.txt` e `pyproject.toml`, e `hunspell-pt-br` entra no CI (`.github/workflows/ci.yml`).
- **Armadilha conhecida (`spylls==0.1.7`)**: o wheel do `spylls` instala um diretório top-level `site-packages/tests/` que pode sombrear `tests/` local durante `unittest discover -s tests`; por isso `tests/test_regression_suite.py` importa `create_sample_book` com fallback local.
