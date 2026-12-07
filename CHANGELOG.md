# Changelog

Todas as mudanças relevantes do **VertoPress** são registradas neste arquivo.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/).

## [1.0.0] — 2026-12-07

### Added
- **Lançamento inicial do VertoPress sob licença GNU AGPL-3.0**:
  - Motor CLI completo com **23 subcomandos** (`vertopress`, alias `traduz-livro`) e **44 módulos** em `src/` para tradução vetorial de livros técnicos e acadêmicos em PDF (EN → PT-BR).
  - Extração cirúrgica com preservação de código (`<c>`), matemática (`<m>`), equações vetoriais, tabelas, colunas e deduplicação de blocos sobrepostos em PDFs de Google Docs.
  - Composição tipográfica adaptativa via PyMuPDF `insert_htmlbox` em 3 tiers (normal, condensada, escala controlada), hifenização PT-BR, alinhamento de Sumários em 1 ou 2 colunas e preservação de linhas divisórias horizontais.
  - Pipeline de imagens e diagramas 100% em CPU (`RapidOCR` ONNX, `DocLayout-YOLO` ONNX, inpainting cirúrgico OpenCV + fallback neural opcional `LaMa ONNX` via `download-models --with-lama`, proteção de formas coloridas e harmonização de capas por altura de linha).
  - Portões automatizados de qualidade: `canary --strict`, `check-batch` (com `lingua-language-detector` EN/PT, `spylls`/Hunspell PT-BR, glossário, auto-quebra de bullets inline e travas de Sumário), `doctor --apply`, `check-images`, `visual-audit`, `audit --strict`, `proof-sheet --stratified` e emenda cirúrgica `patch-pages`.
  - Suíte automatizada de regressão com **216 testes unitários** e workflow CI no GitHub Actions.
