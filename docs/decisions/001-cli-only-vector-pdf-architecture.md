# ADR-001: Arquitetura 100% CLI com redaction vetorial PyMuPDF e Auto-Fit em 3 níveis

## Status
Accepted

## Date
2026-11-23

## Context
Livros técnicos em PDF combinam texto corrido, diagramas vetoriais, blocos de código, equações matemáticas, tabelas zebradas, sumários com bookmarks e índices remissivos em coordenadas absolutas $(x, y)$. Além disso, o Português do Brasil (PT-BR) expande 15% a 25% em comprimento em relação ao inglês técnico.

Requisitos operacionais:
- Preservar texto selecionável, nitidez vetorial, fundos coloridos, setas e bordas de caixas originais.
- Operar de forma 100% reproduzível e automatizável por agentes e scripts sem dependência de servidor web ou interface gráfica.
- Acomodar a expansão do PT-BR sem truncamento e sem encolher fontes de forma desnecessária.

## Decision
1. Manter a aplicação **100% CLI** (`cli.py`, entrypoint `traduz-livro` com 18 subcomandos emitindo JSON UTF-8 no `stdout`), sem GUI nem servidores HTTP.
2. Utilizar **PyMuPDF (`pymupdf`)** com redaction cirúrgica de glifos (`fill=None`, `images=PDF_REDACT_IMAGE_NONE`, `graphics=PDF_REDACT_LINE_ART_NONE`, recuo vertical `v_inset=1.2pt`) para remover apenas o texto em inglês sem destruir arte vetorial ou imagens subjacentes (`src/pdf_builder.py`).
3. Diagramar o texto PT-BR via `page.insert_htmlbox` com **Auto-Fit em 3 níveis** (`src/pdf_typesetter.py`):
   - **Nível 1 (95%–100%)**: fontes Unicode embarcadas em `assets/fonts/` (`Gelasio`, `Inter`, `Liberation`, `JetBrainsMono`).
   - **Nível 2 (90%–100%)**: variantes `NotoSerif-SemiCondensed` e `NotoSans-SemiCondensed` combinadas com hifenização silábica PT-BR (`&shy;` em `src/pt_hyphenator.py`).
   - **Nível 3**: escala contínua garantida sem truncamento, limitada por barreiras vetoriais reais (`extract_page_vector_obstacles`) e `Strict Neighbor Y-Clamping`.

## Alternatives Considered

### Converter PDF para DOCX/Markdown/LaTeX e recompilar
- Prós: fluxo de texto automático sem precisar calcular retângulos por bloco.
- Contras: destrói diagramas vetoriais, posicionamento de callouts, numeração exata de páginas do índice remissivo e paginação de editoras como O'Reilly e Manning.
- Rejeitada: perda estrutural alta demais para livros técnicos ilustrados.

### Rasterizar páginas e substituir texto sobre imagem
- Prós: implementação simples de apagamento e desenho com Pillow/OpenCV.
- Contras: elimina texto pesquisável/selecionável, degrada a nitidez tipográfica ao dar zoom e multiplica o tamanho do arquivo PDF.
- Rejeitada: reservada exclusivamente para figuras que já nascem rasterizadas no PDF original (ver ADR-003).

### Interface web local (Flask/FastAPI/Streamlit)
- Prós: visualização integrada no navegador.
- Contras: adiciona superfície de dependências, estado de servidor e fricção para execução por agentes autônomos e pipelines batch.
- Rejeitada: provas comparativas estáticas (`proof_sheet.html`, `proof_sheet.md`, PNGs lado a lado) cobrem a revisão visual sem servidor.

## Consequences
- O PDF final mantém texto vetorial pesquisável, bookmarks traduzidos, `/PageLabels` originais e links internos clicáveis (`LINK_GOTO`).
- Em livros completos (ex.: *Hands-On Large Language Models*, 598 páginas, 4.180 blocos), mais de 99% dos blocos cabem no Nível 1/2 sem supercompressão.
- **Armadilha conhecida (PyMuPDF CSS)**: o parser de `insert_htmlbox` reseta a cor externa quando encontra `<b>`, `<i>`, `<u>` ou `<s>` dentro de `<span style="color:#HEX">`. A tag `<span style="color:#HEX">` deve sempre ser a tag mais interna (ex.: `<u><b><span style="color:#0a509c">texto</span></b></u>`), regra reforçada em `AGENTS.md` e verificada por `check-batch`.
