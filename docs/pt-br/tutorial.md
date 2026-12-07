# 🎓 Tutorial: Traduzindo seu Primeiro Livro Técnico em PDF (EN → PT-BR)

> **Idioma / Language:** **🇧🇷 Português (PT-BR)** | **[🇺🇸 English](../en/tutorial.md)**  
> **Quadrante Diátaxis:** *Tutorial (Orientado ao Aprendizado)* — Uma lição prática passo a passo para conduzir você da instalação até o primeiro PDF técnico traduzido, auditado e visualmente verificado.

---

## 🎯 O que você vai aprender

Neste tutorial, você vai traduzir um capítulo completo de um livro técnico em PDF do Inglês para o **Português do Brasil (PT-BR)** mantendo **100% da diagramação vetorial original** (fontes, caixas de diagramas, fórmulas matemáticas, blocos de código, sumário clicável e imagens).

Ao concluir esta lição, você saberá:
1. Preparar o ambiente Python e o comando CLI `traduz-livro`.
2. Inspecionar a estrutura de capítulos do PDF original (`chapters`).
3. Extrair o projeto estruturado em lotes JSON e regiões de imagem (`extract`).
4. Traduzir e validar lotes de texto e comentários de código (`check-batch` e `check-code-comments`).
5. Traduzir e renderizar diagramas rasterizados e capas (`render-images`).
6. Compilar o PDF final em PT-BR (`build`) e auditar a qualidade gráfica (`audit` e `proof-sheet`).

---

## 🛠️ Pré-requisitos

- **Sistema Operacional:** Linux, macOS ou Windows (WSL2 recomendado).
- **Python:** `>= 3.10` com ambiente virtual `.venv`.
- **Tesseract OCR** instalado no sistema (usado pelo detector automático de texto em imagens rasterizadas).

### Passo 1: Instalar e verificar a CLI

No diretório raiz do repositório `Traduz_Livro`, crie/ative o ambiente virtual e instale o pacote em modo editável:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
```

Verifique se o comando `traduz-livro` está ativo:

```bash
.venv/bin/traduz-livro --help
```

Você verá a lista dos **21 subcomandos** disponíveis (`chapters`, `extract`, `download-models`, `status`, `render-images`, `build`, `refresh`, `verify`, `audit`, `canary`, `merge`, `sort-index`, `sync-tm`, `proof-sheet`, `harmonize-terms`, `check-batch`, `check-code-comments`, `check-images`, `sync-titles`, `doctor`, `visual-audit`).

---

## 📖 Passo 2: Inspecionar os Capítulos do PDF Original

Antes de extrair um livro inteiro, liste os capítulos detectados a partir da árvore de marcadores/Sumário do PDF:

```bash
.venv/bin/traduz-livro chapters "meu_livro.pdf"
```

**Saída esperada (JSON):**
```json
{
  "pdf": "/caminho/para/meu_livro.pdf",
  "total_pages": 370,
  "chapters": [
    {
      "chapter_index": 3,
      "title": "1 Understanding large language models",
      "start_page": 23,
      "end_page": 38,
      "page_count": 16
    }
  ]
}
```

---

## 🧩 Passo 3: Extrair o Projeto de Tradução

Você pode extrair o livro inteiro ou começar por um único capítulo/intervalo de páginas. Vamos extrair o Capítulo 1 (`--pages 23-38`) com o identificador `meu_livro_cap1`:

```bash
.venv/bin/traduz-livro extract "meu_livro.pdf" --book-id meu_livro_cap1 --pages 23-38
```

O motor criará a pasta `work/meu_livro_cap1/` com a seguinte estrutura:

```text
work/meu_livro_cap1/
├── manifest.json                  # Metadados do PDF, perfil da editora (Manning/O'Reilly/Academic) e estatísticas
├── toc.json                       # Entradas do Sumário interativo (Bookmarks) para tradução
├── glossary.json                  # Glossário técnico canônico EN -> PT-BR do projeto
├── batches/
│   ├── batch_001.json             # Blocos de prosa, rótulos de diagramas vetoriais e comentários de código
│   └── batch_002.json
└── images/
    └── images_manifest.json       # Regiões OCR detectadas em figuras rasterizadas (se houver)
```

> [!TIP]
> Se o texto já tiver correspondência na Memória de Tradução Global (`work/global_tm_cache.json`), o campo `"translated_text"` já virá pré-preenchido automaticamente!

---

## ✍️ Passo 4: Traduzir os Lotes JSON e Validar com `check-batch`

Abra `work/meu_livro_cap1/batches/batch_001.json`. Cada bloco possui a seguinte estrutura:

```json
{
  "id": "p025_b002",
  "page": 25,
  "type": "PROSE",
  "source_text": "LLMs utilize an architecture called the <i>transformer</i>, as shown in figure 1.1.",
  "translated_text": "Os LLMs utilizam uma arquitetura chamada <i>transformer</i>, como mostra a figura 1.1.",
  "orig_line_count": 3,
  "source_char_count": 78,
  "target_char_budget": 84
}
```

### Regras de Ouro durante a Tradução
1. **100% Português do Brasil (PT-BR)**: Use *arquivo*, *usuário*, *tela*, *banco de dados*, *planejamento*, *otimização* e gerúndio (*"está processando"*). Nunca use termos de Portugal (*ficheiro*, *utilizador*, *ecrã*) nem falsos cognatos (*"eventually"* $\rightarrow$ *"com o tempo"*, *"assuming"* $\rightarrow$ *"supondo"*).
2. **Preserve 100% dos Tokens Protegidos (`<c>` e `<m>`)**: Jamais altere o `id` ou o conteúdo interno de `<c id="c1">torch.nn.Linear</c>` (código inline) ou `<m id="m1">W_q</m>` (matemática inline).
3. **Ordem de Aninhamento de Cores no PyMuPDF**: Quando houver cor (`<span style="color:#HEX">`) combinada com negrito (`<b>`), itálico (`<i>`) ou sublinhado (`<u>`), a tag `<span style="color:#HEX">` **deve ser sempre a tag mais interna**:
   - Correto: `<b><span style="color:#0a509c">Atenção</span></b>`

### Validando o Lote Traduzido

Após preencher `"translated_text"` no lote, execute o validador de lote:

```bash
.venv/bin/traduz-livro check-batch meu_livro_cap1 batch_001.json
```

O comando verifica se todos os blocos foram traduzidos, corrige automaticamente lusitanismos residuais, valida o balanço de tags HTML/código/matemática e retorna `"status": "PASSED"`.

---

## 🖼️ Passo 5: Traduzir o Sumário (`toc.json`) e Imagens Rasterizadas

1. Em `work/meu_livro_cap1/toc.json`, preencha `"title_pt_br"` para cada entrada do Sumário.
2. Verifique o progresso geral com:
   ```bash
   .venv/bin/traduz-livro status meu_livro_cap1
   ```
3. Se `image_regions.total > 0`, preencha `"translated_text"` em `work/meu_livro_cap1/images/images_manifest.json` e renderize as imagens com supersampling LANCZOS $2\times$:
   ```bash
   .venv/bin/traduz-livro render-images meu_livro_cap1
   ```

---

## 🏗️ Passo 6: Compilar o PDF e Executar a Auditoria Visual

Agora compile o PDF traduzido em Português do Brasil:

```bash
.venv/bin/traduz-livro build meu_livro_cap1 --output output/Meu_Livro_Cap1_PT-BR.pdf
```

Durante o `build`, o motor executa automaticamente:
- Renderização das imagens traduzidas (`render-images`);
- Higienização de comentários de código (`check-code-comments`);
- Sincronização de títulos entre TOC, aberturas de capítulo e cabeçalhos (`sync-titles`);
- Reordenação A–Z em PT-BR do Índice Remissivo (`sort-index`, quando presente);
- Auto-Fit tipográfico em 3 níveis com proteção de barreiras vetoriais.

Em seguida, execute a auditoria completa e gere a folha de contato visual lado a lado:

```bash
.venv/bin/traduz-livro audit meu_livro_cap1
.venv/bin/traduz-livro proof-sheet meu_livro_cap1 --pdf output/Meu_Livro_Cap1_PT-BR.pdf
```

Abra as imagens geradas em `work/meu_livro_cap1/proofs/page_*_comparison.png` para comparar a página original em inglês (à esquerda) com a página traduzida em PT-BR (à direita).

---

## ➡️ Próximos Passos

- Precisa resolver uma tarefa específica (como recompilar apenas 2 páginas em 3 segundos ou rodar subagentes em paralelo)? Consulte os **[Guias Práticos (How-To Guides)](how-to-guides.md)**.
- Quer consultar todos os parâmetros de cada comando e o formato exato dos JSONs? Veja a **[Referência Técnica da CLI](reference.md)**.
- Quer entender como o motor preserva diagramas vetoriais e calcula caixas sem colisão? Leia a **[Explicação da Arquitetura](explanation.md)**.
