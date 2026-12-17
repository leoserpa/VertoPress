# 🛠️ Guias Práticos (How-To Guides) — Receitas de Operação Editorial

> **Idioma / Language:** **🇧🇷 Português (PT-BR)** | **[🇺🇸 English](../en/how-to-guides.md)**  
> **Quadrante Diátaxis:** *How-To Guides (Orientado a Problemas)* — Receitas diretas e acionáveis para resolver cenários reais de tradução, diagramação e controle de qualidade.

---

## 📑 Índice de Receitas

1. [Como traduzir um livro inteiro em paralelo com a Mesa Editorial Multi-Agente](#1-como-traduzir-um-livro-inteiro-em-paralelo-com-a-mesa-editorial-multi-agente)
2. [Como recompilar incrementalmente apenas páginas específicas em menos de 5 segundos](#2-como-recompilar-incrementalmente-apenas-páginas-específicas-em-menos-de-5-segundos)
3. [Como gerar uma Edição de Estudo Bilíngue Lado a Lado (EN + PT-BR) ou com Tema Sépia](#3-como-gerar-uma-edição-de-estudo-bilíngue-lado-a-lado-en--pt-br-ou-com-tema-sépia)
4. [Como sincronizar títulos e harmonizar terminologia técnica entre todos os capítulos](#4-como-sincronizar-títulos-e-harmonizar-terminologia-técnica-entre-todos-os-capítulos)
5. [Como reordenar alfabeticamente o Índice Remissivo (A–Z) em 2 colunas](#5-como-reordenar-alfabeticamente-o-índice-remissivo-az-em-2-colunas)
6. [Como auditar e corrigir comentários de código (`CODE_COMMENT`) sem quebrar a sintaxe](#6-como-auditar-e-corrigir-comentários-de-código-code_comment-sem-quebrar-a-sintaxe)
7. [Como corrigir rótulos comprimidos dentro de diagramas vetoriais ou tabelas](#7-como-corrigir-rótulos-comprimidos-dentro-de-diagramas-vetoriais-ou-tabelas)
8. [Como mesclar múltiplos capítulos traduzidos separadamente em um único PDF](#8-como-mesclar-múltiplos-capítulos-traduzidos-separadamente-em-um-único-pdf)
9. [Como medir a qualidade da tradução e revisar blocos suspeitos com um segundo modelo](#9-como-medir-a-qualidade-da-tradução-e-revisar-blocos-suspeitos-com-um-segundo-modelo)

---

## 1. Como traduzir um livro inteiro em paralelo com a Mesa Editorial Multi-Agente

Quando um livro possui dezenas ou centenas de lotes (`batch_001.json` até `batch_176.json`), use o orquestrador de workflow [workflows/editorial_workflow.py](../../workflows/editorial_workflow.py) na ferramenta `run_workflow` do Antigravity.

O pipeline executa 4 fases coordenadas:
1. **Extração e Glossário**: Extrai o PDF e pré-popula acertos da Memória de Tradução Global (`work/global_tm_cache.json`).
2. **Fan-Out de Lotes**: Distribui grupos de lotes JSON entre subagentes tradutores paralelos, exigindo `traduz-livro check-batch <book_id> <batch_NNN.json>` com `"status": "PASSED"` em cada lote.
3. **Especialista em Diagramas e Capa**: Traduz `toc.json` e `images_manifest.json` e renderiza imagens rasterizadas com supersampling $2\times$.
4. **Revisor-Chefe (Gatekeeper)**: Executa `harmonize-terms --apply`, `sync-titles --apply`, `check-code-comments --apply`, `build`, `audit` e `proof-sheet`.

---

## 2. Como recompilar incrementalmente apenas páginas específicas em menos de 5 segundos

Ao ajustar a tradução ou o `bbox` de uma página em um livro grande (ex: 370 a 990 páginas), você **não precisa** recompilar o livro inteiro. Caso o PDF de saída já exista em `output/`, passe `--pages`:

```bash
# Recompila apenas as páginas 10, 11, 25, 30 e 94 in-place no PDF existente
.venv/bin/traduz-livro build build_llm_scratch \
  --output output/Build_a_Large_Language_Model_From_Scratch_PT-BR.pdf \
  --pages 10,11,25,30,94
```

O construtor copia apenas as páginas indicadas a partir do PDF original limpo, aplica as redactions e o motor tipográfico somente nelas e salva o PDF completo atualizado em **2 a 4 segundos**.

> [!NOTE]
> A compilação incremental com `--pages` não executa a reordenação alfabética completa do Índice Remissivo (`sort_project_index_pt_br`) e redesenha apenas as páginas listadas. Ao alterar traduções de entradas do Índice Remissivo, execute `.venv/bin/traduz-livro sort-index <book_id>` e recompile todas as páginas do índice (ou execute `build` completo) para manter a redistribuição alfabética sincronizada.

---

## 3. Como gerar uma Edição de Estudo Bilíngue Lado a Lado (EN + PT-BR) ou com Tema Sépia

### Edição Bilíngue Panorâmica Vetorial (`--bilingual`)
Gera simultaneamente o PDF traduzido padrão e um segundo PDF panorâmico (`*_Bilingue_EN_PT-BR.pdf`) com a página original em inglês à esquerda e a página traduzida em português à direita, mantendo **100% dos vetores e seleção de texto**:

```bash
.venv/bin/traduz-livro build build_llm_scratch \
  --output output/Build_a_Large_Language_Model_From_Scratch_PT-BR.pdf \
  --bilingual
```

### Tema Editorial Sépia (`--theme sepia`)
Aplica fundo creme suave (`#fbf7ef`, `overlay=False`) nas páginas internas para leitura prolongada sem alterar a capa ou os diagramas:

```bash
.venv/bin/traduz-livro build build_llm_scratch \
  --output output/Build_a_Large_Language_Model_From_Scratch_Sepia_PT-BR.pdf \
  --theme sepia
```

---

## 4. Como sincronizar títulos e harmonizar terminologia técnica entre todos os capítulos

Quando múltiplos subagentes traduzem lotes diferentes em paralelo, um mesmo título de seção ou termo técnico curto de diagrama pode receber variações sutis.

1. **Sincronizar Títulos entre Sumário, Aberturas de Capítulo e Running Headers**:
   ```bash
   # Apenas audita divergências
   .venv/bin/traduz-livro sync-titles build_llm_scratch

   # Aplica a unificação canônica in-place nos lotes e no toc.json
   .venv/bin/traduz-livro sync-titles build_llm_scratch --apply
   ```
2. **Harmonizar Rótulos de Diagramas e Termos Técnicos Recorrentes**:
   ```bash
   # Lista termos em inglês que tiveram mais de uma tradução nos lotes
   .venv/bin/traduz-livro harmonize-terms build_llm_scratch

   # Unifica automaticamente pela tradução canônica majoritária (protegendo abreviações e linhas empilhadas)
   .venv/bin/traduz-livro harmonize-terms build_llm_scratch --apply
   ```

---

## 5. Como reordenar alfabeticamente o Índice Remissivo (A–Z) em 2 colunas

Os termos de um Índice Remissivo mudam de letra inicial ao serem traduzidos (ex: *Attention mechanisms* $\rightarrow$ *Mecanismos de atenção*; *Weights* $\rightarrow$ *Pesos*). O comando `build` já ordena o índice automaticamente, mas você também pode executá-lo manualmente ou especificar a faixa exata de páginas do índice:

```bash
# Auto-detecta as páginas finais de Índice Remissivo e reordena de A a Z em PT-BR
.venv/bin/traduz-livro sort-index build_llm_scratch

# Ou especificando explicitamente as páginas do índice no PDF
.venv/bin/traduz-livro sort-index build_llm_scratch --pages 359-365
```

---

## 6. Como auditar e corrigir comentários de código (`CODE_COMMENT`) sem quebrar a sintaxe

O extrator mantém todas as linhas de código executável 100% intocadas no PDF e extrai apenas os comentários (`# ...`, `// ...`, `-- ...`) como blocos `CODE_COMMENT`. Para garantir que nenhum identificador de código ou flag CLI foi corrompido:

```bash
.venv/bin/traduz-livro check-code-comments build_llm_scratch --apply
```

---

## 7. Como corrigir rótulos comprimidos dentro de diagramas vetoriais ou tabelas

Execute o simulador tipográfico via `audit` para listar todos os blocos cuja escala ficou abaixo do limiar ideal (`over_compressed`):

```bash
.venv/bin/traduz-livro audit build_llm_scratch
```

A saída JSON informará para cada bloco comprimido:
- `"scale"`: escala atual da fonte (ex: `0.78`);
- `"current_chars"`: número atual de caracteres da tradução;
- `"recommended_max_chars"`: orçamento exato de caracteres para o bloco subir para $\ge 92\%$ da fonte original.

Edite o `"translated_text"` do bloco indicado tornando a tradução mais concisa (ex: *"Codificação por pares de bytes"* $\rightarrow$ *"Codificação BPE"* em caixas estreitas) e recompile a página com `build --pages <N>`.

---

## 8. Como mesclar múltiplos capítulos traduzidos separadamente em um único PDF

Se você extraiu e traduziu capítulos em projetos separados (`work/cap1`, `work/cap2`, `work/cap3`), consolide todos em um único PDF final:

```bash
# Gera um PDF contendo apenas as páginas traduzidas nos projetos listados
.venv/bin/traduz-livro merge cap1 cap2 cap3 --output output/Livro_Consolidado_PT-BR.pdf

# Ou mantém todas as páginas do PDF original, aplicando as traduções dos projetos listados
.venv/bin/traduz-livro merge cap1 cap2 cap3 --full-book --output output/Livro_Completo_PT-BR.pdf
```

---

## 9. Como medir a qualidade da tradução e revisar blocos suspeitos com um segundo modelo

Antes de trocar o modelo, o prompt ou uma regra de tradução, meça o efeito com o Benchmark Gold ([ADR-014](../decisions/014-quality-lab-benchmark-and-cross-model-review.md)). O conjunto fica em `work/_benchmarks/` (fora do Git, por direitos autorais):

```bash
# 1. Monta o conjunto (casos já corrigidos entram primeiro; a referência nunca vai para o lote a traduzir)
.venv/bin/python -m src.quality_lab benchmark-build --books livro_a livro_b --max 300

# 2. Traduza work/_benchmarks/gold/gold_batch.json com o modelo que quer avaliar e salve como candidato.json

# 3. Dá a nota (chrF++, portões objetivos e similaridade semântica ONNX) e compara com o relatório anterior
.venv/bin/python -m src.quality_lab benchmark-score --candidate candidato.json --label modelo_x \
    --baseline work/_benchmarks/gold/benchmark_report.json --report work/_benchmarks/modelo_x.json
```

O comando `benchmark-score` retorna código `1` quando há regressão (queda de chrF++ maior que 1 ponto, queda de mais de 2% nos portões ou segmentos faltando).

Para revisar só os blocos que o `check-batch` marcou como suspeitos, use um modelo **diferente** do tradutor:

```bash
.venv/bin/vertopress check-batch livro_a batch_001.json batch_002.json --export-review
# o revisor preenche suggested_translation e reviewer_note em work/livro_a/review_queue.json
.venv/bin/vertopress check-batch livro_a batch_001.json batch_002.json --apply-review
```

Toda correção feita em um bloco já aprovado é salva em `work/<book_id>/corrections.jsonl`. Para exportar esses pares como dados de preferência (formato DPO), use `.venv/bin/python -m src.quality_lab export-corrections`.
