# ADR-014: Laboratório de Qualidade (benchmark com nota, revisão cruzada entre modelos e registro de correções)

- **Status:** Accepted
- **Data:** 2026-12-17

## Contexto

Até a Wave 11 o projeto tinha muitos portões que **detectam** defeitos (`check-batch`, `check-images`, `audit --strict`, `certify`), mas nenhuma forma de **medir** a qualidade da tradução em si. Sem medida, não havia como saber se uma mudança de prompt, de modelo ou de regra melhorou ou piorou o resultado. Além disso:

1. O mesmo modelo traduzia e corrigia os próprios blocos apontados pela fila MQM, e um modelo tende a aprovar o próprio erro (viés de autoavaliação).
2. Cada correção feita depois da aprovação (pelo usuário, pelo agente ou por um revisor) se perdia: não virava teste nem dado de treino.
3. A ideia de "treinar um modelo novo" não tinha base de dados nem métrica para dizer se valeria a pena.

## Decisão

Criar o módulo `src/quality_lab.py` com três peças, sem adicionar subcomandos à CLI principal (que continua com 25):

1. **Registro de correções** (`work/<book_id>/corrections.jsonl`): `record_approved_batch_to_book_tm` passa a manter `block_map` (tradução aprovada por `id` de bloco) em `book_tm.json`. Quando um bloco já aprovado é aprovado de novo com outro texto, o par `rejected -> chosen` é salvo (`origin = approved_revision`). `export-corrections` exporta tudo como pares de preferência (`prompt`, `chosen`, `rejected`), formato aceito por treinadores DPO/ORPO.
2. **Benchmark Gold** (`python -m src.quality_lab benchmark-build | benchmark-score`): amostra estratificada proporcional por tipo de bloco (prosa, rótulos de diagrama, regiões de imagem), com os casos corrigidos sempre incluídos primeiro (`hard_case`). O lote a traduzir (`gold_batch.json`) nunca contém a referência. A nota usa chrF++ (Popović, WMT 2015 e 2017) implementado localmente, chrF++ por tipo e nos casos difíceis, taxa de aprovação em portões objetivos (tokens `<c>`/`<m>`, números, eco em inglês, inglês residual, HTML) e, quando os modelos ONNX existem, similaridade semântica e juiz cross-encoder. Com `--baseline`, aponta regressão (queda de chrF++ maior que 1 ponto, queda de mais de 2% nos portões ou segmentos faltando) e retorna código 1.
3. **Revisão cruzada entre modelos** (`check-batch --export-review | --apply-review` e Fase 2c do `workflows/editorial_workflow.py` com `reviewer_model` diferente de `translator_model`): o segundo modelo revisa só os blocos da fila MQM. A sugestão só entra se não introduzir nenhuma falha nova nos portões objetivos nem em negação, números e orçamento de caracteres; cada sugestão aceita vira correção registrada (`origin = cross_model_review`) e o lote volta a passar pelo `check-batch` estrito.

O conjunto Gold fica em `work/_benchmarks/` (ignorado pelo Git), pois contém trechos de livros protegidos por direitos autorais.

## Alternativas rejeitadas

- **Treinar ou ajustar um modelo de tradução agora:** sem métrica e sem pares de preferência suficientes, não haveria como provar ganho. O registro de correções cria esse conjunto ao longo do uso.
- **COMET/xCOMET/MetricX como dependência obrigatória:** exigem PyTorch e downloads de vários GB, o que quebraria a instalação leve em CPU. chrF++ é determinístico, sem dependências, e os modelos ONNX existentes cobrem a parte semântica. COMET pode ser adicionado depois como etapa opcional.
- **Novo subcomando `benchmark` na CLI:** aumentaria a superfície da CLI usada pelos agentes tradutores; o benchmark é uma ferramenta de engenharia e fica no módulo.

## Consequências

- Mudanças de modelo, prompt ou regra passam a ser comparadas por número, contra um relatório anterior.
- A revisão cruzada aumenta o custo apenas nos blocos suspeitos (fila MQM), não no livro inteiro.
- `book_tm.json` ganha a chave `block_map`; arquivos antigos continuam válidos e passam a registrar correções a partir da próxima aprovação.
- chrF++ mede proximidade com a referência aprovada, não qualidade absoluta; por isso é combinado com os portões objetivos e com a parte semântica.
