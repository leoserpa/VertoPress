---
description: Regras editoriais sempre ativas para tradução técnica EN -> PT-BR, preservação de tags PyMuPDF e verificação visual zero-colisão.
trigger: always_on
---

# Regras Editoriais Sempre Ativas — `VertoPress`

1. **Arquitetura 100% CLI**: Jamais adicione interfaces gráficas (GUI/web servers). Toda operação deve ser executada via CLI (`.venv/bin/vertopress`, alias legado `.venv/bin/traduz-livro`, ou `.venv/bin/python cli.py`).
2. **100% Português do Brasil (PT-BR) e Padrão Editorial Brasileiro**: Zero palavras de Portugal (PT-PT) e zero falsos cognatos/calques (*"eventually"* $\rightarrow$ *"com o tempo"*, *"assuming"* $\rightarrow$ *"supondo"*, *"in order to"* $\rightarrow$ *"para"*). Adote vírgula decimal fora de `<c>` (`0,6%`), títulos em *Sentence case*, horários BR (`9h53`, sem `am/pm`) e preserve 100% do projeto gráfico original (sem layout ABNT).
3. **Aninhamento HTML no PyMuPDF**: Sempre coloque `<span style="color:#HEX">` como a **tag mais interna** dentro de `<b>`, `<i>`, `<u>` ou `<s>` (ex: `<u><b><span style="color:#0a509c">texto</span></b></u>`).
4. **Validação por Lote e Inspeção Visual**:
   - Após traduzir qualquer lote JSON, valide-o com `.venv/bin/traduz-livro check-batch <book_id> <batch_NNN.json>`.
   - Após compilar páginas no PDF, inspecione visualmente as provas `work/<book_id>/proofs/page_*_comparison.png` com `read_file` e confirme `glyph_overlaps == 0`.
