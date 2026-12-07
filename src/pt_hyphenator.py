"""Hifenizador silábico determinístico de Português do Brasil (PT-BR) com `pyphen` (dicionário oficial LibreOffice) + fallback fonológico e soft hyphens (&shy; / \\u00ad)."""
import re
from typing import List, Optional

_PYPHEN_DIC = None
_PYPHEN_CHECKED = False


def _get_pyphen_pt_br():
    """Carrega preguiçosamente o dicionário oficial LibreOffice/Hunspell `pt_BR` via `pyphen` (~1 MB)."""
    global _PYPHEN_DIC, _PYPHEN_CHECKED
    if not _PYPHEN_CHECKED:
        _PYPHEN_CHECKED = True
        try:
            import pyphen

            # left=1, right=1 preserva a divisão silábica ortográfica completa (ex: 'a-ba-ca-te');
            # as margens tipográficas (left_min=3, right_min=3) são aplicadas apenas em `hyphenate_pt_br_word`.
            _PYPHEN_DIC = pyphen.Pyphen(lang="pt_BR", left=1, right=1)
        except Exception:
            _PYPHEN_DIC = None
    return _PYPHEN_DIC

_VOWELS = set("aáàâãeéêiíoóôõuúüAÁÀÂÃEÉÊIÍOÓÔÕUÚÜ")
_ACCENTED_HIGH = set("íúÍÚ")
_HIGH_VOWELS = set("iuIU")
_STRONG_VOWELS = set("aeoáàâãéêóôõAEOÁÀÂÃÉÊÓÔÕ")

_INSEPARABLE_ONSETS = {
    "bl", "br", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "pl", "pr", "tl", "tr", "vr",
    "ch", "lh", "nh", "qu", "gu",
}
_SEPARABLE_PAIRS = {"rr", "ss", "sc", "sç", "xc", "xs"}

# Tokens técnicos em inglês comuns que não devem ser hifenizados por regras fonológicas do português
_SKIP_TECH_WORDS = {
    "embedding", "embeddings", "transformer", "transformers", "retriever", "retrievers",
    "benchmark", "benchmarks", "framework", "frameworks", "prompting", "finetuning",
    "guardrail", "guardrails", "hallucination", "tokenization", "langchain", "llamaindex",
    "chromadb", "pinecone", "weaviate", "milvus", "qdrant", "postgresql", "elasticsearch",
    "wikipedia", "anthropic", "huggingface", "kubernetes", "tensorflow", "pytorch",
    "javascript", "typescript", "markdown", "knowledge", "retrieval", "augmented",
    "generation", "evaluation", "faithfulness", "relevance", "chunking", "reranking",
}

_WORD_RE = re.compile(r"\b([A-Za-zÀ-ÿ]{9,})\b")
_URL_OR_EMAIL_RE = re.compile(r"(?:https?://|www\.|\S+@\S+)", re.IGNORECASE)
_TAG_SPLIT_RE = re.compile(r"(<[^>]+>)")


def _is_vowel(ch: str) -> bool:
    return ch in _VOWELS


def syllabify_pt_br(word: str) -> List[str]:
    """
    Divide uma palavra em Português do Brasil em sílabas usando o dicionário oficial `pyphen` (`pt_BR`,
    corrigindo prefixos fechados `sub-/sob-/ab-rup` onde o dicionário LibreOffice falha) com fallback
    automático para regras fonológicas ortográficas puras em Python.
    """
    if len(word) < 4:
        return [word]

    low = word.lower()
    # Usa dicionário oficial LibreOffice (`pyphen`) exceto em prefixos fechados (sub-li-nhar, ab-rup-to)
    # onde a regra ortográfica explícita corrige o hífen antes de bl/br
    has_closed_prefix_override = (
        low.startswith(("subl", "subr", "sobl", "sobr", "abrup"))
    )
    if not has_closed_prefix_override:
        dic = _get_pyphen_pt_br()
        if dic is not None:
            pts = dic.positions(word)
            if pts:
                syls: List[str] = []
                prev_p = 0
                for p in pts:
                    if p > prev_p:
                        syls.append(word[prev_p:p])
                        prev_p = p
                if prev_p < len(word):
                    syls.append(word[prev_p:])
                if len(syls) > 1:
                    return syls
    # Localiza núcleos vocálicos (agrupando ditongos/tritongos e tratando qu/gu antes de e/i)
    nuclei: List[tuple[int, int]] = []
    i = 0
    n = len(low)
    while i < n:
        if _is_vowel(low[i]):
            # 'u' mudo em 'qu'/'gu' seguido de 'e'/'i' faz parte do ataque consonantal, não é núcleo isolado
            if i > 0 and low[i] == "u" and low[i - 1] in ("q", "g") and (i + 1) < n and low[i + 1] in "eéií":
                i += 1
                continue
            start = i
            end = i + 1
            while end < n and _is_vowel(low[end]):
                prev_v = low[end - 1]
                curr_v = low[end]
                # Hiato: duas vogais fortes (ex: a-o em ca-os? não, ao é ditongo nasal/oral; e-a, o-a, a-e, e-o, o-e)
                # ou 'í'/'ú' tônico (ex: sa-í-da, pro-í-be, ba-ú)
                if curr_v in _ACCENTED_HIGH or prev_v in _ACCENTED_HIGH:
                    break
                if prev_v in _STRONG_VOWELS and curr_v in _STRONG_VOWELS:
                    pair_v = prev_v + curr_v
                    if pair_v not in ("ão", "ãe", "õe", "ao"):
                        break
                if prev_v == curr_v:
                    break
                # Ditongo crescente/decrescente permitido: V + (i/u) ou (i/u) + V
                end += 1
            nuclei.append((start, end))
            i = end
        else:
            i += 1

    if len(nuclei) <= 1:
        return [word]

    split_points: List[int] = []
    for k in range(len(nuclei) - 1):
        v1_start, v1_end = nuclei[k]
        v2_start, v2_end = nuclei[k + 1]
        cons_start = v1_end
        cons_end = v2_start
        cons = low[cons_start:cons_end]
        clen = len(cons)

        if clen == 0:
            # Hiato direto entre núcleos vocálicos
            split_at = v1_end
        elif clen == 1:
            # Consoante simples intervocálica vai para a sílaba seguinte (V-CV)
            split_at = cons_start
        elif clen == 2:
            # Exceções de prefixos fechados antes de l/r (ex: sub-li-nhar, sub-lo-car, ab-rup-to, sub-ro-gar)
            if cons_start in (2, 3) and low[:cons_start + 1] in ("sub", "sob") and cons in ("bl", "br"):
                split_at = cons_start + 1
            elif cons_start == 1 and low.startswith("abrup") and cons == "br":
                split_at = cons_start + 1
            elif cons in _INSEPARABLE_ONSETS:
                # Verifica 'qu'/'gu' já anexado antes de e/i
                split_at = cons_start
            elif cons in _SEPARABLE_PAIRS:
                split_at = cons_start + 1
            else:
                split_at = cons_start + 1
        else:
            # 3 ou mais consoantes entre núcleos (ex: ins-tru-ção, trans-for-ma-ção, subs-ti-tuir)
            last_two = cons[-2:]
            if last_two in _INSEPARABLE_ONSETS:
                split_at = cons_end - 2
            else:
                split_at = cons_end - 1

        # Protege 'qu'/'gu' caso o 'u' tenha sido tratado como consoante antes de e/i
        if split_at > 0 and split_at < n and low[split_at - 1] in ("q", "g") and low[split_at] == "u":
            split_at -= 1

        if split_at > 0 and (not split_points or split_at > split_points[-1]):
            split_points.append(split_at)

    syllables: List[str] = []
    prev = 0
    for sp in split_points:
        if sp > prev:
            syllables.append(word[prev:sp])
            prev = sp
    if prev < n:
        syllables.append(word[prev:])
    return syllables if syllables else [word]


def hyphenate_pt_br_word(
    word: str,
    min_len: int = 9,
    left_min: int = 3,
    right_min: int = 3,
    hyphen: str = "\u00ad",
) -> str:
    """
    Insere soft hyphens (`\\u00ad`) nos pontos silábicos válidos de uma palavra longa em PT-BR.
    Nunca hifeniza siglas (ALL CAPS), identificadores CamelCase ou termos técnicos em inglês.
    """
    if len(word) < min_len:
        return word
    if word.isupper():
        return word
    # Ignora CamelCase / identificadores técnicos (ex: ChatGPT, LangChain, DataFrameLoader)
    if any(ch.isupper() for ch in word[1:]):
        return word
    if word.lower() in _SKIP_TECH_WORDS:
        return word

    syls = syllabify_pt_br(word)
    if len(syls) <= 1:
        return word

    out_parts: List[str] = [syls[0]]
    pos = len(syls[0])
    total = len(word)
    for s in syls[1:]:
        rem = total - pos
        if pos >= left_min and rem >= right_min:
            out_parts.append(hyphen + s)
        else:
            out_parts.append(s)
        pos += len(s)
    return "".join(out_parts)


def insert_pt_br_soft_hyphens_in_html(
    html_text: str,
    min_len: int = 9,
    hyphen: str = "\u00ad",
) -> str:
    """
    Aplica hifenização silábica PT-BR com soft hyphens (`\\u00ad`) apenas nos nós de texto de uma
    string HTML, pulando integralmente tags (`<...>`) e qualquer conteúdo dentro de `<code>`, `<c>`,
    `<m>`, `.code-inline`, `.math-inline` ou URLs.
    """
    if not html_text or len(html_text) < min_len:
        return html_text

    tokens = _TAG_SPLIT_RE.split(html_text)
    skip_depth = 0
    out: List[str] = []

    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("<") and tok.endswith(">"):
            low_t = tok.lower()
            if low_t.startswith(("<code", "<c ", "<c>", "<m ", "<m>")) or "math-inline" in low_t or "code-inline" in low_t:
                if not low_t.endswith("/>"):
                    skip_depth += 1
            elif low_t.startswith(("</code", "</c>", "</m>")):
                skip_depth = max(0, skip_depth - 1)
            elif low_t.startswith("</span") and skip_depth > 0:
                skip_depth = max(0, skip_depth - 1)
            out.append(tok)
            continue

        if skip_depth > 0 or _URL_OR_EMAIL_RE.search(tok):
            out.append(tok)
            continue

        def _repl_word(m: re.Match) -> str:
            return hyphenate_pt_br_word(m.group(1), min_len=min_len, hyphen=hyphen)

        out.append(_WORD_RE.sub(_repl_word, tok))

    return "".join(out)
