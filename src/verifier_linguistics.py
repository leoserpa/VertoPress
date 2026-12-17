"""Validadores linguísticos e estruturais de texto PT-BR (anti-lusitanismo, HTML, invariância numérica/negação, referências e auto-enxugamento)."""
import html
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from .config import PT_PT_FORBIDDEN_REGEX, PT_PT_FORBIDDEN_WORDS, WORK_DIR


_PROTECTED_INLINE_RE = re.compile(r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>", re.IGNORECASE | re.DOTALL)


def _mask_protected_spans(text: str) -> Tuple[str, List[str]]:
    saved: List[str] = []

    def _hold(m: re.Match) -> str:
        idx = len(saved)
        saved.append(m.group(0))
        return f"\x00PROT{idx}\x00"

    return (_PROTECTED_INLINE_RE.sub(_hold, text), saved)


def _unmask_protected_spans(text: str, saved: List[str]) -> str:
    for idx, orig in enumerate(saved):
        text = text.replace(f"\x00PROT{idx}\x00", orig)
    return text


def check_and_fix_pt_br_text(text: str, auto_fix: bool = True) -> Tuple[str, List[str]]:
    """
    Analisa uma string traduzida contra vocabulário e construções gramaticais de Portugal (PT-PT),
    preservando intactos os blocos protegidos `<c>`, `<m>` e `<code>`.
    Se auto_fix=True, corrige automaticamente os termos diretos para Português do Brasil (PT-BR).
    """
    if not text:
        return ("", [])

    issues: List[str] = []
    masked, saved_spans = _mask_protected_spans(text)
    fixed = masked

    for pt_word, br_word in PT_PT_FORBIDDEN_WORDS.items():
        if not br_word:
            continue
        pattern = re.compile(rf"\b{re.escape(pt_word)}\b", re.IGNORECASE)
        if pattern.search(fixed):
            clean_replacement = br_word.split("/")[0].split("(")[0].strip()
            issues.append(f"Termo PT-PT detectado: '{pt_word}' -> substituir por PT-BR '{br_word}'")
            if auto_fix and pt_word != "rato":
                def _match_case(m: re.Match, repl: str = clean_replacement) -> str:
                    orig = m.group(0)
                    if orig.isupper():
                        return repl.upper()
                    if orig[0].isupper():
                        return repl.capitalize()
                    return repl
                fixed = pattern.sub(_match_case, fixed)

    for rx_str, msg in PT_PT_FORBIDDEN_REGEX:
        rx = re.compile(rx_str, re.IGNORECASE)
        if rx.search(fixed):
            issues.append(f"Construção sintática PT-PT detectada: {msg}")

    return (_unmask_protected_spans(fixed, saved_spans), issues)


_ALLOWED_PAIRED_TAGS = ("b", "i", "u", "s", "del", "sup", "sub", "code", "span")
_TAG_TOKEN_RE = re.compile(r"<(/?)(b|i|u|s|del|sup|sub|code|span)(?:\s+[^>]*)?>", re.IGNORECASE)


def check_and_fix_html_tag_balance(text: str, auto_fix: bool = True) -> Tuple[str, List[str]]:
    """
    Verifica se todas as tags HTML inline de formatação (<b>, <i>, <u>, <sup>, <sub>, <code>, <span>)
    estão perfeitamente balanceadas. Se auto_fix=True, fecha tags abertas e remove fechamentos órfãos.
    """
    if not text or "<" not in text:
        return (text or "", [])

    issues: List[str] = []
    stack: List[str] = []
    out_parts: List[str] = []
    last_idx = 0

    for m in _TAG_TOKEN_RE.finditer(text):
        out_parts.append(text[last_idx:m.start()])
        last_idx = m.end()
        is_close = (m.group(1) == "/")
        tname = m.group(2).lower()
        full_tag = m.group(0)

        if not is_close:
            stack.append(tname)
            out_parts.append(full_tag)
        else:
            if stack and stack[-1] == tname:
                stack.pop()
                out_parts.append(full_tag)
            elif tname in stack:
                # Fecha tags intermediárias desalinhadas antes de fechar tname
                issues.append(f"Tag </{tname}> desalinhada com <{stack[-1]}>")
                if auto_fix:
                    while stack and stack[-1] != tname:
                        top = stack.pop()
                        out_parts.append(f"</{top}>")
                    if stack and stack[-1] == tname:
                        stack.pop()
                        out_parts.append(f"</{tname}>")
                else:
                    out_parts.append(full_tag)
            else:
                issues.append(f"Tag de fechamento órfã </{tname}> removida")
                if not auto_fix:
                    out_parts.append(full_tag)

    out_parts.append(text[last_idx:])
    if stack:
        for unclosed in reversed(stack):
            issues.append(f"Tag <{unclosed}> não fechada no fim do bloco")
            if auto_fix:
                out_parts.append(f"</{unclosed}>")

    final_str = "".join(out_parts) if auto_fix else text
    # Regra 2.2 AGENTS.md: <span style="...color:..."> deve ser sempre a tag mais interna dentro de <b>/<i>/<u>/<s>
    _outer_span_rx = re.compile(
        r'(<span\s+style="[^"]*color:[^"]*">)\s*(<(?:b|i|u|s)>)(.*?)(</(?:b|i|u|s)>)\s*(</span>)',
        re.IGNORECASE | re.DOTALL,
    )
    if _outer_span_rx.search(final_str):
        issues.append("Tag <span style=\"color:...\"> externa a <b>/<i>/<u>/<s> reordenada para a posição mais interna")
        if auto_fix:
            for _ in range(2):
                final_str = _outer_span_rx.sub(r"\2\1\3\5\4", final_str)

    return (final_str, issues)


_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_/#])(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)(?![A-Za-z0-9_])")
_NUMBER_WORDS_PT = {
    "1": ("um", "uma", "primeiro", "primeira"),
    "2": ("dois", "duas", "segundo", "segunda", "ambos", "ambas"),
    "3": ("três", "terceiro", "terceira"),
    "4": ("quatro", "quarto", "quarta"),
    "5": ("cinco", "quinto", "quinta"),
    "6": ("seis", "sexto", "sexta"),
    "7": ("sete", "sétimo", "sétima"),
    "8": ("oito", "oitavo", "oitava"),
    "9": ("nove", "nono", "nona"),
    "10": ("dez", "décimo", "décima"),
}


def _normalize_numeric_token(tok: str) -> str:
    """
    Normaliza números entre formato EN ('1,250,307', '3.14') e PT-BR ('1.250.307', '3,14')
    preservando separadores decimais ('3.14' e '3,14' -> '3.14') para detectar corrupção como '3.14' -> '314'.
    """
    t = tok.strip()
    # Separador de milhar explícito (ex: 1,250,307 ou 1.250.307 ou 1,250.50 ou 1.250,50)
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", t) or re.fullmatch(r"\d{1,3}(?:\.\d{3})+", t):
        return re.sub(r"[.,]", "", t)
    if "," in t and "." in t:
        # O último separador é o decimal; o anterior é milhar
        if t.rfind(",") > t.rfind("."):
            return t.replace(".", "").replace(",", ".")
        return t.replace(",", "")
    if "," in t:
        return t.replace(",", ".")
    return t


_SIGNED_NEG_NUM_RE = re.compile(
    r"(?:^|(?<=[\s(\[=:<>]))[-−](?:(?:US\$|\$|€|£)\s*)?(\d+(?:[.,]\d+)?)(?![0-9]|[.,][0-9])"
)
_TRN_SIGNED_NEG_NUM_RE = re.compile(
    r"(?:^|(?<=[\s(\[=:<>]))[-−–](?:(?:US\$|R\$|\$|€|£)\s*)?(\d+(?:[.,]\d+)?)(?![0-9]|[.,][0-9])"
)
_VERBAL_NEG_NUM_CONTEXT_RE = re.compile(r"\b(?:menos|negativ[oa]s?)\b", re.IGNORECASE)


def check_numeric_invariance(source_text: str, translated_text: str) -> List[str]:
    """
    Verifica se todos os números relevantes do texto original em inglês (anos, porcentagens, métricas, contagens),
    seus sinais negativos (`-2.9%`), ordens de grandeza (`million`/`billion`/`trillion`) e moedas (`$` vs `R$`)
    estão preservados no texto traduzido em PT-BR (aceitando localização '1,250,307' -> '1.250.307'
    e numerais por extenso de 1 a 10).
    """
    if not source_text or not translated_text:
        return []

    # Remove tags protegidas (<c>, <m>, <code>) e tags HTML antes de extrair números
    clean_src = _PROTECTED_INLINE_RE.sub(" ", source_text)
    clean_src = re.sub(r"<[^>]+>", " ", clean_src)
    clean_trn = _PROTECTED_INLINE_RE.sub(" ", translated_text)
    clean_trn = re.sub(r"<[^>]+>", " ", clean_trn)

    warnings: List[str] = []
    src_nums = _NUM_TOKEN_RE.findall(clean_src)
    if src_nums:
        trn_nums_norm = {_normalize_numeric_token(x) for x in _NUM_TOKEN_RE.findall(clean_trn)}
        trn_lower = clean_trn.lower()
        missing: List[str] = []

        for s_num in src_nums:
            norm = _normalize_numeric_token(s_num)
            if not norm:
                continue
            if norm in trn_nums_norm or s_num in clean_trn:
                continue
            # Verifica se número de 1 a 10 foi escrito por extenso
            if norm in _NUMBER_WORDS_PT and any(re.search(rf"\b{w}\b", trn_lower) for w in _NUMBER_WORDS_PT[norm]):
                continue
            missing.append(s_num)

        if missing:
            warnings.append(f"Números do original ausentes na tradução: {missing}")

    # 2. Preservação de sinal negativo explícito (ex.: '-2.9%' -> '2,9%', '-$250K' -> 'US$ 250 mil' sem sinal negativo)
    src_neg_mags = _SIGNED_NEG_NUM_RE.findall(clean_src)
    if src_neg_mags:
        trn_neg_norms = {_normalize_numeric_token(x) for x in _TRN_SIGNED_NEG_NUM_RE.findall(clean_trn)}
        has_verbal_neg = bool(_VERBAL_NEG_NUM_CONTEXT_RE.search(clean_trn))
        lost_signs: List[str] = []
        for raw_mag in src_neg_mags:
            norm_mag = _normalize_numeric_token(raw_mag)
            if not norm_mag or norm_mag in ("0", "0.0", "0.00"):
                continue
            if norm_mag not in trn_neg_norms and not has_verbal_neg:
                lost_signs.append(f"-{raw_mag}")
        if lost_signs:
            warnings.append(f"Sinal negativo do original perdido na tradução: {lost_signs}")

    # 3. Inversão de escala ('billion' <-> 'milhão', 'trillion' <-> 'bilhão')
    src_has_b = bool(re.search(r"\bbillions?\b|\$\s*\d+(?:[.,]\d+)?\s*B\b", clean_src, re.IGNORECASE))
    src_has_m = bool(re.search(r"\bmillions?\b|\$\s*\d+(?:[.,]\d+)?\s*M\b", clean_src, re.IGNORECASE))
    src_has_t = bool(re.search(r"\btrillions?\b|\$\s*\d+(?:[.,]\d+)?\s*T\b", clean_src, re.IGNORECASE))
    trn_has_b = bool(re.search(r"\bbilh(?:ão|ões)\b|\b\d+(?:[.,]\d+)?\s*bi\b|\$\s*\d+(?:[.,]\d+)?\s*B\b", clean_trn, re.IGNORECASE))
    trn_has_m = bool(re.search(r"\bmilh(?:ão|ões)\b|\b\d+(?:[.,]\d+)?\s*mi\b|\$\s*\d+(?:[.,]\d+)?\s*M\b", clean_trn, re.IGNORECASE))
    trn_has_t = bool(re.search(r"\btrilh(?:ão|ões)\b|\$\s*\d+(?:[.,]\d+)?\s*T\b", clean_trn, re.IGNORECASE))

    if src_has_b and not src_has_m and trn_has_m and not trn_has_b:
        warnings.append("Escala numérica invertida: original usa 'billion/B', mas a tradução usou 'milhão/milhões'")
    elif src_has_m and not src_has_b and trn_has_b and not trn_has_m:
        warnings.append("Escala numérica invertida: original usa 'million/M', mas a tradução usou 'bilhão/bilhões'")
    elif src_has_t and not src_has_b and trn_has_b and not trn_has_t:
        warnings.append("Escala numérica invertida: original usa 'trillion/T', mas a tradução usou 'bilhão/bilhões'")

    # 4. Conversão indevida de dólar ($ / USD) para Real (R$)
    if (
        (re.search(r"\$\s*\d", clean_src) or re.search(r"\bUSD\b", clean_src))
        and not re.search(r"\b(?:R\$|BRL|reais|real\s+brasileiro)\b", clean_src, re.IGNORECASE)
        and re.search(r"\bR\$\s*\d", clean_trn)
    ):
        warnings.append("Moeda original ('$/USD') convertida indevidamente para 'R$'")

    return warnings


_EN_NEGATION_RE = re.compile(r"\b(?:not|never|cannot|can't|don't|doesn't|didn't|won't|shouldn't|mustn't|without|no|none|neither)\b", re.IGNORECASE)
_EN_BENIGN_NEGATION_IDIOM_RE = re.compile(
    r"\b(?:not\s+only|whether\s+or\s+not|or\s+not\b|no\s+matter|no\s+(?:more|less|fewer|later)\s+than)\b",
    re.IGNORECASE,
)
_PT_NEGATION_RE = re.compile(
    r"\b(?:não|nunca|jamais|tampouco|sequer|sem|nenhum|nenhuma|nem|nada|ninguém|inexistente|ausente|ausentes|"
    r"livre\s+de|impossível|incapaz|incapazes|evitar|evite|evita|evitam|evitando|impede|impedem|impedir|"
    r"proibido|proibida|proibidos|proibidas|falta|faltar|deix(?:a|am|ou|aram|ar)\s+de|"
    r"dispens(?:a|am|ando|ar)|isent[oa]s?|inválid[oa]s?|incorret[oa]s?|indisponíve(?:l|is)|inviáve(?:l|is)|"
    r"desnecessári[oa]s?)\b",
    re.IGNORECASE,
)
_NEG_SENT_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|vs|dr|mr|mrs|ms|prof|fig|no|inc|ltd|corp|u\.s|u\.k|etc|al|vol|ch|sec|st|jr|sr)\.",
    re.IGNORECASE,
)


def _split_sentences_preserving_words(text: str) -> List[str]:
    masked = _NEG_SENT_ABBREV_RE.sub(lambda m: m.group(0)[:-1] + "\x00", text)
    masked = re.sub(r"(\d)\.(\d)", lambda m: f"{m.group(1)}\x00{m.group(2)}", masked)
    raw_parts = re.split(r"[.!?]+(?:\s+|$)", masked)
    return [p.replace("\x00", ".").strip() for p in raw_parts if len(p.split()) >= 3]


def _check_single_pair_negation(src_seg: str, trn_seg: str) -> Optional[str]:
    scrubbed_src = _EN_BENIGN_NEGATION_IDIOM_RE.sub(" ", src_seg)
    en_negs = _EN_NEGATION_RE.findall(scrubbed_src)
    if not en_negs:
        return None
    if not _PT_NEGATION_RE.search(trn_seg):
        return (
            f"Possível perda de negação: original contém {sorted(set(w.lower() for w in en_negs))}, "
            "mas a tradução não contém marcador de negação em PT-BR."
        )
    return None


def check_negation_invariance(source_text: str, translated_text: str) -> List[str]:
    """
    Detecta perda de negação explícita ('not', 'never', 'without', 'cannot') tanto em blocos curtos (<= 35 palavras)
    quanto **sentença por sentença** em parágrafos longos (> 35 palavras) quando o número de sentenças é preservado,
    com fallback em nível de parágrafo caso todas as negações desapareçam.
    """
    if not source_text or not translated_text:
        return []
    clean_src = re.sub(r"<[^>]+>", " ", _PROTECTED_INLINE_RE.sub(" ", source_text)).strip()
    clean_trn = re.sub(r"<[^>]+>", " ", _PROTECTED_INLINE_RE.sub(" ", translated_text)).strip()
    src_words = clean_src.split()
    if len(src_words) < 3:
        return []

    if len(src_words) <= 35:
        hit = _check_single_pair_negation(clean_src, clean_trn)
        return [hit] if hit else []

    src_sents = _split_sentences_preserving_words(clean_src)
    trn_sents = _split_sentences_preserving_words(clean_trn)
    if len(src_sents) >= 2 and len(src_sents) == len(trn_sents):
        issues: List[str] = []
        for s_en, s_pt in zip(src_sents, trn_sents):
            hit = _check_single_pair_negation(s_en, s_pt)
            if hit:
                issues.append(hit)
        return issues

    # Fallback conservador quando sentenças foram fundidas/divididas: alerta só se o parágrafo inteiro perdeu toda negação
    hit = _check_single_pair_negation(clean_src, clean_trn)
    return [hit] if hit else []


_INLINE_MATH_SYMBOLS = frozenset("∑∏∫√∞≈≠≤≥±∂∇∈∉∀∃αβγδεθλμρστφωΔΣΩ")
_INLINE_MATH_CALL_RE = re.compile(
    r"(?<![A-Za-z0-9_])((?:Var|Cov|[PpQqfgFhHG])\([^()\n]{1,18}\)|(?:Var|Cov|E)\[[^\[\]\n]{1,18}\])"
)
_INLINE_MATH_ARG_TOKEN_RE = re.compile(r"^(?:[A-Za-zα-ωΑ-Ω](?:_[A-Za-z0-9]{1,2}|[0-9]{0,2})?|\d+)$")
_INLINE_MATH_SUBSCRIPT_RE = re.compile(
    r"(?<![A-Za-z0-9_/.])([A-Za-zα-ωΑ-Ω]_[A-Za-z0-9]{1,2})(?![A-Za-z0-9_])"
)


def _strip_protected_and_html(text: str) -> str:
    clean = re.sub(r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    return re.sub(r"<[^>]+>", " ", clean)


def _extract_inline_math_calls(clean_text: str) -> List[str]:
    found: List[str] = []
    for m in _INLINE_MATH_CALL_RE.finditer(clean_text):
        expr = m.group(1)
        open_idx = expr.find("(") if "(" in expr else expr.find("[")
        inner = expr[open_idx + 1:-1].strip()
        if not inner:
            continue
        tokens = [t for t in re.split(r"[\s,|+\-;]+", inner) if t]
        if not (1 <= len(tokens) <= 4):
            continue
        if all(_INLINE_MATH_ARG_TOKEN_RE.fullmatch(t) for t in tokens):
            found.append(expr)
    return found


def check_inline_math_invariance(source_text: str, translated_text: str) -> List[str]:
    """
    Audita a preservação de notação matemática solta em prosa (fora de tags `<c>`/`<m>`):
    - Símbolos matemáticos e gregos Unicode (`∑`, `∫`, `√`, `≤`, `≥`, `α`, `β`, `σ`, `λ`, etc.)
    - Expressões funcionais/probabilísticas curtas (`P(A|B)`, `f(x)`, `E[R_t]`, `Var(X)`)
    - Variáveis com subscrito simples (`R_f`, `w_i`, `x_t`, `β_1`)
    Evita tradução indevida de variáveis matemáticas em blocos de texto comum.
    """
    if not source_text or not translated_text:
        return []

    clean_src = _strip_protected_and_html(source_text)
    clean_trn = _strip_protected_and_html(translated_text)
    warnings: List[str] = []

    missing_syms = sorted({ch for ch in clean_src if ch in _INLINE_MATH_SYMBOLS and ch not in clean_trn})
    if missing_syms:
        warnings.append(f"Símbolos matemáticos do original ausentes na tradução: {missing_syms}")

    compact_trn = re.sub(r"\s+", "", clean_trn)
    missing_exprs: List[str] = []
    seen_exprs: set[str] = set()
    for expr in _extract_inline_math_calls(clean_src):
        compact_expr = re.sub(r"\s+", "", expr)
        if compact_expr in seen_exprs:
            continue
        seen_exprs.add(compact_expr)
        if compact_expr not in compact_trn:
            missing_exprs.append(expr)
    if missing_exprs:
        warnings.append(f"Expressões matemáticas do original alteradas/ausentes na tradução: {missing_exprs}")

    missing_subs: List[str] = []
    seen_subs: set[str] = set()
    for m in _INLINE_MATH_SUBSCRIPT_RE.finditer(clean_src):
        sub = m.group(1)
        if sub in seen_subs:
            continue
        seen_subs.add(sub)
        if sub not in clean_trn:
            missing_subs.append(sub)
    if missing_subs:
        warnings.append(f"Variáveis matemáticas com subscrito alteradas/ausentes na tradução: {missing_subs}")

    return warnings


_EN_XREF_RE = re.compile(
    r"\b(figure|fig\.?|table|section|sec\.?|listing|chapter|chap\.?)\s+(\d+(?:\.\d+)*[a-z]?)\b",
    re.IGNORECASE,
)
_XREF_PT_EXPECT: Dict[str, Tuple[str, ...]] = {
    "figure": ("figura", "fig"),
    "fig": ("figura", "fig"),
    "table": ("tabela", "tab", "quadro"),
    "section": ("seção", "secao", "sec"),
    "sec": ("seção", "secao", "sec"),
    "listing": ("listagem", "código", "codigo"),
    "chapter": ("capítulo", "capitulo", "cap"),
    "chap": ("capítulo", "capitulo", "cap"),
}


_UNTRANSLATED_STRUCT_XREF_RE = re.compile(
    r"\b(figure|table|chapter|section|appendix|listing)\s+(\d+(?:\.\d+)*|[A-Z]\b)",
    re.IGNORECASE,
)
_STRUCT_NOUN_PT_MAP = {
    "figure": "figura",
    "table": "tabela",
    "chapter": "capítulo",
    "section": "seção",
    "appendix": "apêndice",
    "listing": "listagem",
}
_EN_FUNCTION_LEAK_RE = re.compile(
    r"\b(the|and|with|from|that|this|which|however|between|instead|through|without|within|because|although|while|where|when|these|those)\b",
    re.IGNORECASE,
)


def check_english_word_leaks_in_pt_br(
    source_text: str,
    translated_text: str,
    auto_fix: bool = False,
) -> Tuple[str, List[str]]:
    """
    Detector determinístico (custo zero de IA) de palavras inglesas vazadas no meio de frases em PT-BR:
    1. Auto-corrige substantivos estruturais não traduzidos seguidos de número ('figure 6.17' -> 'figura 6.17',
       'table 2.1' -> 'tabela 2.1', 'chapter 3' -> 'capítulo 3', 'section 4.2' -> 'seção 4.2') fora de código e citações.
    2. Alerta caso 2+ stopwords funcionais exclusivas do inglês ('the', 'and', 'which', 'however', 'between', 'instead'...)
       apareçam fora de tags <c>/<m>/<code>, URLs e títulos bibliográficos entre aspas.
    """
    if not translated_text or translated_text in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
        return (translated_text or "", [])

    issues: List[str] = []
    cur = translated_text

    # Divide preservando tags <c>, <m>, <code> e tags HTML
    tag_split_rx = re.compile(r"(<c\b[^>]*>.*?</c>|<m\b[^>]*>.*?</m>|<code\b[^>]*>.*?</code>|<[^>]+>)", re.IGNORECASE | re.DOTALL)
    parts = tag_split_rx.split(cur)
    fixed_parts: List[str] = []

    for part in parts:
        if not part or part.startswith("<"):
            fixed_parts.append(part)
            continue
        seg = part
        if _UNTRANSLATED_STRUCT_XREF_RE.search(seg):
            def _repl_struct(m: re.Match) -> str:
                noun_en = m.group(1)
                num_part = m.group(2)
                pt_noun = _STRUCT_NOUN_PT_MAP.get(noun_en.lower(), noun_en)
                if noun_en[0].isupper():
                    pt_noun = pt_noun[0].upper() + pt_noun[1:]
                return f"{pt_noun}\u00a0{num_part}"

            new_seg = _UNTRANSLATED_STRUCT_XREF_RE.sub(_repl_struct, seg)
            if new_seg != seg:
                issues.append("Referência estrutural em inglês ('figure/table/chapter X') convertida para PT-BR")
                if auto_fix:
                    seg = new_seg
        fixed_parts.append(seg)

    if auto_fix:
        cur = "".join(fixed_parts)

    # Para checagem de stopwords inglesas, remove blocos de código, matemática, URLs e títulos de artigos entre aspas
    stripped = re.sub(r"<[cm]\b[^>]*>.*?</[cm]>", " ", cur, flags=re.IGNORECASE | re.DOTALL)
    stripped = re.sub(r"<code\b[^>]*>.*?</code>", " ", stripped, flags=re.IGNORECASE | re.DOTALL)
    stripped = re.sub(r"<[^>]+>", " ", stripped)
    stripped = re.sub(r"https?://\S+", " ", stripped)
    stripped = re.sub(r"“[^”]+”|\"[^\"]+\"", " ", stripped)

    leaked_words = [m.group(0).lower() for m in _EN_FUNCTION_LEAK_RE.finditer(stripped)]
    if len(leaked_words) >= 2:
        issues.append(f"Possível vazamento de palavras funcionais em inglês no meio da frase em PT-BR: {sorted(set(leaked_words))}")

    return (cur, issues)

def check_cross_reference_consistency(source_text: str, translated_text: str) -> List[str]:
    """
    Auditor de Consistência de Referências Cruzadas (Figura X.Y / Tabela X.Y / Seção X.Y / Listagem X.Y / Capítulo X):
    Verifica se todas as referências numeradas no inglês foram preservadas com o número exato e o substantivo
    correspondente em Português do Brasil.
    """
    if not source_text or not translated_text:
        return []
    clean_src = re.sub(r"<[^>]+>", " ", source_text)
    clean_trn = re.sub(r"<[^>]+>", " ", translated_text).lower()
    issues: List[str] = []
    for m in _EN_XREF_RE.finditer(clean_src):
        kind_raw = m.group(1).lower().rstrip(".")
        num_str = m.group(2).lower()
        pt_nouns = _XREF_PT_EXPECT.get(kind_raw, ())
        if not pt_nouns:
            continue
        pattern = rf"\b(?:{'|'.join(pt_nouns)})\.?\s+{re.escape(num_str)}\b"
        if not re.search(pattern, clean_trn):
            issues.append(
                f"Referência cruzada '{m.group(0)}' ausente ou divergente na tradução (esperado '{pt_nouns[0]} {num_str}')."
            )
    return issues


_STITCH_DUP_2LETTER_WORDS = {
    "de", "da", "do", "em", "no", "na", "ao", "os", "as", "um", "se", "ou", "às",
}
_MASC_SG_DETERMINERS = {"um", "do", "no", "pelo", "deste", "desse", "neste", "nesse", "este", "esse", "novo", "outro"}
_FEM_SG_DETERMINERS = {"uma", "da", "na", "pela", "desta", "dessa", "nesta", "nessa", "esta", "essa", "nova", "outra"}
_COMMON_FEM_SG_NOUNS = {
    "estrutura", "arquitetura", "estratégia", "carteira", "análise", "métrica", "tabela", "figura",
    "camada", "política", "janela", "árvore", "rede", "matriz", "lista", "fila", "memória", "taxa",
    "curva", "função", "abordagem", "etapa", "fase", "regra", "ferramenta", "saída", "entrada",
}
_COMMON_MASC_SG_NOUNS = {
    "arcabouço", "modelo", "sistema", "agente", "fluxo", "banco", "gráfico", "cálculo", "risco",
    "retorno", "índice", "método", "algoritmo", "vetor", "estado", "conjunto", "processo", "relatório",
    "parâmetro", "limite", "ambiente", "repositório", "mecanismo", "pipeline",
}


def _is_unambiguously_fem_sg_noun(word_low: str) -> bool:
    if word_low in _COMMON_FEM_SG_NOUNS:
        return True
    if word_low.endswith("s") or len(word_low) < 5:
        return False
    if word_low in {"coração", "personagem"}:
        return False
    return word_low.endswith(("ção", "são", "dade", "tude", "agem"))


def _is_unambiguously_masc_sg_noun(word_low: str) -> bool:
    if word_low in _COMMON_MASC_SG_NOUNS:
        return True
    if word_low.endswith("s") or len(word_low) < 6:
        return False
    return word_low.endswith("mento")


def check_cross_page_stitch_continuity(
    blocks: List[Dict[str, Any]],
    auto_fix: bool = True,
) -> List[Dict[str, Any]]:
    """
    Valida a continuidade sintática e lexical entre pares de blocos costurados na virada de página/coluna
    (`cross_page_stitch`: `sentence_start_on_prev_page` -> `sentence_end_on_next_page`):
    - Detecta e remove palavra ou preposição de 2+ letras repetida na fronteira (`de` + `de`, `dados` + `dados`).
    - Detecta e remove ponto final precoce no fim da página anterior quando o original não encerrava sentença.
    - Detecta e corrige inicial maiúscula indevida no meio da frase continuada na página seguinte (preservando nomes próprios).
    - Sinaliza discordância de gênero entre artigo/determinante no fim da página N e substantivo no topo da página N+1.
    """
    by_id: Dict[str, Dict[str, Any]] = {b["id"]: b for b in blocks if b.get("id")}
    warnings: List[Dict[str, Any]] = []

    for b in blocks:
        stitch = b.get("cross_page_stitch")
        if not isinstance(stitch, dict) or stitch.get("role") not in (
            "head_on_prev_page",
            "sentence_start_on_prev_page",
            "sentence_start_on_prev_column",
        ):
            continue
        next_id = stitch.get("continues_to_block_id")
        next_b = by_id.get(next_id or "")
        if not next_b:
            continue

        t1 = (b.get("translated_text") or "").strip()
        t2 = (next_b.get("translated_text") or "").strip()
        if not t1 or not t2 or t1 in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]") or t2 in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
            warnings.append({
                "head_id": b["id"],
                "tail_id": next_b["id"],
                "kind": "missing_half",
                "auto_fixed": False,
                "issue": "Uma das metades da frase dividida entre páginas está sem tradução.",
            })
            continue

        s1_plain = re.sub(r"<[^>]+>", "", str(b.get("source_text") or "")).strip()
        s2_plain = re.sub(r"<[^>]+>", "", str(next_b.get("source_text") or "")).strip()

        # 1) Ponto final precoce no bloco anterior (quando o inglês não terminava frase e a continuação segue a mesma oração)
        t1_plain = re.sub(r"<[^>]+>", "", t1).strip()
        if (
            s1_plain
            and not s1_plain.endswith((".", "!", "?", ":", ";"))
            and t1_plain.endswith(".")
            and not t1_plain.endswith("...")
            and (not s2_plain or s2_plain[0].islower())
        ):
            if auto_fix:
                t1 = re.sub(r"\.(?=(?:</[^>]+>)*\s*$)", "", t1, count=1).strip()
                b["translated_text"] = t1
            warnings.append({
                "head_id": b["id"],
                "tail_id": next_b["id"],
                "kind": "premature_terminal_period",
                "auto_fixed": auto_fix,
                "issue": f"Ponto final precoce no fim de {b['id']} antes da continuação em {next_b['id']}.",
            })

        # 2) Palavra ou preposição repetida na fronteira (`de` + `de`, `em` + `em`, `dados` + `dados`)
        w1_list = re.sub(r"<[^>]+>", "", t1).split()
        w2_list = re.sub(r"<[^>]+>", "", t2).split()
        if w1_list and w2_list:
            last_w = w1_list[-1].strip(".,;:!?\"'“”()").lower()
            first_w = w2_list[0].strip(".,;:!?\"'“”()").lower()
            if (len(last_w) >= 3 or last_w in _STITCH_DUP_2LETTER_WORDS) and last_w == first_w:
                if auto_fix:
                    t2 = re.sub(
                        rf"^(\s*(?:<[^>]+>\s*)*){re.escape(w2_list[0])}\s+",
                        r"\1",
                        t2,
                        count=1,
                    )
                    next_b["translated_text"] = t2
                    w2_list = re.sub(r"<[^>]+>", "", t2).split()
                warnings.append({
                    "head_id": b["id"],
                    "tail_id": next_b["id"],
                    "kind": "duplicate_boundary_word",
                    "duplicate_boundary_word": last_w,
                    "auto_fixed": auto_fix,
                    "issue": f"Palavra repetida '{last_w}' na virada entre {b['id']} e {next_b['id']}.",
                })

        # 3) Inicial maiúscula indevida no meio da frase continuada na página seguinte
        t1_plain_now = re.sub(r"<[^>]+>", "", t1).strip()
        if (
            w2_list
            and t1_plain_now
            and not t1_plain_now.endswith((".", "!", "?", ":"))
            and (not s2_plain or s2_plain[0].islower())
        ):
            raw_first_tok = w2_list[0].strip("(\"“'‘[")
            if re.match(r"^[A-ZÀ-Ý][a-zà-ÿ]{2,}$", raw_first_tok):
                src_cap_words = set(re.findall(r"\b[A-Z][A-Za-z0-9_]+\b", f"{s1_plain} {s2_plain}"))
                if raw_first_tok not in src_cap_words and not t2.lstrip().startswith(("<c ", "<m ", "<code>")):
                    lowered_tok = raw_first_tok[0].lower() + raw_first_tok[1:]
                    if auto_fix:
                        t2 = re.sub(
                            rf"^(\s*(?:<[^>]+>\s*)*[\"“'‘(\[]*){re.escape(raw_first_tok)}\b",
                            rf"\1{lowered_tok}",
                            t2,
                            count=1,
                        )
                        next_b["translated_text"] = t2
                        w2_list = re.sub(r"<[^>]+>", "", t2).split()
                    warnings.append({
                        "head_id": b["id"],
                        "tail_id": next_b["id"],
                        "kind": "spurious_mid_sentence_caps",
                        "auto_fixed": auto_fix,
                        "issue": f"Inicial maiúscula indevida '{raw_first_tok}' na continuação de frase em {next_b['id']}.",
                    })

        # 4) Discordância de gênero entre determinante final de t1 e substantivo inicial de t2
        if w1_list and w2_list:
            det_low = w1_list[-1].strip(".,;:!?\"'“”()").lower()
            noun_low = w2_list[0].strip(".,;:!?\"'“”()").lower()
            if (det_low in _MASC_SG_DETERMINERS and _is_unambiguously_fem_sg_noun(noun_low)) or (
                det_low in _FEM_SG_DETERMINERS and _is_unambiguously_masc_sg_noun(noun_low)
            ):
                warnings.append({
                    "head_id": b["id"],
                    "tail_id": next_b["id"],
                    "kind": "gender_number_mismatch",
                    "auto_fixed": False,
                    "issue": (
                        f"Discordância gramatical na virada de página entre '{w1_list[-1]}' ({b['id']}) "
                        f"e '{w2_list[0]}' ({next_b['id']})."
                    ),
                })

    return warnings


_TIGHTEN_RULES: List[Tuple[re.Pattern, str, str]] = [
    (re.compile(r"\bpor meio de\b", re.IGNORECASE), "via", "por meio de -> via"),
    (re.compile(r"\bpor meio do\b", re.IGNORECASE), "pelo", "por meio do -> pelo"),
    (re.compile(r"\bpor meio da\b", re.IGNORECASE), "pela", "por meio da -> pela"),
    (re.compile(r"\bcom o objetivo de\b", re.IGNORECASE), "para", "com o objetivo de -> para"),
    (re.compile(r"\ba fim de\b", re.IGNORECASE), "para", "a fim de -> para"),
    (re.compile(r"\bno sentido de\b", re.IGNORECASE), "para", "no sentido de -> para"),
    (re.compile(r"\bde maneira a\b", re.IGNORECASE), "para", "de maneira a -> para"),
    (re.compile(r"\bde modo a\b", re.IGNORECASE), "para", "de modo a -> para"),
    (re.compile(r"\bde forma a\b", re.IGNORECASE), "para", "de forma a -> para"),
    (re.compile(r"\bcom a finalidade de\b", re.IGNORECASE), "para", "com a finalidade de -> para"),
    (re.compile(r"\bcom o intuito de\b", re.IGNORECASE), "para", "com o intuito de -> para"),
    (re.compile(r"\bno que diz respeito ao\b", re.IGNORECASE), "quanto ao", "no que diz respeito ao -> quanto ao"),
    (re.compile(r"\bno que diz respeito à\b", re.IGNORECASE), "quanto à", "no que diz respeito à -> quanto à"),
    (re.compile(r"\bno que diz respeito a\b", re.IGNORECASE), "quanto a", "no que diz respeito a -> quanto a"),
    (re.compile(r"\bé importante notar que\b", re.IGNORECASE), "note que", "é importante notar que -> note que"),
    (re.compile(r"\bé importante observar que\b", re.IGNORECASE), "observe que", "é importante observar que -> observe que"),
    (re.compile(r"\bdevido ao fato de que\b", re.IGNORECASE), "porque", "devido ao fato de que -> porque"),
    (re.compile(r"\bpelo fato de que\b", re.IGNORECASE), "porque", "pelo fato de que -> porque"),
    (re.compile(r"\bComponente de armazenamento:\s*", re.IGNORECASE), "Armazenamento: ", "Componente de armazenamento -> Armazenamento"),
    (re.compile(r"\bcomponentes de interação para\b", re.IGNORECASE), "interação para", "componentes de interação para -> interação para"),
    (re.compile(r"\bpara a continuidade contextual\b", re.IGNORECASE), "p/ continuidade contextual", "para a -> p/"),
    (re.compile(r"\bbase de conhecimento\b", re.IGNORECASE), "base de conhec.", "base de conhecimento -> base de conhec."),
]


def auto_tighten_over_compressed_text(
    text: str,
    max_chars: Optional[int] = None,
) -> Tuple[str, List[str]]:
    """
    Auto-Compactador Linguístico Guiado pelo Simulador (Typesetting-Guided Tightener):
    Quando um bloco traduzido excede o orçamento de caracteres (`max_chars`) e cai no Tier 3 (<85% da fonte),
    aplica substituições editoriais concisas e determinísticas apenas em prosa (fora de `<c>`, `<m>` e `<code>`).
    """
    if not text:
        return text, []
    curr, saved_spans = _mask_protected_spans(text)
    applied: List[str] = []
    for pat, repl, desc in _TIGHTEN_RULES:
        unmasked_now = _unmask_protected_spans(curr, saved_spans)
        plain_len = len(re.sub(r"<[^>]+>", "", unmasked_now).strip())
        if max_chars is not None and plain_len <= max_chars:
            break
        new_curr = pat.sub(repl, curr)
        if new_curr != curr:
            curr = new_curr
            applied.append(desc)
    return _unmask_protected_spans(curr, saved_spans), applied


_UI_ACTION_CONTEXT_RE = re.compile(
    r"\b(botão|botões|menu|aba|abas|opção|opções|clicar|clique|selecionar|selecione|campo|painel|figura|tela)\b",
    re.IGNORECASE,
)
_EMPHASIZED_UI_LABEL_RE = re.compile(
    r"<b>([^<>]{2,40})</b>|“([^”<>]{2,40})”|\"([^\"<>]{2,40})\""
)


_UI_LABEL_NON_BOLD_TAG_RE = re.compile(r"<(?!/?b>)[^<>]+>", re.IGNORECASE)
_UI_LABEL_PLACEHOLDER_RE = re.compile(r"\x00UI[PT]\d+\x00")


def _mask_for_ui_labels(text: str) -> Tuple[str, List[str]]:
    """
    Mascara tokens protegidos (`<c>`, `<m>`, `<code>`) como `\\x00UIP{n}\\x00` e as demais tags HTML
    (exceto `<b>`/`</b>`) como `\\x00UIT{n}\\x00`, para que a busca de rótulos de UI destacados
    nunca case aspas de atributos (`style="..."`, `id="c1"`) nem literais dentro de código protegido.
    """
    saved: List[str] = []

    def _hold(kind: str):
        def _inner(m: re.Match) -> str:
            saved.append(m.group(0))
            return f"\x00UI{kind}{len(saved) - 1}\x00"
        return _inner

    masked = _PROTECTED_INLINE_RE.sub(_hold("P"), text or "")
    masked = _UI_LABEL_NON_BOLD_TAG_RE.sub(_hold("T"), masked)
    return masked, saved


def _unmask_ui_labels(text: str, saved: List[str]) -> str:
    return _UI_LABEL_PLACEHOLDER_RE.sub(lambda m: saved[int(m.group(0)[4:-1])], text)


def _iter_ui_label_matches(masked: str):
    """Itera `(match, group_index, plain_label)` de rótulos destacados em texto já mascarado."""
    for m in _EMPHASIZED_UI_LABEL_RE.finditer(masked):
        gi = 1 if m.group(1) is not None else (2 if m.group(2) is not None else 3)
        grp = m.group(gi) or ""
        if "\x00UIP" in grp or (gi != 1 and "\x00UI" in grp):
            continue
        label = _UI_LABEL_PLACEHOLDER_RE.sub("", grp).strip()
        if len(label) >= 2:
            yield m, gi, label


def _extract_ui_labels(text: str) -> List[str]:
    masked, _ = _mask_for_ui_labels(text)
    return [label for _m, _gi, label in _iter_ui_label_matches(masked)]


def _norm_ui_label(txt: str) -> str:
    clean = re.sub(r"<[^>]+>", "", txt or "")
    clean = re.sub(r"[^\wÀ-ÿ\s\-]", " ", clean)
    return re.sub(r"\s+", " ", clean).strip().lower()


def _are_inflected_ui_variants(a_norm: str, b_norm: str) -> bool:
    wa = (a_norm or "").split()
    wb = (b_norm or "").split()
    if not wa or len(wa) != len(wb):
        return False
    for ta, tb in zip(wa, wb):
        if ta == tb:
            continue
        if len(ta) < 5 or len(tb) < 5:
            return False
        min_stem = max(4, min(len(ta), len(tb)) - 3)
        if ta[:min_stem] != tb[:min_stem]:
            return False
    return True


def check_prose_figure_ui_coherence(
    all_blocks: List[Dict[str, Any]],
    images_manifest: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Portão de coerência Prosa × Figura × Botão:
    Cruza rótulos de UI destacados (`<b>...</b>` ou entre aspas) em parágrafos que citam botões/menus/figuras
    com as regiões traduzidas de `images_manifest.json` na mesma página (ou páginas adjacentes ±1).
    Aponta divergências quando o mesmo rótulo em inglês foi traduzido de um jeito na prosa (ex: 'Construir')
    e de outro na captura de tela (ex: 'Criar').
    """
    if not all_blocks or not images_manifest:
        return []

    # Mapeia página -> {norm_en_label: [(xref, orig_en, translated_pt)]}
    page_img_labels: Dict[int, Dict[str, List[Tuple[int, str, str]]]] = {}
    for img in images_manifest.get("images", []):
        if not img.get("has_translatable_text") or img.get("skip_image"):
            continue
        xref = int(img.get("xref", 0))
        pages = [int(p) for p in (img.get("pages") or [])]
        for reg in img.get("regions", []):
            if reg.get("skip_region") or reg.get("erase_only"):
                continue
            src_r = str(reg.get("source_text") or "").strip()
            trn_r = str(reg.get("translated_text") or "").strip()
            if not src_r or not trn_r:
                continue
            src_n = _norm_ui_label(src_r)
            trn_n = _norm_ui_label(trn_r)
            if not src_n or not trn_n or len(src_n.split()) > 4:
                continue
            for p in pages:
                page_img_labels.setdefault(p, {}).setdefault(src_n, []).append((xref, src_r, trn_r))

    if not page_img_labels:
        return []

    warnings: List[Dict[str, Any]] = []
    seen_keys = set()
    for blk in all_blocks:
        src = str(blk.get("source_text") or "")
        trn = str(blk.get("translated_text") or "")
        if not src or not trn or trn in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]"):
            continue
        if not _UI_ACTION_CONTEXT_RE.search(trn):
            continue
        pnum = int(blk.get("page", 0))
        nearby_labels: Dict[str, List[Tuple[int, str, str]]] = {}
        for adj_p in (pnum, pnum - 1, pnum + 1):
            for k, vals in page_img_labels.get(adj_p, {}).items():
                nearby_labels.setdefault(k, []).extend(vals)
        if not nearby_labels:
            continue

        src_emph = _extract_ui_labels(src)
        trn_emph = _extract_ui_labels(trn)
        if not src_emph or not trn_emph or len(src_emph) != len(trn_emph):
            continue

        for s_lbl, t_lbl in zip(src_emph, trn_emph):
            sn = _norm_ui_label(s_lbl)
            tn = _norm_ui_label(t_lbl)
            if not sn or not tn or sn not in nearby_labels:
                continue
            # Verifica se alguma região da imagem na página traduziu o mesmo rótulo EN de forma diferente
            img_entries = nearby_labels[sn]
            img_norms = {_norm_ui_label(tr) for _, _, tr in img_entries}
            if tn not in img_norms and sn not in img_norms:
                # Ignora apenas quando o rótulo inclui o outro como palavra(s) inteira(s) (ex: 'Criar (Build)' vs 'Criar'),
                # sem confundir prefixo/substring como 'criar' em 'recriar'
                tn_words = set(tn.split())
                if any(
                    (tn_words.issubset(set(imn.split())) or set(imn.split()).issubset(tn_words))
                    or _are_inflected_ui_variants(tn, imn)
                    for imn in img_norms
                ):
                    continue
                xref0, _, img_tr0 = img_entries[0]
                key = (pnum, blk.get("id"), sn)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                warnings.append({
                    "page": pnum,
                    "block_id": blk.get("id", ""),
                    "xref": xref0,
                    "source_ui_term": s_lbl,
                    "prose_term": t_lbl,
                    "image_term": img_tr0,
                })

    return warnings


def sync_prose_figure_ui_coherence(
    book_id: str,
    auto_fix: bool = True,
) -> Dict[str, Any]:
    """
    Sincronizador determinístico Prosa × Figura:
    Quando um parágrafo instrucional mantém um rótulo de UI curto em inglês (`<b>Yes</b>` ou `"Yes"`)
    ausente de `keep_in_english`, e a figura correspondente na mesma página (±1) possui tradução única
    canônica PT-BR no `images_manifest.json` (ex.: `"Sim"`), propaga automaticamente o termo PT-BR para a prosa.
    """
    project_dir = WORK_DIR / book_id
    batches_dir = project_dir / "batches"
    manifest_path = project_dir / "images" / "images_manifest.json"
    if not batches_dir.is_dir() or not manifest_path.is_file():
        return {"synced_ui_terms_count": 0, "synced_items": []}

    try:
        images_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"synced_ui_terms_count": 0, "synced_items": []}

    keep_in_en: set[str] = set()
    glossary_path = project_dir / "glossary.json"
    if glossary_path.is_file():
        try:
            gdata = json.loads(glossary_path.read_text(encoding="utf-8"))
            if isinstance(gdata, dict):
                keep_in_en = {
                    _norm_ui_label(str(x))
                    for x in (gdata.get("keep_in_english") or [])
                    if isinstance(x, str) and x.strip()
                }
        except (OSError, json.JSONDecodeError):
            keep_in_en = set()

    page_img_labels: Dict[int, Dict[str, List[str]]] = {}
    for img in images_manifest.get("images", []):
        if not img.get("has_translatable_text") or img.get("skip_image"):
            continue
        pages = [int(p) for p in (img.get("pages") or [])]
        for reg in img.get("regions", []):
            if reg.get("skip_region") or reg.get("erase_only"):
                continue
            src_r = re.sub(r"<[^>]+>", "", str(reg.get("source_text") or "")).strip()
            trn_r = re.sub(r"<[^>]+>", "", str(reg.get("translated_text") or "")).strip()
            if not src_r or not trn_r:
                continue
            sn = _norm_ui_label(src_r)
            tn = _norm_ui_label(trn_r)
            if not sn or not tn or not (1 <= len(sn.split()) <= 3) or sn == tn:
                continue
            for p in pages:
                page_img_labels.setdefault(p, {}).setdefault(sn, []).append(trn_r)

    if not page_img_labels:
        return {"synced_ui_terms_count": 0, "synced_items": []}

    synced_items: List[Dict[str, Any]] = []
    for bpath in sorted(batches_dir.glob("batch_*.json")):
        try:
            bdata = json.loads(bpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        modified = False
        for blk in bdata.get("blocks", []):
            src = str(blk.get("source_text") or "")
            trn = str(blk.get("translated_text") or "")
            if not src or not trn or trn in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]"):
                continue
            if not _UI_ACTION_CONTEXT_RE.search(trn):
                continue
            pnum = int(blk.get("page", 0))
            nearby: Dict[str, List[str]] = {}
            for adj_p in (pnum, pnum - 1, pnum + 1):
                for k, vals in page_img_labels.get(adj_p, {}).items():
                    nearby.setdefault(k, []).extend(vals)
            if not nearby:
                continue

            src_plain_unesc = html.unescape(re.sub(r"<[^>]+>", " ", _PROTECTED_INLINE_RE.sub(" ", src)))
            trn_masked, trn_saved = _mask_for_ui_labels(trn)
            trn_matches = list(_iter_ui_label_matches(trn_masked))
            if not trn_matches:
                continue

            replacements: List[Tuple[int, int, str]] = []
            for m_tr, gi_tr, t_lbl in trn_matches:
                tn = _norm_ui_label(t_lbl)
                if not tn or tn in keep_in_en or tn not in nearby:
                    continue
                if re.search(rf"(?<!\w){re.escape(t_lbl)}(?!\w)", src_plain_unesc, re.IGNORECASE) is None:
                    continue
                cand_norms = {_norm_ui_label(v): v for v in nearby[tn] if _norm_ui_label(v) and _norm_ui_label(v) != tn}
                if len(cand_norms) != 1 or len({_norm_ui_label(v) for v in nearby[tn]}) != 1:
                    continue
                canon_pt = next(iter(cand_norms.values()))
                grp_parts = re.split(r"(\x00UI[PT]\d+\x00)", m_tr.group(gi_tr) or "")
                hit_idx = next(
                    (i for i, part in enumerate(grp_parts) if i % 2 == 0 and t_lbl in part),
                    None,
                )
                if hit_idx is None:
                    continue
                grp_parts[hit_idx] = grp_parts[hit_idx].replace(t_lbl, canon_pt, 1)
                replacements.append((m_tr.start(gi_tr), m_tr.end(gi_tr), "".join(grp_parts)))
                synced_items.append({
                    "page": pnum,
                    "block_id": blk.get("id", ""),
                    "source_ui_term": t_lbl,
                    "synced_to": canon_pt,
                })

            if replacements and auto_fix:
                cur_masked = trn_masked
                for st, en, rep in sorted(replacements, key=lambda x: x[0], reverse=True):
                    cur_masked = cur_masked[:st] + rep + cur_masked[en:]
                cur_trn = _unmask_ui_labels(cur_masked, trn_saved)
                if cur_trn != trn:
                    blk["translated_text"] = cur_trn
                    modified = True

        if modified and auto_fix:
            bpath.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"synced_ui_terms_count": len(synced_items), "synced_items": synced_items[:30]}


_EN_AMPM_TIME_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)\b", re.IGNORECASE)
_EN_DECIMAL_PCT_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+\.\d+\s*%")


def check_pt_br_editorial_format(text: str) -> List[str]:
    """
    Detecta convenções numéricas e horárias em inglês fora de blocos protegidos `<c>`, `<m>` e `<code>`:
    - Horários com `am`/`pm` (ex.: `9:53am`, `10:16 pm`) -> preferir formato BR (`9h53`, `22h16`);
    - Percentuais com ponto decimal (ex.: `0.6%`, `55.0%`) -> preferir vírgula decimal (`0,6%`, `55,0%`).
    """
    if not text:
        return []
    masked, _ = _mask_protected_spans(text)
    plain = re.sub(r"<[^>]+>", "", masked)
    warnings: List[str] = []
    ampm_hits = _EN_AMPM_TIME_RE.findall(plain)
    if ampm_hits:
        warnings.append(f"Horário em formato inglês (am/pm): {', '.join(ampm_hits[:3])} -> usar formato BR (ex.: 9h53)")
    pct_hits = _EN_DECIMAL_PCT_RE.findall(plain)
    if pct_hits:
        warnings.append(f"Percentual com ponto decimal EN: {', '.join(pct_hits[:3])} -> usar vírgula decimal PT-BR")
    return warnings


_URL_OR_PATH_RE = re.compile(r"https?://\S+|www\.\S+|[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+")
_HTML_SAFE_ENTITIES: Dict[str, str] = {
    "&mdash;": "—",
    "&ndash;": "–",
    "&hellip;": "…",
    "&nbsp;": "\u00a0",
    "&quot;": '"',
    "&#39;": "'",
    "&apos;": "'",
}


def check_untranslated_echo(
    source_text: str,
    translated_text: str,
    min_alpha_chars: int = 20,
) -> Optional[str]:
    """
    Detecta blocos em prosa onde `translated_text` foi devolvido idêntico ao `source_text` em inglês
    (ex.: parágrafo ou título copiado sem traduzir), ignorando tags HTML, blocos protegidos `<c>`/`<m>`/`<code>`,
    URLs e caminhos de arquivo.
    """
    if not source_text or not translated_text:
        return None
    src_masked, _ = _mask_protected_spans(source_text)
    trn_masked, _ = _mask_protected_spans(translated_text)
    src_plain = re.sub(r"\x00PROT\d+\x00", " ", re.sub(r"<[^>]+>", " ", src_masked))
    trn_plain = re.sub(r"\x00PROT\d+\x00", " ", re.sub(r"<[^>]+>", " ", trn_masked))
    src_plain = _URL_OR_PATH_RE.sub(" ", src_plain)
    trn_plain = _URL_OR_PATH_RE.sub(" ", trn_plain)
    src_norm = " ".join(src_plain.split()).strip()
    trn_norm = " ".join(trn_plain.split()).strip()
    alpha_count = sum(1 for ch in src_norm if ch.isalpha())
    if alpha_count < min_alpha_chars:
        return None
    if src_norm.lower() == trn_norm.lower():
        return f"Bloco devolvido idêntico ao original em inglês ({alpha_count} letras): '{src_norm[:65]}'"
    return None


def sanitize_pt_br_typography(text: str, auto_fix: bool = True) -> Tuple[str, List[str]]:
    """
    Higieniza microtipografia PT-BR fora de blocos protegidos `<c>`, `<m>` e `<code>` e fora de tags HTML:
    - Decodifica entidades HTML residuais seguras (`&mdash;`, `&ndash;`, `&hellip;`, `&nbsp;`, `&quot;`, `&#39;`),
      mantendo `&amp;`, `&lt;` e `&gt;` escapados para o parser `insert_htmlbox` do PyMuPDF;
    - Remove espaços ASCII acidentais antes de pontuação (` ,`, ` .`, ` ;`, ` :`, ` !`, ` ?`);
    - Colapsa espaços ASCII duplos no meio da frase preservando `\u00a0` e quebras de linha.
    """
    if not text:
        return ("", [])

    masked, saved_spans = _mask_protected_spans(text)
    issues: List[str] = []

    # Separa tags HTML para nunca alterar atributos internos de <span>/<b>/<a>
    parts = re.split(r"(<[^>]+>)", masked)
    changed = False
    for idx, seg in enumerate(parts):
        if not seg or seg.startswith("<"):
            continue
        cur = seg
        for ent, repl in _HTML_SAFE_ENTITIES.items():
            if ent in cur:
                issues.append(f"Entidade HTML residual '{ent}' normalizada para '{repl}'")
                if auto_fix:
                    cur = cur.replace(ent, repl)
        # Espaços antes de pontuação PT-BR (inclusive logo após tag de fechamento como `</span> ,`)
        prev_is_close_tag = idx > 0 and parts[idx - 1].startswith("</")
        new_cur = re.sub(r"(?<=[^\s\n]) +([.,;:!?])", r"\1", cur)
        if prev_is_close_tag:
            new_cur = re.sub(r"^ +([.,;:!?])", r"\1", new_cur)
        if new_cur != cur:
            issues.append("Espaço indevido antes de pontuação removido")
            if auto_fix:
                cur = new_cur
        # Espaços ASCII duplos no meio da linha (preserva indentação e \u00a0)
        new_cur2 = re.sub(r"(?<=[^ \n]) {2,}", " ", cur)
        if new_cur2 != cur:
            issues.append("Espaços duplos no meio da frase colapsados")
            if auto_fix:
                cur = new_cur2
        if cur != seg:
            parts[idx] = cur
            changed = True

    final_text = _unmask_protected_spans("".join(parts), saved_spans) if (auto_fix and changed) else text
    return (final_text, issues)


_BOLD_SPAN_RE = re.compile(r"<(?:b|strong)\b[^>]*>(.*?)</(?:b|strong)>", re.IGNORECASE | re.DOTALL)
_MD_BOLD_SPAN_RE = re.compile(r"\*\*([^*\n]{2,140})\*\*")
_ITALIC_SPAN_RE = re.compile(r"<(?:i|em)\b[^>]*>(.*?)</(?:i|em)>", re.IGNORECASE | re.DOTALL)
_PROTECTED_INLINE_RE = re.compile(r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>", re.IGNORECASE | re.DOTALL)


def _measure_styled_spans(text: str, span_re: re.Pattern) -> Tuple[int, int]:
    """Retorna `(total_alpha_chars, total_words)` contidos em spans de estilo (`<b>` ou `<i>`) fora de `<c>/<m>/<code>`."""
    cleaned = _PROTECTED_INLINE_RE.sub(" ", text or "")
    chars = 0
    words = 0
    for m in span_re.finditer(cleaned):
        inner = re.sub(r"<[^>]+>", " ", m.group(1))
        inner = re.sub(r"\s+", " ", inner).strip()
        chars += sum(1 for ch in inner if ch.isalnum())
        words += len(re.findall(r"[A-Za-zÀ-ÿ0-9]+", inner))
    return chars, words


def check_style_fidelity(
    source_text: str,
    translated_text: str,
    *,
    block_bold: bool = False,
    block_italic: bool = False,
) -> List[Dict[str, Any]]:
    """
    Detecta deriva de negrito (`<b>`) e itálico (`<i>`) entre `source_text` e `translated_text`:
    - `phantom_bold_added`: tradução inseriu `<b>` quando o inglês não tinha negrito (`severity="high"` se >= 35% do bloco ou >= 4 palavras);
    - `missing_source_bold`: inglês tinha trecho relevante em `<b>` (>= 2 palavras e >= 10 caracteres) que desapareceu na tradução;
    - `phantom_italic_added`: tradução colocou >= 40% do bloco (>= 5 palavras) em `<i>` sem itálico no original (preserva estrangeirismos curtos em itálico).
    """
    if not source_text or not translated_text:
        return []
    if translated_text in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
        return []

    plain_trn = re.sub(r"<[^>]+>", " ", _PROTECTED_INLINE_RE.sub(" ", translated_text))
    trn_total_chars = max(1, sum(1 for ch in plain_trn if ch.isalnum()))

    src_b_chars, src_b_words = _measure_styled_spans(source_text, _BOLD_SPAN_RE)
    if src_b_chars == 0 and "**" in source_text:
        md_b_chars, md_b_words = _measure_styled_spans(source_text, _MD_BOLD_SPAN_RE)
        src_b_chars += md_b_chars
        src_b_words += md_b_words
    trn_b_chars, trn_b_words = _measure_styled_spans(translated_text, _BOLD_SPAN_RE)
    src_i_chars, _src_i_words = _measure_styled_spans(source_text, _ITALIC_SPAN_RE)
    trn_i_chars, trn_i_words = _measure_styled_spans(translated_text, _ITALIC_SPAN_RE)

    findings: List[Dict[str, Any]] = []
    if not block_bold and src_b_chars == 0 and trn_b_chars > 0:
        b_ratio = round(trn_b_chars / trn_total_chars, 2)
        sev = "high" if (b_ratio >= 0.35 or trn_b_words >= 4) else "low"
        findings.append({
            "kind": "phantom_bold_added",
            "severity": sev,
            "bold_words": trn_b_words,
            "bold_ratio": b_ratio,
            "message": f"Negrito <b> inexistente no original inserido na tradução ({trn_b_words} palavra(s), {int(b_ratio * 100)}% do bloco)",
        })
    elif not block_bold and src_b_chars >= 10 and src_b_words >= 2 and trn_b_chars == 0:
        findings.append({
            "kind": "missing_source_bold",
            "severity": "medium",
            "message": f"Negrito estrutural <b> do original ({src_b_words} palavras) perdido na tradução",
        })

    if not block_italic and src_i_chars == 0 and trn_i_words >= 5 and (trn_i_chars / trn_total_chars) >= 0.40:
        i_ratio = round(trn_i_chars / trn_total_chars, 2)
        findings.append({
            "kind": "phantom_italic_added",
            "severity": "medium",
            "italic_words": trn_i_words,
            "italic_ratio": i_ratio,
            "message": f"Itálico <i> extenso inexistente no original inserido na tradução ({trn_i_words} palavras, {int(i_ratio * 100)}% do bloco)",
        })

    return findings


_ABBREV_DOT_RE = re.compile(
    r"\b(?:e\.g|i\.e|vs|dr|mr|mrs|ms|prof|fig|no|inc|ltd|corp|u\.s|u\.k|etc|al|vol|ch|sec|st|jr|sr)\.",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_QA_RE = re.compile(r"[.!?]+(?:\s+|$)")
_BULLET_MARKER_RE = re.compile(r"[•■▪◦]")
_UPPER_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")

_COMMON_NON_ACRONYM_CAPS = frozenset({
    "OK", "OR", "AND", "NOT", "IN", "ON", "OF", "TO", "BY", "AT", "AS", "IS", "IT",
    "IF", "NO", "SO", "DO", "UP", "VS", "AM", "PM", "AN", "BE", "WE", "HE", "ME",
    "MY", "GO", "ALL", "THE", "FOR", "BUT", "ARE", "WAS", "HAS", "HAD", "CAN", "MAY",
    "NEW", "OLD", "ONE", "TWO", "OUT", "NOW", "HOW", "WHO", "WHY", "USE", "END", "KEY",
    "MAX", "MIN", "AVG", "SUM", "TOP", "LOW", "BUY", "SELL", "HOLD", "YES", "TRUE",
    "FALSE", "NONE", "NULL", "NOTE", "TIP", "STEP", "PART", "AFTER", "BEFORE", "MUST",
    "ONLY", "VERY", "WHEN", "WHAT", "WITH", "FROM", "THAT", "THIS", "HAVE", "WILL",
    "YOUR", "EACH", "MORE", "MOST", "SOME", "SUCH", "THAN", "THEN", "THEY", "WERE",
    "HERE", "ALSO", "BOTH", "INTO", "OVER", "SAME", "THEM", "WELL", "EVEN", "BACK",
    "GOOD", "HIGH", "LAST", "LONG", "MAKE", "MUCH", "NEED", "NEXT", "TIME", "WORK",
    "YEAR", "ZERO", "REAL", "RISK", "DATA", "CODE", "TEST", "TEXT", "USER", "FILE",
    "LINE", "LIST", "NAME", "PAGE", "RULE", "TYPE", "CASE", "GOAL", "PLAN", "COST",
    "RATE", "SIZE", "TERM", "VIEW", "WORD", "PASS", "FAIL", "WARN", "INFO", "TODO",
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII",
})

_PT_BR_ACRONYM_EQUIVALENTS: Dict[str, Tuple[str, ...]] = {
    "AI": ("IA", "AI"),
    "US": ("EUA", "US", "ESTADOS UNIDOS"),
    "USA": ("EUA", "USA", "ESTADOS UNIDOS"),
    "UK": ("RU", "UK", "REINO UNIDO"),
    "EU": ("UE", "EU", "UNIÃO EUROPEIA"),
    "UN": ("ONU", "UN"),
    "WHO": ("OMS", "WHO"),
    "GDP": ("PIB", "GDP"),
    "DCF": ("FCD", "DCF"),
    "NPV": ("VPL", "NPV"),
    "IRR": ("TIR", "IRR"),
    "IPO": ("OPI", "IPO"),
    "PE": ("P/L", "PE", "P/E"),
    "ML": ("AM", "ML", "APRENDIZADO DE MÁQUINA"),
    "NLP": ("PLN", "NLP", "PROCESSAMENTO DE LINGUAGEM NATURAL"),
    "FAQ": ("FAQ", "PERGUNTAS FREQUENTES"),
    "PDF": ("PDF",),
    "UTC": ("UTC",),
    "GMT": ("GMT",),
}


def _clean_plain_for_alignment(text: str) -> str:
    txt = _PROTECTED_INLINE_RE.sub(" ", text or "")
    txt = re.sub(r"<br\s*/?>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = _URL_OR_PATH_RE.sub(" ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _count_sentences_for_qa(plain: str) -> int:
    if not plain:
        return 0
    s = _ABBREV_DOT_RE.sub("abbr", plain)
    s = re.sub(r"\d+[.,]\d+", "0", s)
    parts = [p.strip() for p in _SENTENCE_SPLIT_QA_RE.split(s) if len(re.findall(r"[A-Za-zÀ-ÿ]{2,}", p)) >= 3]
    return len(parts)


def check_omission_and_truncation(
    source_text: str,
    translated_text: str,
) -> List[Dict[str, Any]]:
    """
    Guarda determinística inspirada em métricas *Document-Level MT* (ACL/NAACL 2025):
    - `severe_truncation` (`high`): parágrafo `>= 120` chars encolheu para `< 50%` do original;
    - `severe_expansion` (`high`): parágrafo `>= 120` chars expandiu para `> 215%` (alucinação/duplicação);
    - `missing_sentences` (`high`): original tinha `>= 3` sentenças (`>= 140` chars), perdeu `>= 2` sentenças e `ratio < 0.72`;
    - `sentence_count_drop` (`medium`): original tinha `>= 4` sentenças e perdeu `>= 2` sentenças;
    - `missing_bullets` (`high`): original tinha `>= 2` bullets (`•`/`■`) e a tradução perdeu `>= 2` (ou zerou os bullets).
    """
    if not source_text or not translated_text:
        return []
    if translated_text in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
        return []

    src_plain = _clean_plain_for_alignment(source_text)
    trn_plain = _clean_plain_for_alignment(translated_text)
    src_alpha = sum(1 for ch in src_plain if ch.isalnum())
    trn_alpha = sum(1 for ch in trn_plain if ch.isalnum())

    findings: List[Dict[str, Any]] = []

    # 1) Invariância de bullets (fora de tags protegidas)
    src_bullets = len(_BULLET_MARKER_RE.findall(_PROTECTED_INLINE_RE.sub(" ", source_text)))
    trn_bullets = len(_BULLET_MARKER_RE.findall(_PROTECTED_INLINE_RE.sub(" ", translated_text)))
    if src_bullets >= 2 and (trn_bullets == 0 or trn_bullets <= src_bullets - 2):
        findings.append({
            "kind": "missing_bullets",
            "severity": "high",
            "source_bullets": src_bullets,
            "translated_bullets": trn_bullets,
            "message": f"Marcadores de lista perdidos na tradução ({src_bullets} no original -> {trn_bullets} em PT-BR)",
        })

    if src_alpha < 120:
        return findings

    ratio = round(trn_alpha / max(1, src_alpha), 2)
    if ratio < 0.50:
        findings.append({
            "kind": "severe_truncation",
            "severity": "high",
            "length_ratio": ratio,
            "message": f"Possível truncamento/omissão severa: tradução tem apenas {int(ratio * 100)}% do tamanho do original ({trn_alpha}/{src_alpha} chars)",
        })
    elif ratio > 2.15:
        findings.append({
            "kind": "severe_expansion",
            "severity": "high",
            "length_ratio": ratio,
            "message": f"Expansão anômala/possível duplicação: tradução tem {int(ratio * 100)}% do tamanho do original ({trn_alpha}/{src_alpha} chars)",
        })

    if src_alpha >= 140:
        src_sents = _count_sentences_for_qa(src_plain)
        trn_sents = _count_sentences_for_qa(trn_plain)
        if src_sents >= 3 and trn_sents <= src_sents - 2 and ratio < 0.72:
            findings.append({
                "kind": "missing_sentences",
                "severity": "high",
                "source_sentences": src_sents,
                "translated_sentences": trn_sents,
                "length_ratio": ratio,
                "message": f"Sentenças possivelmente omitidas ({src_sents} no original -> {trn_sents} em PT-BR, ratio={ratio})",
            })
        elif src_sents >= 4 and trn_sents <= src_sents - 2:
            findings.append({
                "kind": "sentence_count_drop",
                "severity": "medium",
                "source_sentences": src_sents,
                "translated_sentences": trn_sents,
                "length_ratio": ratio,
                "message": f"Queda na contagem de sentenças ({src_sents} no original -> {trn_sents} em PT-BR)",
            })

    return findings


def check_acronym_invariance(
    source_text: str,
    translated_text: str,
) -> List[Dict[str, Any]]:
    """
    Verifica se acrônimos/tickers técnicos em caixa alta (`EBITDA`, `AAPL`, `API`, `SQL`, `LLM`, `RAG`, `ETF`, etc.)
    presentes em prosa mista foram preservados (ou convertidos para equivalente PT-BR oficial como `AI -> IA`, `GDP -> PIB`).
    Ignora blocos em CAIXA ALTA inteira (`>= 50%` maiúsculas) e palavras comuns em inglês.
    """
    if not source_text or not translated_text:
        return []
    if translated_text in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
        return []

    src_plain = _clean_plain_for_alignment(source_text)
    trn_plain = _clean_plain_for_alignment(translated_text)
    alpha_chars = [ch for ch in src_plain if ch.isalpha()]
    if len(alpha_chars) < 20:
        return []
    upper_ratio = sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars)
    if upper_ratio >= 0.50:
        return []

    trn_upper = trn_plain.upper()
    # Remove apenas tags HTML preservando conteúdo interno de `<c>`/`<m>`/`<code>` (evita mascarar siglas como `ID`, `SPAN`, `CODE` via atributos HTML)
    trn_no_tags_upper = re.sub(r"<[^>]+>", " ", translated_text or "").upper()
    missing: List[str] = []
    seen: set = set()
    for acr in _UPPER_ACRONYM_RE.findall(src_plain):
        if acr in seen or acr in _COMMON_NON_ACRONYM_CAPS:
            continue
        seen.add(acr)
        equivalents = _PT_BR_ACRONYM_EQUIVALENTS.get(acr, (acr,))
        found = any(
            (re.search(rf"\b{re.escape(eq)}\b", trn_upper) is not None)
            or (re.search(rf"\b{re.escape(eq)}\b", trn_no_tags_upper) is not None)
            for eq in equivalents
        )
        if not found:
            missing.append(acr)

    if not missing:
        return []
    return [{
        "kind": "missing_acronym",
        "severity": "medium",
        "acronyms": missing[:10],
        "message": f"Acrônimo(s)/ticker(s) técnico(s) ausente(s) na tradução: {', '.join(missing[:10])}",
    }]





