"""
Polidor Editorial & Micro-Tipografia PT-BR (Hardcore Publisher Engine):
- Insere espaços inseparáveis (\u00a0) em referências cruzadas ('Figura\u00a09.4', 'Tabela\u00a05.2', 'Capítulo\u00a03')
  e entre números e unidades ('200\u00a0ms', '32\u00a0MB', '100\u00a0k'), impedindo quebras de linha feias.
- Elimina 'forcas tipográficas' (Runt / Orphan Last-Line Words) unindo a última palavra curta (<= 7 caracteres)
  de parágrafos multi-linha à penúltima palavra com '\u00a0'.
- Corrige falsos cognatos e calques sintáticos do inglês técnico ('eventually' -> 'com o tempo' em vez de 'eventualmente',
  'em ordem para' -> 'para', 'é mostrado na figura' -> 'como mostra a figura').
- Converte aspas retas de máquina ("...") em aspas curvas editoriais (“...”) estritamente fora de tags HTML e blocos de código/matemática.
"""
import re
from typing import List, Tuple

# Protege blocos inteiros de código/matemática (<c...>...</c>, <code>...</code>, <m...>...</m>) e tags HTML individuais (<...>)
_PROTECTED_BLOCK_OR_TAG_RE = re.compile(
    r"(<c\b[^>]*>.*?</c>|<code\b[^>]*>.*?</code>|<m\b[^>]*>.*?</m>|<[^>]+>)",
    re.IGNORECASE | re.DOTALL,
)

# Referências cruzadas que jamais podem quebrar entre o substantivo e o número (ex: "Figura\u00a09.4")
_XREF_NBSP_RE = re.compile(
    r"\b(Figura|Figuras|Fig\.|Tabela|Tabelas|Tab\.|Capítulo|Capítulos|Cap\.|Seção|Seções|Listagem|Listagens|Equação|Equações|Apêndice|Parte)\s+(\d+(?:[\.\-–]\d+)*|[A-Z]\b)",
    re.IGNORECASE,
)

# Números seguidos de unidades técnicas que jamais devem se separar no fim da linha (ex: "200\u00a0ms", "32\u00a0MB")
_UNIT_NBSP_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s+(ms|s|min|h|MB|GB|KB|TB|Hz|kHz|MHz|GHz|pt|px|dpi|tokens/s|consultas/s|k)\b"
)

# Calques sintáticos comuns do inglês técnico -> Português do Brasil editorial fluido
_CALQUE_PATTERNS: List[Tuple[re.Pattern, str, str]] = [
    (
        re.compile(r"\bem ordem para\b", re.IGNORECASE),
        "para",
        "Calque 'em ordem para' ('in order to') substituído por 'para'",
    ),
    (
        re.compile(r"\bcom o objetivo de que\b", re.IGNORECASE),
        "para que",
        "Locução pesada 'com o objetivo de que' simplificada para 'para que'",
    ),
    (
        re.compile(r"\ba fim de que\b", re.IGNORECASE),
        "para que",
        "Locução pesada 'a fim de que' simplificada para 'para que'",
    ),
    (
        re.compile(r"\bcom a finalidade de\b", re.IGNORECASE),
        "para",
        "Locução pesada 'com a finalidade de' simplificada para 'para'",
    ),
    (
        re.compile(r"\bcomo é mostrad[oa] na (figura|tabela)\b", re.IGNORECASE),
        r"como mostra a \1",
        "Voz passiva literal 'como é mostrado(a) na figura/tabela' refinada para 'como mostra a figura/tabela'",
    ),
    (
        re.compile(r"\bcomo é ilustrad[oa] na (figura|tabela)\b", re.IGNORECASE),
        r"como ilustra a \1",
        "Voz passiva literal 'como é ilustrado(a) na figura/tabela' refinada para 'como ilustra a figura/tabela'",
    ),
    (
        re.compile(r"\bpode ser visto que\b", re.IGNORECASE),
        "nota-se que",
        "Calque 'pode ser visto que' ('it can be seen that') refinado para 'nota-se que'",
    ),
    (
        re.compile(r"\bé mostrado na (figura|tabela)\b", re.IGNORECASE),
        r"como mostra a \1",
        "Voz passiva literal 'é mostrado na figura/tabela' refinada para 'como mostra a figura/tabela'",
    ),
    (
        re.compile(r"\bé mostrada na (figura|tabela)\b", re.IGNORECASE),
        r"como mostra a \1",
        "Voz passiva literal 'é mostrada na figura/tabela' refinada para 'como mostra a figura/tabela'",
    ),
    (
        re.compile(r"\bé ilustrado na (figura|tabela)\b", re.IGNORECASE),
        r"como ilustra a \1",
        "Voz passiva literal 'é ilustrado na figura/tabela' refinada para 'como ilustra a figura/tabela'",
    ),
]

# Aspas duplas retas pareadas em texto puro (fora de tags HTML e fora de código)
_STRAIGHT_QUOTES_PAIR_RE = re.compile(r'"([^"<>]+)"')

# Hífen duplo (--) usado como travessão improvisado em prosa (ignora flags CLI como --pages ou ---)
_DOUBLE_HYPHEN_DASH_RE = re.compile(r"(?<![\-/])--(?![\-a-zA-Z0-9])")

# Intervalo numérico simples (ex: 10-20, 204-206) que não faz parte de ISBN/data/código (sem outro hífen adjacente)
_NUMERIC_RANGE_ENDASH_RE = re.compile(r"(?<![\d\-/\.])\b(\d{1,4})-(\d{1,4})\b(?![\-\d/\.])")

# Reticências de três pontos (...)
_TRIPLE_DOT_ELLIPSIS_RE = re.compile(r"(?<!\.)\.\.\.(?!\.)")

# Últimas duas palavras de um parágrafo multi-linha para prevenção de "forca tipográfica" (runt line)
_RUNT_TAIL_RE = re.compile(r"(\b[^\s<>]{1,12})\s+([^\s<>]{1,7}[.!?…:;]?)(\s*)$")

# Palavra em prosa colada diretamente antes/depois de tag <c id="..."> ou <m id="..."> sem espaço (ex: 'antes<c id="c1">eval_iter=5</c>')
_GLUED_BEFORE_CODE_TAG_RE = re.compile(r"([A-Za-zÀ-ÿ]{2,})(<[cm]\s+id=[\"'][^\"']+[\"']>[A-Za-z0-9_])")
_GLUED_AFTER_CODE_TAG_RE = re.compile(r"([A-Za-z0-9_)]</[cm]>)([a-zà-ÿ]{2,})\b")

# Duas palavras coladas em prosa com transição minúscula -> Maiúscula de cargo/conector em PT-BR (ex: 'MuskallaEngenheiro', 'WolfeCientista', 'dadosPara')
_GLUED_ROLE_WORDS = (
    "Engenheiro", "Engenheira", "Cientista", "Professor", "Professora", "Diretor", "Diretora",
    "Autor", "Autora", "Pesquisador", "Pesquisadora", "Fundador", "Fundadora", "Arquiteto", "Arquiteta",
    "Desenvolvedor", "Desenvolvedora",
)
_GLUED_PROSE_WORDS = _GLUED_ROLE_WORDS + (
    "Quando", "Como", "Onde", "Porque", "Para", "Embora", "Enquanto", "Portanto", "Contudo",
    "Todavia", "Entretanto", "Assim", "Além", "Depois", "Antes", "Durante", "Segundo",
    "Capítulo", "Seção", "Figura", "Tabela", "Listagem", "Apêndice", "Exercício",
)
_GLUED_CAMEL_PROSE_RE = re.compile(
    rf"\b([A-Za-zÀ-ÿ]{{2,}}[a-zà-ÿ])({'|'.join(_GLUED_PROSE_WORDS)})\b"
)


def fix_glued_words_and_tag_spacing(text: str) -> Tuple[str, List[str]]:
    """
    Detecta e corrige deterministicamente (custo zero de IA):
    1. Falta de espaço antes ou depois de tags protegidas `<c id="...">` e `<m id="...">`
       (ex: 'antes<c id="c1">eval_iter=5</c>' -> 'antes <c id="c1">eval_iter=5</c>').
    2. Palavras coladas na transição de linha em prosa fora de tags de código
       (ex: 'MuskallaEngenheiro' -> 'Muskalla, Engenheiro', 'dadosPara' -> 'dados Para').
    """
    if not text:
        return ("", [])
    notes: List[str] = []
    cur = text

    if _GLUED_BEFORE_CODE_TAG_RE.search(cur):
        cur = _GLUED_BEFORE_CODE_TAG_RE.sub(r"\1 \2", cur)
        notes.append("Espaço ausente antes de tag <c>/<m> restaurado automaticamente")

    if _GLUED_AFTER_CODE_TAG_RE.search(cur):
        cur = _GLUED_AFTER_CODE_TAG_RE.sub(r"\1 \2", cur)
        notes.append("Espaço ausente após tag </c>/</m> restaurado automaticamente")

    parts = _PROTECTED_BLOCK_OR_TAG_RE.split(cur)
    out_parts: List[str] = []
    for part in parts:
        if not part or part.startswith("<"):
            out_parts.append(part)
            continue
        if _GLUED_CAMEL_PROSE_RE.search(part):
            def _split_glued(m: re.Match) -> str:
                left, right = m.group(1), m.group(2)
                sep = ", " if (left[0].isupper() and right in _GLUED_ROLE_WORDS) else " "
                return f"{left}{sep}{right}"
            new_part = _GLUED_CAMEL_PROSE_RE.sub(_split_glued, part)
            if new_part != part:
                notes.append("Palavras coladas sem espaço ('minúsculaMaiúscula') separadas automaticamente")
                part = new_part
        out_parts.append(part)

    return ("".join(out_parts), notes)


def _preserve_initial_case(orig: str, repl: str) -> str:
    if orig and orig[0].isupper() and repl:
        return repl[0].upper() + repl[1:]
    return repl


def apply_micro_typography_nbsp(
    html_text: str,
    prevent_runt_line: bool = False,
) -> str:
    """
    Aplica espaços inseparáveis (\u00a0) em referências cruzadas ('Figura\u00a09.4'), números com unidades ('200\u00a0ms')
    e, opcionalmente, une a última palavra curta de parágrafos multi-linha à palavra anterior para impedir
    'forcas tipográficas' (linhas finais com 1 única palavra curta isolada).
    Preserva 100% das tags HTML e blocos <c>/<code>/<m>.
    """
    if not html_text:
        return ""

    parts = _PROTECTED_BLOCK_OR_TAG_RE.split(html_text)
    out: List[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("<"):
            out.append(part)
            continue
        seg = _XREF_NBSP_RE.sub(lambda m: f"{m.group(1)}\u00a0{m.group(2)}", part)
        seg = _UNIT_NBSP_RE.sub(lambda m: f"{m.group(1)}\u00a0{m.group(2)}", seg)
        out.append(seg)

    if prevent_runt_line:
        plain_words = re.sub(r"<[^>]+>", "", "".join(out)).split()
        if len(plain_words) >= 7:
            # Procura o último segmento de texto puro não vazio (apenas se não houver token <code/<c/<m após ele)
            for idx in range(len(out) - 1, -1, -1):
                if out[idx].lower().startswith(("<code", "<c ", "<m ", "<span")):
                    break
                if not out[idx].startswith("<") and out[idx].strip():
                    out[idx] = _RUNT_TAIL_RE.sub(lambda m: f"{m.group(1)}\u00a0{m.group(2)}{m.group(3)}", out[idx])
                    break

    return "".join(out)


def polish_editorial_pt_br(
    text: str,
    source_text: str = "",
    apply_curly_quotes: bool = True,
    prevent_runt_line: bool = False,
) -> Tuple[str, List[str]]:
    """
    Executa a lapidação editorial em um texto traduzido:
    1. Corrige falsos cognatos ('eventually' -> 'com o tempo' quando traduzido como 'eventualmente',
       'assuming' -> 'supondo' quando traduzido como 'assumindo') e calques de voz passiva.
    2. Converte aspas retas "..." em aspas curvas editoriais “...” fora de tags HTML e blocos de código.
    3. Aplica micro-tipografia de espaço inseparável (\u00a0) em referências cruzadas, unidades e fim de parágrafo.
    Retorna (texto_polido, lista_de_notas_aplicadas).
    """
    if not text or text in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
        return (text or "", [])

    notes: List[str] = []
    text, spacing_notes = fix_glued_words_and_tag_spacing(text)
    if spacing_notes:
        notes.extend(spacing_notes)
    src_low = (source_text or "").lower()
    parts = _PROTECTED_BLOCK_OR_TAG_RE.split(text)
    polished_parts: List[str] = []

    for part in parts:
        if not part:
            continue
        if part.startswith("<"):
            polished_parts.append(part)
            continue

        seg = part
        # 1. Falsos cognatos guiados pelo source_text em inglês
        if "eventually" in src_low and re.search(r"\beventualmente\b", seg, re.IGNORECASE):
            seg = re.sub(
                r"\beventualmente\b",
                lambda m: _preserve_initial_case(m.group(0), "com o tempo"),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'eventualmente' ('eventually') corrigido para 'com o tempo'")

        if ("assuming" in src_low or "assume " in src_low) and re.search(r"\bassumindo que\b", seg, re.IGNORECASE):
            seg = re.sub(
                r"\bassumindo que\b",
                lambda m: _preserve_initial_case(m.group(0), "supondo que"),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'assumindo que' ('assuming that') corrigido para 'supondo que'")
        elif (
            re.search(r"\bassum(?:e|es|ing|ed)\b", src_low)
            and not re.search(r"\b(?:take\s+(?:on|over)|assume\s+(?:control|responsibility|role|office))\b", src_low)
            and re.search(r"\bassumindo\b", seg, re.IGNORECASE)
        ):
            seg = re.sub(
                r"\bassumindo\b",
                lambda m: _preserve_initial_case(m.group(0), "supondo"),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'assumindo' ('assuming') corrigido para 'supondo'")

        if "deprecated" in src_low and re.search(r"\bdepreciad(o|a|os|as)\b", seg, re.IGNORECASE):
            seg = re.sub(
                r"\bdepreciad(o|a|os|as)\b",
                lambda m: _preserve_initial_case(m.group(0), "obsolet" + m.group(1).lower()),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'depreciado(a)' ('deprecated') corrigido para 'obsoleto(a)'")

        # Só corrige 'atualmente' -> 'na verdade' quando 'actually' aparece na origem SEM termo temporal válido ('currently'/'nowadays'/'presently')
        if (
            re.search(r"\bactually\b", src_low)
            and not re.search(r"\b(?:currently|nowadays|presently)\b", src_low)
            and re.search(r"\batualmente\b", seg, re.IGNORECASE)
        ):
            seg = re.sub(
                r"\batualmente\b",
                lambda m: _preserve_initial_case(m.group(0), "na verdade"),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'atualmente' ('actually') corrigido para 'na verdade'")

        if "comprehensive" in src_low and re.search(r"\bcompreensiv(o|a|os|as)\b", seg, re.IGNORECASE):
            seg = re.sub(
                r"\bcompreensiv(o|a|os|as)\b",
                lambda m: _preserve_initial_case(
                    m.group(0),
                    "abrangentes" if m.group(1).lower().endswith("s") else "abrangente",
                ),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'compreensivo(a)' ('comprehensive') corrigido para 'abrangente'")

        if (
            re.search(r"\blibrar(?:y|ies)\b", src_low)
            and not re.search(r"\bbookstores?\b", src_low)
            and re.search(r"\blivraria(s)?\b", seg, re.IGNORECASE)
        ):
            seg = re.sub(
                r"\blivraria(s)?\b",
                lambda m: _preserve_initial_case(m.group(0), "bibliotecas" if m.group(1) else "biblioteca"),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'livraria(s)' ('library/libraries') corrigido para 'biblioteca(s)'")

        if (
            re.search(r"\blarge(?:r|st)?\b", src_low)
            and not re.search(r"\b(?:wide|wider|widest|broad|width)\b", src_low)
            and re.search(r"\blarg(o|a|os|as)\b(?!\s+escalas?\b)", seg, re.IGNORECASE)
        ):
            seg = re.sub(
                r"\blarg(o|a|os|as)\b(?!\s+escalas?\b)",
                lambda m: _preserve_initial_case(
                    m.group(0),
                    "grandes" if m.group(1).lower().endswith("s") else "grande",
                ),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'largo(a)' ('large') corrigido para 'grande'")

        if (
            re.search(r"\bsensible\b", src_low)
            and not re.search(r"\bsensitiv(?:e|ity|ely)\b", src_low)
            and re.search(r"\bsensíve(l|is)\b", seg, re.IGNORECASE)
        ):
            seg = re.sub(
                r"\bsensíve(l|is)\b",
                lambda m: _preserve_initial_case(
                    m.group(0),
                    "razoáveis" if m.group(1).lower() == "is" else "razoável",
                ),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'sensível' ('sensible') corrigido para 'razoável'")

        if (
            re.search(r"\bsilicon\b", src_low)
            and not re.search(r"\bsilicone\b", src_low)
            and re.search(r"\bsilicone\b", seg, re.IGNORECASE)
        ):
            seg = re.sub(
                r"\bsilicone\b",
                lambda m: _preserve_initial_case(m.group(0), "silício"),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'silicone' ('silicon') corrigido para 'silício'")

        if (
            re.search(r"\bdata\s+fabrics?\b", src_low)
            and not re.search(r"\bfactor(?:y|ies)\b", src_low)
            and re.search(r"\bfábrica(s)?\s+de\s+dados\b", seg, re.IGNORECASE)
        ):
            seg = re.sub(
                r"\bfábrica(s)?\s+de\s+dados\b",
                lambda m: _preserve_initial_case(
                    m.group(0),
                    "malhas de dados" if m.group(1) else "malha de dados",
                ),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'fábrica de dados' ('data fabric') corrigido para 'malha de dados'")

        if (
            re.search(r"\bpretend(?:s|ing|ed)?\b", src_low)
            and not re.search(r"\bintend(?:s|ing|ed)?\b", src_low)
            and re.search(r"\bpretend(er|e|em|endo|ia)\b", seg, re.IGNORECASE)
        ):
            _pretend_map = {
                "er": "fingir",
                "e": "finge",
                "em": "fingem",
                "endo": "fingindo",
                "ia": "fingia",
            }
            seg = re.sub(
                r"\bpretend(er|e|em|endo|ia)\b",
                lambda m: _preserve_initial_case(m.group(0), _pretend_map[m.group(1).lower()]),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'pretender' ('pretend') corrigido para 'fingir'")

        if (
            re.search(r"\bnotice(?:s|d)?\b", src_low)
            and not re.search(r"\b(?:news|press|journal|media|headline)\b", src_low)
            and re.search(r"\bnotici(ar|amos|ou|ando)\b", seg, re.IGNORECASE)
        ):
            _notice_map = {
                "ar": "notar",
                "amos": "notamos",
                "ou": "notou",
                "ando": "notando",
            }
            seg = re.sub(
                r"\bnotici(ar|amos|ou|ando)\b",
                lambda m: _preserve_initial_case(m.group(0), _notice_map[m.group(1).lower()]),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato 'noticiar' ('notice') corrigido para 'notar'")

        if (
            re.search(r"\bequit(?:y|ies)\b", src_low)
            and re.search(
                r"\b(?:portfolio|stock|stocks|share|shares|market|markets|return|returns|debt|bond|bonds|asset|assets|fund|trading|valuation|balance\s+sheet|invest\w*|ticker|sector|capital)\b",
                src_low,
            )
            and not re.search(r"\b(?:fairness|diversity|inclusion|gender|social|health)\b", src_low)
            and re.search(r"\bequidade(s)?\b", seg, re.IGNORECASE)
        ):
            _eq_use_shares = bool(re.search(r"\b(?:equities|equity\s+(?:portfolio|market|markets|allocation|exposure|holdings|fund))\b", src_low))
            seg = re.sub(
                r"\bequidade(s)?\b",
                lambda m: _preserve_initial_case(
                    m.group(0),
                    "ações" if (m.group(1) or _eq_use_shares) else "patrimônio líquido",
                ),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato financeiro 'equidade(s)' ('equity/equities') corrigido")

        if (
            re.search(r"\bsecurities\b", src_low)
            and not re.search(r"\bsecurity\s+controls?\b", src_low)
            and re.search(r"\bseguranças\b", seg, re.IGNORECASE)
        ):
            seg = re.sub(
                r"\bseguranças\b",
                lambda m: _preserve_initial_case(m.group(0), "valores mobiliários"),
                seg,
                flags=re.IGNORECASE,
            )
            notes.append("Falso cognato financeiro 'seguranças' ('securities') corrigido para 'valores mobiliários'")

        # 2. Calques sintáticos independentes (preservando inicial maiúscula em início de frase)
        for rx, repl_pattern, msg in _CALQUE_PATTERNS:
            if rx.search(seg):
                seg = rx.sub(lambda m, rp=repl_pattern: _preserve_initial_case(m.group(0), m.expand(rp)), seg)
                notes.append(msg)

        # 3. Aspas curvas tipográficas em prosa ("..." -> “...”)
        if apply_curly_quotes and '"' in seg:
            new_seg = _STRAIGHT_QUOTES_PAIR_RE.sub(r"“\1”", seg)
            if new_seg != seg:
                seg = new_seg
                notes.append("Aspas retas convertidas para aspas curvas editoriais (“...”)")

        # 4. Normalização de travessão (-- -> —), meia-risca em intervalos numéricos (10-20 -> 10–20) e reticências (... -> …)
        if "--" in seg:
            new_seg = _DOUBLE_HYPHEN_DASH_RE.sub("—", seg)
            if new_seg != seg:
                seg = new_seg
                notes.append("Hífen duplo (--) convertido para travessão editorial (—)")
        if "..." in seg:
            new_seg = _TRIPLE_DOT_ELLIPSIS_RE.sub("…", seg)
            if new_seg != seg:
                seg = new_seg
                notes.append("Três pontos (...) convertidos para reticências tipográficas (…)")
        if "-" in seg:
            new_seg = _NUMERIC_RANGE_ENDASH_RE.sub(r"\1–\2", seg)
            if new_seg != seg:
                seg = new_seg
                notes.append("Hífen em intervalo numérico convertido para meia-risca (–)")

        polished_parts.append(seg)

    joined = "".join(polished_parts)
    final_text = apply_micro_typography_nbsp(joined, prevent_runt_line=prevent_runt_line)
    return (final_text, notes)
