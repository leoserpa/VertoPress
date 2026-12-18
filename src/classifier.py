"""Classificador semântico de blocos de PDF: Prosa, Código, Comentários, Matemática e Diagramas."""
import re
from typing import Dict, Any, List, Tuple, Optional
from .font_manager import detect_font_category

# Símbolos matemáticos Unicode frequentes em livros acadêmicos/técnicos
MATH_UNICODE_CHARS = set("∑∏∫∮∂∇∆√∞≈≠≤≥±×÷∈∉⊂⊃⊆⊇∪∩∀∃⇒⇔→↔↦⊕⊗⊥∥∠∧∨¬≡≅∝ℵℏℓℝℂℕℤℚαβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩ")

# Padrões de sintaxe inequívoca de código (evita falso positivo em prosa inglesa começando com 'with', 'from', 'for', 'if', etc.)
CODE_SYNTAX_PATTERNS = [
    re.compile(r"^\s*def\s+[A-Za-z_]\w*\s*\("),
    re.compile(r"^\s*class\s+[A-Za-z_]\w*\s*[:(\{]"),
    re.compile(r"^\s*import\s+[A-Za-z_][\w.]*"),
    re.compile(r"^\s*from\s+[A-Za-z_][\w.]*\s+import\s+"),
    re.compile(r"^\s*(?:elif|if|while|for)\s+.+:\s*$"),
    re.compile(r"^\s*(?:else|try|finally)\s*:\s*$"),
    re.compile(r"^\s*except(?:\s+\w+.*)?:\s*$"),
    re.compile(r"^\s*with\s+.+\s+as\s+[A-Za-z_]\w*\s*:"),
    re.compile(r"^\s*(?:async\s+def|await\s+[A-Za-z_]\w*\()"),
    re.compile(r"^\s*(?:const|let|var)\s+[A-Za-z_$]\w*\s*="),
    re.compile(r"^\s*(?:export\s+)?function\s+[A-Za-z_$]\w*\s*\("),
    re.compile(r"^\s*(?:public|private|protected)\s+(?:static\s+)?[A-Za-z_]\w*[\s<]"),
    re.compile(r"^\s*(?:SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|CREATE\s+TABLE)\b"),
    re.compile(r"[={}\[\]();]{2,}"),
    re.compile(r"^\s*>>>\s+"),
    re.compile(r"^\s*\$\s+[a-z][a-z0-9_\-]*"),
]

# Símbolos / padrões que indicam que um texto monoespaçado é realmente código, comando, caminho ou identificador (não prosa em inglês)
# Nota: usa `[A-Za-z_]\w*\.[A-Za-z_]` em vez de `[A-Za-z0-9]\.[A-Za-z0-9]` para não confundir decimais ('1.2B', '12.5%') com `obj.attr`.
MONO_CODE_SIGNAL_RE = re.compile(
    r"(?:[={}\[\];<>\\/|`~]|->|=>|::|\(\)|\w\(|_[A-Za-z0-9]|[a-z][A-Z]|[A-Za-z_]\w*\.[A-Za-z_]|^\s*[\$>\#]|^\s*--[a-z])"
)
# Sinais estritos de código (excluindo '=' e '/' isolados usados em cálculos em linguagem natural como '2021 net profit margin = 100M / 1B = 10%')
_STRICT_MONO_CODE_SIGNAL_RE = re.compile(
    r"(?:[{}\[\];<>\\|`~]|->|=>|::|\(\)|\w\(|_[A-Za-z0-9]|[a-z][A-Z]|[A-Za-z_]\w*\.[A-Za-z_]|^\s*[\$>\#]|^\s*--[a-z])"
)
CLI_COMMAND_PREFIX_RE = re.compile(
    r"^\s*(?:[%!]\s*)?(?:pip|pip3|uv|conda|python|python3|git|npm|npx|yarn|pnpm|docker|kubectl|curl|wget|cd|ls|mkdir|rm|cp|mv|cat|grep|sed|awk|ssh|sudo|apt|brew|go|cargo|java|javac|node|bash|sh|matplotlib|load_ext|timeit)\s+",
    re.IGNORECASE,
)


# Rótulos curtos comuns em exemplos de prompts de IA (traduzíveis, não código), com ou sem marcador/valor numérico
PROMPT_SINGLE_LABEL_RE = re.compile(
    r"^\s*(?:[•◦▪\-*]\s*)?(?:"
    r"(?:Question|Answer|Response|Prompt|Context|Instruction|Input|Output|Summary|Example|User|Assistant|System|Note|Task|Role|Query|Thought|Action|Observation)\s*:\s*$"
    r"|(?:Step|Stage|Phase|Part|Item|Rule|Option)\s+\d+\s*:\s*$"
    r"|(?:Revenue|Income|Profit|Margin|Cost|Price|Total|Score|Result|Budget|Sales|Expense)\s+\d{4}\s*:\s*[$€£¥]?\s*\d[\d.,]*\s*[KMBT%]?\s*$"
    r")",
    re.IGNORECASE,
)
# Placeholders descritivos em linguagem natural dentro de prompts (ex: '<email content>', '[QUESTION]', '{role_name}', '{{ system_prompt }}')
NATURAL_PLACEHOLDER_RE = re.compile(r"<[a-z][a-z0-9\s\-]{2,40}>|\[[A-Z][A-Z0-9\s\-_]{2,35}\]|\{+[a-zA-Z_][a-zA-Z0-9_\s\-]{1,40}\}+")


# Cabeçalhos Markdown (2..6 '#' + espaço ou símbolo como emoji, jamais '# ' de comentário Python ou '#include'), citações (`> `) e negrito fechado (**...**)
_MD_HEADING_PREFIX_RE = re.compile(r"(?m)^\s*#{2,6}(?:\s+|(?=[^\w#]))")
_MD_BLOCKQUOTE_PREFIX_RE = re.compile(r"(?m)^\s*>\s+")
_MD_BOLD_INLINE_RE = re.compile(r"\*\*([A-Za-z0-9][^*]{0,80})\*\*")
_MD_LIST_PREFIX_RE = re.compile(r"(?m)^\s*(?:[•◦▪\-*]\s+|\d+[.)]\s+)")
# Abreviações latinas comuns em prosa técnica que não são acesso a atributo (`obj.attr`)
_PROSE_LATIN_ABBR_RE = re.compile(r"\b(?:e\.g\.|i\.e\.|vs\.|etc\.)", re.IGNORECASE)
# Escalas/enums maiúsculos em prompts (ex.: '[STRONG | SOLID | MIXED | WEAK]'), sem confundir com listas Python
_PROMPT_CHOICE_ENUM_RE = re.compile(r"\[[A-Z][A-Z0-9\s\-_]*(?:\s*\|\s*[A-Z][A-Z0-9\s\-_]*)+\]")
# Barras simples entre duas palavras em prosa/índices financeiros (ex.: 'P/E', 'E/S', 'growing/declining', 'Healthcare/Utilities.')
_PROSE_WORD_SLASH_RE = re.compile(r"(?<![/\w.\-])([A-Za-z]{1,20})/([A-Za-z]{1,20})(?![/\w\-]|\.[A-Za-z0-9])")
_PROSE_ACRONYM_SLASH_RE = re.compile(r"(?<![/\w.\-])([A-Z]{1,5})/([A-Z]{1,5})(?![/\w\-]|\.[A-Za-z0-9])")
_PATH_OR_URL_SIGNAL_RE = re.compile(r"(?:https?://|//|\./|\.\./|/[A-Za-z0-9_\-]+/)")
# Aproximação numérica em prosa financeira (`~29.3`, `~11.8×`), sem afetar operador bitwise `~x`
_PROSE_APPROX_NUM_RE = re.compile(r"~(?=\d)")
# Rótulos de papel/cabeçalho de saída de agente em console (`[Agent Response]`, `[FinancialAnalyst]`)
_CONSOLE_ROLE_BADGE_RE = re.compile(r"(?m)^\s*\[[A-Z][A-Za-z ]{1,24}\](?=\s|$)")
# Ponto e vírgula separando cláusulas em prosa (`trailing earnings; JPM at`), sem afetar `;` em código
_PROSE_SEMICOLON_RE = re.compile(r"(?<=[A-Za-z0-9×%\)]);\s+(?=[A-Z])")


def _is_natural_language_mono_prose(cleaned: str) -> bool:
    """
    Detecta quando um bloco em fonte monoespaçada é na verdade um rótulo, saída Markdown
    ou frase em linguagem natural traduzível (ex: 'Constant width bold',
    '### Apple's Liquidity Ratios (2025)', '1. **Current Ratio**: **0.8933**',
    'Question: Is this email likely spam? <email content>', 'Answer:')
    e NÃO código-fonte executável.
    """
    if PROMPT_SINGLE_LABEL_RE.match(cleaned):
        return True
    # Remove cabeçalhos Markdown (## .. ######), marcadores de lista e negrito fechado (**texto**)
    # sem afetar comentários de código ('# comment'), diretivas ('#include') ou '**kwargs'.
    probe = _MD_HEADING_PREFIX_RE.sub("", cleaned)
    probe = _MD_BLOCKQUOTE_PREFIX_RE.sub("", probe)
    probe = _MD_LIST_PREFIX_RE.sub("", probe)
    probe = _MD_BOLD_INLINE_RE.sub(r"\1", probe)
    probe = _PROMPT_CHOICE_ENUM_RE.sub("choices", probe)
    probe = NATURAL_PLACEHOLDER_RE.sub("placeholder", probe)
    probe = _PROSE_LATIN_ABBR_RE.sub("eg", probe)
    probe = _PROSE_APPROX_NUM_RE.sub("", probe)
    probe = _CONSOLE_ROLE_BADGE_RE.sub("Agent", probe)
    probe = _PROSE_SEMICOLON_RE.sub(", ", probe)
    if not _PATH_OR_URL_SIGNAL_RE.search(probe):
        probe = _PROSE_ACRONYM_SLASH_RE.sub(r"\1\2", probe)
    words = re.findall(r"[A-Za-z]{2,}", probe)
    if len(words) >= 4 and not _PATH_OR_URL_SIGNAL_RE.search(probe):
        probe = _PROSE_WORD_SLASH_RE.sub(r"\1 \2", probe)
    # Permite títulos Markdown curtos de 1 palavra (ex.: '### Summary', '## Overview')
    is_md_heading = bool(_MD_HEADING_PREFIX_RE.match(cleaned))
    if len(words) < (1 if is_md_heading else 2):
        return False
    if MONO_CODE_SIGNAL_RE.search(probe):
        # Permite expressões financeiras/aritméticas em linguagem natural dentro de prompts
        # (ex.: '2021 net profit margin = 100M / 1B = 10%') desde que tenha 3+ palavras em inglês
        # e nenhum sinal estrito de sintaxe de código.
        if not (len(words) >= 3 and not _STRICT_MONO_CODE_SIGNAL_RE.search(probe) and re.search(r"[=≈]\s*[\d$€£¥]", probe)):
            return False
    if CLI_COMMAND_PREFIX_RE.match(probe):
        return False
    if any(pat.search(ln) for ln in probe.splitlines() for pat in CODE_SYNTAX_PATTERNS):
        return False
    return True

# Padrões de comentários dentro de linhas de código
CODE_COMMENT_PATTERNS = [
    # Python / Shell / R / YAML / Ruby comment: # comment (avoiding shebang #! or hex colors #fff inside quotes)
    re.compile(r"^(\s*(?:[^\"'#\n]*?))(#\s+[^\n]+)$"),
    # C / JS / Java / Go / Rust single-line comment: // comment
    re.compile(r"^(\s*(?:[^\"'\n]*?))(//\s*[^\n]+)$"),
    # SQL / Lua / Haskell comment: -- comment
    re.compile(r"^(\s*(?:[^\"'\n]*?))(--\s+[^\n]+)$"),
]

# Padrão para números de página isolados, cabeçalhos puramente numéricos, marcadores isolados ou URLs isoladas
PURE_NUMBER_OR_SYMBOL_RE = re.compile(r"^[\d\s.,:/\-–—−()\[\]|+*^=%$#@!~`<>?■▪•◆▲►★¡]+$")
URL_OR_EMAIL_RE = re.compile(r"^(https?://\S+|www\.\S+|\S+@\S+\.\S+)$", re.IGNORECASE)
ISOLATED_MATH_FUNC_RE = re.compile(r"^(?:var|cov|corr|std|lim|min|max|arg|exp|log|ln|sin|cos|tan|det|dim|sgn|mod|inf|sup)$", re.IGNORECASE)
SHORT_ENGLISH_WORDS = frozenset({
    "a", "i", "in", "on", "of", "to", "or", "if", "is", "it", "be", "by", "as", "at",
    "we", "no", "so", "do", "up", "an", "he", "me", "my", "us", "go", "ok", "hi", "am",
    "id", "ai", "ml", "ui", "ux", "db", "ip", "os", "qa", "cd", "ci", "ab", "vs",
})
INLINE_MATH_EXPR_RE = re.compile(
    r"(?:[A-Za-z]\([A-Za-z0-9_,\s]+\)\s*=\s*[^\s,.;]+|[A-Za-z0-9_]+\s*[=<>≤≥≈≠±×÷+\-]\s*[A-Za-z0-9_(\[∑∏∫√]+)"
)


# Padrão estrutural pré-compilado para reconhecer listagens de código em fontes Type3 (ex.: Manning/DocBook)
# sem confundir prosa comum contendo palavras como 'from', 'class' ou 'return' no meio de uma frase.
_TYPE3_CODE_HINT_RE = re.compile(
    r"(?m)(?:"
    r"^\s*#\s+\S"
    r"|^\s*(?:import\s+[A-Za-z_]|from\s+[A-Za-z_][\w.]*\s+import\b|def\s+[A-Za-z_]\w*\s*\(|class\s+[A-Za-z_]\w*\s*[:(\{]|return\b|SELECT\b|INSERT\s+INTO\b|UPDATE\b|DELETE\s+FROM\b|CREATE\s+TABLE\b)"
    r"|\b[A-Za-z_]\w*\s*=\s*[\[\{\"'\w(]"
    r"|\b[A-Za-z_]\w*\.[A-Za-z_]\w*\s*\("
    r")"
)


def is_math_heavy_text(text: str) -> bool:
    """Verifica se uma string curta ou linha é predominantemente uma equação matemática."""
    stripped = text.strip()
    if not stripped:
        return False
    alpha_words = re.findall(r"[A-Za-z]{4,}", stripped)
    has_math_op = any(op in stripped for op in ("=", "≤", "≥", "≈", "≠", "∑", "∏", "∫", "±", "→", "⇔"))
    # Se há caracteres matemáticos dedicados:
    # - Sem palavras em inglês de 4+ letras (ex: 'α + β'), é matemática pura.
    # - Com até 1 palavra de 4+ letras (ex: 'where x_i = ∑ w_i'), só é MATH_BLOCK se tiver operador de equação!
    #   (Assim, rótulos de tabela como 'Human α' viram PROSE com tag inline <m>α</m> em vez de serem pulados!)
    if any(c in MATH_UNICODE_CHARS for c in stripped):
        if len(alpha_words) == 0:
            return True
        if len(alpha_words) == 1 and has_math_op:
            return True
    if len(alpha_words) == 0 and has_math_op:
        return True
    return False


def classify_block(
    spans: List[Dict[str, Any]],
    block_text: str,
    in_vector_drawing_region: bool = False,
) -> str:
    """
    Classifica um bloco de texto extraído do PDF em:
    - 'SKIP': Números de página isolados, pontuação isolada, URLs puras.
    - 'MATH_BLOCK': Equação matemática isolada (não deve ser traduzida como prosa).
    - 'CODE_BLOCK': Bloco de código-fonte (apenas comentários internos serão traduzidos).
    - 'DIAGRAM_LABEL': Rótulo textual curto dentro de um diagrama vetorial.
    - 'PROSE': Texto normal, títulos, notas, legendas, tabelas.
    """
    cleaned = block_text.strip()
    if not cleaned:
        return "SKIP"
    if PURE_NUMBER_OR_SYMBOL_RE.match(cleaned) or URL_OR_EMAIL_RE.match(cleaned):
        return "SKIP"
    # Variáveis matemáticas isoladas de 1 letra minúscula (ex.: 'n', 'i', 'x' em denominadores/limites)
    if len(cleaned) == 1 and cleaned.islower() and cleaned != "a":
        return "SKIP"
    # Micro-variáveis matemáticas com subscrito/sobrescrito (ex.: 'Yt', 'Yc', 'Xi') ou operadores isolados ('var', 'cov')
    if ISOLATED_MATH_FUNC_RE.match(cleaned) and any(bool(s.get("flags", 0) & 2) for s in spans):
        return "MATH_BLOCK"
    if (
        len(cleaned) == 2
        and cleaned[0].isupper()
        and cleaned[1].islower()
        and cleaned.lower() not in SHORT_ENGLISH_WORDS
        and any(bool(s.get("flags", 0) & 2) or float(s.get("size", 10.0)) <= 8.5 for s in spans)
    ):
        return "MATH_BLOCK"

    total_chars = sum(len(s.get("text", "").strip()) for s in spans) or 1
    mono_chars = sum(
        len(s.get("text", "").strip())
        for s in spans
        if detect_font_category(s.get("font", ""), s.get("flags", 0)) == "mono"
    )
    math_chars = sum(
        len(s.get("text", "").strip())
        if detect_font_category(s.get("font", ""), s.get("flags", 0)) == "math"
        else sum(1 for c in s.get("text", "") if c in MATH_UNICODE_CHARS)
        for s in spans
    )

    # 1. Verifica se é bloco de código:
    #    - Se >=65% fonte monoespaçada: só bloqueia se NÃO for frase/rótulo puramente em linguagem natural (ex: 'Constant width bold')
    #    - Se fonte proporcional (prosa): só bloqueia se >=75% das linhas (mínimo 2) tiverem sintaxe inequívoca de código
    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    code_pattern_hits = sum(
        1 for ln in lines if any(pat.search(ln) for pat in CODE_SYNTAX_PATTERNS)
    )
    mono_ratio = mono_chars / total_chars
    type3_chars = sum(
        len(s.get("text", "").strip())
        for s in spans
        if "type3" in str(s.get("font", "")).lower()
    )
    type3_ratio = type3_chars / total_chars
    has_code_syntax_hint = bool(code_pattern_hits >= 1 or _TYPE3_CODE_HINT_RE.search(cleaned))
    if mono_ratio >= 0.65:
        if not _is_natural_language_mono_prose(cleaned):
            return "CODE_BLOCK"
    elif type3_ratio >= 0.65 and has_code_syntax_hint and not is_math_heavy_text(cleaned):
        if not _is_natural_language_mono_prose(cleaned):
            return "CODE_BLOCK"
    elif len(lines) >= 2 and (code_pattern_hits / len(lines) >= 0.75):
        return "CODE_BLOCK"

    # 2. Verifica se é equação matemática isolada (inclui caracteres de controle de fontes Type3/CMEX, PUA F8E0-F8FF e expressões algébricas puras)
    #    Ignora BEL (\x07) / BS (\x08) isolados de PDFs Apress/Springer quando acompanhados de palavras em prosa sem matemática real!
    has_eq_op = any(op in cleaned for op in ("=", "≤", "≥", "≈", "≠", "∑", "∏", "∫"))
    has_pua_math = any(0xF8E0 <= ord(c) <= 0xF8FF for c in cleaned)
    has_low_ctrl = any(ord(c) < 32 and c not in "\n\r\t\x07\x08" for c in cleaned)
    has_bel_bs_only = any(c in "\x07\x08" for c in cleaned)
    has_alg_op = any(op in cleaned for op in ("+", "-", "−", "/", "=", "^", "_", "*", "∗", "×"))
    alpha_words_4 = re.findall(r"[A-Za-z]{4,}", cleaned)
    math_ratio = math_chars / total_chars
    has_ctrl_glyph = has_pua_math or has_low_ctrl or (has_bel_bs_only and len(alpha_words_4) == 0)
    if (
        has_ctrl_glyph
        or (math_ratio >= 0.65 and len(alpha_words_4) <= 2)
        or (math_ratio >= 0.55 and has_eq_op and len(alpha_words_4) <= 3)
        or (len(alpha_words_4) == 0 and has_alg_op and len(cleaned) <= 45 and any(ch.isalpha() for ch in cleaned))
        or is_math_heavy_text(cleaned)
    ):
        return "MATH_BLOCK"

    # 3. Verifica se está dentro de uma região de diagrama vetorial e é um rótulo curto (nunca títulos display >= 16.5pt!)
    max_span_sz = max((float(s.get("size", 10.0)) for s in spans), default=10.0)
    if in_vector_drawing_region and max_span_sz < 16.5 and len(cleaned) <= 90 and len(lines) <= 3:
        return "DIAGRAM_LABEL"

    return "PROSE"


C_PREPROCESSOR_DIRECTIVE_RE = re.compile(
    r"^(?:include\s*[<\"']|define\s+[A-Za-z_]\w*(?:\s|$)|ifdef\b|ifndef\b|endif\b|elif\b|pragma\b|undef\b|error\s+[^a-z]|region\b|endregion\b)"
)
LINTER_PRAGMA_DIRECTIVE_RE = re.compile(
    r"^(?:noqa\b|type:\s*ignore\b|pylint:|flake8:|pyright:|fmt:\s*(?:off|on)|@ts-ignore\b|eslint-disable\b)",
    re.IGNORECASE,
)


def extract_code_comment(line_text: str) -> Optional[Tuple[str, str, str]]:
    """
    Analisa uma linha de bloco de código.
    Se houver um comentário traduzível (ex: '# Calculate mean' ou '// Initialize buffer'),
    mesmo após strings entre aspas na mesma linha, retorna (codigo_prefixo, marcador_comentario, texto_comentario).
    Caso contrário, retorna None.
    """
    stripped = line_text.strip()
    if not stripped or stripped.startswith("#!"):
        return None

    in_single = False
    in_double = False
    escaped = False
    n = len(line_text)

    for i, ch in enumerate(line_text):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue

        if not in_single and not in_double:
            # Verifica '#' (ignorando diretivas C/C++ #include/#define/#pragma e pragmas de linter # noqa / # type: ignore)
            if ch == "#":
                prefix = line_text[:i]
                rest_hash = line_text[i + 1:]
                if not rest_hash:
                    continue
                if not rest_hash[0].isspace():
                    if (
                        not prefix.strip()
                        and not C_PREPROCESSOR_DIRECTIVE_RE.match(rest_hash.strip())
                        and len(rest_hash.strip().split()) >= 4
                        and re.match(r"^[A-Za-z_][A-Za-z0-9_]{2,}\s+[a-z]{2,}\b", rest_hash.strip())
                    ):
                        return (prefix, "#", rest_hash.strip())
                    continue
                comment_body = rest_hash.strip()
                if C_PREPROCESSOR_DIRECTIVE_RE.match(comment_body) or LINTER_PRAGMA_DIRECTIVE_RE.match(comment_body):
                    return None
                if re.search(r"[A-Za-z]{3,}", comment_body):
                    return (prefix, "#", comment_body)
                return None
            # Verifica '//' ou '--' (ignorando flags CLI '--quiet', divisão inteira 'a // b' e URLs 'http://')
            if i + 1 < n and line_text[i:i + 2] in ("//", "--"):
                marker = line_text[i:i + 2]
                prefix = line_text[:i]
                rest = line_text[i + 2:]
                if marker == "--":
                    # Em SQL/Lua, '--' de comentário DEVE ser seguido de espaço e NÃO pode ser flag CLI (ex: 'pip install --quiet')
                    # nem travessão ASCII ('--') no meio de texto/prompt (ex: '- growth_rate: 0.08 (8%) -- use unless...').
                    if not rest or not rest[0].isspace():
                        continue
                    if CLI_COMMAND_PREFIX_RE.match(prefix.lstrip("!%")):
                        continue
                    _pref_s = prefix.strip()
                    if _pref_s and not re.search(
                        r"\b(?:SELECT|FROM|WHERE|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|TABLE|JOIN|GROUP\s+BY|ORDER\s+BY|VALUES|SET|HAVING|LIMIT|BEGIN|END|DECLARE|RETURN)\b|;",
                        _pref_s,
                        re.IGNORECASE,
                    ):
                        continue
                if marker == "//":
                    if prefix.rstrip().endswith(":"):
                        continue
                    # Se houver um '#' mais adiante na linha ou se parecer divisão inteira (ex: 'total_nodes // 2)')
                    if "#" in rest or re.match(r"^\s*[0-9A-Za-z_]+\s*[)+\-*/\]:]", rest):
                        continue
                comment_body = rest.strip()
                if re.match(r"^(?:@ts-ignore|@ts-expect-error|eslint-disable|prettier-ignore|nolint)\b", comment_body, re.IGNORECASE):
                    return None
                if re.search(r"[A-Za-z]{3,}", comment_body):
                    return (prefix, marker, comment_body)
                return None

    return None
