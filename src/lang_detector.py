"""
Detector leve de idioma (Inglês vs. Português do Brasil) em CPU via `lingua-language-detector`.

Usado pelo `check-batch` (`src/verifier.py`) e `check-images` (`src/image_auditor.py`) para
detectar títulos de passos em inglês antes de `:` e frases residuais em inglês sem depender
apenas de listas estáticas de verbos em regex.

Possui fallback 100% gracioso caso `lingua-language-detector` não esteja instalado no ambiente.
"""
import re
from typing import Any, Dict, Optional

_DETECTOR_CACHE: Dict[str, Any] = {"initialized": False, "detector": None}

# Acentos e cedilha típicos do português (nunca aparecem em inglês comum)
_PT_DIACRITICS_RE = re.compile(r"[ãõçêâôáéíóúàÃÕÇÊÂÔÁÉÍÓÚÀ]")

# Palavras funcionais inequívocas do português (evita falso positivo em frases PT-BR
# repletas de nomes próprios/produtos em inglês como "Usando GitHub Actions com Databricks Asset Bundles")
_PT_STOPWORDS = frozenset({
    "para", "com", "como", "usando", "sobre", "entre", "quando", "onde",
    "você", "voce", "neste", "nesta", "pelo", "pela", "pelos", "pelas",
    "dos", "das", "nos", "nas", "que", "não", "nao", "são", "sao",
    "será", "sera", "pode", "podem", "podemos", "aqui", "agora", "depois",
    "antes", "após", "apos", "cada", "todos", "todas", "outro", "outra",
    "outros", "outras", "este", "esta", "estes", "estas", "esse", "essa",
    "isso", "isto", "seu", "sua", "seus", "suas", "nosso", "nossa",
    "criar", "crie", "adicionar", "adicione", "definir", "defina",
    "escolher", "escolha", "validar", "valide", "implantar", "implante",
    "executar", "execute", "configurar", "configure", "verificar", "verifique",
    "abrir", "abra", "clicar", "clique", "selecionar", "selecione",
    "carregar", "carregue", "salvar", "salve", "gravar", "grave",
    "ler", "lendo", "filtrar", "filtrando", "mesclar", "mesclando",
    "atualizar", "atualizando", "monitorar", "monitorando", "remover", "excluir",
    "habilitar", "ativar", "conectar", "instalar", "importar", "testar",
})

_PROTECTED_TAG_RE = re.compile(r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>", re.IGNORECASE | re.DOTALL)
_BR_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+")
_CURLY_QUOTE_TITLE_RE = re.compile(r"“[^”]{2,120}”")
_SEGMENT_SPLIT_RE = re.compile(r"(?:\n+|(?<=[.!?])\s+|\s*(?:—|--)\s*|;\s+)")
_FSTRING_PLACEHOLDER_RE = re.compile(r"\{[^{}\n]{1,40}\}")
_CODE_STMT_RE = re.compile(
    r"^\s*(?:import|from|def|class|return|raise|for|while|if|elif|else|try|except|finally|with|"
    r"async\s+def|await|yield|pass|break|continue|const|let|var|function|SELECT|CREATE|ALTER|DROP|INSERT|UPDATE)\b"
)
_CODE_ASSIGN_RE = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_.\[\]]*\s*=\s*")
_CODE_CALL_ONLY_RE = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_.]*\s*\([^)]*\)\s*,?\s*$")
_STRING_LITERAL_RE = re.compile(r"""(?:[fFrRbBuU]{0,2})(?:"([^"\n]{18,})"|'([^'\n]{18,})')""")
_ASCII_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'\-/]*$")
_CODE_OP_RE = re.compile(r"(?:==|!=|=>|::|\[[^\]]*\]\s*=)")
_NUM_SYM_TOKEN_RE = re.compile(r"[+\-~$\d.,/%]+")
_PT_UNAMBIGUOUS_BREAKS = _PT_STOPWORDS | frozenset({
    "de", "da", "do", "das", "dos", "na", "nas", "nos", "um", "uma", "por",
    "ao", "aos", "ou", "mas", "mais", "menos", "muito", "sugere", "sugerem",
    "indica", "indicam", "mostra", "mostram", "apresenta", "apresentam",
    "representa", "permite", "garante", "apenas", "somente", "tambem",
})

# Palavras funcionais inequívocas do inglês (evita falso positivo em listas de nomes próprios/produtos)
_EN_SEGMENT_FUNCTION_WORDS = frozenset({
    "the", "and", "with", "from", "that", "this", "which", "should", "would",
    "could", "between", "however", "instead", "when", "where", "while",
    "through", "across", "without", "under", "into", "against", "during",
    "within", "before", "after", "about", "their", "these", "those", "have",
    "has", "were", "been", "being", "are", "was", "for", "your", "our",
    "they", "them", "must", "will", "not", "only", "also", "more", "most",
    "each", "every", "such", "other", "both", "than", "then", "onto",
    "using", "based", "given", "shown", "below", "above",
})


def _get_detector() -> Optional[Any]:
    if _DETECTOR_CACHE["initialized"]:
        return _DETECTOR_CACHE["detector"]
    _DETECTOR_CACHE["initialized"] = True
    try:
        from lingua import Language, LanguageDetectorBuilder

        det = (
            LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.PORTUGUESE)
            .with_low_accuracy_mode()
            .build()
        )
        _DETECTOR_CACHE["detector"] = det
        return det
    except Exception:
        _DETECTOR_CACHE["detector"] = None
        return None


def is_lingua_available() -> bool:
    """Retorna `True` se `lingua-language-detector` estiver disponível no ambiente."""
    return _get_detector() is not None


def detect_residual_english(
    text: str,
    min_confidence: float = 0.85,
    min_words: int = 2,
) -> Optional[Dict[str, Any]]:
    """
    Avalia se um trecho de prosa ou título de passo (já sem tags `<c>`/`<m>`/`<code>`)
    está majoritariamente em inglês.

    Retorna `{"en_confidence": float, "excerpt": str}` quando detecta inglês residual
    com confiança `>= min_confidence`, ou `None` quando está em português, ambíguo
    ou quando `lingua-language-detector` não está instalado.
    """
    det = _get_detector()
    if det is None or not text:
        return None

    cleaned = _PROTECTED_TAG_RE.sub(" ", str(text))
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None

    # Qualquer acento/cedilha PT-BR descarta falso positivo imediatamente
    if _PT_DIACRITICS_RE.search(cleaned):
        return None

    words = _WORD_RE.findall(cleaned)
    if len(words) < min_words:
        return None

    lower_words = [w.lower() for w in words]
    pt_hits = sum(1 for w in lower_words if w in _PT_STOPWORDS)
    # Se há stopword/verbo inequívoco PT-BR (1 em frase curta <= 6 palavras, ou >= 2 em frase longa), não é inglês puro
    if (len(words) <= 6 and pt_hits >= 1) or pt_hits >= 2:
        return None

    try:
        confs = det.compute_language_confidence_values(cleaned)
    except Exception:
        return None

    en_conf = 0.0
    for cv in confs:
        if getattr(cv.language, "name", "") == "ENGLISH":
            en_conf = float(cv.value)
            break

    if en_conf >= min_confidence:
        return {
            "en_confidence": round(en_conf, 3),
            "excerpt": cleaned[:100],
        }
    return None


def detect_residual_english_segments(
    text: str,
    min_confidence: float = 0.92,
    min_words: int = 5,
    segment_min_confidence: float = 0.93,
) -> Optional[Dict[str, Any]]:
    """
    Detecta inglês residual tanto no bloco inteiro quanto **frase por frase / linha por linha**
    (capturando trechos mistos EN + PT-BR dentro do mesmo parágrafo ou caixa escura).

    Ignora tags `<c>`/`<m>`/`<code>`, URLs e títulos curtos entre aspas tipográficas (`“...”`),
    e exige pelo menos uma palavra funcional inequívoca do inglês nos sub-segmentos para
    jamais gerar falso positivo em listas de nomes de produtos ou bibliotecas.
    """
    whole_hit = detect_residual_english(text, min_confidence=min_confidence, min_words=min_words)
    if whole_hit is not None:
        return whole_hit

    det = _get_detector()
    if det is None or not text:
        return None

    pre = _PROTECTED_TAG_RE.sub(" ", str(text))
    pre = _BR_TAG_RE.sub("\n", pre)
    pre = _HTML_TAG_RE.sub(" ", pre)
    pre = _URL_RE.sub(" ", pre)
    pre = _CURLY_QUOTE_TITLE_RE.sub(" ", pre)

    for raw_seg in _SEGMENT_SPLIT_RE.split(pre):
        seg = re.sub(r"\s+", " ", raw_seg).strip(" \t\r\n>•-*#[]()")
        if not seg:
            continue
        if _PT_DIACRITICS_RE.search(seg):
            continue
        words = _WORD_RE.findall(seg)
        if len(words) < min_words:
            continue
        low_words = [w.lower() for w in words]
        if any(w in _PT_STOPWORDS for w in low_words):
            continue
        if not any(w in _EN_SEGMENT_FUNCTION_WORDS for w in low_words):
            continue
        seg_hit = detect_residual_english(seg, min_confidence=segment_min_confidence, min_words=min_words)
        if seg_hit is not None:
            seg_hit["segment_level"] = True
            return seg_hit
    return None


def _is_pure_code_line(line: str) -> bool:
    """Retorna True se a linha for código executável puro (sem literal longo de prosa/prompt)."""
    s = line.strip()
    if not s or " " not in s:
        return True
    has_long_prose_str = any(
        len(_WORD_RE.findall(m.group(1) or m.group(2) or "")) >= 5
        for m in _STRING_LITERAL_RE.finditer(s)
    )
    if _CODE_STMT_RE.match(s) and '"""' not in s and "'''" not in s and not has_long_prose_str:
        return True
    if _CODE_ASSIGN_RE.match(s) and '"""' not in s and "'''" not in s and not has_long_prose_str:
        return True
    if _CODE_CALL_ONLY_RE.match(s) and not has_long_prose_str:
        return True
    if not has_long_prose_str and _CODE_OP_RE.search(s):
        return True
    tokens = s.split()
    code_like_tokens = sum(
        1 for tok in tokens
        if "_" in tok or "()" in tok or tok.endswith((");", "){", "]:")) or "::" in tok
    )
    if not has_long_prose_str and len(tokens) >= 3 and (code_like_tokens / len(tokens)) >= 0.45:
        return True
    return False


def _scan_ascii_english_run(
    seg: str,
    min_words: int = 6,
    min_confidence: float = 0.93,
) -> Optional[Dict[str, Any]]:
    """
    Detecta corridas contíguas em inglês (>= min_words palavras ASCII sem stopwords PT-BR
    e com >= 2 stopwords funcionais EN) embutidas dentro de uma frase que também contém PT-BR.
    """
    runs: list[list[str]] = []
    cur_run: list[str] = []
    for raw_tok in seg.split():
        cleaned_tok = raw_tok.strip(" \t\r\n.,;:!?\"'“”‘’()[]{}*`>•-—")
        if not cleaned_tok:
            if len(cur_run) >= min_words:
                runs.append(cur_run)
            cur_run = []
            continue
        # Ignora tokens puramente numéricos/percentuais/símbolos curtos sem quebrar a frase (ex: "(+16%)", "2.49")
        if _NUM_SYM_TOKEN_RE.fullmatch(cleaned_tok):
            continue
        if (
            _PT_DIACRITICS_RE.search(cleaned_tok)
            or not _ASCII_WORD_RE.match(cleaned_tok)
            or cleaned_tok.lower() in _PT_UNAMBIGUOUS_BREAKS
        ):
            if len(cur_run) >= min_words:
                runs.append(cur_run)
            cur_run = []
            continue
        cur_run.append(cleaned_tok)
    if len(cur_run) >= min_words:
        runs.append(cur_run)

    for run in runs:
        en_func_hits = sum(1 for w in run if w.lower() in _EN_SEGMENT_FUNCTION_WORDS)
        if en_func_hits < 2:
            continue
        probe = " ".join(run)
        hit = detect_residual_english(probe, min_confidence=min_confidence, min_words=min_words)
        if hit is not None:
            hit["segment_level"] = True
            hit["mixed_language"] = True
            return hit
    return None


def detect_mixed_language_prompt_or_box(
    text: str,
    *,
    require_pt_context: bool = True,
    strip_protected: bool = True,
    min_words: int = 5,
    min_confidence: float = 0.92,
) -> Optional[Dict[str, Any]]:
    """
    Detector cirúrgico de coerência de idioma para prompts, caixas escuras e sentenças mistas EN + PT-BR:
    - Ignora código executável puro (zero falso positivo em blocos `CODE_BLOCK` intocados ou código com comentário PT-BR).
    - Quando o bloco já contém português (tradução parcial), verifica cada linha, string literal de prompt
      e corrida intra-frase em busca de trechos descritivos em inglês deixados sem tradução.
    """
    det = _get_detector()
    if det is None or not text:
        return None

    pre = str(text)
    if strip_protected:
        pre = _PROTECTED_TAG_RE.sub(" ", pre)
    pre = _BR_TAG_RE.sub("\n", pre)
    pre = _HTML_TAG_RE.sub(" ", pre)
    pre = _URL_RE.sub(" ", pre)
    pre = _FSTRING_PLACEHOLDER_RE.sub(" ", pre)
    pre = _CURLY_QUOTE_TITLE_RE.sub(" ", pre)

    all_words_low = [w.lower() for w in _WORD_RE.findall(pre)]
    pt_word_hits = sum(1 for w in all_words_low if w in _PT_STOPWORDS)
    has_pt = bool(_PT_DIACRITICS_RE.search(pre)) or pt_word_hits >= 2
    if require_pt_context and not has_pt:
        return None

    candidates: list[str] = []
    for raw_line in pre.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Extrai strings literais longas de prompt dentro de linhas Python (ex.: `f"Get only the latest news..."`)
        # sem descartar eventual texto de prosa fora das aspas quando o restante não for código puro.
        str_matches = [m.group(1) or m.group(2) or "" for m in _STRING_LITERAL_RE.finditer(line)]
        if str_matches:
            for sm in str_matches:
                if len(_WORD_RE.findall(sm)) >= min_words:
                    candidates.append(sm)
            remainder = _STRING_LITERAL_RE.sub(" ", line).strip()
            if remainder and not _is_pure_code_line(remainder):
                candidates.append(remainder)
            continue
        if _is_pure_code_line(line):
            continue
        candidates.append(line)

    for cand in candidates:
        for raw_seg in _SEGMENT_SPLIT_RE.split(cand):
            seg = re.sub(r"\s+", " ", raw_seg).strip(" \t\r\n>•-*#[]()\"'`")
            if not seg:
                continue
            words = _WORD_RE.findall(seg)
            if len(words) < min_words:
                continue
            low_words = [w.lower() for w in words]
            if not any(w in _EN_SEGMENT_FUNCTION_WORDS for w in low_words):
                continue
            has_seg_pt = bool(_PT_DIACRITICS_RE.search(seg)) or any(w in _PT_STOPWORDS for w in low_words)
            if not has_seg_pt:
                seg_hit = detect_residual_english(seg, min_confidence=min_confidence, min_words=min_words)
                if seg_hit is not None:
                    seg_hit["segment_level"] = True
                    seg_hit["mixed_language"] = True
                    return seg_hit
            elif len(words) >= 9:
                run_hit = _scan_ascii_english_run(seg, min_words=max(6, min_words), min_confidence=max(0.93, min_confidence))
                if run_hit is not None:
                    return run_hit
    return None
