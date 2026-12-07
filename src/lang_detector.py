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
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+")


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
