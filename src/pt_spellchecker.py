"""Revisor ortográfico 100% offline para Português do Brasil (`spylls` + dicionário Hunspell `pt_BR`)."""
import re
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from .config import BASE_DIR

_DICTIONARY = None
_DICT_CHECKED = False
_LOOKUP_CACHE: Dict[str, bool] = {}

_PROTECTED_BLOCK_RE = re.compile(
    r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_EMAIL_RE = re.compile(r"(?:https?://\S+|www\.\S+|\S+@\S+)", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"\[[A-Z0-9_ -]{2,}\]|\{[A-Za-z0-9_]+\}")
_TOKEN_RE = re.compile(r"\b[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'\-]{2,}[A-Za-zÀ-ÿ]\b")
_ABBREV_WITH_DOT: Set[str] = {
    "comp", "classif", "repres", "lanç", "aprox", "pág", "págs", "figs", "núm", "refs",
    "trad", "orig", "proc", "sist", "entr", "saíd", "conhec", "espec", "técn", "otim",
}
_ENCLITIC_SUFFIXES = ("-se", "-me", "-te", "-nos", "-vos", "-lhe", "-lhes", "-lo", "-la", "-los", "-las", "-no", "-na", "-nos", "-nas")

# Neologismos técnicos consagrados em IA/engenharia de software PT-BR ausentes em dicionários Hunspell antigos
_TECH_PT_BR_ALLOWLIST: Set[str] = {
    "token", "tokens", "tokenização", "tokenizador", "tokenizadores", "tokenizar", "tokenizado", "tokenizados",
    "embedding", "embeddings", "prompt", "prompts", "prompting", "transformer", "transformers",
    "dataset", "datasets", "chunk", "chunks", "chunking", "batch", "batches", "pipeline", "pipelines",
    "framework", "frameworks", "benchmark", "benchmarks", "reranker", "rerankers", "reranking",
    "ranqueamento", "ranquear", "ranqueado", "ranqueados", "reordenador", "reordenadores", "reordenamento",
    "hiperparâmetro", "hiperparâmetros", "autoatenção", "multicabeça", "multicabeças", "subpalavra", "subpalavras",
    "pré-treinado", "pré-treinada", "pré-treinados", "pré-treinadas", "pré-treinamento", "pós-treinamento",
    "codificador", "codificadores", "decodificador", "decodificadores", "vetorização", "vetorizar", "vetorizado",
    "vetorizados", "clusterização", "clusterizar", "clusters", "cluster", "agrupamentos",
    "alucinação", "alucinações", "alucinar", "factualidade", "inferência", "quantização", "quantizado", "quantizados",
    "destilação", "adaptador", "adaptadores", "normalização", "regularização", "otimizador", "otimizadores",
    "overfitting", "underfitting", "backpropagation", "dropout", "softmax", "sigmoid", "relu", "gelu",
    "checkpoint", "checkpoints", "finetuning", "fine-tuning", "zero-shot", "few-shot", "one-shot",
    "word2vec", "fasttext", "bertopic", "langchain", "llamaindex", "huggingface", "pytorch", "tensorflow",
    "numpy", "pandas", "polars", "sklearn", "scikit", "docker", "kubernetes", "github", "gitlab", "linux",
    "python", "javascript", "typescript", "markdown", "json", "yaml", "regex", "onnx", "cuda",
    "microserviço", "microserviços", "serverless", "frontend", "backend", "fullstack", "devops", "mlops",
    "chatbot", "chatbots", "copilot", "copilots", "agentic", "guardrail", "guardrails", "fallback",
    "baseline", "baselines", "throughput", "latência", "escalabilidade", "observabilidade", "rastreabilidade",
    "multimodal", "multimodais", "unimodal", "bilinear", "inpainting", "upscaling", "supersampling",
    "subword", "subwords", "tokenizer", "tokenizers", "retriever", "retrievers", "encoder", "encoders",
    "decoder", "decoders", "logits", "logit", "perplexidade", "entropia", "cosseno", "euclidiana",
    "vetoriais", "tabular", "tabulares", "paramétrico", "paramétrica", "paramétricos", "paramétricas",
    "não-paramétrico", "autoencoders", "autoencoder", "diffusers", "diffusion", "indentação", "indentações",
    "feedback", "feedbacks", "subótimo", "subótima", "subótimos", "subótimas", "unigrama", "unigramas",
    "bigrama", "bigramas", "trigrama", "trigramas", "pré-processamento", "pós-processamento", "pré-processar",
    "fork", "forks", "webhook", "webhooks", "endpoint", "endpoints", "payload", "payloads", "middleware",
    "multilíngue", "multilíngues", "monolíngue", "monolíngues", "bilíngue", "bilíngues",
    "patch", "patches", "feedforward", "template", "templates", "pixelado", "pixelada", "pixelados", "pixeladas",
    "autoconsistência", "autossupervisionado", "autossupervisionada", "multiconsulta", "semidifícil",
    "chain-of-thought", "bag-of-words", "self-attention", "cross-attention", "multi-head",
    "log", "logs", "logger", "stream", "streaming", "backfill", "changelog", "params", "evals",
    "pod", "pods", "proxy", "proxies", "commit", "commits", "lakehouse",
    "agêntico", "agêntica", "agênticos", "agênticas",
    "subsegundo", "subsegundos", "subamostrado", "subamostrada", "subamostrados", "subamostradas",
    "autoescala", "autoescalador", "featurizado", "featurizada", "featurizados", "featurizadas",
}
_TECH_STEM_RE = re.compile(
    r"^(?:tokeniz|vetoriz|ranque|clusteriz|quantiz|reorden|destokeniz|desserializ|serializ)"
    r"(?:a|o|e|am|em|amos|emos|ar|er|ado|ada|ados|adas|ido|ida|idos|idas|ando|endo|ação|ações|ador|adores|ável|áveis|mento|mentos|r|s)?$",
    re.IGNORECASE,
)


def _find_pt_br_dictionary_prefix() -> Optional[Path]:
    """Localiza o par `pt_BR.dic` / `pt_BR.aff` no projeto ou nos caminhos padrão do Linux."""
    candidates = [
        BASE_DIR / "assets" / "dictionaries" / "pt_BR",
        Path("/usr/share/hunspell/pt_BR"),
        Path("/usr/share/myspell/pt_BR"),
        Path("/usr/share/myspell/dicts/pt_BR"),
    ]
    for prefix in candidates:
        if prefix.with_suffix(".dic").exists() and prefix.with_suffix(".aff").exists():
            return prefix
    return None


def get_pt_br_spellchecker():
    """Carrega preguiçosamente o dicionário Hunspell `pt_BR` via `spylls`, ou `None` se indisponível."""
    global _DICTIONARY, _DICT_CHECKED
    if not _DICT_CHECKED:
        _DICT_CHECKED = True
        prefix = _find_pt_br_dictionary_prefix()
        if prefix is not None:
            try:
                from spylls.hunspell import Dictionary

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ResourceWarning)
                    _DICTIONARY = Dictionary.from_files(str(prefix))
            except Exception:
                _DICTIONARY = None
    return _DICTIONARY


def get_spellchecker_status() -> Dict[str, object]:
    """Retorna o estado do revisor ortográfico offline PT-BR (usado por `doctor` e diagnósticos)."""
    prefix = _find_pt_br_dictionary_prefix()
    available = get_pt_br_spellchecker() is not None
    return {
        "available": available,
        "dictionary_prefix": str(prefix) if prefix is not None else None,
        "warning": (
            None
            if available
            else "Dicionário Hunspell pt_BR (pt_BR.dic / pt_BR.aff) ausente. Instale `hunspell-pt-br` ou copie os arquivos para `assets/dictionaries/`."
        ),
    }


def is_valid_pt_br_word(word: str) -> bool:
    """Verifica se uma palavra é ortograficamente válida em PT-BR (com cache em memória)."""
    dic = get_pt_br_spellchecker()
    if dic is None:
        return True
    low = word.lower()
    if low in _TECH_PT_BR_ALLOWLIST:
        return True
    cached = _LOOKUP_CACHE.get(word)
    if cached is not None:
        return cached

    ok = bool(dic.lookup(word) or dic.lookup(low))
    if not ok and "-" in low:
        # Trata próclise/ênclise e compostos hifenizados (ex: 'mostra-se', 'auto-atenção')
        base = low
        for suf in _ENCLITIC_SUFFIXES:
            if base.endswith(suf) and len(base) > len(suf) + 2:
                base = base[: -len(suf)]
                break
        if base != low:
            ok = bool(dic.lookup(base) or dic.lookup(base + "r") or dic.lookup(base + "s"))
        if not ok:
            parts = [p for p in low.split("-") if len(p) >= 2]
            if len(parts) >= 2:
                ok = all(
                    (p in _TECH_PT_BR_ALLOWLIST or bool(dic.lookup(p)))
                    for p in parts
                )

    _LOOKUP_CACHE[word] = ok
    return ok


def extract_glossary_whitelist(glossary: Optional[Dict]) -> Set[str]:
    """Extrai palavras autorizadas de `glossary.json` para não gerar falsos positivos no revisor."""
    allowed: Set[str] = set()
    if not isinstance(glossary, dict):
        return allowed

    def _collect(val: object) -> None:
        if isinstance(val, str):
            for tok in re.findall(r"[A-Za-zÀ-ÿ\-]{3,}", val):
                allowed.add(tok.lower())
        elif isinstance(val, list):
            for item in val:
                _collect(item)
        elif isinstance(val, dict):
            for k, v in val.items():
                if k not in ("forbidden_pt", "locale", "editorial_standard"):
                    _collect(k)
                    _collect(v)

    _collect(glossary.get("mandatory_pt_br_terms"))
    _collect(glossary.get("enforced_translations"))
    _collect(glossary.get("terms"))
    return allowed


def check_pt_br_spelling(
    translated_text: str,
    source_text: str = "",
    extra_whitelist: Optional[Iterable[str]] = None,
    max_flagged: int = 8,
) -> List[str]:
    """
    Audita ortografia em PT-BR de um bloco traduzido usando `spylls` + dicionário Hunspell `pt_BR`.
    Ignora código (`<c>`, `<m>`, `<code>`), URLs, siglas, CamelCase, nomes próprios no meio de frase,
    termos presentes literalmente no `source_text` (anglicismos mantidos) e palavras do glossário.
    Retorna lista ordenada de palavras suspeitas de erro ortográfico/acentuação.
    """
    if not translated_text or get_pt_br_spellchecker() is None:
        return []

    cleaned = _PROTECTED_BLOCK_RE.sub(" ", translated_text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_EMAIL_RE.sub(" ", cleaned)
    cleaned = _PLACEHOLDER_RE.sub(" ", cleaned)

    # Palavras presentes no inglês original (nomes próprios, marcas, termos técnicos mantidos) são isentas
    src_cleaned = _HTML_TAG_RE.sub(" ", source_text or "")
    src_tokens: Set[str] = set()
    for t in re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'\-]{2,}", src_cleaned):
        tl = t.lower()
        src_tokens.add(tl)
        if "-" in tl:
            for part in tl.split("-"):
                if len(part) >= 3:
                    src_tokens.add(part)
    extra_set = {str(w).lower() for w in (extra_whitelist or ())}

    flagged: List[str] = []
    seen_low: Set[str] = set()

    for m in _TOKEN_RE.finditer(cleaned):
        tok = m.group(0).strip("'-")
        if len(tok) < 4:
            continue
        low = tok.lower()
        if low in seen_low or low in src_tokens or low in extra_set or low in _TECH_PT_BR_ALLOWLIST:
            continue
        if low in _ABBREV_WITH_DOT and m.end() < len(cleaned) and cleaned[m.end()] == ".":
            continue
        if _TECH_STEM_RE.match(low):
            continue
        if "-" in low and all((p in src_tokens or p in _TECH_PT_BR_ALLOWLIST or len(p) <= 2) for p in low.split("-")):
            continue
        # Ignora siglas ALL CAPS e identificadores CamelCase
        if tok.isupper() or any(ch.isupper() for ch in tok[1:]):
            continue
        # Ignora nomes próprios capitalizados no meio da frase (preserva `\n` para não pular erro no início de nova linha)
        if tok[0].isupper():
            before = cleaned[: m.start()].rstrip(" \t")
            if before and before[-1] not in ".!?:;\n([\"“—–-":
                continue

        if not is_valid_pt_br_word(tok):
            seen_low.add(low)
            flagged.append(tok)
            if len(flagged) >= max_flagged:
                break

    return flagged
