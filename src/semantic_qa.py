"""
Auditor Semântico Bilíngue EN <-> PT-BR + Reranker Semântico de TM (ONNX INT8 CPU).

Usa o modelo leve destilado (`assets/models/bilingual_qa/model_quantized.onnx` +
`tokenizer.json`) via `onnxruntime` + `tokenizers` (Rust puro, zero PyTorch/GPU),
com fallback gracioso caso o modelo ou as dependências opcionais não estejam presentes.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
BILINGUAL_QA_DIR = _PROJECT_ROOT / "assets" / "models" / "bilingual_qa"
BILINGUAL_QA_ONNX = BILINGUAL_QA_DIR / "model_quantized.onnx"
BILINGUAL_QA_TOKENIZER = BILINGUAL_QA_DIR / "tokenizer.json"
BILINGUAL_QA_META = BILINGUAL_QA_DIR / "model_meta.json"

CROSS_ENCODER_DIR = _PROJECT_ROOT / "assets" / "models" / "cross_encoder_qa"
CROSS_ENCODER_ONNX = CROSS_ENCODER_DIR / "model_quantized.onnx"
CROSS_ENCODER_TOKENIZER = CROSS_ENCODER_DIR / "tokenizer.json"
CROSS_ENCODER_META = CROSS_ENCODER_DIR / "model_meta.json"

DEFAULT_QA_THRESHOLD = 0.724
SEVERE_QA_THRESHOLD = 0.50
DEFAULT_JUDGE_THRESHOLD = 0.75
SEVERE_JUDGE_THRESHOLD = 0.30

_EN_NEGATION_RE = re.compile(
    r"\b(?:not|never|cannot|can't|don't|doesn't|didn't|won't|wouldn't|shouldn't|couldn't|isn't|aren't|wasn't|weren't|without|neither|nor)\b",
    re.IGNORECASE,
)

_PROTECTED_RE = re.compile(
    r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SKIP_BLOCK_TYPES = frozenset({"CODE", "CODE_BLOCK", "MATH_BLOCK", "HEADER", "FOOTER", "PAGE_NUM", "TOC"})

_LOCK = threading.Lock()
_SESSION: Any = None
_TOKENIZER: Any = None
_INPUT_NAMES: Tuple[str, ...] = ()
_META: Dict[str, Any] = {}
_LOAD_ATTEMPTED: bool = False

_JUDGE_LOCK = threading.Lock()
_JUDGE_SESSION: Any = None
_JUDGE_TOKENIZER: Any = None
_JUDGE_INPUT_NAMES: Tuple[str, ...] = ()
_JUDGE_META: Dict[str, Any] = {}
_JUDGE_LOAD_ATTEMPTED: bool = False


def _clean_for_semantic(raw: str) -> str:
    txt = _PROTECTED_RE.sub(" ", raw or "")
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = txt.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    txt = re.sub(r"(?<=\d),(?=\d)", ".", txt)
    return " ".join(txt.split()).strip()


def _load_runtime() -> bool:
    """Carrega sessão ONNX INT8 e tokenizer Rust uma única vez (thread-safe)."""
    global _SESSION, _TOKENIZER, _INPUT_NAMES, _META, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _SESSION is not None and _TOKENIZER is not None

    with _LOCK:
        if _LOAD_ATTEMPTED:
            return _SESSION is not None and _TOKENIZER is not None
        try:
            if not BILINGUAL_QA_ONNX.exists() or not BILINGUAL_QA_TOKENIZER.exists():
                return False
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer
            except Exception:
                return False

            try:
                tok = Tokenizer.from_file(str(BILINGUAL_QA_TOKENIZER))
                tok.enable_truncation(max_length=256)
                tok.enable_padding(pad_id=0, pad_token="<pad>")

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                sess = ort.InferenceSession(
                    str(BILINGUAL_QA_ONNX),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                input_names = tuple(inp.name for inp in sess.get_inputs())
                meta: Dict[str, Any] = {}
                if BILINGUAL_QA_META.exists():
                    try:
                        meta = json.loads(BILINGUAL_QA_META.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}

                _TOKENIZER = tok
                _SESSION = sess
                _INPUT_NAMES = input_names
                _META = meta
                return True
            except Exception:
                _SESSION = None
                _TOKENIZER = None
                return False
        finally:
            _LOAD_ATTEMPTED = True


def is_semantic_qa_available() -> bool:
    """Retorna True se o modelo ONNX INT8 e o tokenizer estiverem prontos na CPU."""
    return _load_runtime()


def get_semantic_qa_threshold() -> float:
    """Retorna o limiar calibrado de QA salvo em `model_meta.json` (ou padrão 0.724)."""
    _load_runtime()
    try:
        val = float(_META.get("suggested_qa_threshold", DEFAULT_QA_THRESHOLD))
        if 0.30 <= val <= 0.95:
            return val
    except (TypeError, ValueError):
        pass
    return DEFAULT_QA_THRESHOLD


def encode_texts(
    texts: Sequence[str],
    prefix: str = "query: ",
    batch_size: int = 16,
) -> Optional[np.ndarray]:
    """Codifica uma lista de textos em vetores L2-normalizados (N, 384) via ONNX INT8 CPU."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    if not _load_runtime():
        return None

    prefixed = [f"{prefix}{t}" for t in texts]
    chunks: List[np.ndarray] = []

    for start in range(0, len(prefixed), max(1, batch_size)):
        sub = prefixed[start : start + batch_size]
        with _LOCK:
            encodings = _TOKENIZER.encode_batch(sub)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feed: Dict[str, np.ndarray] = {}
        if "input_ids" in _INPUT_NAMES:
            feed["input_ids"] = input_ids
        if "attention_mask" in _INPUT_NAMES:
            feed["attention_mask"] = attention_mask
        if "token_type_ids" in _INPUT_NAMES:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        out = _SESSION.run(None, feed)[0]
        mask = attention_mask[..., None].astype(np.float32)
        pooled = (out * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        pooled = pooled / np.clip(norms, 1e-9, None)
        chunks.append(pooled.astype(np.float32))

    return np.vstack(chunks)


def score_translation_pairs(
    pairs: Sequence[Tuple[str, str]],
    batch_size: int = 16,
) -> Optional[List[float]]:
    """Calcula a similaridade cosseno EN <-> PT-BR para cada par `(source_en, translated_pt)`."""
    if not pairs:
        return []
    if not _load_runtime():
        return None

    en_list = [_clean_for_semantic(src) for src, _ in pairs]
    pt_list = [_clean_for_semantic(dst) for _, dst in pairs]

    en_embs = encode_texts(en_list, prefix="query: ", batch_size=batch_size)
    pt_embs = encode_texts(pt_list, prefix="passage: ", batch_size=batch_size)
    if en_embs is None or pt_embs is None:
        return None

    sims = np.sum(en_embs * pt_embs, axis=1)
    return [round(float(s), 4) for s in sims]


def _load_judge_runtime() -> bool:
    """Carrega sessão ONNX INT8 do Cross-Encoder Juiz (`assets/models/cross_encoder_qa/`) uma única vez."""
    global _JUDGE_SESSION, _JUDGE_TOKENIZER, _JUDGE_INPUT_NAMES, _JUDGE_META, _JUDGE_LOAD_ATTEMPTED
    if _JUDGE_LOAD_ATTEMPTED:
        return _JUDGE_SESSION is not None and _JUDGE_TOKENIZER is not None

    with _JUDGE_LOCK:
        if _JUDGE_LOAD_ATTEMPTED:
            return _JUDGE_SESSION is not None and _JUDGE_TOKENIZER is not None
        try:
            if not CROSS_ENCODER_ONNX.exists() or not CROSS_ENCODER_TOKENIZER.exists():
                return False
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer
            except Exception:
                return False

            try:
                tok = Tokenizer.from_file(str(CROSS_ENCODER_TOKENIZER))
                pad_id = tok.token_to_id("<pad>")
                if pad_id is None:
                    pad_id = 1
                tok.enable_truncation(max_length=320)
                tok.enable_padding(pad_id=int(pad_id), pad_token="<pad>")

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                sess = ort.InferenceSession(
                    str(CROSS_ENCODER_ONNX),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                input_names = tuple(inp.name for inp in sess.get_inputs())
                meta: Dict[str, Any] = {}
                if CROSS_ENCODER_META.exists():
                    try:
                        meta = json.loads(CROSS_ENCODER_META.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}

                _JUDGE_TOKENIZER = tok
                _JUDGE_SESSION = sess
                _JUDGE_INPUT_NAMES = input_names
                _JUDGE_META = meta
                return True
            except Exception:
                _JUDGE_SESSION = None
                _JUDGE_TOKENIZER = None
                return False
        finally:
            _JUDGE_LOAD_ATTEMPTED = True


def is_cross_encoder_judge_available() -> bool:
    """Retorna True se o Cross-Encoder Juiz ONNX INT8 estiver pronto na CPU."""
    return _load_judge_runtime()


def get_judge_threshold() -> float:
    """Retorna o limiar calibrado do Cross-Encoder Juiz salvo em `model_meta.json` (padrão 0.55)."""
    _load_judge_runtime()
    try:
        val = float(_JUDGE_META.get("suggested_judge_threshold", DEFAULT_JUDGE_THRESHOLD))
        if 0.15 <= val <= 0.90:
            return val
    except (TypeError, ValueError):
        pass
    return DEFAULT_JUDGE_THRESHOLD


def judge_translation_pairs(
    pairs: Sequence[Tuple[str, str]],
    batch_size: int = 8,
) -> Optional[List[float]]:
    """
    Avalia pares `(source_en, translated_pt)` em atenção conjunta via Cross-Encoder Juiz ONNX INT8.
    Retorna probabilidades em `[0.0, 1.0]` (1.0 = fiel; <0.55 = suspeita de omissão/negação perdida/erro).
    """
    if not pairs:
        return []
    if not _load_judge_runtime():
        return None

    cleaned = [(_clean_for_semantic(src), _clean_for_semantic(dst)) for src, dst in pairs]
    probs_out: List[float] = []

    for start in range(0, len(cleaned), max(1, batch_size)):
        sub = cleaned[start : start + batch_size]
        with _JUDGE_LOCK:
            encodings = _JUDGE_TOKENIZER.encode_batch(sub)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feed: Dict[str, np.ndarray] = {}
        if "input_ids" in _JUDGE_INPUT_NAMES:
            feed["input_ids"] = input_ids
        if "attention_mask" in _JUDGE_INPUT_NAMES:
            feed["attention_mask"] = attention_mask
        if "token_type_ids" in _JUDGE_INPUT_NAMES:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        logits = _JUDGE_SESSION.run(None, feed)[0].reshape(-1).astype(np.float64)
        logits = np.clip(logits, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        probs_out.extend(round(float(p), 4) for p in probs)

    return probs_out


def audit_batch_semantics(
    blocks: Sequence[Dict[str, Any]],
    threshold: Optional[float] = None,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """
    Audita semanticamente os blocos traduzidos de um lote (`check-batch`) em cascata de 2 estágios:
    1. Bi-Encoder ONNX INT8 (`bilingual_qa`): varre todos os blocos rapidamente.
    2. Cross-Encoder Juiz ONNX INT8 (`cross_encoder_qa`, quando disponível): segunda peneira
       cirúrgica em blocos abaixo do limiar, zona cinzenta (< 0.86) ou com negação em inglês
       — elimina falsos alarmes do Bi-Encoder e captura negações perdidas / omissões sutis.
    Retorna `[]` silenciosamente se nenhum modelo ONNX estiver instalado.
    """
    has_bi = _load_runtime()
    has_judge = _load_judge_runtime()
    if not blocks or (not has_bi and not has_judge):
        return []

    eff_threshold = float(threshold) if threshold is not None else get_semantic_qa_threshold()
    judge_threshold = get_judge_threshold()
    eval_items: List[Tuple[Dict[str, Any], str, str]] = []

    for b in blocks:
        btype = str(b.get("type") or "").upper()
        if btype in _SKIP_BLOCK_TYPES:
            continue
        if b.get("skip_redact"):
            continue
        raw_trn = str(b.get("translated_text") or "").strip()
        if raw_trn in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]"):
            continue
        src = _clean_for_semantic(str(b.get("source_text") or ""))
        dst = _clean_for_semantic(raw_trn)
        if len(src) < 30 or len(dst) < 5:
            continue
        if src.lower() == dst.lower():
            continue
        eval_items.append((b, src, dst))

    if not eval_items:
        return []

    bi_scores: Optional[List[float]] = None
    if has_bi:
        bi_scores = score_translation_pairs([(s, d) for _, s, d in eval_items], batch_size=batch_size)

    # Seleciona candidatos para o Cross-Encoder Juiz (2ª peneira)
    judge_scores_by_idx: Dict[int, float] = {}
    if has_judge:
        if bi_scores is not None:
            cand_indices = [
                idx
                for idx, ((_, src, _), sc) in enumerate(zip(eval_items, bi_scores))
                if sc < max(eff_threshold, 0.86) or bool(_EN_NEGATION_RE.search(src))
            ]
        else:
            cand_indices = list(range(len(eval_items)))

        if cand_indices:
            cand_pairs = [(eval_items[i][1], eval_items[i][2]) for i in cand_indices]
            j_scores = judge_translation_pairs(cand_pairs, batch_size=8)
            if j_scores is not None:
                for idx, js in zip(cand_indices, j_scores):
                    judge_scores_by_idx[idx] = js

    warnings: List[Dict[str, Any]] = []
    for idx, (b, src, dst) in enumerate(eval_items):
        bi_sc = bi_scores[idx] if bi_scores is not None else None
        j_sc = judge_scores_by_idx.get(idx)

        if j_sc is not None:
            # Juiz disponível para este bloco: decide com precisão cirúrgica
            if j_sc < judge_threshold:
                warnings.append(
                    {
                        "block_id": b.get("id"),
                        "page": b.get("page"),
                        "score": round(float(j_sc), 4),
                        "bi_score": round(float(bi_sc), 4) if bi_sc is not None else None,
                        "judge_score": round(float(j_sc), 4),
                        "threshold": round(judge_threshold, 3),
                        "severity": "high" if j_sc < SEVERE_JUDGE_THRESHOLD else "medium",
                        "source_preview": src[:110],
                        "translated_preview": dst[:110],
                    }
                )
        elif bi_sc is not None and bi_sc < eff_threshold:
            warnings.append(
                {
                    "block_id": b.get("id"),
                    "page": b.get("page"),
                    "score": round(float(bi_sc), 4),
                    "bi_score": round(float(bi_sc), 4),
                    "judge_score": None,
                    "threshold": round(eff_threshold, 3),
                    "severity": "high" if bi_sc < SEVERE_QA_THRESHOLD else "medium",
                    "source_preview": src[:110],
                    "translated_preview": dst[:110],
                }
            )

    warnings.sort(key=lambda w: w["score"])
    return warnings


def rerank_tm_candidates(
    source_text: str,
    candidates: Sequence[Tuple[str, str]],
    min_cosine: float = 0.84,
    embedding_cache: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Reranqueia candidatos da Memória de Tradução `(matched_source, suggested_translation)`
    por similaridade semântica com `source_text`, permitindo reaproveitar paráfrases.
    Quando `embedding_cache` é fornecido, evita recodificar textos já vistos na mesma sessão.
    """
    if not candidates or not _load_runtime():
        return None
    clean_q = _clean_for_semantic(source_text)
    if len(clean_q) < 20:
        return None

    clean_cands = [_clean_for_semantic(c[0]) for c in candidates]
    if embedding_cache is not None:
        if clean_q in embedding_cache:
            q_vec = embedding_cache[clean_q]
        else:
            q_emb = encode_texts([clean_q], prefix="query: ", batch_size=1)
            if q_emb is None:
                return None
            q_vec = q_emb[0]
            if len(embedding_cache) < 4096:
                embedding_cache[clean_q] = q_vec

        missing = list(dict.fromkeys(t for t in clean_cands if t not in embedding_cache))
        if missing:
            m_embs = encode_texts(missing, prefix="query: ", batch_size=16)
            if m_embs is None:
                return None
            if len(embedding_cache) + len(missing) >= 4096:
                embedding_cache.clear()
            for txt, vec in zip(missing, m_embs):
                embedding_cache[txt] = vec
        c_embs = np.vstack([embedding_cache[t] for t in clean_cands])
    else:
        q_emb = encode_texts([clean_q], prefix="query: ", batch_size=1)
        c_embs = encode_texts(clean_cands, prefix="query: ", batch_size=16)
        if q_emb is None or c_embs is None:
            return None
        q_vec = q_emb[0]

    sims = np.dot(c_embs, q_vec)
    best_idx = int(np.argmax(sims))
    best_sim = float(sims[best_idx])
    if best_sim < min_cosine:
        return None

    m_src, m_trn = candidates[best_idx]
    return {
        "matched_source": m_src,
        "suggested_translation": m_trn,
        "score": round(best_sim * 100.0, 1),
        "match_type": "semantic",
    }
