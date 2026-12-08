"""
Gerenciador centralizado de Memória de Tradução (TM Store):
Unifica o cache local de cada livro (`work/tm_<stem>.json`) e o cache global
compartilhado entre livros (`work/global_tm_cache.json`).
"""
import json
import os
import re
import tempfile
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import WORK_DIR

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NUM_PARAM_RE = re.compile(r"\b\d+(?:[.,\-]\d+)*\b")


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Grava JSON de forma atômica via arquivo temporário no mesmo diretório + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def normalize_tm_for_fuzzy(text: str) -> str:
    """Normaliza texto da TM removendo tags HTML e parametrizando números para busca fuzzy rápida."""
    plain = _HTML_TAG_RE.sub(" ", text or "")
    plain = _NUM_PARAM_RE.sub("<N>", plain)
    return " ".join(plain.lower().split())


class FuzzyTMIndex:
    """
    Índice leve de busca fuzzy sobre a Memória de Tradução (`work/global_tm_cache.json`).
    Usa `rapidfuzz` (C++ SIMD) com pré-filtro por buckets de tamanho e lookup O(1) paramétrico;
    faz fallback automático para `difflib.SequenceMatcher` se `rapidfuzz` não estiver instalado.
    """

    def __init__(self, tm_cache: Dict[str, str]) -> None:
        self.exact_norm: Dict[str, Tuple[str, str]] = {}
        self.buckets: Dict[int, List[Tuple[str, str, str]]] = defaultdict(list)
        try:
            from rapidfuzz import fuzz, process

            self._rf_fuzz = fuzz
            self._rf_process = process
        except Exception:
            self._rf_fuzz = None
            self._rf_process = None

        for src, trn in (tm_cache or {}).items():
            if not src or not trn or trn in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
                continue
            norm = normalize_tm_for_fuzzy(src)
            if len(norm) < 12 or len(norm) > 360:
                continue
            self.exact_norm.setdefault(norm, (src, trn))
            b_idx = len(norm) // 16
            self.buckets[b_idx].append((norm, src, trn))

    def lookup(self, source_text: str, min_score: float = 86.0) -> Optional[Dict[str, Any]]:
        """Retorna a melhor sugestão fuzzy (`score >= min_score`) para `source_text`, ou `None`."""
        norm_q = normalize_tm_for_fuzzy(source_text)
        qlen = len(norm_q)
        if qlen < 12 or qlen > 360:
            return None

        # 1. Acerto O(1) paramétrico (ex: 'Figure 8-19 shows...' == 'Figure 8-20 shows...')
        if 99.0 >= min_score and norm_q in self.exact_norm:
            m_src, m_trn = self.exact_norm[norm_q]
            if m_src != source_text:
                return {
                    "matched_source": m_src,
                    "suggested_translation": m_trn,
                    "score": 99.0,
                }

        # 2. Pré-filtro por buckets de tamanho (±25%) para manter busca em poucos milissegundos
        min_l = max(12, int(qlen * 0.75))
        max_l = int(qlen * 1.25)
        b_start, b_end = min_l // 16, max_l // 16
        candidates: List[Tuple[str, str, str]] = []
        for bi in range(b_start, b_end + 1):
            for entry in self.buckets.get(bi, ()):
                if min_l <= len(entry[0]) <= max_l:
                    candidates.append(entry)
        if not candidates:
            return None

        if self._rf_process is not None and self._rf_fuzz is not None:
            norms = [c[0] for c in candidates]
            hit = self._rf_process.extractOne(
                norm_q,
                norms,
                scorer=self._rf_fuzz.ratio,
                score_cutoff=min_score,
            )
            if hit is None:
                return None
            _, score, idx = hit
            _, m_src, m_trn = candidates[idx]
            eff_score = min(float(score), 99.0) if m_src != source_text else float(score)
            if eff_score < min_score:
                return None
            return {
                "matched_source": m_src,
                "suggested_translation": m_trn,
                "score": round(eff_score, 1),
            }

        # Fallback puro Python via difflib
        best_score = min_score
        best_pair: Optional[Tuple[str, str]] = None
        for norm_c, m_src, m_trn in candidates[:400]:
            raw_sc = SequenceMatcher(None, norm_q, norm_c).ratio() * 100.0
            sc = min(raw_sc, 99.0) if m_src != source_text else raw_sc
            if sc >= best_score:
                best_score = sc
                best_pair = (m_src, m_trn)
        if best_pair is None:
            return None
        return {
            "matched_source": best_pair[0],
            "suggested_translation": best_pair[1],
            "score": round(best_score, 1),
        }

    def lookup_semantic(
        self,
        source_text: str,
        min_lexical_score: float = 86.0,
        min_cosine: float = 0.84,
        candidate_pool: int = 24,
    ) -> Optional[Dict[str, Any]]:
        """
        Busca primeiro por match fuzzy lexical rápido; se não houver match forte,
        usa o Encoder Bilíngue ONNX INT8 (`src/semantic_qa.py`) para reranquear
        paráfrases candidatas na TM.
        """
        lexical_hit = self.lookup(source_text, min_score=min_lexical_score)
        if lexical_hit is not None:
            return lexical_hit

        from .semantic_qa import is_semantic_qa_available, rerank_tm_candidates

        if not is_semantic_qa_available():
            return None

        norm_q = normalize_tm_for_fuzzy(source_text)
        qlen = len(norm_q)
        if qlen < 20:
            return None
        min_l = max(16, int(qlen * 0.65))
        max_l = int(qlen * 1.45)
        b_start, b_end = min_l // 16, max_l // 16
        pool: List[Tuple[str, str, str]] = []
        for bi in range(b_start, b_end + 1):
            for entry in self.buckets.get(bi, ()):
                if min_l <= len(entry[0]) <= max_l:
                    pool.append(entry)
        if not pool:
            return None

        top_pairs: List[Tuple[str, str]]
        if self._rf_process is not None and self._rf_fuzz is not None:
            norms = [c[0] for c in pool]
            hits = self._rf_process.extract(
                norm_q,
                norms,
                scorer=self._rf_fuzz.token_set_ratio,
                limit=candidate_pool,
            )
            top_pairs = [(pool[idx][1], pool[idx][2]) for _, _, idx in hits]
        else:
            scored = sorted(
                pool[:300],
                key=lambda c: SequenceMatcher(None, norm_q, c[0]).ratio(),
                reverse=True,
            )[:candidate_pool]
            top_pairs = [(c[1], c[2]) for c in scored]

        return rerank_tm_candidates(source_text, top_pairs, min_cosine=min_cosine)


def find_fuzzy_tm_match(
    source_text: str,
    tm_cache: Dict[str, str],
    min_score: float = 86.0,
) -> Optional[Dict[str, Any]]:
    """Wrapper utilitário para consulta fuzzy pontual em um dicionário de TM."""
    return FuzzyTMIndex(tm_cache).lookup(source_text, min_score=min_score)


def is_synthetic_test_stem(safe_stem: str) -> bool:
    """Identifica livros sintéticos criados por suítes de teste para não poluir o cache global."""
    low = (safe_stem or "").lower()
    return not low or low.startswith("_test") or any(k in low for k in ("box_test", "sample", "tmp", "dbg"))


def load_tm_cache(pdf_stem: str = "", include_global: bool = True) -> Dict[str, str]:
    """
    Carrega a Memória de Tradução combinando:
    1. `work/global_tm_cache.json` (base compartilhada entre todos os livros traduzidos, quando `include_global=True`)
    2. `work/tm_<stem>.json` (específico deste livro, que sempre prevalece em caso de conflito).
    """
    stem_str = pdf_stem.stem if isinstance(pdf_stem, Path) else str(pdf_stem or "")
    safe_stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", stem_str).strip("_").lower()[:40] if stem_str else "global"
    merged: Dict[str, str] = {}
    if include_global and not is_synthetic_test_stem(safe_stem):
        global_path = WORK_DIR / "global_tm_cache.json"
        if global_path.exists():
            try:
                merged.update(json.loads(global_path.read_text(encoding="utf-8")))
            except Exception:
                pass
    tm_path = WORK_DIR / f"tm_{safe_stem}.json"
    if tm_path.exists():
        try:
            merged.update(json.loads(tm_path.read_text(encoding="utf-8")))
        except Exception:
            pass
    return merged


def sync_global_tm_cache() -> int:
    """Consolida todas as Memórias de Tradução de livros reais (`work/tm_*.json`) em `work/global_tm_cache.json`."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    global_path = WORK_DIR / "global_tm_cache.json"
    merged: Dict[str, str] = {}
    if global_path.exists():
        try:
            merged.update(json.loads(global_path.read_text(encoding="utf-8")))
        except Exception:
            merged = {}
    for tm_file in sorted(WORK_DIR.glob("tm_*.json")):
        stem_part = tm_file.stem[3:]
        if is_synthetic_test_stem(stem_part):
            continue
        try:
            data = json.loads(tm_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k, v in data.items():
            if k and v and str(v).strip() and v not in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
                merged[str(k).strip()] = str(v).strip()
    _atomic_write_json(global_path, merged)
    return len(merged)


def update_tm_cache(blocks: List[Dict[str, Any]], pdf_stem: str = "", update_global: bool = True) -> int:
    """
    Atualiza o cache de Memória de Tradução do livro (`work/tm_<stem>.json`) e,
    para livros reais (não sintéticos de teste), sincroniza também `work/global_tm_cache.json`.
    """
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    stem_str = pdf_stem.stem if isinstance(pdf_stem, Path) else str(pdf_stem or "")
    safe_stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", stem_str).strip("_").lower()[:40] if stem_str else "global"
    tm_path = WORK_DIR / f"tm_{safe_stem}.json"
    tm: Dict[str, str] = {}
    if tm_path.exists():
        try:
            tm = json.loads(tm_path.read_text(encoding="utf-8"))
        except Exception:
            tm = {}
    new_pairs: Dict[str, str] = {}
    for b in blocks:
        src = (b.get("source_text") or "").strip()
        trn = (b.get("translated_text") or "").strip()
        if src and trn and trn not in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
            tm[src] = trn
            new_pairs[src] = trn
    _atomic_write_json(tm_path, tm)

    if update_global and new_pairs and not is_synthetic_test_stem(safe_stem):
        global_path = WORK_DIR / "global_tm_cache.json"
        g_tm: Dict[str, str] = {}
        if global_path.exists():
            try:
                g_tm = json.loads(global_path.read_text(encoding="utf-8"))
            except Exception:
                g_tm = {}
        g_tm.update(new_pairs)
        _atomic_write_json(global_path, g_tm)

    return len(tm)
