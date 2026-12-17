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
        self._semantic_emb_cache: Dict[str, Any] = {}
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

    def lookup_top_k(
        self,
        source_text: str,
        k: int = 3,
        min_score: float = 78.0,
        use_semantic: bool = False,
        min_cosine: float = 0.85,
    ) -> List[Dict[str, Any]]:
        """
        Retorna até `k` exemplos fuzzy aprovados da Memória de Tradução (Moslem et al., EAMT 2023),
        ordenados em ordem CRESCENTE de similaridade (o exemplo mais parecido por último, logo antes
        do segmento a traduzir, maximizando adaptação em contexto).
        Quando `use_semantic=True`, usa `lookup_semantic` como fallback para paráfrases semânticas.
        """
        k = max(1, int(k))
        norm_q = normalize_tm_for_fuzzy(source_text)
        qlen = len(norm_q)
        if qlen < 12 or qlen > 360:
            return []

        min_l = max(12, int(qlen * 0.70))
        max_l = int(qlen * 1.30)
        b_start, b_end = min_l // 16, max_l // 16
        candidates: List[Tuple[str, str, str]] = []
        for bi in range(b_start, b_end + 1):
            for entry in self.buckets.get(bi, ()):
                if min_l <= len(entry[0]) <= max_l:
                    candidates.append(entry)

        scored: List[Tuple[float, str, str]] = []
        if candidates:
            if self._rf_process is not None and self._rf_fuzz is not None:
                norms = [c[0] for c in candidates]
                hits = self._rf_process.extract(
                    norm_q,
                    norms,
                    scorer=self._rf_fuzz.ratio,
                    limit=max(k * 4, 12),
                    score_cutoff=min_score,
                )
                for _m, raw_sc, idx in hits:
                    _nc, m_src, m_trn = candidates[idx]
                    eff_sc = min(float(raw_sc), 99.0) if m_src != source_text else float(raw_sc)
                    if eff_sc >= min_score:
                        scored.append((round(eff_sc, 1), m_src, m_trn))
            else:
                for norm_c, m_src, m_trn in candidates[:400]:
                    raw_sc = SequenceMatcher(None, norm_q, norm_c).ratio() * 100.0
                    eff_sc = min(raw_sc, 99.0) if m_src != source_text else raw_sc
                    if eff_sc >= min_score:
                        scored.append((round(eff_sc, 1), m_src, m_trn))

        top_hits: List[Dict[str, Any]] = []
        seen_pairs: set = set()
        if scored:
            scored.sort(key=lambda item: (-item[0], item[1]))
            for sc, m_src, m_trn in scored:
                pk = (m_src, m_trn)
                if pk in seen_pairs:
                    continue
                seen_pairs.add(pk)
                top_hits.append({
                    "matched_source": m_src,
                    "suggested_translation": m_trn,
                    "score": sc,
                })
                if len(top_hits) >= k:
                    break

        if use_semantic and (not top_hits or max(float(h["score"]) for h in top_hits) < 86.0) and 20 <= qlen <= 320:
            sem_hit = self.lookup_semantic(
                source_text,
                min_lexical_score=88.0,
                min_cosine=min_cosine,
                candidate_pool=16,
            )
            if sem_hit is not None:
                top_hits = _merge_semantic_hit(top_hits, sem_hit, k)

        # Ordem crescente de similaridade (mais parecido imediatamente antes do alvo)
        top_hits.sort(key=lambda item: (item["score"], item["matched_source"]))
        return top_hits

    def lookup_semantic(
        self,
        source_text: str,
        min_lexical_score: float = 86.0,
        min_cosine: float = 0.84,
        candidate_pool: int = 24,
        min_token_overlap: float = 45.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Busca primeiro por match fuzzy lexical rápido; se não houver match forte,
        usa o Encoder Bilíngue ONNX INT8 (`src/semantic_qa.py`) para reranquear
        paráfrases candidatas na TM (com pré-filtro `token_set_ratio` e cache de embeddings).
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
                score_cutoff=min_token_overlap,
            )
            if not hits:
                return None
            top_pairs = [(pool[idx][1], pool[idx][2]) for _, _, idx in hits]
        else:
            scored = [
                (SequenceMatcher(None, norm_q, c[0]).ratio(), c[1], c[2])
                for c in pool[:300]
            ]
            scored = [item for item in scored if item[0] >= 0.35]
            if not scored:
                return None
            scored.sort(key=lambda item: -item[0])
            top_pairs = [(s, t) for _, s, t in scored[:candidate_pool]]

        return rerank_tm_candidates(
            source_text,
            top_pairs,
            min_cosine=min_cosine,
            embedding_cache=self._semantic_emb_cache,
        )


def find_fuzzy_tm_match(
    source_text: str,
    tm_cache: Dict[str, str],
    min_score: float = 86.0,
) -> Optional[Dict[str, Any]]:
    """Wrapper utilitário para consulta fuzzy pontual em um dicionário de TM."""
    return FuzzyTMIndex(tm_cache).lookup(source_text, min_score=min_score)


def is_synthetic_test_stem(safe_stem: str) -> bool:
    """Identifica livros sintéticos criados por suítes de teste para não poluir o cache global."""
    low = (safe_stem or "").strip().lower()
    return (
        not low
        or low.startswith("_")
        or low.startswith("test_")
        or any(k in low for k in ("__test", "box_test", "sample", "tmp", "dbg"))
    )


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


from contextlib import contextmanager

_PROTECTED_ID_TAG_RE = re.compile(r'<(?:c|m)\s+id=["\']([^"\']+)["\']')


@contextmanager
def _acquire_book_tm_lock(lock_path: Path):
    """Adquire lock exclusivo de arquivo (`fcntl.flock`) em `.book_tm.lock` quando suportado pelo SO."""
    lock_fh = None
    try:
        if lock_path.parent.is_dir():
            try:
                import fcntl

                lock_fh = lock_path.open("a+", encoding="utf-8")
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                pass
        yield
    finally:
        if lock_fh is not None:
            try:
                import fcntl

                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except (ImportError, OSError):
                pass
            lock_fh.close()


def _harvest_block_into_book_tm_maps(
    blk: Dict[str, Any],
    exact_map: Dict[str, str],
    plain_map: Dict[str, str],
) -> bool:
    if blk.get("skip_redact"):
        return False
    src = (blk.get("source_text") or "").strip()
    trn = (blk.get("translated_text") or "").strip()
    if not src or not trn or trn in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
        return False
    exact_map[src] = trn
    if "<c " not in src and "<m " not in src:
        p_src = " ".join(_HTML_TAG_RE.sub(" ", src).split()).strip()
        p_trn = " ".join(_HTML_TAG_RE.sub(" ", trn).split()).strip()
        # Nunca propaga traduções genéricas de 1 palavra curta (< 4 letras) globalmente para imagens
        if 2 <= len(p_src) <= 140 and p_trn and (len(p_src.split()) >= 2 or len(p_src) >= 4):
            plain_map[p_src] = p_trn
    return True


def record_approved_batch_to_book_tm(book_id: str, blocks: List[Dict[str, Any]]) -> int:
    """
    Registra atomicamente (sob lock de arquivo `work/<book_id>/.book_tm.lock`, seguro para
    subagentes paralelos) os pares aprovados de um lote validado no `work/<book_id>/book_tm.json`,
    sem modificar outros lotes `batch_*.json` em edição paralela.
    """
    project_dir = WORK_DIR / book_id
    if not project_dir.is_dir():
        return 0

    book_tm_path = project_dir / "book_tm.json"
    with _acquire_book_tm_lock(project_dir / ".book_tm.lock"):
        exact_map: Dict[str, str] = {}
        plain_map: Dict[str, str] = {}
        block_map: Dict[str, str] = {}
        if book_tm_path.is_file():
            try:
                existing = json.loads(book_tm_path.read_text(encoding="utf-8"))
                if isinstance(existing.get("exact_map"), dict):
                    exact_map.update(existing["exact_map"])
                if isinstance(existing.get("plain_map"), dict):
                    plain_map.update(existing["plain_map"])
                if isinstance(existing.get("block_map"), dict):
                    block_map.update(existing["block_map"])
            except (OSError, json.JSONDecodeError):
                pass

        added = 0
        corrections: List[Dict[str, Any]] = []
        for blk in blocks:
            if _harvest_block_into_book_tm_maps(blk, exact_map, plain_map):
                added += 1
                bid = str(blk.get("id") or "")
                if bid:
                    new_trn = (blk.get("translated_text") or "").strip()
                    prev_trn = block_map.get(bid)
                    # Bloco já aprovado antes com outra tradução -> correção real (vira dado de benchmark/preferência)
                    if prev_trn and prev_trn != new_trn:
                        corrections.append({
                            "block_id": bid,
                            "page": blk.get("page"),
                            "source_text": (blk.get("source_text") or "").strip(),
                            "rejected": prev_trn,
                            "chosen": new_trn,
                            "origin": "approved_revision",
                        })
                    block_map[bid] = new_trn

        if added > 0 or not book_tm_path.is_file():
            _atomic_write_json(
                book_tm_path,
                {
                    "book_id": book_id,
                    "entries_count": len(exact_map),
                    "exact_map": exact_map,
                    "plain_map": plain_map,
                    "block_map": block_map,
                },
            )
        if corrections:
            from .quality_lab import append_correction_records

            append_correction_records(book_id, corrections)
        return len(exact_map)


def _merge_semantic_hit(
    examples: List[Dict[str, Any]],
    sem_hit: Optional[Dict[str, Any]],
    k: int,
) -> List[Dict[str, Any]]:
    """Mescla um hit semântico na lista `examples`, mantém os `k` maiores por score e ordena crescente."""
    merged = list(examples or [])
    if sem_hit is not None:
        pk = (sem_hit.get("matched_source"), sem_hit.get("suggested_translation"))
        seen = {(e.get("matched_source"), e.get("suggested_translation")) for e in merged}
        if pk not in seen:
            merged.append(sem_hit)
    merged.sort(key=lambda item: (-float(item.get("score", 0.0)), str(item.get("matched_source") or "")))
    merged = merged[: max(1, int(k))]
    merged.sort(key=lambda item: (float(item.get("score", 0.0)), str(item.get("matched_source") or "")))
    return merged


def propagate_book_tm_hints(
    book_id: str,
    *,
    include_images: bool = True,
    autofill_exact: bool = False,
    min_fuzzy_score: float = 88.0,
    top_k: int = 3,
    use_semantic: bool = True,
    max_semantic_lookups: int = 200,
) -> Dict[str, Any]:
    """
    Memória de Tradução Viva Intra-Livro:
    Consolida 100% dos blocos já traduzidos de `work/<book_id>` em `book_tm.json` e injeta
    `tm_hint` exato/fuzzy (com fallback semântico ONNX para paráfrases) nos lotes ainda
    pendentes e em `images_manifest.json` (com opção `autofill_exact=True`).
    """
    project_dir = WORK_DIR / book_id
    batches_dir = project_dir / "batches"
    book_tm_path = project_dir / "book_tm.json"

    batch_files = sorted(batches_dir.glob("batch_*.json")) if batches_dir.is_dir() else []
    loaded_batches: List[Tuple[Path, Dict[str, Any]]] = []
    for bp in batch_files:
        try:
            bdata = json.loads(bp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        loaded_batches.append((bp, bdata))

    exact_map: Dict[str, str] = {}
    plain_map: Dict[str, str] = {}
    block_map: Dict[str, str] = {}
    with _acquire_book_tm_lock(project_dir / ".book_tm.lock"):
        if book_tm_path.is_file():
            try:
                saved_tm = json.loads(book_tm_path.read_text(encoding="utf-8"))
                if isinstance(saved_tm.get("exact_map"), dict):
                    exact_map.update(saved_tm["exact_map"])
                if isinstance(saved_tm.get("plain_map"), dict):
                    plain_map.update(saved_tm["plain_map"])
                if isinstance(saved_tm.get("block_map"), dict):
                    block_map.update(saved_tm["block_map"])
            except (OSError, json.JSONDecodeError):
                pass

        for _bp, bdata in loaded_batches:
            for blk in bdata.get("blocks", []):
                _harvest_block_into_book_tm_maps(blk, exact_map, plain_map)

        if project_dir.is_dir():
            _atomic_write_json(
                book_tm_path,
                {
                    "book_id": book_id,
                    "entries_count": len(exact_map),
                    "exact_map": exact_map,
                    "plain_map": plain_map,
                    "block_map": block_map,
                },
            )

    fuzzy_idx = FuzzyTMIndex(exact_map)
    exact_hints_injected = 0
    exact_autofilled_blocks = 0
    fuzzy_hints_injected = 0
    semantic_hints_injected = 0
    semantic_queries_used = 0
    tm_examples_injected = 0
    batches_updated = 0

    for bp, bdata in loaded_batches:
        dirty = False
        for blk in bdata.get("blocks", []):
            if (blk.get("translated_text") or "").strip():
                continue
            src = (blk.get("source_text") or "").strip()
            if not src:
                continue

            if src in exact_map:
                cand_trn = exact_map[src]
                cand_ids = set(_PROTECTED_ID_TAG_RE.findall(cand_trn))
                blk_ids = set((blk.get("protected_tokens") or {}).keys())
                if cand_ids == blk_ids:
                    blk["tm_hint"] = {
                        "matched_source": src,
                        "suggested_translation": cand_trn,
                        "score": 100.0,
                        "origin": "book_tm_exact",
                    }
                    if autofill_exact:
                        blk["translated_text"] = cand_trn
                        exact_autofilled_blocks += 1
                    else:
                        exact_hints_injected += 1
                    dirty = True
                    continue

            if 14 <= len(src) <= 340:
                examples = fuzzy_idx.lookup_top_k(
                    src,
                    k=max(1, top_k),
                    min_score=min(min_fuzzy_score, 78.0),
                    use_semantic=False,
                )
                if (
                    use_semantic
                    and semantic_queries_used < max_semantic_lookups
                    and 20 <= len(src) <= 320
                    and (not examples or float(examples[-1]["score"]) < min_fuzzy_score)
                ):
                    semantic_queries_used += 1
                    sem_hit = fuzzy_idx.lookup_semantic(
                        src,
                        min_lexical_score=min_fuzzy_score,
                        min_cosine=0.85,
                        candidate_pool=16,
                    )
                    if sem_hit is not None:
                        examples = _merge_semantic_hit(examples, sem_hit, max(1, top_k))
                if examples:
                    tagged_examples = [
                        {
                            **ex,
                            "origin": "book_tm_semantic" if ex.get("match_type") == "semantic" else "book_tm_fuzzy",
                        }
                        for ex in examples
                    ]
                    if blk.get("tm_examples") != tagged_examples:
                        blk["tm_examples"] = tagged_examples
                        tm_examples_injected += 1
                        dirty = True
                    best_hit = tagged_examples[-1]
                    is_sem_best = best_hit.get("match_type") == "semantic"
                    if is_sem_best and float(best_hit["score"]) >= 85.0:
                        prev_sc = float((blk.get("tm_hint") or {}).get("score", 0.0) or 0.0)
                        if float(best_hit["score"]) >= prev_sc:
                            blk["tm_hint"] = best_hit
                            semantic_hints_injected += 1
                            dirty = True
                    elif float(best_hit["score"]) >= min_fuzzy_score:
                        prev_sc = float((blk.get("tm_hint") or {}).get("score", 0.0) or 0.0)
                        if float(best_hit["score"]) >= prev_sc:
                            blk["tm_hint"] = best_hit
                            fuzzy_hints_injected += 1
                            dirty = True

        if dirty:
            _atomic_write_json(bp, bdata)
            batches_updated += 1

    image_hints_injected = 0
    image_regions_autofilled = 0
    im_path = project_dir / "images" / "images_manifest.json"
    if include_images and im_path.is_file() and plain_map:
        try:
            im_data = json.loads(im_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            im_data = {}
        im_dirty = False
        for img in im_data.get("images", []):
            for reg in img.get("regions", []):
                if reg.get("skip_region") or reg.get("erase_only") or (reg.get("translated_text") or "").strip():
                    continue
                raw_r_src = str(reg.get("source_text") or "")
                r_src = " ".join(_HTML_TAG_RE.sub(" ", raw_r_src).split()).strip()
                if r_src in plain_map:
                    cand_r = plain_map[r_src]
                    reg["tm_hint"] = {
                        "matched_source": r_src,
                        "suggested_translation": cand_r,
                        "score": 100.0,
                        "origin": "book_tm_exact",
                    }
                    if autofill_exact and "<span" not in raw_r_src.lower():
                        reg["translated_text"] = cand_r
                        image_regions_autofilled += 1
                    else:
                        image_hints_injected += 1
                    im_dirty = True
        if im_dirty:
            _atomic_write_json(im_path, im_data)

    return {
        "book_id": book_id,
        "book_tm_entries": len(exact_map),
        "batches_updated": batches_updated,
        "exact_hints_injected": exact_hints_injected,
        "exact_autofilled_blocks": exact_autofilled_blocks,
        "fuzzy_hints_injected": fuzzy_hints_injected,
        "semantic_hints_injected": semantic_hints_injected,
        "tm_examples_injected": tm_examples_injected,
        "image_hints_injected": image_hints_injected,
        "image_regions_autofilled": image_regions_autofilled,
    }
