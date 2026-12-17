"""Impositor de Glossário Técnico Editorial PT-BR e Sincronizador de Títulos Canônicos (TOC ↔ Corpo)."""
import functools
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Regras terminológicas padrão para livros de IA, Dados e Engenharia de Software no Brasil:
# Chave (inglês lowercase) -> { "canonical_pt_br": ..., "forbidden_pt": [...] }
DEFAULT_ENFORCED_TRANSLATIONS: Dict[str, Dict[str, Any]] = {
    "ground truth": {
        "canonical_pt_br": "gabarito",
        "allowed_pt_br": ["gabarito", "ground truth", "dados de referência", "verdade de referência"],
        "forbidden_pt": {
            "verdade terrestre": "gabarito",
            "verdade absoluta do solo": "gabarito",
            "verdade fundamental": "gabarito",
        },
    },
    "knowledge base": {
        "canonical_pt_br": "base de conhecimento",
        "allowed_pt_br": ["base de conhecimento", "bases de conhecimento", "base de conhec."],
        "forbidden_pt": {
            "base de saber": "base de conhecimento",
            "banco de saberes": "base de conhecimento",
            "base de sabedoria": "base de conhecimento",
        },
    },
    "database": {
        "canonical_pt_br": "banco de dados",
        "allowed_pt_br": ["banco de dados", "bancos de dados", "banco vetorial", "bancos vetoriais"],
        "forbidden_pt": {
            "base de dados": "banco de dados",
            "bases de dados": "bancos de dados",
        },
    },
    "vector database": {
        "canonical_pt_br": "banco de dados vetorial",
        "allowed_pt_br": ["banco de dados vetorial", "bancos de dados vetoriais", "banco vetorial", "bancos vetoriais"],
        "forbidden_pt": {
            "base de dados vetorial": "banco de dados vetorial",
            "bases de dados vetoriais": "bancos de dados vetoriais",
        },
    },
    "cutoff": {
        "canonical_pt_br": "corte",
        "allowed_pt_br": ["corte", "data de corte", "ponto de corte", "limite"],
        "forbidden_pt": {
            "data de corte do saber": "data de corte de conhecimento",
        },
    },
    "cut-off": {
        "canonical_pt_br": "corte",
        "allowed_pt_br": ["corte", "data de corte", "ponto de corte", "limite"],
        "forbidden_pt": {
            "data de corte do saber": "data de corte de conhecimento",
        },
    },
    "deployment": {
        "canonical_pt_br": "implantação",
        "allowed_pt_br": ["implantação", "implantações", "deploy", "publicação"],
        "forbidden_pt": {
            "desdobramento": "implantação",
            "desdobramentos": "implantações",
        },
    },
    "endpoint": {
        "canonical_pt_br": "endpoint",
        "allowed_pt_br": ["endpoint", "endpoints"],
        "forbidden_pt": {
            "ponto final": "endpoint",
            "pontos finais": "endpoints",
        },
    },
    "deprecated": {
        "canonical_pt_br": "obsoleto",
        "allowed_pt_br": ["obsoleto", "obsoleta", "obsoletos", "obsoletas", "descontinuado", "descontinuada"],
        "forbidden_pt": {
            "depreciado": "obsoleto",
            "depreciada": "obsoleta",
            "depreciados": "obsoletos",
            "depreciadas": "obsoletas",
        },
    },
    "overhead": {
        "canonical_pt_br": "sobrecarga",
        "allowed_pt_br": ["sobrecarga", "overhead", "custo adicional"],
        "forbidden_pt": {
            "despesa geral": "sobrecarga",
            "custo suspenso": "sobrecarga",
        },
    },
    "throughput": {
        "canonical_pt_br": "vazão",
        "allowed_pt_br": ["vazão", "throughput", "taxa de transferência"],
        "forbidden_pt": {
            "passagem de dados": "vazão",
        },
    },
    "rollback": {
        "canonical_pt_br": "reversão",
        "allowed_pt_br": ["reversão", "rollback"],
        "forbidden_pt": {
            "rolagem para trás": "reversão",
        },
    },
    "boilerplate": {
        "canonical_pt_br": "código padrão",
        "allowed_pt_br": ["código padrão", "boilerplate", "código repetitivo"],
        "forbidden_pt": {
            "chapa de caldeira": "código padrão",
        },
    },
    "comprehensive": {
        "canonical_pt_br": "abrangente",
        "allowed_pt_br": ["abrangente", "abrangentes", "completo", "completa", "amplo", "ampla"],
        "forbidden_pt": {
            "compreensivo": "abrangente",
            "compreensiva": "abrangente",
            "compreensivos": "abrangentes",
            "compreensivas": "abrangentes",
        },
    },
    "library": {
        "canonical_pt_br": "biblioteca",
        "allowed_pt_br": ["biblioteca", "bibliotecas"],
        "forbidden_pt": {
            "livraria": "biblioteca",
            "livrarias": "bibliotecas",
        },
    },
}

# Termos técnicos que a literatura brasileira consagrada (Novatec / O'Reilly Brasil / Bookman) mantém em inglês
DEFAULT_KEEP_IN_ENGLISH: List[str] = [
    "cache",
    "chunk",
    "chunks",
    "chunking",
    "embedding",
    "embeddings",
    "endpoint",
    "endpoints",
    "fine-tuning",
    "lakehouse",
    "pipeline",
    "pipelines",
    "prompt",
    "prompts",
    "serverless",
    "token",
    "tokens",
    "framework",
    "frameworks",
    "dropout",
    "backpropagation",
    "overfitting",
    "underfitting",
]


def extract_recurring_structural_labels(
    blocks: List[Dict[str, Any]],
    min_count: int = 3,
    max_labels: int = 30,
) -> List[Dict[str, Any]]:
    """
    Identifica rótulos curtos e recorrentes do livro (ex.: 'TRY IT NOW', 'Key Takeaway:', 'How to Handle It')
    que aparecem `>= min_count` vezes em blocos curtos, para pré-alinhar a tradução canônica entre subagentes paralelos.
    """
    counts: Dict[str, int] = {}
    for b in blocks or []:
        if b.get("type") in ("CODE", "CODE_BLOCK", "CODE_COMMENT", "MATH_BLOCK"):
            continue
        raw_src = str(b.get("source_text") or "").strip()
        if not raw_src or "<c " in raw_src or "<m " in raw_src:
            continue
        plain = re.sub(r"<[^>]+>", "", raw_src).strip()
        plain = " ".join(plain.split())
        if not (3 <= len(plain) <= 55):
            continue
        if sum(1 for ch in plain if ch.isalpha()) < 3:
            continue
        if re.match(r"^(?:figure|fig\.|table|listing|chapter|part)\s+\d+", plain, re.IGNORECASE):
            continue
        counts[plain] = counts.get(plain, 0) + 1
    ranked = sorted(
        ((txt, cnt) for txt, cnt in counts.items() if cnt >= min_count),
        key=lambda kv: (-kv[1], kv[0].lower()),
    )[:max_labels]
    return [{"source_label": txt, "occurrences": cnt, "canonical_pt_br": None} for txt, cnt in ranked]


def sync_global_glossary(work_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Consolida decisões terminológicas canônicas de todos os projetos reais em
    `work/*/glossary.json` para `work/global_glossary.json`, ignorando projetos sintéticos de teste.
    """
    from .config import WORK_DIR
    from .tm_store import _atomic_write_json, is_synthetic_test_stem

    base_work = Path(work_dir) if work_dir is not None else WORK_DIR
    base_work.mkdir(parents=True, exist_ok=True)
    out_path = base_work / "global_glossary.json"

    enf_canon_counts: Dict[str, Counter] = defaultdict(Counter)
    enf_allowed: Dict[str, List[str]] = defaultdict(list)
    enf_forbidden: Dict[str, Dict[str, str]] = defaultdict(dict)
    keep_set: set[str] = set(DEFAULT_KEEP_IN_ENGLISH)
    terms_counts: Dict[str, Counter] = defaultdict(Counter)
    labels_counts: Dict[str, Counter] = defaultdict(Counter)
    books_scanned = 0

    for gpath in sorted(base_work.glob("*/glossary.json")):
        book_name = gpath.parent.name
        if book_name.startswith("_") or is_synthetic_test_stem(book_name):
            continue
        try:
            data = json.loads(gpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        books_scanned += 1

        for raw_k, rule in (data.get("enforced_translations") or {}).items():
            if not isinstance(rule, dict):
                continue
            k_norm = str(raw_k or "").strip().lower()
            if not k_norm:
                continue
            canon = str(rule.get("canonical_pt_br") or "").strip()
            if canon:
                enf_canon_counts[k_norm][canon] += 1
                if canon not in enf_allowed[k_norm]:
                    enf_allowed[k_norm].append(canon)
            for al in (rule.get("allowed_pt_br") or []):
                al_s = str(al or "").strip()
                if al_s and al_s not in enf_allowed[k_norm]:
                    enf_allowed[k_norm].append(al_s)
            for fb_k, fb_v in (rule.get("forbidden_pt") or {}).items():
                fb_ks = str(fb_k or "").strip()
                fb_vs = str(fb_v or "").strip()
                if fb_ks and fb_vs:
                    enf_forbidden[k_norm][fb_ks] = fb_vs

        for kw in (data.get("keep_in_english") or []):
            kw_s = str(kw or "").strip()
            if kw_s:
                keep_set.add(kw_s)

        for tkey in ("terms", "book_terms"):
            tdict = data.get(tkey)
            if not isinstance(tdict, dict):
                continue
            for tk, tv in tdict.items():
                if not isinstance(tk, str) or not isinstance(tv, str):
                    continue
                tks = tk.strip()
                tvs = tv.strip()
                if tks and tvs and len(tks) <= 80 and len(tvs) <= 100:
                    terms_counts[tks][tvs] += 1

        for item in (data.get("recurring_structural_labels") or []):
            if not isinstance(item, dict):
                continue
            sl = str(item.get("source_label") or "").strip()
            cp = str(item.get("canonical_pt_br") or "").strip()
            if sl and cp:
                labels_counts[sl][cp] += 1

    merged_enforced: Dict[str, Dict[str, Any]] = {}
    for k_norm in sorted(set(enf_canon_counts.keys()) | set(DEFAULT_ENFORCED_TRANSLATIONS.keys())):
        counts = enf_canon_counts.get(k_norm)
        if counts:
            winner = min(counts.items(), key=lambda kv: (-kv[1], 0 if kv[0] == kv[0].lower() else 1, kv[0]))[0]
            allowed_list: List[str] = [winner]
            for cand in enf_allowed.get(k_norm, []):
                if cand not in allowed_list:
                    allowed_list.append(cand)
            allowed_low = {a.lower() for a in allowed_list}
            forbidden_map = {
                fk: fv
                for fk, fv in enf_forbidden.get(k_norm, {}).items()
                if fk.lower() not in allowed_low and fk != winner
            }
            merged_enforced[k_norm] = {
                "canonical_pt_br": winner,
                "allowed_pt_br": allowed_list,
                "forbidden_pt": forbidden_map,
            }
        else:
            merged_enforced[k_norm] = dict(DEFAULT_ENFORCED_TRANSLATIONS[k_norm])

    merged_keep = sorted(keep_set)
    merged_terms: Dict[str, str] = {}
    for tk, cnts in sorted(terms_counts.items()):
        if tk.lower() in merged_enforced or not cnts:
            continue
        winner_v = min(cnts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        merged_terms[tk] = winner_v

    merged_labels: Dict[str, str] = {}
    for sl, cnts in sorted(labels_counts.items()):
        if not cnts:
            continue
        merged_labels[sl] = min(cnts.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    payload = {
        "locale": "pt-BR",
        "books_scanned": books_scanned,
        "enforced_translations": merged_enforced,
        "keep_in_english": merged_keep,
        "terms": merged_terms,
        "structural_labels": merged_labels,
    }
    _atomic_write_json(out_path, payload)
    return {
        "global_glossary_path": str(out_path),
        "books_scanned": books_scanned,
        "enforced_translations_count": len(merged_enforced),
        "keep_in_english_count": len(merged_keep),
        "terms_count": len(merged_terms),
        "structural_labels_count": len(merged_labels),
    }


def build_or_load_glossary(
    project_dir: Path,
    candidate_terms: Optional[List[Dict[str, Any]]] = None,
    toc_items: Optional[List[Dict[str, Any]]] = None,
    all_blocks: Optional[List[Dict[str, Any]]] = None,
    include_global: bool = True,
) -> Dict[str, Any]:
    """
    Cria ou atualiza `work/<book_id>/glossary.json` enriquecendo-o com:
    - Regras terminológicas estruturadas (`enforced_translations` e `keep_in_english`),
      semeadas opcionalmente por `work/global_glossary.json` para livros reais.
    - Mapa canônico de títulos do Sumário (`canonical_toc_titles`: title_en -> title_pt_br).
    - Candidatos extraídos por frequência no livro (`candidate_book_terms`).
    """
    from .tm_store import is_synthetic_test_stem

    glossary_path = project_dir / "glossary.json"
    glossary: Dict[str, Any] = {}
    if glossary_path.exists():
        try:
            glossary = json.loads(glossary_path.read_text(encoding="utf-8"))
        except Exception:
            glossary = {}

    global_gl: Dict[str, Any] = {}
    if include_global and not is_synthetic_test_stem(project_dir.name):
        gg_path = project_dir.parent / "global_glossary.json"
        if gg_path.is_file():
            try:
                loaded_gg = json.loads(gg_path.read_text(encoding="utf-8"))
                if isinstance(loaded_gg, dict):
                    global_gl = loaded_gg
            except Exception:
                global_gl = {}

    glossary.setdefault("locale", "pt-BR")
    glossary.setdefault(
        "editorial_standard",
        "Português do Brasil (Padrão Editorial Técnico: Novatec / Bookman / Alta Books). Proibido uso de vocabulário ou sintaxe de Portugal (PT-PT).",
    )
    glossary.setdefault(
        "mandatory_pt_br_terms",
        {
            "file": "arquivo",
            "user": "usuário",
            "screen / display": "tela",
            "database": "banco de dados",
            "directory / folder": "diretório / pasta",
            "console / terminal": "console / terminal",
            "register / log": "registrar",
            "planning": "planejamento",
            "optimization": "otimização",
            "implementation": "implementação",
            "array": "array / vetor",
            "thread": "thread",
            "framework": "framework",
            "pipeline": "pipeline",
        },
    )

    enforced = glossary.get("enforced_translations") or {}
    for k, v in (global_gl.get("enforced_translations") or {}).items():
        if k not in enforced and isinstance(v, dict):
            enforced[k] = v
    for k, v in DEFAULT_ENFORCED_TRANSLATIONS.items():
        if k not in enforced:
            enforced[k] = v
    glossary["enforced_translations"] = enforced

    keep_en = set(glossary.get("keep_in_english") or [])
    keep_en.update(str(t) for t in (global_gl.get("keep_in_english") or []) if str(t).strip())
    keep_en.update(DEFAULT_KEEP_IN_ENGLISH)
    glossary["keep_in_english"] = sorted(keep_en)

    global_terms = global_gl.get("terms") or {}
    if isinstance(global_terms, dict) and global_terms:
        book_terms_dict = dict(glossary.get("terms") or {})
        for tk, tv in global_terms.items():
            if tk not in book_terms_dict and isinstance(tv, str) and tv.strip():
                book_terms_dict[tk] = tv.strip()
        if book_terms_dict:
            glossary["terms"] = book_terms_dict

    if candidate_terms is not None and "candidate_book_terms" not in glossary:
        glossary["candidate_book_terms"] = candidate_terms

    if all_blocks is not None and "recurring_structural_labels" not in glossary:
        recurring = extract_recurring_structural_labels(all_blocks)
        if recurring:
            g_labels_low = {
                str(k).strip().lower(): str(v).strip()
                for k, v in (global_gl.get("structural_labels") or {}).items()
                if str(k).strip() and str(v).strip()
            }
            for item in recurring:
                sl_low = str(item.get("source_label") or "").strip().lower()
                if item.get("canonical_pt_br") is None and sl_low in g_labels_low:
                    item["canonical_pt_br"] = g_labels_low[sl_low]
            glossary["recurring_structural_labels"] = recurring

    # Sincroniza títulos canônicos do TOC (title_en -> title_pt_br)
    if toc_items is None:
        toc_path = project_dir / "toc.json"
        if toc_path.exists():
            try:
                toc_items = json.loads(toc_path.read_text(encoding="utf-8"))
            except Exception:
                toc_items = []

    canonical_titles: Dict[str, str] = glossary.get("canonical_toc_titles") or {}
    for item in toc_items or []:
        t_en = (item.get("title_en") or "").strip()
        t_pt = (item.get("title_pt_br") or "").strip()
        if t_en and t_pt:
            canonical_titles[t_en] = t_pt
            # Também registra a versão sem prefixo numérico ("1.2 Foo" -> "Foo")
            clean_en = re.sub(r"^(?:chapter\s+\d+|part\s+\d+|\d+(?:\.\d+)*)\s*[:.\-–—]?\s*", "", t_en, flags=re.I).strip()
            clean_pt = re.sub(r"^(?:capítulo\s+\d+|parte\s+\d+|\d+(?:\.\d+)*)\s*[:.\-–—]?\s*", "", t_pt, flags=re.I).strip()
            if len(clean_en) >= 8 and len(clean_pt) >= 8:
                canonical_titles[clean_en] = clean_pt
    glossary["canonical_toc_titles"] = canonical_titles

    glossary_path.write_text(json.dumps(glossary, indent=2, ensure_ascii=False), encoding="utf-8")
    return glossary


def _match_case_replacement(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl.upper()
    if orig and orig[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


_PROTECTED_CODE_MATH_RE = re.compile(
    r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>",
    re.IGNORECASE | re.DOTALL,
)


def _source_mentions_term(source_text: str, term_en: str) -> bool:
    """Verifica se `source_text` contém `term_en` (aceitando plural simples `-s`/`-es` ou flexão `-ed`/`-ing`)."""
    if not source_text or not term_en:
        return True
    clean_src = _PROTECTED_CODE_MATH_RE.sub(" ", source_text)
    pat = re.compile(rf"\b{re.escape(term_en)}(?:s|es)?\b", re.IGNORECASE)
    return bool(pat.search(clean_src))


def enforce_glossary_on_block(
    source_text: str,
    translated_text: str,
    glossary: Dict[str, Any],
    auto_fix: bool = True,
) -> Tuple[str, List[str]]:
    """
    Verifica e corrige violações de glossário em um bloco traduzido:
    1. Substitui traduções proibidas/literais somente em segmentos de prosa (preservando `<c>`, `<code>`, `<m>`)
       e condicionado à presença do termo inglês correspondente em `source_text`.
    """
    if not translated_text:
        return ("", [])

    saved_spans: List[str] = []

    def _hold(m: re.Match) -> str:
        idx = len(saved_spans)
        saved_spans.append(m.group(0))
        return f"\x00GPROT{idx}\x00"

    fixed = _PROTECTED_CODE_MATH_RE.sub(_hold, translated_text)
    issues: List[str] = []
    enforced_map: Dict[str, Dict[str, Any]] = glossary.get("enforced_translations") or DEFAULT_ENFORCED_TRANSLATIONS

    for term_en, rule in enforced_map.items():
        if source_text and not _source_mentions_term(source_text, term_en):
            continue
        forbidden_dict: Dict[str, str] = rule.get("forbidden_pt") or {}
        for bad_pt, good_pt in forbidden_dict.items():
            pat = re.compile(rf"\b{re.escape(bad_pt)}\b", re.IGNORECASE)
            if pat.search(fixed):
                issues.append(
                    f"Violação de glossário para '{term_en}': termo não-padrão '{bad_pt}' -> usar '{good_pt}'"
                )
                if auto_fix:
                    fixed = pat.sub(lambda m, g=good_pt: _match_case_replacement(m.group(0), g), fixed)

    for idx, orig in enumerate(saved_spans):
        fixed = fixed.replace(f"\x00GPROT{idx}\x00", orig)

    return (fixed, issues)


def _pt_flexible_word_pattern(word: str) -> str:
    w = word.strip().lower()
    if not w:
        return ""
    if w in ("de", "do", "da", "dos", "das"):
        return r"(?:de|do|da|dos|das)"
    if len(w) <= 2:
        return re.escape(w)
    if w.endswith("ão") and len(w) >= 4:
        return re.escape(w[:-2]) + r"(?:ão|ões|ãos)"
    if w.endswith(("al", "ol", "ul")) and len(w) >= 4:
        return re.escape(w[:-1]) + r"(?:l|is)"
    if w.endswith("el") and len(w) >= 4:
        return re.escape(w[:-2]) + r"(?:el|éis|eis)"
    if w.endswith("il") and len(w) >= 4:
        return re.escape(w[:-2]) + r"(?:il|is|eis)"
    if (w.endswith("ês") or w.endswith("és")) and len(w) >= 4:
        return re.escape(w[:-2]) + r"(?:[êé]s|eses)"
    if w.endswith("m") and len(w) >= 4:
        return re.escape(w[:-1]) + r"(?:m|ns)"
    if w.endswith(("r", "z")) and len(w) >= 4:
        return re.escape(w) + r"(?:es)?"
    if w.endswith(("o", "a")) and len(w) >= 4:
        return re.escape(w[:-1]) + r"[oa]s?"
    return re.escape(w) + r"s?"


_PROTECTED_C_OR_M_ONLY_RE = re.compile(
    r"<(?:c|m)\b[^>]*>.*?</(?:c|m)>",
    re.IGNORECASE | re.DOTALL,
)


@functools.lru_cache(maxsize=512)
def _compile_pt_phrase_regex(phrase_pt: str) -> Optional[re.Pattern]:
    tokens = [t for t in phrase_pt.strip().split() if t]
    if not tokens:
        return None
    pat_str = r"(?<![A-Za-zÀ-ÿ0-9_])" + r"\s+".join(_pt_flexible_word_pattern(t) for t in tokens) + r"(?![A-Za-zÀ-ÿ0-9_])"
    return re.compile(pat_str, re.IGNORECASE)


def _pt_phrase_matches(clean_trn: str, phrase_pt: str) -> bool:
    rx = _compile_pt_phrase_regex(phrase_pt)
    return rx.search(clean_trn) is not None if rx is not None else False


def check_active_glossary_compliance(
    source_text: str,
    translated_text: str,
    glossary: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Audita a aderência ativa ao glossário do projeto dentro da prosa traduzida:
    quando `source_text` menciona um termo curado em `glossary["terms"]` (ou `enforced_translations`),
    verifica se `translated_text` contém a tradução canônica ou uma das variantes `allowed_pt_br`
    (aceitando flexões de gênero e plural em PT-BR).
    """
    if not source_text or not translated_text or not glossary:
        return []
    if translated_text in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
        return []

    # Remove <c> e <m> (simétrico a _source_mentions_term), mantendo <code> para termos estilizados em prosa
    trn_without_cm = _PROTECTED_C_OR_M_ONLY_RE.sub(" ", translated_text)
    clean_trn = html.unescape(re.sub(r"<[^>]+>", " ", trn_without_cm))
    clean_trn = re.sub(r"\s+", " ", clean_trn).strip()
    if not clean_trn:
        return []

    keep_en_low = {str(t).strip().lower() for t in (glossary.get("keep_in_english") or []) if str(t).strip()}
    rules_to_check: List[Tuple[str, str, List[str]]] = []

    for term_en, val in (glossary.get("terms") or {}).items():
        t_en = str(term_en or "").strip()
        if len(t_en) < 4:
            continue
        if isinstance(val, str) and val.strip():
            allowed = [p.strip() for p in val.split("/") if p.strip()]
            rules_to_check.append((t_en, allowed[0], allowed))
        elif isinstance(val, dict) and val.get("canonical_pt_br"):
            canon = str(val["canonical_pt_br"]).strip()
            allowed = [str(x).strip() for x in (val.get("allowed_pt_br") or [canon]) if str(x).strip()]
            if canon not in allowed:
                allowed.insert(0, canon)
            rules_to_check.append((t_en, canon, allowed))

    for term_en, rule in (glossary.get("enforced_translations") or {}).items():
        t_en = str(term_en or "").strip()
        if len(t_en) < 4 or not isinstance(rule, dict):
            continue
        canon = str(rule.get("canonical_pt_br") or "").strip()
        if not canon:
            continue
        allowed = [str(x).strip() for x in (rule.get("allowed_pt_br") or [canon]) if str(x).strip()]
        if canon not in allowed:
            allowed.insert(0, canon)
        rules_to_check.append((t_en, canon, allowed))

    seen_en: set = set()
    violations: List[Dict[str, Any]] = []
    for term_en, canon, allowed in rules_to_check:
        key_low = term_en.lower()
        if key_low in seen_en:
            continue
        seen_en.add(key_low)
        if not _source_mentions_term(source_text, term_en):
            continue
        candidates = list(allowed)
        if key_low in keep_en_low and term_en not in candidates:
            candidates.append(term_en)
        if any(_pt_phrase_matches(clean_trn, cand) for cand in candidates):
            continue
        violations.append({
            "term_en": term_en,
            "expected_pt_br": canon,
            "allowed_pt_br": candidates[:5],
            "message": f"Termo do glossário '{term_en}' presente no original, mas forma canônica '{canon}' ausente na tradução",
        })

    return violations


def _resolve_chapter_context_for_pages(
    toc_items: List[Dict[str, Any]],
    batch_pages: List[int],
) -> Optional[Dict[str, Any]]:
    """Identifica o capítulo (nível 1) e a seção (nível >= 2) ativos para a página inicial do lote."""
    if not toc_items or not batch_pages:
        return None
    first_page = min(batch_pages)
    last_page = max(batch_pages)
    active_chapter: Optional[Dict[str, Any]] = None
    active_section: Optional[Dict[str, Any]] = None
    for item in toc_items:
        try:
            p = int(item.get("page") or 0)
            lvl = int(item.get("level") or 1)
        except (TypeError, ValueError):
            continue
        if p <= 0 or p > first_page:
            continue
        if lvl == 1:
            active_chapter = item
            active_section = None
        elif lvl >= 2:
            active_section = item
    if active_chapter is None and active_section is None:
        return None
    ctx: Dict[str, Any] = {"page_range": [first_page, last_page]}
    if active_chapter is not None:
        ctx["chapter_en"] = str(active_chapter.get("title_en") or "").strip()
        if active_chapter.get("title_pt_br"):
            ctx["chapter_pt_br"] = str(active_chapter["title_pt_br"]).strip()
    if active_section is not None:
        ctx["section_en"] = str(active_section.get("title_en") or "").strip()
        if active_section.get("title_pt_br"):
            ctx["section_pt_br"] = str(active_section["title_pt_br"]).strip()
    return ctx


def inject_batch_glossary_hints(book_id: str, work_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Fusão Multi-Conhecimento (*Multi-Knowledge Fusion*, arXiv 2025) por lote:
    filtra `glossary.json` e `toc.json` gravando em cada `batches/batch_*.json`:
    - `batch_glossary_hints`: apenas os termos EN -> PT-BR canônicos que realmente ocorrem no lote;
    - `batch_keep_in_english`: apenas os termos de `keep_in_english` que realmente ocorrem no lote;
    - `batch_chapter_context`: capítulo e seção do `toc.json` correspondentes às páginas do lote.
    Reduz ruído de contexto e garante consistência terminológica e discursiva entre subagentes paralelos.
    """
    from .config import WORK_DIR

    base_dir = Path(work_dir) if work_dir is not None else WORK_DIR
    project_dir = base_dir / book_id
    batches_dir = project_dir / "batches"
    if not batches_dir.exists():
        return {"book_id": book_id, "batches_updated": 0, "total_hints": 0}

    glossary = build_or_load_glossary(project_dir)
    enforced_map: Dict[str, Dict[str, Any]] = glossary.get("enforced_translations") or DEFAULT_ENFORCED_TRANSLATIONS
    term_map: Dict[str, str] = {}
    for term_en, rule in enforced_map.items():
        canon = str(rule.get("canonical_pt_br") or "").strip()
        if term_en and canon:
            term_map[term_en] = canon
    for term_en, canon in (glossary.get("terms") or {}).items():
        if isinstance(canon, str) and canon.strip():
            term_map[str(term_en)] = canon.strip()

    keep_en_list = [str(t).strip() for t in (glossary.get("keep_in_english") or []) if str(t).strip()]
    toc_items: List[Dict[str, Any]] = []
    toc_path = project_dir / "toc.json"
    if toc_path.exists():
        try:
            toc_items = json.loads(toc_path.read_text(encoding="utf-8")) or []
        except (OSError, json.JSONDecodeError):
            toc_items = []

    batches_updated = 0
    total_hints = 0
    total_keep_en = 0
    for bf in sorted(batches_dir.glob("batch_*.json")):
        bdata = json.loads(bf.read_text(encoding="utf-8"))
        blks = bdata.get("blocks", [])
        combined_src = "\n".join(str(blk.get("source_text") or "") for blk in blks)
        hints: Dict[str, str] = {}
        for term_en, canon in sorted(term_map.items()):
            if _source_mentions_term(combined_src, term_en):
                hints[term_en] = canon
        keep_hits = [
            term for term in sorted(set(keep_en_list))
            if _source_mentions_term(combined_src, term)
        ]
        batch_pages = sorted({int(blk["page"]) for blk in blks if blk.get("page") is not None})
        chap_ctx = _resolve_chapter_context_for_pages(toc_items, batch_pages)

        changed = False
        if bdata.get("batch_glossary_hints") != hints:
            bdata["batch_glossary_hints"] = hints
            changed = True
        if keep_hits and bdata.get("batch_keep_in_english") != keep_hits:
            bdata["batch_keep_in_english"] = keep_hits
            changed = True
        elif not keep_hits and "batch_keep_in_english" in bdata:
            bdata.pop("batch_keep_in_english", None)
            changed = True
        if chap_ctx is not None and bdata.get("batch_chapter_context") != chap_ctx:
            bdata["batch_chapter_context"] = chap_ctx
            changed = True
        elif chap_ctx is None and "batch_chapter_context" in bdata:
            bdata.pop("batch_chapter_context", None)
            changed = True
        if changed:
            from .tm_store import _atomic_write_json

            _atomic_write_json(bf, bdata)
            batches_updated += 1
        total_hints += len(hints)
        total_keep_en += len(keep_hits)

    return {
        "book_id": book_id,
        "batches_updated": batches_updated,
        "total_hints": total_hints,
        "total_keep_in_english_hints": total_keep_en,
        "glossary_terms_available": len(term_map),
    }

