"""
Perfis Editoriais Declarativos (Manning, O'Reilly, Academic):
Carrega regras tipográficas e paletas de cores de `profiles/*.json` e detecta automaticamente
a editora de um PDF a partir de seus metadados, fontes embutidas e páginas iniciais.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import pymupdf

from .config import PDF_EXTRACT_TEXT_FLAGS, PROFILES_DIR


def list_publisher_profiles() -> List[str]:
    """Lista os IDs de todos os perfis editoriais disponíveis em `profiles/*.json`."""
    if not PROFILES_DIR.exists():
        return []
    return sorted(p.stem for p in PROFILES_DIR.glob("*.json"))


def load_publisher_profile(profile_id: str = "manning") -> Dict[str, Any]:
    """Carrega um perfil editorial pelo ID (ex: 'manning', 'oreilly', 'academic')."""
    p_path = PROFILES_DIR / f"{profile_id.lower()}.json"
    if not p_path.exists():
        p_path = PROFILES_DIR / "manning.json"
    return json.loads(p_path.read_text(encoding="utf-8"))


def detect_publisher_profile(pdf_source: Union[str, Path, pymupdf.Document]) -> Dict[str, Any]:
    """
    Inspeciona metadados, texto das primeiras páginas e nomes de fontes embutidas no PDF
    para detectar automaticamente o perfil editorial mais adequado ('manning', 'oreilly' ou 'academic').
    """
    close_after = False
    if isinstance(pdf_source, (str, Path)):
        doc = pymupdf.open(str(pdf_source))
        close_after = True
    else:
        doc = pdf_source

    try:
        corpus_parts: List[str] = []
        meta = doc.metadata or {}
        for v in meta.values():
            if v:
                corpus_parts.append(str(v).lower())

        sample_pages = min(6, len(doc))
        for pno in range(sample_pages):
            page = doc[pno]
            corpus_parts.append(page.get_text("text", flags=PDF_EXTRACT_TEXT_FLAGS).lower())
            for f_info in page.get_fonts():
                if len(f_info) >= 4 and f_info[3]:
                    corpus_parts.append(str(f_info[3]).lower())
        if len(doc) > 1:
            last_p = doc[-1]
            corpus_parts.append(last_p.get_text("text", flags=PDF_EXTRACT_TEXT_FLAGS).lower())
            for f_info in last_p.get_fonts():
                if len(f_info) >= 4 and f_info[3]:
                    corpus_parts.append(str(f_info[3]).lower())

        haystack = " ".join(corpus_parts)
        best_profile: Optional[Dict[str, Any]] = None
        best_hits = -1

        for pid in list_publisher_profiles():
            prof = load_publisher_profile(pid)
            keywords = prof.get("detection_keywords", [])
            hits = sum(1 for kw in keywords if kw.lower() in haystack)
            if hits > best_hits:
                best_hits = hits
                best_profile = prof

        return best_profile or load_publisher_profile("manning")
    finally:
        if close_after:
            doc.close()
