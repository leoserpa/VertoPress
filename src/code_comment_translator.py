"""
Auditor, Higienizador e Tradutor Seletivo de Comentários de Código (`CODE_COMMENT`):
- Garante que 100% do código-fonte executável permaneça intacto enquanto apenas comentários explicativos reais
  (`# ...`, `// ...`, `-- ...`) sejam traduzidos para Português do Brasil (PT-BR).
- Detecta e neutraliza falsos positivos históricos de flags de CLI (ex: `--quiet`, `--upgrade`, `--no-cache`)
  ou diretivas de pré-processador/linter (`#include`, `#define`, `# noqa`, `# type: ignore`) para que jamais
  sejam apagados ou alterados no PDF compilado (`skip_redact = True`).
- Remove marcadores duplicados no início do texto traduzido (ex: `# # Importa...` -> `Importa...`, já que o
  diagramador `prepare_block_html` insere o marcador original automaticamente).
"""
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from .config import WORK_DIR
from .verifier import check_and_fix_pt_br_text

_CLI_FLAG_FALSE_POSITIVE_RE = re.compile(
    r"^(?:quiet|upgrade|user|no-cache-dir|force-reinstall|pre|editable|version|help|rm|it|detach|build)\b",
    re.IGNORECASE,
)

_PRAGMA_FALSE_POSITIVE_RE = re.compile(
    r"^(?:include\b|define\b|ifdef\b|ifndef\b|endif\b|pragma\b|noqa\b|type:\s*ignore\b|pylint:|flake8:|@ts-ignore\b|eslint-disable\b)",
    re.IGNORECASE,
)


def is_false_positive_code_comment(block: Dict[str, Any]) -> bool:
    """
    Retorna True se um bloco classificado como `CODE_COMMENT` for na verdade uma flag de CLI
    (ex: `--quiet` em `!pip install bs4 --quiet`) ou diretiva de compilador/linter.
    """
    if block.get("type") != "CODE_COMMENT":
        return False
    marker = (block.get("comment_marker") or "#").strip()
    src = (block.get("source_text") or "").strip()
    if not src:
        return True
    if marker == "--" and (_CLI_FLAG_FALSE_POSITIVE_RE.match(src) or len(src.split()) == 1):
        return True
    if _PRAGMA_FALSE_POSITIVE_RE.match(src):
        return True
    return False


def audit_and_fix_code_comments(
    book_id: str,
    auto_fix: bool = False,
) -> Dict[str, Any]:
    """
    Audita e (se `auto_fix=True`) corrige todos os blocos `CODE_COMMENT` nos lotes de `work/<book_id>/batches`:
    1. Neutraliza falsos positivos de flags CLI (`--quiet`) com `skip_redact=True` para preservar o PDF original.
    2. Remove marcadores duplicados (`# `, `// `, `-- `) no início de `translated_text`.
    3. Aplica o linter PT-BR (`check_and_fix_pt_br_text`) nos comentários traduzidos.
    Retorna o relatório detalhado e a lista de páginas afetadas.
    """
    project_dir = WORK_DIR / book_id
    batches_dir = project_dir / "batches"
    if not batches_dir.exists():
        raise FileNotFoundError(f"Diretório de lotes não encontrado: {batches_dir}")

    total_comments = 0
    false_positives_neutralized: List[Dict[str, Any]] = []
    duplicate_markers_stripped: List[Dict[str, Any]] = []
    pt_br_fixes: List[Dict[str, Any]] = []
    untranslated_comments: List[Dict[str, Any]] = []
    affected_pages = set()

    for bp in sorted(batches_dir.glob("batch_*.json")):
        bdata = json.loads(bp.read_text(encoding="utf-8"))
        modified = False
        for b in bdata.get("blocks", []):
            if b.get("type") != "CODE_COMMENT":
                continue
            total_comments += 1
            bid = b.get("id", "")
            page = int(b.get("page", 1))
            marker = (b.get("comment_marker") or "#").strip()
            src = (b.get("source_text") or "").strip()
            trn = (b.get("translated_text") or "").strip()

            # 1. Verifica falso positivo de flag CLI (--quiet) ou diretiva (#include / # noqa)
            if is_false_positive_code_comment(b):
                if not b.get("skip_redact"):
                    false_positives_neutralized.append({
                        "batch": bp.name,
                        "id": bid,
                        "page": page,
                        "marker": marker,
                        "source_text": src,
                    })
                    affected_pages.add(page)
                    if auto_fix:
                        b["skip_redact"] = True
                        b["translated_text"] = src
                        modified = True
                continue

            if not trn:
                untranslated_comments.append({"batch": bp.name, "id": bid, "page": page, "source_text": src})
                continue

            cur = trn
            # 2. Remove todos os marcadores de comentário duplicados consecutivos no início de translated_text (ex: '# # ...')
            if cur.startswith(marker):
                stripped_cur = cur
                while stripped_cur.startswith(marker):
                    stripped_cur = stripped_cur[len(marker):].lstrip()
                if stripped_cur:
                    duplicate_markers_stripped.append({
                        "batch": bp.name,
                        "id": bid,
                        "page": page,
                        "before": cur,
                        "after": stripped_cur,
                    })
                    if auto_fix:
                        cur = stripped_cur

            # 3. Linter PT-PT -> PT-BR em comentários de código
            fixed_pt, issues = check_and_fix_pt_br_text(cur, auto_fix=auto_fix)
            if issues:
                pt_br_fixes.append({"batch": bp.name, "id": bid, "page": page, "issues": issues})
                if auto_fix and fixed_pt != cur:
                    cur = fixed_pt

            if auto_fix and cur != trn:
                b["translated_text"] = cur
                modified = True
                affected_pages.add(page)

        if auto_fix and modified:
            bp.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "book_id": book_id,
        "total_code_comments": total_comments,
        "false_positives_neutralized_count": len(false_positives_neutralized),
        "false_positives_neutralized": false_positives_neutralized,
        "duplicate_markers_stripped_count": len(duplicate_markers_stripped),
        "duplicate_markers_stripped": duplicate_markers_stripped,
        "pt_br_fixes_count": len(pt_br_fixes),
        "untranslated_comments_count": len(untranslated_comments),
        "affected_pages": sorted(affected_pages),
        "auto_fixed": auto_fix,
    }
