"""
Gerenciador de download dos modelos leves ONNX INT8 do VertoPress (100% CPU, zero PyTorch).

Baixa e extrai automaticamente os 5 modelos treinados para o pipeline editorial:
1. `bilingual_qa`      (~113 MB) — Bi-Encoder E5-Small INT8 (QA semântico + TM)
2. `cross_encoder_qa`  (~113 MB) — Cross-Encoder MiniLMv2 INT8 (Juiz cirúrgico de omissões/negações)
3. `visual_qa`         (~1,7 MB) — MobileNetV3-Small INT8 ("Olho Mecânico" de QA visual)
4. `ocr_style`         (~170 KB) — TinyStyleCNN INT8 (Classificador de negrito/itálico em diagramas)
5. `diagram_yolo`      (~2,9 MB) — YOLO11n INT8 (Detector de ícones, setas, caixas e rótulos)
"""

from __future__ import annotations

import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import BASE_DIR

MODELS_RELEASE_REPO = "leoserpa/VertoPress"
MODELS_RELEASE_TAG = "v1.1.0-models"
MODELS_RELEASE_BASE_URL = (
    f"https://github.com/{MODELS_RELEASE_REPO}/releases/download/{MODELS_RELEASE_TAG}"
)

VERTOPRESS_ONNX_PACKS: List[Dict[str, Any]] = [
    {
        "name": "bilingual_qa",
        "asset": "vertopress_bilingual_qa_onnx.zip",
        "subdir": "bilingual_qa",
        "check_file": "model_quantized.onnx",
        "required_files": ["model_quantized.onnx", "tokenizer.json"],
        "min_bytes": 10_000_000,
    },
    {
        "name": "cross_encoder_qa",
        "asset": "vertopress_cross_encoder_qa_onnx.zip",
        "subdir": "cross_encoder_qa",
        "check_file": "model_quantized.onnx",
        "required_files": ["model_quantized.onnx", "tokenizer.json"],
        "min_bytes": 10_000_000,
    },
    {
        "name": "visual_qa",
        "asset": "vertopress_visual_qa_onnx.zip",
        "subdir": "visual_qa",
        "check_file": "model_quantized.onnx",
        "required_files": ["model_quantized.onnx"],
        "min_bytes": 500_000,
    },
    {
        "name": "ocr_style",
        "asset": "vertopress_ocr_style_onnx.zip",
        "subdir": "ocr_style",
        "check_file": "model_quantized.onnx",
        "required_files": ["model_quantized.onnx"],
        "min_bytes": 50_000,
    },
    {
        "name": "diagram_yolo",
        "asset": "vertopress_diagram_yolo11n_onnx.zip",
        "subdir": "diagram_yolo",
        "check_file": "model_quantized.onnx",
        "required_files": ["model_quantized.onnx"],
        "min_bytes": 500_000,
    },
]


def _extract_model_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extrai um pacote ZIP de modelo ONNX garantindo layout plano dentro de `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            fname = Path(member.filename).name
            if not fname or fname.startswith("."):
                continue
            target = dest_dir / fname
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def ensure_vertopress_onnx_pack(
    pack: Dict[str, Any],
    *,
    models_root: Optional[Path] = None,
    base_url: str = MODELS_RELEASE_BASE_URL,
    download: bool = True,
) -> Dict[str, Any]:
    """Garante a presença de um pacote de modelo ONNX em `assets/models/<subdir>/`."""
    root = models_root or (BASE_DIR / "assets" / "models")
    dest_dir = root / str(pack["subdir"])
    check_path = dest_dir / str(pack["check_file"])
    required_files = [str(f) for f in (pack.get("required_files") or [pack["check_file"]])]
    min_bytes = int(pack.get("min_bytes", 1024))

    def _is_pack_ready() -> bool:
        if not (check_path.exists() and check_path.stat().st_size >= min_bytes):
            return False
        return all((dest_dir / fname).exists() and (dest_dir / fname).stat().st_size > 0 for fname in required_files)

    if _is_pack_ready():
        return {
            "name": pack["name"],
            "status": "READY",
            "path": str(check_path),
            "size_mb": round(check_path.stat().st_size / (1024 * 1024), 2),
        }

    if not download:
        return {
            "name": pack["name"],
            "status": "MISSING",
            "path": str(check_path),
            "size_mb": 0.0,
        }

    root.mkdir(parents=True, exist_ok=True)
    tmp_zip = root / f"{pack['asset']}.tmp"
    url = f"{base_url.rstrip('/')}/{pack['asset']}"
    try:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "VertoPress/1.1"})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp_zip.open("wb") as fh:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    fh.write(chunk)
        except urllib.error.HTTPError as http_err:
            # Se o repositório ainda estiver privado, tenta fallback autenticado via `gh release download`
            if http_err.code in (401, 403, 404) and shutil.which("gh"):
                tmp_zip.unlink(missing_ok=True)
                subprocess.run(
                    [
                        "gh",
                        "release",
                        "download",
                        MODELS_RELEASE_TAG,
                        "--repo",
                        MODELS_RELEASE_REPO,
                        "--pattern",
                        str(pack["asset"]),
                        "--output",
                        str(tmp_zip),
                    ],
                    check=True,
                    timeout=180,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            else:
                raise
        _extract_model_zip(tmp_zip, dest_dir)
        tmp_zip.unlink(missing_ok=True)
        ok = _is_pack_ready()
        return {
            "name": pack["name"],
            "status": "READY" if ok else "FAILED",
            "path": str(check_path),
            "size_mb": round(check_path.stat().st_size / (1024 * 1024), 2) if ok else 0.0,
        }
    except Exception as exc:
        tmp_zip.unlink(missing_ok=True)
        return {
            "name": pack["name"],
            "status": "FAILED",
            "path": str(check_path),
            "size_mb": 0.0,
            "error": str(exc),
        }


def download_all_vertopress_models(
    *,
    models_root: Optional[Path] = None,
    base_url: str = MODELS_RELEASE_BASE_URL,
) -> List[Dict[str, Any]]:
    """Baixa todos os 5 modelos ONNX INT8 do VertoPress."""
    return [
        ensure_vertopress_onnx_pack(pack, models_root=models_root, base_url=base_url, download=True)
        for pack in VERTOPRESS_ONNX_PACKS
    ]
