"""
Inpainting Neural opcional via LaMa ONNX (`onnxruntime` em CPU, sem PyTorch nem GPU).

Acionado seletivamente por `src/image_inpaint.py` apenas em regiões de arte complexa/fotográfica
(`bg_type == "complex_art"`) quando o modelo `assets/models/lama_fp32.onnx` estiver baixado.
Caso o modelo não exista no disco (ou ocorra qualquer erro), retorna `None` para que o
motor use o fallback instantâneo OpenCV `INPAINT_TELEA` de forma transparente.
"""
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from .config import BASE_DIR

LAMA_MODEL_PATH = BASE_DIR / "assets" / "models" / "lama_fp32.onnx"
LAMA_MODEL_URL = (
    "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
)
_LAMA_INPUT_SIZE = 512

_LAMA_SESSION_CACHE: Dict[str, Any] = {"session": None, "path": None}
_LAMA_SESSION_LOCK = threading.Lock()


def ensure_lama_model(download: bool = False) -> Optional[Path]:
    """Retorna o caminho de `lama_fp32.onnx` se existir (ou baixa se `download=True`)."""
    if LAMA_MODEL_PATH.exists() and LAMA_MODEL_PATH.stat().st_size > 1_000_000:
        return LAMA_MODEL_PATH
    if not download:
        return None
    LAMA_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = LAMA_MODEL_PATH.with_suffix(".onnx.tmp")
    try:
        req = urllib.request.Request(
            LAMA_MODEL_URL,
            headers={"User-Agent": "TraduzLivro/1.0"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
        tmp_path.replace(LAMA_MODEL_PATH)
        return LAMA_MODEL_PATH
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return None


def _get_lama_session(model_path: Optional[Path] = None) -> Optional[Any]:
    mpath = model_path or ensure_lama_model(download=False)
    if mpath is None or not mpath.exists():
        return None
    mpath_str = str(mpath)
    if _LAMA_SESSION_CACHE["session"] is not None and _LAMA_SESSION_CACHE["path"] == mpath_str:
        return _LAMA_SESSION_CACHE["session"]
    with _LAMA_SESSION_LOCK:
        if _LAMA_SESSION_CACHE["session"] is not None and _LAMA_SESSION_CACHE["path"] == mpath_str:
            return _LAMA_SESSION_CACHE["session"]
        try:
            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
            sess_opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                mpath_str,
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            _LAMA_SESSION_CACHE["path"] = mpath_str
            _LAMA_SESSION_CACHE["session"] = session
            return session
        except Exception:
            return None


def is_lama_available() -> bool:
    """Retorna `True` se `lama_fp32.onnx` estiver presente e carregável via `onnxruntime`."""
    return _get_lama_session() is not None


def inpaint_patch_lama_onnx(
    patch_rgb: np.ndarray,
    mask_u8: np.ndarray,
    model_path: Optional[Path] = None,
) -> Optional[np.ndarray]:
    """
    Executa inpainting neural LaMa ONNX em um recorte RGB (`H x W x 3`, uint8) com máscara
    binária (`H x W`, uint8 > 0 = apagar).

    Redimensiona para `512x512`, executa inferência CPU em `onnxruntime`, retorna ao tamanho
    original e compõe somente os pixels mascarados (preservando 100% dos pixels fora da máscara).
    Retorna `None` se o modelo não estiver disponível ou se a inferência falhar.
    """
    session = _get_lama_session(model_path=model_path)
    if session is None:
        return None
    if patch_rgb.ndim != 3 or patch_rgb.shape[2] != 3 or mask_u8.ndim != 2:
        return None

    orig_h, orig_w = patch_rgb.shape[:2]
    if orig_h < 8 or orig_w < 8 or not np.any(mask_u8 > 0):
        return None

    try:
        img_512 = cv2.resize(patch_rgb, (_LAMA_INPUT_SIZE, _LAMA_INPUT_SIZE), interpolation=cv2.INTER_AREA)
        msk_512 = cv2.resize(mask_u8, (_LAMA_INPUT_SIZE, _LAMA_INPUT_SIZE), interpolation=cv2.INTER_NEAREST)

        # Normaliza para NCHW float32: image em [0, 1], mask em {0.0, 1.0}
        img_tensor = np.transpose(img_512.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        msk_tensor = ((msk_512 > 0).astype(np.float32))[None, None, ...]

        inputs = session.get_inputs()
        if len(inputs) < 2:
            return None
        img_name = None
        msk_name = None
        for inp in inputs:
            lname = str(getattr(inp, "name", "")).lower()
            shape = getattr(inp, "shape", None) or []
            if "mask" in lname or (len(shape) >= 2 and shape[1] == 1):
                msk_name = inp.name
            elif "image" in lname or "img" in lname or (len(shape) >= 2 and shape[1] == 3):
                img_name = inp.name
        if not img_name or not msk_name or img_name == msk_name:
            img_name, msk_name = inputs[0].name, inputs[1].name
        feeds = {img_name: img_tensor, msk_name: msk_tensor}
        out = session.run(None, feeds)[0]

        if out.ndim == 4:
            out = out[0]
        if out.shape[0] == 3:
            out = np.transpose(out, (1, 2, 0))
        # Alguns exports LaMa retornam [0, 255] e outros [0, 1]
        if float(np.nanmax(out)) <= 1.5:
            out = out * 255.0
        out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
        out_resized = cv2.resize(out_u8, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Compõe apenas a área mascarada, mantendo intacto o entorno original
        result = patch_rgb.copy()
        m_bool = mask_u8 > 0
        result[m_bool] = out_resized[m_bool]
        return result
    except Exception:
        return None
