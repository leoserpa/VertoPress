import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from src.model_downloader import ensure_vertopress_onnx_pack


class TestModelDownloader(unittest.TestCase):
    def test_returns_ready_when_model_already_present(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack_dir = root / "ocr_style"
            pack_dir.mkdir(parents=True, exist_ok=True)
            model_file = pack_dir / "model_quantized.onnx"
            model_file.write_bytes(b"x" * 2048)

            res = ensure_vertopress_onnx_pack(
                {
                    "name": "ocr_style",
                    "asset": "vertopress_ocr_style_onnx.zip",
                    "subdir": "ocr_style",
                    "check_file": "model_quantized.onnx",
                    "min_bytes": 1024,
                },
                models_root=root,
                download=False,
            )
            self.assertEqual(res["status"], "READY")

    def test_downloads_and_extracts_flat_zip_into_subdir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_zip = root / "source.zip"
            with zipfile.ZipFile(src_zip, "w") as zf:
                zf.writestr("nested/model_quantized.onnx", b"ONNX" * 512)
                zf.writestr("nested/model_meta.json", b'{"ok": true}')

            class _FakeResp:
                def __init__(self, data: bytes) -> None:
                    self._data = data
                    self._pos = 0

                def read(self, n: int = -1) -> bytes:
                    if self._pos >= len(self._data):
                        return b""
                    chunk = self._data[self._pos : self._pos + n]
                    self._pos += len(chunk)
                    return chunk

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            raw_bytes = src_zip.read_bytes()
            with patch("urllib.request.urlopen", return_value=_FakeResp(raw_bytes)):
                res = ensure_vertopress_onnx_pack(
                    {
                        "name": "ocr_style",
                        "asset": "vertopress_ocr_style_onnx.zip",
                        "subdir": "ocr_style",
                        "check_file": "model_quantized.onnx",
                        "min_bytes": 512,
                    },
                    models_root=root,
                    base_url="https://example.invalid/releases",
                    download=True,
                )

            self.assertEqual(res["status"], "READY")
            self.assertTrue((root / "ocr_style" / "model_quantized.onnx").exists())
            self.assertTrue((root / "ocr_style" / "model_meta.json").exists())
