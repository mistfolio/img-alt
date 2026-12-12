"""Shared fixtures: tiny real images and a fake VLM answer."""
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from PIL import Image


def make_png(path: Path, size: int = 96, color: tuple | None = None) -> Path:
    """Write a real PNG. Noise by default so the decorative pre-check never fires."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if color is None:
        data = os.urandom(size * size * 3)
    else:
        data = bytes(color) * (size * size)
    Image.frombytes("RGB", (size, size), data).save(path, "PNG")
    return path


def fake_vlm_answer(description: str = "描述" * 40, title: str = "标题", itype: str = "photography"):
    """A qualified answer: long CJK description, non-empty title, valid type."""
    return {"obj": {"type": itype, "title": title, "description": description,
                    "lang": "zh-CN", "mermaid": None},
            "tokens_in": 10, "tokens_out": 5}


@contextmanager
def tempdir():
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)
