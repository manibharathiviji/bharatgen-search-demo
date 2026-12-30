"""Shared fixtures. A fake encoder stands in for Param2 so tests run without the model."""

import io
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAMPLE_PDF = ROOT / "demo" / "sample-scholarship-circular.pdf"
QUERIES_JSON = ROOT / "demo" / "queries.json"


class HashingEncoder:
    """Hashed bag-of-words: deterministic, multilingual-blind, no downloads.

    Records every batch it receives so tests can check batching.
    """

    name = "fake-hashing-encoder"

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.batches: list[list[str]] = []
        self.instructions: list[str | None] = []

    def encode(self, texts, instruction=None):
        self.batches.append(list(texts))
        self.instructions.append(instruction)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in re.findall(r"\w+", text.lower()):
                out[row, zlib.crc32(tok.encode("utf-8")) % self.dim] += 1.0
        return out  # deliberately NOT normalised: the core must normalise


class ExplodingEncoder(HashingEncoder):
    """Fails if asked to encode documents, to prove the cache was used."""

    def encode(self, texts, instruction=None):
        if instruction is None:
            raise AssertionError("documents were re-encoded instead of loaded from cache")
        return super().encode(texts, instruction)


@pytest.fixture
def encoder():
    return HashingEncoder()


@pytest.fixture
def sample_pdf_bytes():
    return SAMPLE_PDF.read_bytes()


def make_pdf(blank_pages=0, password=None, clone_from=None) -> bytes:
    """Build small PDFs in memory for error tests."""
    from pypdf import PdfWriter

    writer = PdfWriter(clone_from=str(clone_from)) if clone_from else PdfWriter()
    for _ in range(blank_pages):
        writer.add_blank_page(width=595, height=842)
    if password is not None:
        writer.encrypt(user_password=password, owner_password=password + "-owner", algorithm="RC4-128")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()
