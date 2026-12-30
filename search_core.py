"""Core logic for multilingual PDF search with BharatGen Param2-Embedding-1.4B.

This module has no Streamlit code, so it can be used from the app, the Colab
notebook and the tests. torch and transformers are imported lazily, only when
the real model is loaded; everything else needs just numpy and pypdf.

Pipeline:
    PDF bytes -> page texts -> overlapping chunks (with page numbers)
    -> batched document embeddings (cached on disk by file hash)
    -> query embedding (with a retrieval instruction) -> dot-product top-k
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence, Union

import numpy as np

# --------------------------------------------------------------------------
# Model settings
# --------------------------------------------------------------------------
MODEL_ID = "bharatgenai/Param2-Embedding-1.4B"

# SECURITY: the model is loaded with trust_remote_code=True, which downloads
# and RUNS Python code from the Hugging Face repo. Pin it to an exact commit
# so the code cannot change under you:
#   1. Open https://huggingface.co/bharatgenai/Param2-Embedding-1.4B/commits/main
#   2. Copy the full 40-character hash of the commit you reviewed.
#   3. Paste it below (or set the PARAM2_REVISION environment variable).
# The default below is the commit this demo was tested on (30 Dec 2026). "main" would follow whatever is pushed next.
MODEL_REVISION = os.environ.get("PARAM2_REVISION", "96ba7c9b464f438c46392ec3b8e7c2610d0a18f9")

# Queries get this instruction; documents get none (per the model card).
QUERY_INSTRUCTION = "Retrieve text based on user query."

CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
DEFAULT_BATCH_SIZE = 16
DEFAULT_CACHE_DIR = Path(
    os.environ.get("BG_CACHE_DIR", Path(__file__).resolve().parent / ".cache" / "embeddings")
)

PdfSource = Union[bytes, bytearray, str, Path]


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class PDFError(Exception):
    """Base class for PDF problems shown to the user."""


class EncryptedPDFError(PDFError):
    pass


class BrokenPDFError(PDFError):
    pass


class NoTextPDFError(PDFError):
    """The PDF has no extractable text (usually a scanned document)."""


class GatedModelError(RuntimeError):
    """Hugging Face refused access (401/403): token missing or conditions not accepted."""


GATED_HELP = (
    "Hugging Face refused access to the model (401/403). Param2-Embedding-1.4B is a "
    "gated model. Fix it in three steps:\n"
    "1. Log in at huggingface.co and open bharatgenai/Param2-Embedding-1.4B.\n"
    "2. Accept the access conditions on the model page.\n"
    "3. Create a token at huggingface.co/settings/tokens (type: Read) and set it as "
    "the HF_TOKEN environment variable or in .streamlit/secrets.toml."
)


# --------------------------------------------------------------------------
# PDF loading and chunking
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Chunk:
    page: int  # physical page number, starting at 1
    text: str


def _read_bytes(source: PdfSource) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    return Path(source).read_bytes()


def extract_pages(source: PdfSource) -> list[str]:
    """Return the text of every page (index 0 = page 1).

    Raises EncryptedPDFError, BrokenPDFError or NoTextPDFError with a message
    that can be shown to the user as is.
    """
    from pypdf import PdfReader
    from pypdf.errors import DependencyError, PdfReadError

    data = _read_bytes(source)
    if not data:
        raise BrokenPDFError("The file is empty.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            # Many PDFs are encrypted only to restrict editing and open with an
            # empty password. Anything else needs the real password.
            try:
                ok = reader.decrypt("")
            except DependencyError as exc:
                raise EncryptedPDFError(
                    "This PDF uses AES encryption. Run `pip install cryptography` and try again."
                ) from exc
            if not ok:
                raise EncryptedPDFError(
                    "This PDF is password-protected. Remove the password (or print it to a "
                    "new PDF) and upload it again."
                )
        pages = [" ".join((page.extract_text() or "").split()) for page in reader.pages]
    except PDFError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        raise BrokenPDFError(f"Could not read this PDF; it may be damaged ({exc}).") from exc

    if not pages:
        raise BrokenPDFError("The PDF has no pages.")
    if not any(pages):
        raise NoTextPDFError(
            "No text could be extracted. This looks like a scanned PDF; run OCR on it "
            "first (for example with ocrmypdf) and upload the result."
        )
    return pages


def chunk_text(text: str, chunk_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping windows of at most chunk_chars characters.

    Windows end on a word boundary where possible, and a window is never
    emitted if it would be fully contained in the previous one.
    """
    if chunk_chars <= 0 or overlap < 0 or overlap >= chunk_chars:
        raise ValueError("need chunk_chars > 0 and 0 <= overlap < chunk_chars")
    text = " ".join(text.split())
    n = len(text)
    chunks: list[str] = []
    start = 0
    while start < n:
        end = min(start + chunk_chars, n)
        if end < n:
            space = text.rfind(" ", start + overlap + 1, end + 1)
            if space != -1:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = end - overlap
        space = text.find(" ", next_start, end)
        if space != -1:
            next_start = space + 1
        start = max(next_start, start + 1)
    return chunks


def chunk_pages(
    pages: Sequence[str], chunk_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    """Chunk each page separately so every chunk keeps its page number."""
    chunks: list[Chunk] = []
    for page_no, text in enumerate(pages, start=1):
        for piece in chunk_text(text, chunk_chars, overlap):
            chunks.append(Chunk(page=page_no, text=piece))
    return chunks


def chunk_pdf(source: PdfSource, chunk_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    return chunk_pages(extract_pages(source), chunk_chars, overlap)


# --------------------------------------------------------------------------
# Encoders
# --------------------------------------------------------------------------
class Encoder(Protocol):
    """Anything that turns texts into an (n, dim) array. Tests use a fake one."""

    name: str

    def encode(self, texts: list[str], instruction: str | None = None) -> np.ndarray: ...


def _to_numpy(emb) -> np.ndarray:
    if hasattr(emb, "detach"):  # torch.Tensor
        emb = emb.detach().float().cpu().numpy()
    return np.asarray(emb, dtype=np.float32)


def _l2_normalise(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class Param2Encoder:
    """Adapter around the model's custom `model.encode(texts, tok, instruction=...)`."""

    def __init__(self, model, tokenizer, device: str = "cpu", dtype: str = "float32",
                 model_id: str = MODEL_ID, revision: str = MODEL_REVISION):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype
        self.name = f"{model_id}@{revision}"

    def encode(self, texts: list[str], instruction: str | None = None) -> np.ndarray:
        kwargs = {"instruction": instruction} if instruction else {}
        try:
            import torch

            ctx = torch.no_grad()
        except ImportError:  # only when a fake model is injected without torch
            ctx = contextlib.nullcontext()
        with ctx:
            emb = self.model.encode(list(texts), self.tokenizer, **kwargs)
        return _to_numpy(emb)


def pick_device_dtype(torch, device: str | None = None, dtype: str | None = None):
    """fp32 on CPU; bf16 on CUDA GPUs that support it natively (Ampere+); else fp32.

    A T4 (compute capability 7.5) has no native bf16, so it gets fp32.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = "float32"
        if device.startswith("cuda") and torch.cuda.get_device_capability(device)[0] >= 8:
            dtype = "bfloat16"
    return device, getattr(torch, dtype)


def is_gated_error(exc: BaseException) -> bool:
    """True if the exception (or its cause) looks like a 401/403 from Hugging Face."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if type(exc).__name__ in {"GatedRepoError", "RepositoryNotFoundError"}:
            return True
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            return True
        msg = str(exc).lower()
        if any(s in msg for s in ("401", "403", "gated repo", "unauthorized", "forbidden",
                                  "access to model", "restricted")):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def load_param2_encoder(token: str | None = None, model_id: str = MODEL_ID,
                        revision: str = MODEL_REVISION, device: str | None = None,
                        dtype: str | None = None) -> Param2Encoder:
    """Download (first time, ~3.2 GB) and load Param2-Embedding-1.4B.

    token: a Hugging Face read token. If None, huggingface_hub falls back to
    the HF_TOKEN env var or a cached `huggingface-cli login`.
    """
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "torch and transformers>=4.57 are needed for the real model: "
            "pip install -r requirements.txt"
        ) from exc

    device, torch_dtype = pick_device_dtype(torch, device, dtype)
    common = dict(revision=revision, token=token, trust_remote_code=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **common)
        model = AutoModel.from_pretrained(model_id, dtype=torch_dtype, **common)
    except Exception as exc:  # noqa: BLE001 - re-raised with a clearer type
        if is_gated_error(exc):
            raise GatedModelError(GATED_HELP) from exc
        raise
    model = model.to(device).eval()
    return Param2Encoder(model, tokenizer, device=device, dtype=str(torch_dtype).replace("torch.", ""),
                         model_id=model_id, revision=revision)


def encode_batched(encoder: Encoder, texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE,
                   instruction: str | None = None,
                   progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Encode texts in batches; returns float32, L2-normalised, in input order."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    texts = list(texts)
    parts = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        emb = _to_numpy(encoder.encode(batch, instruction=instruction))
        if emb.shape[0] != len(batch):
            raise ValueError(f"encoder returned {emb.shape[0]} rows for {len(batch)} texts")
        parts.append(emb)
        if progress:
            progress(min(i + batch_size, len(texts)), len(texts))
    if not parts:
        return np.zeros((0, 0), dtype=np.float32)
    return _l2_normalise(np.concatenate(parts, axis=0))


# --------------------------------------------------------------------------
# Index, cache and search
# --------------------------------------------------------------------------
@dataclass
class Index:
    chunks: list[Chunk]
    embeddings: np.ndarray  # (n_chunks, dim), L2-normalised
    meta: dict = field(default_factory=dict)


@dataclass
class IndexResult:
    index: Index
    from_cache: bool
    seconds: float
    file_hash: str


@dataclass(frozen=True)
class SearchResult:
    rank: int
    page: int
    score: float
    text: str
    chunk_id: int


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _meta(encoder_name: str, chunk_chars: int, overlap: int) -> dict:
    return {"encoder": encoder_name, "chunk_chars": chunk_chars, "overlap": overlap}


def save_index(index: Index, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "embeddings.npy", index.embeddings.astype(np.float32))
    payload = {"meta": index.meta, "chunks": [asdict(c) for c in index.chunks]}
    tmp = folder / "chunks.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, folder / "chunks.json")  # written last: marks the cache complete


def load_index(folder: Path) -> Index | None:
    folder = Path(folder)
    emb_path, json_path = folder / "embeddings.npy", folder / "chunks.json"
    if not (emb_path.exists() and json_path.exists()):
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        emb = np.load(emb_path, allow_pickle=False)
        chunks = [Chunk(**c) for c in payload["chunks"]]
    except (ValueError, KeyError, TypeError, OSError):
        return None
    if emb.shape[0] != len(chunks):
        return None
    return Index(chunks=chunks, embeddings=emb, meta=payload.get("meta", {}))


def build_index(source: PdfSource, encoder: Encoder, cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
                batch_size: int = DEFAULT_BATCH_SIZE, chunk_chars: int = CHUNK_CHARS,
                overlap: int = CHUNK_OVERLAP,
                progress: Callable[[int, int], None] | None = None) -> IndexResult:
    """Chunk and encode a PDF, or load it from the disk cache if already done.

    The cache folder is <cache_dir>/<sha256 of the PDF>/ and holds
    embeddings.npy + chunks.json. It is reused only if the encoder name and
    chunk settings match; otherwise the PDF is re-encoded.
    """
    t0 = time.perf_counter()
    data = _read_bytes(source)
    digest = file_hash(data)
    meta = _meta(encoder.name, chunk_chars, overlap)
    folder = Path(cache_dir) / digest if cache_dir else None

    if folder is not None:
        cached = load_index(folder)
        if cached is not None and cached.meta == meta:
            return IndexResult(cached, True, time.perf_counter() - t0, digest)

    chunks = chunk_pdf(data, chunk_chars, overlap)
    emb = encode_batched(encoder, [c.text for c in chunks], batch_size, None, progress)
    index = Index(chunks=chunks, embeddings=emb, meta=meta)
    if folder is not None:
        save_index(index, folder)
    return IndexResult(index, False, time.perf_counter() - t0, digest)


def encode_queries(encoder: Encoder, queries: Sequence[str],
                   batch_size: int = DEFAULT_BATCH_SIZE) -> np.ndarray:
    return encode_batched(encoder, queries, batch_size, instruction=QUERY_INSTRUCTION)


def search(index: Index, query_vec: np.ndarray, k: int = 3) -> list[SearchResult]:
    """Top-k chunks by dot product (= cosine, since vectors are normalised)."""
    if len(index.chunks) == 0 or k < 1:
        return []
    q = _l2_normalise(query_vec)[0]
    scores = index.embeddings @ q
    order = np.argsort(-scores, kind="stable")[:k]
    return [
        SearchResult(rank=r, page=index.chunks[i].page, score=float(scores[i]),
                     text=index.chunks[i].text, chunk_id=int(i))
        for r, i in enumerate(order, start=1)
    ]


def search_text(index: Index, encoder: Encoder, query: str, k: int = 3) -> list[SearchResult]:
    return search(index, encode_queries(encoder, [query]), k)


# --------------------------------------------------------------------------
# Evaluation on demo/queries.json
# --------------------------------------------------------------------------
def load_queries(path: Path | str) -> list[dict]:
    """Flatten queries.json into rows: {id, lang, text, expected_page}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for q in data["queries"]:
        for lang, text in q["text"].items():
            rows.append({"id": q["id"], "lang": lang, "text": text,
                         "expected_page": int(q["expected_page"])})
    return rows


def evaluate(index: Index, encoder: Encoder, rows: Iterable[dict], k: int = 3,
             batch_size: int = DEFAULT_BATCH_SIZE) -> tuple[list[dict], dict]:
    """Run every query; return per-query rows and summary hit rates."""
    rows = list(rows)
    vecs = encode_queries(encoder, [r["text"] for r in rows], batch_size)
    out = []
    for row, vec in zip(rows, vecs):
        hits = search(index, vec[None, :], k)
        top = hits[0]
        out.append({**row, "top1_page": top.page, "score": round(top.score, 4),
                    "hit@1": top.page == row["expected_page"],
                    f"hit@{k}": any(h.page == row["expected_page"] for h in hits)})
    n = max(len(out), 1)
    summary = {"queries": len(out),
               "hit_rate@1": sum(r["hit@1"] for r in out) / n,
               f"hit_rate@{k}": sum(r[f"hit@{k}"] for r in out) / n}
    return out, summary
