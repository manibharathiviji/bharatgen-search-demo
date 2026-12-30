import json

import numpy as np
import pytest

import search_core as sc
from conftest import QUERIES_JSON, SAMPLE_PDF, ExplodingEncoder, HashingEncoder, make_pdf

# Phrases that must sit on a specific physical page of the sample PDF.
ANSWERS = {
    1: "Purpose of the scholarship",
    2: "Rs. 3,00,000",
    3: "application window opens on 5 January 2027",
    4: "last date to submit the online application is 20 February 2027",
    5: "Documents required",
    6: "monthly stipend of Rs. 4,000",
    7: "helpdesk@scholarship.example.org",
    8: "provisional list of selected students will be published",
}
BAD_CHARS = ["\u00e2\u20ac", "\ufffd", "\u00c3", "\u2014", "\u2013"]  # mojibake / smart dashes


# ---------------------------------------------------------------- chunking
def test_chunk_text_window_and_overlap():
    words = [f"w{i:03d}" for i in range(400)]  # 400 * 5 chars - 1 = 1999 chars
    chunks = sc.chunk_text(" ".join(words), chunk_chars=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    # no word is cut in half, and every word survives
    seen = {w for c in chunks for w in c.split()}
    assert seen == set(words)
    # consecutive chunks overlap
    for a, b in zip(chunks, chunks[1:]):
        assert set(a.split()) & set(b.split())


def test_chunk_text_short_text_is_one_chunk_without_duplicate_tail():
    text = "word " * 170  # 849 chars after normalising: shorter than one window
    assert len(sc.chunk_text(text, 900, 150)) == 1


def test_chunk_text_rejects_bad_settings():
    with pytest.raises(ValueError):
        sc.chunk_text("abc", chunk_chars=100, overlap=100)


def test_chunk_pages_keeps_page_numbers():
    pages = ["alpha " * 300, "", "gamma delta"]
    chunks = sc.chunk_pages(pages, chunk_chars=200, overlap=40)
    assert {c.page for c in chunks} == {1, 3}  # empty page 2 is skipped, numbering kept
    assert all("alpha" in c.text for c in chunks if c.page == 1)
    assert [c.text for c in chunks if c.page == 3] == ["gamma delta"]


def test_sample_pdf_chunks_have_correct_pages():
    chunks = sc.chunk_pdf(SAMPLE_PDF)
    for page, phrase in ANSWERS.items():
        assert any(phrase in c.text for c in chunks if c.page == page), (page, phrase)


# ---------------------------------------------------------------- batching
@pytest.mark.parametrize("n,batch,expected", [(37, 16, [16, 16, 5]), (16, 16, [16]), (3, 1, [1, 1, 1])])
def test_encode_batched_sizes(n, batch, expected):
    enc = HashingEncoder()
    texts = [f"text number {i}" for i in range(n)]
    out = sc.encode_batched(enc, texts, batch_size=batch)
    assert [len(b) for b in enc.batches] == expected
    assert out.shape == (n, enc.dim) and out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-5)


def test_encode_batched_preserves_order():
    texts = [f"unique token{i}" for i in range(20)]
    batched = sc.encode_batched(HashingEncoder(), texts, batch_size=7)
    single = np.vstack([sc.encode_batched(HashingEncoder(), [t], batch_size=1) for t in texts])
    np.testing.assert_allclose(batched, single, rtol=1e-6)


def test_queries_get_instruction_documents_do_not(sample_pdf_bytes, tmp_path):
    enc = HashingEncoder()
    res = sc.build_index(sample_pdf_bytes, enc, cache_dir=tmp_path)
    assert set(enc.instructions) == {None}
    sc.search_text(res.index, enc, "last date")
    assert enc.instructions[-1] == sc.QUERY_INSTRUCTION


def test_param2_adapter_passes_tokenizer_and_instruction():
    class FakeModel:
        def encode(self, texts, tok, instruction=None):
            self.call = (texts, tok, instruction)
            return [[1.0, 0.0]] * len(texts)

    model = FakeModel()
    enc = sc.Param2Encoder(model, tokenizer="TOK")
    out = enc.encode(["a", "b"], instruction=sc.QUERY_INSTRUCTION)
    assert out.shape == (2, 2)
    assert model.call == (["a", "b"], "TOK", sc.QUERY_INSTRUCTION)


# ---------------------------------------------------------------- cache
def test_cache_round_trip(sample_pdf_bytes, tmp_path):
    first = sc.build_index(sample_pdf_bytes, HashingEncoder(), cache_dir=tmp_path, batch_size=4)
    assert not first.from_cache
    folder = tmp_path / sc.file_hash(sample_pdf_bytes)
    assert (folder / "embeddings.npy").exists() and (folder / "chunks.json").exists()

    second = sc.build_index(sample_pdf_bytes, ExplodingEncoder(), cache_dir=tmp_path)
    assert second.from_cache and second.file_hash == first.file_hash
    assert second.index.chunks == first.index.chunks
    np.testing.assert_array_equal(second.index.embeddings, first.index.embeddings)
    meta = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))["meta"]
    assert meta["encoder"] == "fake-hashing-encoder"


def test_cache_invalidated_when_settings_change(sample_pdf_bytes, tmp_path):
    sc.build_index(sample_pdf_bytes, HashingEncoder(), cache_dir=tmp_path)
    again = sc.build_index(sample_pdf_bytes, HashingEncoder(), cache_dir=tmp_path, chunk_chars=500)
    assert not again.from_cache


def test_corrupt_cache_is_rebuilt(sample_pdf_bytes, tmp_path):
    sc.build_index(sample_pdf_bytes, HashingEncoder(), cache_dir=tmp_path)
    (tmp_path / sc.file_hash(sample_pdf_bytes) / "chunks.json").write_text("{not json", encoding="utf-8")
    assert not sc.build_index(sample_pdf_bytes, HashingEncoder(), cache_dir=tmp_path).from_cache


# ---------------------------------------------------------------- search
def test_top_k_ordering_and_fields(sample_pdf_bytes, tmp_path):
    enc = HashingEncoder()
    index = sc.build_index(sample_pdf_bytes, enc, cache_dir=tmp_path).index
    results = sc.search_text(index, enc, "documents required mark sheet passbook photograph", k=3)
    assert [r.rank for r in results] == [1, 2, 3]
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0].page == 5
    assert results[0].text == index.chunks[results[0].chunk_id].text


def test_top_k_larger_than_index():
    index = sc.Index(chunks=[sc.Chunk(1, "a"), sc.Chunk(2, "b")],
                     embeddings=np.eye(2, dtype=np.float32))
    results = sc.search(index, np.array([[0.2, 0.9]]), k=10)
    assert [r.page for r in results] == [2, 1]


def test_evaluate_reports_hit_rate(sample_pdf_bytes, tmp_path):
    enc = HashingEncoder()
    index = sc.build_index(sample_pdf_bytes, enc, cache_dir=tmp_path).index
    rows = [{"id": "x", "lang": "en", "text": "monthly stipend amount", "expected_page": 6},
            {"id": "y", "lang": "en", "text": "monthly stipend amount", "expected_page": 2}]
    out, summary = sc.evaluate(index, enc, rows)
    assert [r["hit@1"] for r in out] == [True, False]
    assert summary["hit_rate@1"] == 0.5


# ---------------------------------------------------------------- PDF errors
def test_scanned_pdf_raises_no_text():
    with pytest.raises(sc.NoTextPDFError, match="OCR"):
        sc.extract_pages(make_pdf(blank_pages=2))


def test_encrypted_pdf_raises():
    with pytest.raises(sc.EncryptedPDFError, match="password"):
        sc.extract_pages(make_pdf(blank_pages=1, password="secret"))


def test_encrypted_with_empty_password_still_opens():
    pages = sc.extract_pages(make_pdf(password="", clone_from=SAMPLE_PDF))
    assert len(pages) == 8


@pytest.mark.parametrize("data", [b"", b"this is not a pdf", b"%PDF-1.7\n garbage"])
def test_broken_pdf_raises(data):
    with pytest.raises(sc.BrokenPDFError):
        sc.extract_pages(data)


# ---------------------------------------------------------------- gated errors
@pytest.mark.parametrize("msg,expected", [
    ("401 Client Error: Unauthorized for url", True),
    ("You are trying to access a gated repo. 403 Forbidden", True),
    ("CUDA out of memory", False),
])
def test_is_gated_error(msg, expected):
    assert sc.is_gated_error(OSError(msg)) is expected


# ---------------------------------------------------------------- sample files
def test_sample_pdf_pages_and_clean_text():
    pages = sc.extract_pages(SAMPLE_PDF)
    assert len(pages) == 8
    for i, text in enumerate(pages, start=1):
        assert "SAMPLE - FICTIONAL" in text, i
        assert f"Page {i} of 8" in text, i
        for bad in BAD_CHARS:
            assert bad not in text, (i, bad)
        assert text.isascii(), i
    for page, phrase in ANSWERS.items():
        hits = [i for i, t in enumerate(pages, start=1) if phrase in t]
        assert hits == [page], (phrase, hits)


def test_sample_pdf_contains_decoys():
    pages = sc.extract_pages(SAMPLE_PDF)
    assert "30 September 2019" in pages[0]      # old-year date
    assert "opens on 5 January 2027" in pages[2]  # opening date, not the last date
    assert "Sports Grant is 15 March 2027" in pages[7]  # another scheme's deadline


def test_queries_json_shape():
    data = json.loads(QUERIES_JSON.read_text(encoding="utf-8"))
    assert len(data["queries"]) >= 8
    for q in data["queries"]:
        assert set(q["text"]) == {"en", "ta", "hi", "te", "ml"}
        assert 1 <= q["expected_page"] <= 8
        assert all(t.strip() for t in q["text"].values())
    rows = sc.load_queries(QUERIES_JSON)
    assert len(rows) == 5 * len(data["queries"])
