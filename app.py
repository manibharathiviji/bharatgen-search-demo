"""Ask an English PDF in your own language (Streamlit UI).

Multilingual semantic search with BharatGen Param2-Embedding-1.4B.
This is retrieval, not a chatbot: it shows the passages and page numbers
that best match your question, in whatever language you ask.

    streamlit run app.py

The Hugging Face token is read from the HF_TOKEN environment variable or
from .streamlit/secrets.toml (see secrets.toml.example). Never hard-code it.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import streamlit as st

import search_core as sc

APP_DIR = Path(__file__).resolve().parent
SAMPLE_PDF = APP_DIR / "demo" / "sample-scholarship-circular.pdf"
QUERIES_JSON = APP_DIR / "demo" / "queries.json"
LANG_NAMES = {"en": "English", "ta": "Tamil", "hi": "Hindi", "te": "Telugu", "ml": "Malayalam"}


def get_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    try:
        return st.secrets.get("HF_TOKEN")  # raises if there is no secrets file
    except Exception:  # noqa: BLE001
        return None  # huggingface_hub may still find a cached `huggingface-cli login`


@st.cache_resource(show_spinner="Loading Param2-Embedding-1.4B (the first run downloads about 3.2 GB)...")
def get_encoder(_token: str | None):
    return sc.load_param2_encoder(token=_token)


def example_questions() -> list[str]:
    try:
        rows = sc.load_queries(QUERIES_JSON)
    except (OSError, json.JSONDecodeError, KeyError):
        return []
    return [f"{LANG_NAMES.get(r['lang'], r['lang'])}: {r['text']}" for r in rows]


def show_results(results: list[sc.SearchResult]) -> None:
    for res in results:
        label = f"#{res.rank} | Page {res.page} | match score {res.score:.3f}"
        if res.rank == 1:
            st.success(f"**Best match: Page {res.page}** (score {res.score:.3f})")
            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.write(res.text)
        else:
            with st.container(border=True):
                st.caption(label)
                st.write(res.text)


def main() -> None:
    st.set_page_config(page_title="Ask any PDF in your language", layout="centered")
    st.title("Ask an English PDF in your own language")
    st.caption(
        "Search by meaning with BharatGen Param2-Embedding-1.4B (English + 22 scheduled "
        "Indian languages). It finds the passage and page; always read the source page."
    )

    source = st.radio("Document", ["Use the sample circular (fictional)", "Upload a PDF"],
                      horizontal=True)
    if source.startswith("Upload"):
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
        if not uploaded:
            st.info("Upload a text-based PDF (scanned PDFs need OCR first).")
            return
        pdf_bytes, pdf_name = uploaded.getvalue(), uploaded.name
    else:
        if not SAMPLE_PDF.exists():
            st.error("Sample PDF missing. Run: python demo/make_sample_pdf.py")
            return
        pdf_bytes, pdf_name = SAMPLE_PDF.read_bytes(), SAMPLE_PDF.name

    try:
        encoder = get_encoder(get_hf_token())
    except sc.GatedModelError:
        st.error(sc.GATED_HELP)
        st.stop()
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    key = f"index:{sc.file_hash(pdf_bytes)}"
    if key not in st.session_state:
        bar = st.progress(0.0, text=f"Indexing {pdf_name}...")
        try:
            result = sc.build_index(
                pdf_bytes, encoder,
                progress=lambda done, total: bar.progress(done / total, text=f"Encoded {done}/{total} passages"),
            )
        except sc.PDFError as exc:
            bar.empty()
            st.error(str(exc))
            return
        bar.empty()
        st.session_state[key] = result
    result: sc.IndexResult = st.session_state[key]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Passages", len(result.index.chunks))
    c2.metric("Index time", f"{result.seconds:.1f} s")
    c3.metric("Status", "Loaded from cache" if result.from_cache else "Freshly indexed")
    c4.metric("Device", f"{getattr(encoder, 'device', '?')} / {getattr(encoder, 'dtype', '?')}")

    examples = example_questions() if source.startswith("Use") else []
    picked = st.selectbox("Try a sample question", ["(type your own)"] + examples) if examples else None
    default = picked.split(": ", 1)[1] if picked and picked != "(type your own)" else ""
    question = st.text_input("Your question (any language)", value=default,
                             placeholder="What is the last date to apply?")

    if question.strip():
        t0 = time.perf_counter()
        results = sc.search_text(result.index, encoder, question.strip(), k=3)
        st.caption(f"Query encoded and searched in {time.perf_counter() - t0:.2f} s")
        show_results(results)


if __name__ == "__main__":
    main()
