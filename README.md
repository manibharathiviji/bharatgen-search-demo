# Ask an English PDF in your own language

Upload an English PDF, such as a scholarship circular, job notification or office policy, and ask
questions in Tamil, Hindi, Telugu, Malayalam, English or any of the 22 scheduled Indian languages. The
app returns the English passages that best match your question, with their **page numbers** and match
scores.

It uses [BharatGen Param2-Embedding-1.4B](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B),
an open embedding model (1.42B parameters, Apache 2.0) for English plus the 22 scheduled Indian
languages. This is **search, not a chatbot**: it does not write answers. It shows the source passage so
you can check it yourself.

**The video:** https://youtu.be/dot6PQy0vMQ

## Results from my recorded run

30 Dec 2026, free Google Colab (Tesla T4), one run, model commit `96ba7c9b`. Full printed output: [RESULTS.md](RESULTS.md).

| What | Result |
|---|---|
| 8 questions x 5 languages (English, Tamil, Hindi, Telugu, Malayalam) on the 8-page sample circular | **40 of 40**: the right page came first |
| Time to search all 40 questions | **0.65 s** |
| Time to index the PDF (once) | 2.8 s |
| "Is there an application fee?" with 900-character passages | **Wrong**: pages 2, 3, 4. The answer is one line on page 6 |
| The same question with 300, 200 and 150-character passages | Still wrong |
| The same question with about one line per passage (80 characters) | **Right**: page 6 first, and still 40 of 40 |

Lesson: test with questions whose answer is one line hidden in a long page. That is where retrieval breaks.

## Run it in Colab

| Notebook | What it does | Open |
|---|---|---|
| `param2_test_40_questions.ipynb` | The test from the video: 40 questions, the fee question, the passage sizes. Everything is inside the notebook | [Open in Colab](https://colab.research.google.com/github/manibharathiviji/bharatgen-search-demo/blob/main/param2_test_40_questions.ipynb) |
| `bharatgen_colab_onefile.ipynb` | The demo in one file: index the sample PDF, ask your own question, optional app | [Open in Colab](https://colab.research.google.com/github/manibharathiviji/bharatgen-search-demo/blob/main/bharatgen_colab_onefile.ipynb) |
| `colab_demo.ipynb` | The same demo, cloning this repository | [Open in Colab](https://colab.research.google.com/github/manibharathiviji/bharatgen-search-demo/blob/main/colab_demo.ipynb) |

You need a free Hugging Face account, because the model is gated (Step 1 below).

## How it works

1. `pypdf` extracts the text of each page. Pages are split into overlapping chunks (900 characters, 150
   overlap), and each chunk keeps its page number.
2. Chunks are embedded in batches (default 16). Documents get **no** instruction.
3. Embeddings and chunks are saved to `.cache/embeddings/<sha256 of the PDF>/` (`embeddings.npy` +
   `chunks.json`). The next time, the PDF loads from disk and only questions are encoded.
4. Your question is embedded with the instruction `Retrieve text based on user query.`
5. Embeddings are L2-normalised, so a dot product gives the cosine similarity. The top 3 passages are
   shown, and the best one is highlighted.

| File | Purpose |
|---|---|
| `search_core.py` | PDF loading, chunking, batched encoding, disk cache, top-k search, evaluation. No UI code. |
| `app.py` | Streamlit app |
| `colab_demo.ipynb`, `bharatgen_colab_onefile.ipynb` | Run everything on a free Colab T4 GPU and score all test questions |
| `param2_test_40_questions.ipynb` | The recorded test from the video |
| `RESULTS.md` | What that test printed |
| `demo/sample-scholarship-circular.pdf` | 8-page **fictional** circular (`demo/make_sample_pdf.py` regenerates it) |
| `demo/queries.json` | 8 questions x 5 languages, each with the page that holds its answer |
| `tests/` | pytest suite that uses a fake encoder, so it runs without the model |

## Why retrieval first?

If an app sends a whole document to an LLM for every question, you pay for those tokens every time, the
document leaves your infrastructure, and the answer often has no source page. Retrieval indexes each
document **once**. After that, each question costs one small query embedding and a similarity search.
If you want a generated answer, pass only the top 2 or 3 passages to an LLM, not the full document.

## Step 1: get access to the model (it is gated)

1. Create a free account at huggingface.co and log in.
2. Open https://huggingface.co/bharatgenai/Param2-Embedding-1.4B and **accept the access conditions**.
3. Create a token at https://huggingface.co/settings/tokens. **Read** access is enough.
4. Give the token to the app in one of these ways. Never put it in the code.
   - Environment variable: `HF_TOKEN=hf_...`
   - Streamlit secrets: copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (git-ignored).
   - Or run `huggingface-cli login` once.

If the token is missing or the conditions are not accepted, the app shows a 401/403 help message
instead of a stack trace.

**The model code is pinned.** The model loads with `trust_remote_code=True`, which means Python code from the
model repo runs on your machine. `MODEL_REVISION` in `search_core.py` is set to the commit this demo was tested on
(`96ba7c9b464f438c46392ec3b8e7c2610d0a18f9`). To use a newer version, read its changes on the repo's *Files and versions > History* page first,
then set the new hash there or in the `PARAM2_REVISION` environment variable.

## Step 2a: run on Google Colab (recommended)

1. Open a notebook from the table above in Colab and choose *Runtime > Change runtime type > T4 GPU*.
2. Run the cells in order. They install the packages, read your token from Colab's Secrets panel (`HF_TOKEN`) or ask for it (hidden input), load the model in
   fp32 (a T4 has no native bf16), index the sample PDF and run every question in `queries.json`.
3. The notebook prints a table with language, expected page, top-1 page and score, plus the hit rate.
4. Optional: the last cells start the Streamlit app and open it through Colab's own proxy (private) or a
   Cloudflare quick tunnel (a public URL while it runs; do not share it, and stop the runtime afterwards).

## Step 2b: run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
streamlit run app.py
```

Device and precision are chosen automatically: bf16 on GPUs that support it natively (Ampere or newer),
otherwise fp32.

**CPU warning.** These are rough estimates and have not been measured. The first run downloads about
3.2 GB. In fp32 the model needs about 6 GB of RAM, so 16 GB is the practical minimum. On a laptop CPU,
expect a few seconds per passage: the sample PDF takes about 1 to 3 minutes to index, and each question
takes a few seconds. A 100-page PDF can take 15 to 30 minutes or more. Use Colab or a GPU.

## Tests (no model needed)

```bash
pip install -r requirements-dev.txt
python demo/make_sample_pdf.py   # regenerates the sample PDF
pytest
```

The tests use a hashed bag-of-words **fake encoder**. They check chunking and page numbers, batching,
the cache round-trip, top-k ordering, errors for scanned, encrypted and broken PDFs, and the sample PDF
(8 pages, answers on the expected pages, no mojibake). They do **not** test the real model's retrieval
quality. Use the Colab notebook for that.

## Test questions: who checked them

The Tamil, Hindi, Telugu and Malayalam questions in `demo/queries.json` were machine-drafted. I read Tamil. The
Hindi, Telugu and Malayalam questions have **not** been checked by a native speaker: corrections are welcome. The
sample PDF also contains deliberate decoys: an application *opening* date, a correction-window date, an old 2019
closing date and another scheme's last date. This keeps the demo honest.

## Passage size matters

The app splits pages into passages of 900 characters (`CHUNK_CHARS` in `search_core.py`). That found the right
page for all 40 test questions, but it missed a one-line answer inside a long page. About one line per passage
(80 characters, overlap 10) found it and kept the 40. Smaller passages mean more passages to store and search, so
measure on your own documents before you change it.

## Limitations

- **No OCR.** Scanned PDFs have no text layer, and the app says so. Run OCR first (for example with
  `ocrmypdf`).
- **Physical page numbers.** Page numbers count PDF pages from 1. They can differ from the numbers printed
  in the document, such as roman-numeral front matter.
- **Demo scale.** All embeddings are held in memory and searched with one matrix product. That is fine for
  a few PDFs. For thousands of documents, use a vector database (for example FAISS, pgvector, Qdrant or
  Milvus) and add access control.
- Retrieval quality varies by language, phrasing and document. Measure it on your own data. For legal,
  medical or official decisions, always read the original document.
- Text extraction from complex layouts (tables, multiple columns) can be messy, and that hurts retrieval.

## License

The code in this repo is under the MIT License (see `LICENSE`). The model is **not** included. It is
published by BharatGen under the Apache License 2.0 and is gated by its own conditions on Hugging Face.
The sample circular is fictional: its organisation, contacts and dates are made up.

## Credits

Model: BharatGen, Param2-Embedding-1.4B (Apache 2.0). Demo by Manibharathi (@manibharathi_v_), Data
Mentor.
