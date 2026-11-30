# RAG Evaluation Project

Component-level and end-to-end evaluation of a Retrieval-Augmented Generation (RAG) pipeline using [DeepEval](https://github.com/confident-ai/deepeval) and NVIDIA NIM models as LLM judges.

The project builds a small RAG system over a corpus of course transcripts, then evaluates it at three levels:

1. **Retriever** — are the right chunks retrieved? (contextual recall / precision)
2. **Generator** — does it stay grounded in a golden context? (faithfulness / answer relevancy)
3. **RAG pipeline** — how does the whole retrieve → rerank → generate system do on live output? (RAG triad)

---

## How it works

```
data/*.vtt ──► load_transcripts() ──► chunk (1000/150) ──► NVIDIA embeddings
                                                              │
                                                              ▼
                                                        Chroma vector store
                                                              │
 query ──► similarity_search(k=fetch_k) ──► CrossEncoder rerank ──► top_k chunks
                                                              │
                                                              ▼
                                             generate(query, context) ──► answer
                                                              │
                                                              ▼
                                          DeepEval metrics (LLM-as-judge)
```

- **Two-stage retrieval:** dense vector search over-retrieves `fetch_k=10` candidates, then a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re-scores each `(query, chunk)` pair and keeps the best `top_k=5`.
- **Grounded generation:** a faithfulness-first prompt answers only from the retrieved context and abstains when the context is insufficient.
- **NVIDIA NIM judge:** all DeepEval metrics use a custom `DeepEvalBaseLLM` wrapper around NVIDIA's OpenAI-compatible API, with retries, configurable token budget, and JSON-repair on transient failures.

---

## Project structure

```
.
├── src/
│   ├── retriever.py        # VTT ingestion, chunking, embeddings, Chroma index
│   ├── reranker.py         # RerankingRetriever: dense search + cross-encoder
│   ├── generator.py        # grounded generator (prompt | LLM | parser)
│   └── rag_pipeline.py     # RagPipeline: retrieve -> generate composition
├── evals/
│   ├── nim_judge.py        # NVIDIA NIM judge (DeepEvalBaseLLM) with retries
│   ├── harness.py          # golden loading + per-metric summary
│   ├── eval_retriever.py   # contextual recall / precision
│   ├── eval_generator.py   # faithfulness / answer relevancy (golden context)
│   ├── eval_rag_pipeline.py# RAG triad on live pipeline output
│   └── evals_retriever_nim.py  # standalone retriever-eval variant
├── goldens/
│   ├── faithfulness_dataset.json       # query + ideal_context (generator eval)
│   ├── retriever_goldens.json          # query + ideal_answer (retriever eval)
│   ├── retriever_deepeval_goldens.json # draft goldens from the synthesizer
│   └── goldens_generate.py             # generate draft goldens from transcripts
├── data/                   # source corpus: 8 course transcripts (.vtt)
├── nvidia_nim_model.py     # alternate judge used by eval_retriever.py
├── pyproject.toml
├── uv.lock
└── .env.example
```

---

## Requirements

- Python **3.11**
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- An **NVIDIA API key** for the [NIM](https://build.nvidia.com/) endpoints

---

## Setup

```bash
git clone <your-repo-url>
cd Rag_Eval_Project

# install dependencies (creates .venv from uv.lock)
uv sync

# configure secrets
cp .env.example .env
# then edit .env and set NVIDIA_API_KEY
```

If you don't use `uv`:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

### Environment variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `NVIDIA_API_KEY` | ✅ | — | NIM API key (generator + judge) |
| `NVIDIA_BASE_URL` | | `https://integrate.api.nvidia.com/v1` | NIM OpenAI-compatible endpoint |
| `NVIDIA_MODEL` | | `nvidia/nemotron-3.5-lightning-30b-a3b` | **Judge** model for DeepEval metrics |
| `NVIDIA_GENERATOR_MODEL` | | `nvidia/nemotron-3-ultra-550b-a55b` | **Generator** model |
| `NVIDIA_MAX_TOKENS` | | `16384` | Judge output budget (reasoning models need headroom) |
| `CONFIDENT_API_KEY` | | — | Optional: DeepEval cloud logging (`deepeval login`) |
| `OPENAI_API_KEY` | | — | Not required by the current NVIDIA flow; kept for compatibility |

> Never commit `.env`. Only `.env.example` belongs in the repo.

---

## Build the index

The Chroma store is created on first use and persisted to `chroma_store/`.

```bash
python -m src.retriever      # ingest data/*.vtt, embed, build store, smoke-test
```

> **Rebuild after changing chunking or embeddings:** `load_store()` reuses an existing
> `chroma_store/` and will not re-chunk. Delete it to force a rebuild:
>
> ```powershell
> Remove-Item -Recurse -Force chroma_store      # Windows
> rm -rf chroma_store                            # macOS/Linux
> ```

---

## Running the evaluations

| Command | What it evaluates | Golden set | Metrics |
|---|---|---|---|
| `python -m evals.eval_retriever` | Retriever only (live retrieval) | `retriever_goldens.json` | Contextual Recall, Contextual Precision |
| `python -m evals.eval_generator` | Generator only, given golden context | `faithfulness_dataset.json` | Faithfulness, Answer Relevancy |
| `python -m evals.eval_rag_pipeline` | Full pipeline on live retrieval | `faithfulness_dataset.json` (queries only) | Contextual Relevancy, Faithfulness, Answer Relevancy |
| `python -m evals.evals_retriever_nim` | Standalone retriever-eval variant | `retriever_goldens.json` | Contextual Recall, Contextual Precision |

Quick manual smoke tests:

```bash
python -m src.generator      # generate() on a canned example
python -m src.rag_pipeline   # retrieve -> generate on one query
```

Regenerate draft goldens (review them before use):

```bash
python goldens/goldens_generate.py
```

---

## Metrics

| Metric | Question it answers | Needs `expected_output`? |
|---|---|---|
| **Contextual Recall** | Did the retrieved context contain the info in the ideal answer? | ✅ |
| **Contextual Precision** | Are relevant chunks ranked above irrelevant ones? | ✅ |
| **Contextual Relevancy** | How relevant is the retrieved context to the query? | |
| **Faithfulness** | Are the answer's claims supported by the retrieved context? | |
| **Answer Relevancy** | Does the answer address the question? | |

### Notes on Faithfulness

Faithfulness is `supported_claims / total_claims`:

- claims are extracted from the answer, then each is judged `yes` / `no` / `borderline` against the context;
- **`borderline` counts as passing by default** — `eval_generator.py` sets `penalize_ambiguous_claims=True` so ambiguous claims fail;
- an **abstention** ("I don't have enough information...") makes almost no claims, so it can score `1.0` even though it doesn't answer the question. `eval_generator.py` therefore detects and skips abstentions and reports them separately.

Faithfulness measures grounding, not correctness or completeness — pair it with Answer Relevancy (and ideally a correctness metric with an expected answer).

---

## Tuning the RAG pipeline

| Knob | Where |
|---|---|
| Chunk size / overlap | `src/retriever.py` → `load_store()` (`RecursiveCharacterTextSplitter`) |
| Chunking strategy | same spot — swap the splitter class |
| Embedding model | `src/retriever.py` → `load_store()` (`NVIDIAEmbeddings`) |
| Over-retrieval (`fetch_k`) / final context (`top_k`) | `src/reranker.py` + `src/rag_pipeline.py` (`RagPipeline(fetch_k, top_k)`) |
| Reranker model | `src/reranker.py` → `CROSS_ENCODER` |
| Generator model / output budget | `src/generator.py` → `NVIDIA_GENERATOR_MODEL`, `max_completion_tokens` |
| Generator prompt | `src/generator.py` |
| Judge model / token budget | `.env` → `NVIDIA_MODEL`, `NVIDIA_MAX_TOKENS`; retries in `evals/nim_judge.py` |
| Concurrency (rate-limit control) | `MAX_CONCURRENT` in each eval file |

Chunking / embedding changes require deleting `chroma_store/`; `fetch_k` / `top_k` changes do not.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `UnicodeEncodeError: 'charmap' codec can't encode character '\u2728'` | DeepEval's rich banner on a non-UTF-8 Windows console. Eval files reconfigure stdout/stderr to UTF-8; alternatively set `PYTHONUTF8=1`. |
| `NVIDIA NIM returned an empty response` | Reasoning model spent its token budget on hidden reasoning. `evals/nim_judge.py` retries and uses `NVIDIA_MAX_TOKENS` (default 16384). |
| `Invalid JSON: EOF while parsing` | Truncated judge JSON — retried automatically in `evals/nim_judge.py`. |
| `Error code: 429` | NIM rate limit. Retried with backoff; lower `MAX_CONCURRENT` for the free tier. |
| `MissingTestCaseParamsError: 'actual_output' cannot be empty` | Generator returned empty (too few `max_completion_tokens`). Raised to 4096 with retries in `src/generator.py`. |
| Chunk changes don't take effect | Delete `chroma_store/` and rebuild. |
| `nvidia/nemotron-3.5-embed-8b ... type is unknown` warning | Harmless — the embeddings endpoint still works. |

---

## Design notes & limitations

- **Free NIM tier is rate-limited and slow**, especially with reasoning models as judges. The evals use `max_concurrent=2` and retries; expect multi-minute runs.
- **LLM-as-judge is noisy**, particularly on `borderline` calls. Inspect per-claim verdicts and/or run an eval more than once to gauge variance.
- **No hard context-window cap:** the generator joins all retrieved chunks and sends them as-is. Add trimming in `src/generator.py` if you need a token/char limit.
- **The corpus** under `data/` is course material; review its licensing before publishing.

---

## License

No license has been specified yet. Add a `LICENSE` file before distributing.
