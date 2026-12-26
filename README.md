# Production AI Engineering Lab — RAG API

A modular, benchmarked Retrieval-Augmented Generation (RAG) system built in Python across 5 engineering stages. **Stage 1 (Baseline RAG + Observability + Automated Evals + Retrieval Upgrade v2.1)** is complete, traced with **Arize Phoenix (OpenTelemetry)**, and evaluated apples-to-apples with **DeepEval**.

## Roadmap

- [x] **Stage 1:** Modular RAG API (`v1` → `v2` → `v2.1`), OpenTelemetry tracing (Arize Phoenix), Golden Dataset + DeepEval benchmarks
- [ ] **Stage 2:** Local Inference Optimization & Quantization (swapping Gemini API for local vLLM / quantized models)
- [ ] **Stage 3:** AI Security & Red Teaming (prompt injection defenses, PII redaction, adversarial evals)
- [ ] **Stage 4:** High-Performance Rust/Go Backend Acceleration (e.g., swapping Python chunker/retrieval hot paths)
- [ ] **Stage 5:** MLOps & GPU FinOps Deployment

---

## Architecture

Every core stage sits behind a `@runtime_checkable` Python `Protocol` in [`src/interfaces.py`](src/interfaces.py) so vendors, chunkers, vector stores, and rerankers can be swapped via `.env` config without changing pipeline orchestration.

```mermaid
flowchart LR
    subgraph Ingestion ["Ingestion Pipeline (src/ingest.py)"]
        Raw["data/raw/ (.md, .pdf, .txt)"] --> Chunker["Chunker Protocol<br/>(MarkdownHeaderChunker / FixedSizeChunker)"]
        Chunker --> EmbedDoc["Embedder Protocol<br/>(GeminiEmbedder: gemini-embedding-001)"]
        EmbedDoc --> ChromaW["VectorStore Protocol<br/>(ChromaDB cosine)"]
        Chunker --> BM25W["LexicalStore Protocol<br/>(BM25S + JSON sidecar)"]
    end

    subgraph Query ["Query Pipeline (src/api.py -> src/rag.py)"]
        Req["POST /query"] --> EmbedQ["Embedder.embed_query"]
        EmbedQ --> Dense["ChromaDB Dense Search"]
        Req --> Sparse["BM25S Lexical Search<br/>(score > 0.0 filter)"]
        Dense --> RRF["Reciprocal Rank Fusion<br/>(rrf_k = 60)"]
        Sparse --> RRF
        RRF --> Rerank["Reranker Protocol<br/>(FlashRank ONNX MiniLM-L-12-v2)"]
        Rerank --> LLM["LLMClient Protocol<br/>(GeminiLLMClient: gemini-3.5-flash-lite)"]
        LLM --> Resp["JSON Response<br/>(answer, chunks, metadata, latency_ms)"]
    end

    subgraph Obs ["Observability (src/observability.py)"]
        OTel["OpenTelemetry + OpenInference<br/>(rag.query -> rag.retrieve -> bm25 / rrf / rerank)"] --> Phoenix["Arize Phoenix UI<br/>(http://localhost:6006)"]
    end

    Query -.->|"OTLP HTTP/protobuf"| OTel
```

### Active Stack (Stage 1 `v2.1`)
| Layer | Default Implementation | Swappable Config |
| :--- | :--- | :--- |
| **API** | FastAPI + Pydantic v2 (`GET /health`, `POST /ingest`, `POST /query`) | — |
| **Chunker** | `MarkdownHeaderChunker` (1200/150, breadcrumbs, code-block safe, sibling coalescing) | `CHUNKER_STRATEGY=markdown\|fixed`, `MARKDOWN_MERGE_SIBLINGS=true\|false` |
| **Embeddings** | `gemini-embedding-001` (3072 dims, batched by 50) | `EMBEDDING_MODEL` |
| **Vector Store** | Persistent local ChromaDB (`data/chroma_db/`, cosine space, collection-level reset) | `VectorStore` Protocol |
| **Lexical Store** | `bm25s` (`data/bm25_index/`, `mmap=False`, zero-score filtering) | `RETRIEVAL_MODE=hybrid\|dense` |
| **Fusion & Reranker** | RRF (`k=60`) + local CPU FlashRank ONNX (`ms-marco-MiniLM-L-12-v2`) | `ENABLE_RERANKER=true\|false`, `RERANKER_MODEL` |
| **Generator** | `gemini-3.5-flash-lite` (grounded system prompt citing source filenames) | `GEMINI_MODEL` |
| **Tracing** | Arize Phoenix + `GoogleGenAIInstrumentor` + custom `rag.*` spans | `ENABLE_TRACING=true\|false` |
| **Evaluation** | DeepEval (`Faithfulness`, `AnswerRelevancy`, `ContextualRecall`) + deterministic `SourceHit` | `EVAL_JUDGE_MODEL`, `--judge-model`, `--compare` |

---

## Real Arize Phoenix Observability Insights

Live `POST /query` traces captured in Arize Phoenix (`http://localhost:6006`) nest FastAPI, custom RAG spans (`rag.query`, `rag.retrieve`, `rag.bm25_search`, `rag.rrf_fusion`, `rag.rerank`), and auto-instrumented `google-genai` spans (`EmbedContent`, `GenerateContent`) into a single waterfall:

| Traced Query (Session 2, v1) | Total `rag.latency_ms` | `rag.retrieval_latency_ms` | LLM Latency (remainder) | `GenerateContent` Tokens (prompt / completion / total) |
| :--- | :---: | :---: | :---: | :---: |
| FastAPI `Depends()` | `1488.93 ms` | `623.38 ms` | `865.55 ms` | `475 / 200 / 675` |
| OWASP indirect prompt injection | `1074.17 ms` | `347.01 ms` | `727.16 ms` | `430 / 162 / 592` |

In v2+, `rag.retrieve` also records `rag.bm25_search`, `rag.rrf_fusion`, `rag.rerank`, raw `rag.distances`, and full chunk contents with native Python `float` scores under OpenInference `retrieval.documents.{i}.document.*` attributes.

---

## Real Benchmark Progression (`v1` → `v2` → `v2.1`)

All scores below come from **real live runs** saved in [`benchmarks/`](benchmarks/) on the 10-case curated Golden Dataset ([`data/eval/golden_dataset.json`](data/eval/golden_dataset.json): `4 factual`, `4 multi_detail`, `2 unanswerable`), derived from 4 real open-source docs in `data/raw/` (3 FastAPI tutorial docs + OWASP LLM01:2025). Every run used the exact same generator (`gemini-3.5-flash-lite`) and judge (`gemini-3.5-flash-lite`).

| Metric / Setting | `v1_baseline` | `v2_hybrid_rerank` | `v2_1_merged_markdown` | Δ (`v1 → v2.1`) |
| :--- | :---: | :---: | :---: | :---: |
| **Chunker / `chunk_size` / `overlap`** | `fixed` (500/50) | `markdown` (1200/150, `merge=False`) | `markdown` (1200/150, `merge=True`) | — |
| **Indexed Chunks** | `102` | `89` | `67` | `-35` |
| **Retrieval / Reranker / `top_k`** | `dense` / `off` / `3` | `hybrid` / `FlashRank` / `5` | `hybrid` / `FlashRank` / `5` | — |
| **SourceHit (answerable, n=8)** | `1.0000` | `1.0000` | `1.0000` | `+0.0000` |
| **ContextualRecall (overall, n=8)** | `0.8125` | `0.9062` | `0.9062` | **`+0.0937`** |
| **ContextualRecall (`factual`, n=4)** | `0.8750` | `1.0000` | `1.0000` | **`+0.1250`** |
| **ContextualRecall (`multi_detail`, n=4)** | `0.7500` | `0.8125` | `0.8125` | **`+0.0625`** |
| **Faithfulness (overall, n=10)** | `1.0000` | `1.0000` | `0.9667` | `-0.0333` |
| **Faithfulness (`unanswerable`, n=2)** | `1.0000` | `1.0000` | `1.0000` | `+0.0000` |
| **AnswerRelevancy (raw, n=10)** | `0.7221` | `0.7179` | `0.7284` | `+0.0063` |
| **AnswerableRelevancy (n=8)** | `0.9027` | `0.8973` | **`0.9105`** | **`+0.0078`** |
| **AnswerRelevancy (`factual`, n=4)** | `1.0000` | `0.9375` | `1.0000` | `+0.0000` |
| **AnswerRelevancy (`multi_detail`, n=4)** | `0.8054` | `0.8571` | `0.8210` | `+0.0156` |
| **AvgLatency (overall, n=10)** | `2484.1ms` | `2208.1ms` | `4104.1ms` | `+1619.9ms` |

### Key Case-Level Takeaways
- **`q01` (FastAPI `Starlette` + interactive docs):** `ContextualRecall` rose **`0.50 → 1.00`** in `v2` and stayed `1.00` in `v2.1`.
- **`q05` (All 7 OWASP LLM01 mitigations):** In `v2`, splitting every `####` heading into a separate chunk caused `top_k=5` to drop 2 strategies (*"only five of the seven..."*). In `v2.1`, sibling-section coalescing packed all 7 strategies into 3 chunks (`md_chunk_5`–`7`), so the LLM returned **all seven** (`faith=1.00`, `rel=1.00`, `ctx_rec=1.00`).
- **`q07` (Full FastAPI OAuth2/JWT setup):** `ContextualRecall` jumped **`0.50 → 1.00`** from `v1` to `v2`/`v2.1`.
- **`q08` (Multi-section FastAPI Dependencies, `ctx_rec=0.25` in `v2`/`v2.1`):** All four sub-topics live under separate top-level `##` headings, which sibling coalescing intentionally does not merge. FlashRank ranked broad overview chunks above the specific `Annotated`/`Depends()`/`async` sections—pointing to **query decomposition / multi-query retrieval** as a natural future upgrade.
- **`q09` & `q10` (Out-of-scope traps):** All three versions refused cleanly without hallucinating (`Faithfulness = 1.0000`).

---

## Honest Engineering Notes & Gotchas

1. **LLM-as-a-Judge abstention penalty:** DeepEval's `AnswerRelevancyMetric` scores valid refusals (*"I cannot answer this question from the provided documents"*) as **`0.00`**—even calling Qdrant's `ef_search` "common knowledge" on `q10`. We therefore report both raw `AnswerRelevancy` (n=10) and `AnswerableRelevancy` (n=8) and skip `ContextualRecallMetric` on `unanswerable` cases (`null`).
2. **Same-model judge leniency:** In `v1` and `v2`, `gemini-3.5-flash-lite` leniently scored `q05` as `ContextualRecall=1.00` even though the generated answer explicitly admitted the list was cut off. Using a stronger judge (`EVAL_JUDGE_MODEL=gemini-3.6-flash` is the default in [`src/config.py`](src/config.py)) helps mitigate this when server-side latency permits.
3. **Why `gemini-3.5-flash-lite` judged these runs:** During our Session 3 benchmark window, `gemini-3.6-flash` averaged `21–30s` per single call (`504 DEADLINE_EXCEEDED` at 15s) and tripped DeepEval's `88.5s` timeout. Running with `--judge-model gemini-3.5-flash-lite` (`0.7–3.1s`) gave fast, apples-to-apples comparisons across `v1`, `v2`, and `v2.1`.
4. **Latency variance in `v2.1`:** `v2.1` averaged `4104.1ms` vs `2208.1ms` in `v2`, driven by larger merged context windows plus transient Gemini `503 Service Unavailable` spikes during that run (e.g., `q03` spiked to `8228.0ms`).
5. **Library & quota fixes discovered live:**
   - **FlashRank + `tokenizers`:** `flashrank-0.2.10` calls `Tokenizer.enable_truncation()`, removed in `tokenizers-1.0.1`; [`requirements.txt`](requirements.txt) pins `tokenizers<1.0` (`0.23.3`).
   - **`bm25s` on Windows:** Loaded with `mmap=False` to avoid file locks during re-ingestion.
   - **Gemini Free Tier quotas:** `gemini-embedding-001` counts **each text in a batch** toward the 100/min limit. [`src/evals.py`](src/evals.py) uses `async_mode=False`, inter-metric sleep, and exponential retry backoff for `429`/`503`/`504`.
   - **Phoenix pytest plugin:** [`pytest.ini`](pytest.ini) sets `addopts = -p no:phoenix` so `pytest` runs cleanly without writing to `~/.phoenix`.

---

## Quickstart (Windows / PowerShell)

### 1. Setup & Configure `.env`
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Ensure `.env` contains your key (never committed; ignored by `.gitignore`):
```env
GEMINI_API_KEY=your_gemini_api_key_here
ENABLE_TRACING=true
PHOENIX_PROJECT_NAME=ai-prod-rag
PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces
EVAL_JUDGE_MODEL=gemini-3.6-flash
```

### 2. Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Ingest Documents (`data/raw/` → ChromaDB + BM25S)
```powershell
.\.venv\Scripts\python.exe -m src.ingest
```

### 4. Start Arize Phoenix Tracing UI (optional, Terminal 1)
```powershell
.\.venv\Scripts\python.exe -m phoenix.server.main serve
# Open http://localhost:6006
```

### 5. Start the FastAPI RAG Server (Terminal 2)
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --reload
# Query endpoint: POST http://127.0.0.1:8000/query
# Swagger UI:     http://127.0.0.1:8000/docs
```

### 6. Run & Compare DeepEval Benchmarks
```powershell
# Run with default judge (gemini-3.6-flash) or override with --judge-model
.\.venv\Scripts\python.exe -m src.evals --label my_run --output benchmarks/my_run.json --judge-model gemini-3.5-flash-lite

# Compare any two saved benchmark runs
.\.venv\Scripts\python.exe -m src.evals --compare benchmarks/v1_baseline_eval.json benchmarks/v2_1_merged_markdown_eval.json
.\.venv\Scripts\python.exe -m src.evals --compare benchmarks/v2_hybrid_rerank_eval.json benchmarks/v2_1_merged_markdown_eval.json
```
