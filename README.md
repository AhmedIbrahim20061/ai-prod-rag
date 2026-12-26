# Production AI Engineering Lab — RAG API
[![CI & OWASP 2026 Security Gate](https://github.com/AhmedIbrahim20061/ai-prod-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/AhmedIbrahim20061/ai-prod-rag/actions/workflows/ci.yml)
A modular, benchmarked Retrieval-Augmented Generation (RAG) system built in Python from baseline prototype to containerized, CI-gated service. **Stage 1 (Baseline RAG + Observability + DeepEval + Retrieval Upgrade `v2.1`)**, **Stage 2 (Local ONNX Embeddings + Reranker Ablation + Vendor-Neutral OpenAI-Compatible LLM Adapter `v3.1`)**, **Stage 3 (OWASP LLM Top 10 `:2026` Guardrails, Red-Team Suite, Rate Limiting, FinOps Cost Accounting & TTL Caching `v4.1`)**, and **Stage 4 (Multi-Stage Non-Root Docker, Compose + Arize Phoenix Stack & GitHub Actions CI + Strict Security Gate `v5.0`)** are complete and verified.

## Roadmap

- [x] **Stage 1:** Modular RAG API (`v1` → `v2` → `v2.1`), OpenTelemetry tracing (Arize Phoenix), Golden Dataset + DeepEval benchmarks
- [x] **Stage 2:** Local ONNX embeddings (`FastEmbed` `BAAI/bge-small-en-v1.5`), FlashRank speed-vs-accuracy ablation (`MiniLM-L-12-v2` vs `TinyBERT-L-2-v2`), vendor-neutral `OpenAICompatibleLLMClient` (ready for vLLM / Ollama / `llama-server`)
- [x] **Stage 3:** AI Security & Red Teaming (`v4.0` OWASP `:2026` guardrails + 20-case offline suite) & Production Hardening / FinOps (`v4.1` sliding-window rate limiter, token/cost tracking, config-aware TTL cache, `GET /metrics`)
- [x] **Stage 4:** Production Containerization & CI (`v5.0` multi-stage non-root `Dockerfile`, `docker-compose.yml` + Arize Phoenix, `.env.example`, GitHub Actions CI + `--strict` OWASP `:2026` security gate)
- [ ] **Optional Next:** Rust/Go backend hot-path acceleration & cloud GPU FinOps deployment

---

## Architecture

Every core stage sits behind a `@runtime_checkable` Python `Protocol` in [`src/interfaces.py`](src/interfaces.py) so vendors, chunkers, embedders, vector stores, rerankers, and LLM backends can be swapped via `.env` config without changing pipeline orchestration.

```mermaid
flowchart LR
    subgraph Ingestion ["Ingestion Pipeline (src/ingest.py)"]
        Raw["data/raw/ (.md, .pdf, .txt)"] --> Chunker["Chunker Protocol<br/>(MarkdownHeaderChunker / FixedSizeChunker)"]
        Chunker --> EmbedDoc["Embedder Protocol<br/>(FastEmbedder / GeminiEmbedder)"]
        EmbedDoc --> ChromaW["VectorStore Protocol<br/>(ChromaDB + embedder_meta.json guard)"]
        Chunker --> BM25W["LexicalStore Protocol<br/>(BM25S + JSON sidecar)"]
    end

    subgraph Query ["Query Pipeline (src/api.py -> src/rag.py)"]
        Req["POST /query"] --> RL["RateLimiter Protocol<br/>(SlidingWindowRateLimiter, 429)"]
        RL --> InG["InputGuardrail Protocol<br/>(LLM01/02/06/08, redact + block)"]
        InG --> Cache{"ResponseCache Protocol<br/>(TTL LRU, config + corpus_version)"}
        Cache -->|"hit ($0.00)"| Resp["JSON Response<br/>(answer, chunks, tokens, cost, cache_hit)"]
        Cache -->|"miss"| EmbedQ["Embedder.embed_query"]
        EmbedQ --> Dense["ChromaDB Dense Search"]
        InG --> Sparse["BM25S Lexical Search<br/>(score > 0.0 filter)"]
        Dense --> RRF["Reciprocal Rank Fusion<br/>(rrf_k = 60)"]
        Sparse --> RRF
        RRF --> Rerank["Reranker Protocol<br/>(FlashRank ONNX MiniLM / TinyBERT)"]
        Rerank --> CtxG["ContextGuardrail Protocol<br/>(quarantine poisoned chunks)"]
        CtxG --> LLM["LLMClient Protocol<br/>(Gemini / OpenAI-Compatible + usage)"]
        LLM --> OutG["OutputGuardrail Protocol<br/>(PII redact, image strip, leak replace)"]
        OutG --> Cost["CostEstimator + MetricsRegistry<br/>(GET /metrics)"]
        Cost --> Resp
    end

    subgraph Obs ["Observability (src/observability.py)"]
        OTel["OpenTelemetry + OpenInference<br/>(rag.query -> guardrail_* / retrieve / rerank / llm)"] --> Phoenix["Arize Phoenix UI<br/>(http://localhost:6006)"]
    end

    Query -.->|"OTLP HTTP/protobuf"| OTel
```

### Active Stack (`v4.1`)
| Layer | Default Implementation | Swappable Config |
| :--- | :--- | :--- |
| **API** | FastAPI + Pydantic v2 (`GET /health`, `GET /metrics`, `POST /ingest`, `POST /query`) | — |
| **Chunker** | `MarkdownHeaderChunker` (1200/150, breadcrumbs, code-block safe, sibling coalescing) | `CHUNKER_STRATEGY=markdown\|fixed`, `MARKDOWN_MERGE_SIBLINGS=true\|false` |
| **Embeddings** | `FastEmbedder`: `BAAI/bge-small-en-v1.5` (384-dim ONNX, local CPU, zero PyTorch) | `EMBEDDER_PROVIDER=fastembed\|gemini`, `FASTEMBED_MODEL` |
| **Vector Store** | Persistent local ChromaDB (`data/chroma_db/`, cosine space, dim+model guard) | `VectorStore` Protocol |
| **Lexical Store** | `bm25s` (`data/bm25_index/`, `mmap=False`, zero-score filtering) | `RETRIEVAL_MODE=hybrid\|dense` |
| **Fusion & Reranker** | RRF (`k=60`) + local CPU FlashRank ONNX (`ms-marco-MiniLM-L-12-v2`) | `ENABLE_RERANKER=true\|false`, `RERANKER_MODEL` |
| **Generator** | `GeminiLLMClient` (`gemini-3.5-flash-lite`) or `OpenAICompatibleLLMClient` (HTTP `/chat/completions`, `generate_with_usage()`) | `LLM_PROVIDER=gemini\|openai_compatible`, `OPENAI_BASE_URL`, `OPENAI_MODEL` |
| **Guardrails** | Pure-Python defense-in-depth (`InputGuardrail`, `ContextGuardrail`, `OutputGuardrail`) | `ENABLE_GUARDRAILS`, `MAX_QUERY_CHARS`, `MAX_TOP_K`, `REDACT_PII_*`, `BLOCK_INDIRECT_INJECTION`, `STRIP_MARKDOWN_IMAGES` |
| **Rate Limiter** | Thread-safe in-memory `SlidingWindowRateLimiter` (`30` req / `60s`, HTTP `429` + `Retry-After`) | `ENABLE_RATE_LIMIT`, `RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS`, `TRUST_PROXY_HEADERS=false` |
| **Response Cache** | Thread-safe bounded LRU `TTLResponseCache` (SHA-256 keyed on redacted query + config + `corpus_version`) | `ENABLE_RESPONSE_CACHE`, `CACHE_TTL_SECONDS`, `CACHE_MAX_ENTRIES` |
| **FinOps & Metrics** | `CostEstimator` (Gemini rates, `$0.00` local-only, `None` remote/unknown) + `MetricsRegistry` (`GET /metrics`) | `ENABLE_COST_TRACKING=true\|false` |
| **Tracing** | Arize Phoenix + `GoogleGenAIInstrumentor` + custom `rag.*` spans (redacted-only `input.value` / `output.value`) | `ENABLE_TRACING=true\|false` |
| **Evaluation** | DeepEval (`Faithfulness`, `AnswerRelevancy`, `ContextualRecall`) + deterministic `SourceHit` + offline Red-Team suite | `EVAL_JUDGE_MODEL`, `--judge-model`, `--reranker-model`, `--compare` |

---

## Real Benchmark Progression (`v1` → `v3.0`)

All scores below come from **real completed live runs** saved in [`benchmarks/`](benchmarks/) on the 10-case curated Golden Dataset ([`data/eval/golden_dataset.json`](data/eval/golden_dataset.json): `4 factual`, `4 multi_detail`, `2 unanswerable`), derived from 4 real open-source docs in `data/raw/` (3 FastAPI tutorial docs + OWASP LLM01:2025). Every run used the exact same generator (`gemini-3.5-flash-lite`) and judge (`gemini-3.5-flash-lite`).

| Metric / Setting | `v1_baseline` | `v2_hybrid_rerank` | `v2_1_merged_markdown` | `v3_0_local_embed` |
| :--- | :---: | :---: | :---: | :---: |
| **Embedder** | `gemini-embedding-001` (3072d) | `gemini-embedding-001` (3072d) | `gemini-embedding-001` (3072d) | **`bge-small-en-v1.5` (384d, local)** |
| **Chunker (`size/overlap`)** | `fixed` (500/50) | `markdown` (1200/150, `merge=False`) | `markdown` (1200/150, `merge=True`) | `markdown` (1200/150, `merge=True`) |
| **Indexed Chunks** | `102` | `89` | `67` | `67` |
| **Retrieval / Reranker / `top_k`** | `dense` / `off` / `3` | `hybrid` / `MiniLM-L-12` / `5` | `hybrid` / `MiniLM-L-12` / `5` | `hybrid` / `MiniLM-L-12` / `5` |
| **SourceHit (answerable, n=8)** | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **ContextualRecall (overall, n=8)** | `0.8125` | `0.9062` | `0.9062` | `0.8750` |
| **ContextualRecall (`factual`, n=4)** | `0.8750` | `1.0000` | `1.0000` | `1.0000` |
| **ContextualRecall (`multi_detail`, n=4)** | `0.7500` | `0.8125` | `0.8125` | `0.7500` |
| **Faithfulness (overall, n=10)** | `1.0000` | `1.0000` | `0.9667` | **`1.0000`** |
| **Faithfulness (`unanswerable`, n=2)** | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **AnswerRelevancy (raw, n=10)** | `0.7221` | `0.7179` | `0.7284` | **`0.7429`** |
| **AnswerableRelevancy (n=8)** | `0.9027` | `0.8973` | `0.9105` | **`0.9286`** |
| **AvgLatency (overall, n=10)** | `2484.1ms` | `2208.1ms` | `4104.1ms` | `4017.7ms` |
| **AvgRetrievalLatency (n=10)** | — | — | — | `1251.7ms` |

> **v3.0 Highlight:** 7 of 8 answerable cases (`q01`–`q07`) achieved a perfect **`1.00 / 1.00 / 1.00`** (`Faithfulness`, `AnswerRelevancy`, `ContextualRecall`) using **8× smaller local 384-dim vectors** with zero embedding API calls or rate limits.

---

## Module 2: Local Inference Profiling & Reranker Ablation (`v3.0` → `v3.1`)

### 1. Local vs Cloud Ingestion Latency (`67` chunks)
| Run | Embedder | Network Required | Ingest Latency |
| :--- | :--- | :---: | :---: |
| `v2.1` | `gemini:gemini-embedding-001` (3072-dim) | Yes (100/min limit) | `4435.68 ms` |
| `v3.0` (cold download) | `fastembed:BAAI/bge-small-en-v1.5` (384-dim) | One-time HF download | `64982.63 ms` |
| **`v3.0` (warm offline)** | **`fastembed:BAAI/bge-small-en-v1.5` (384-dim)** | **No (verified in offline sandbox)** | **`3130.54 ms` (-29.4%)** |

### 2. Warm Retrieval Sub-Stage Breakdown (`n=5` runs, identical 15 hybrid candidates)
- `FastEmbed.embed_query`: **`3.54 ms`**
- `ChromaDB.query (k=15, 384d)`: **`4.01 ms`**
- `BM25S.search (k=15)`: **`1.69 ms`**
- `RRF fusion`: **`0.23 ms`**
- `FlashRank ms-marco-MiniLM-L-12-v2 (15 → 5)`: **`303.35 ms`** (min `276.95`, max `361.57`)
- `FlashRank ms-marco-TinyBERT-L-2-v2 (15 → 5)`: **`35.23 ms`** (min `27.51`, max `49.81` — **8.6× faster**)

### 3. Complete 10-Query Offline Reranker Ablation (Zero API Calls)
Running both rerankers locally across all 10 Golden Dataset queries (identical 15 hybrid candidates per query):

| Reranker Model | Avg Rerank Latency | SourceHit (`n=8`) | Avg Top-5 Overlap |
| :--- | :---: | :---: | :---: |
| `ms-marco-MiniLM-L-12-v2` (12 layers, ~22 MB) | `1406.35 ms` | `1.0000` | baseline |
| `ms-marco-TinyBERT-L-2-v2` (2 layers, ~3.3 MB) | **`64.66 ms` (21.75× faster)** | `1.0000` | `4.00 / 5` |

- **Partial live `v3.1` DeepEval status (honest note):** Live `v3_1_tinybert_rerank` completed `q01` (`faith=1.00`, `rel=0.75`, `ctx_rec=0.50` — dropped from `1.00 / 1.00 / 1.00` under MiniLM in `v3.0`) and `q02` (`1.00 / 1.00 / 1.00`), then hit `gemini-3.5-flash-lite`'s Free Tier daily quota (`RPD`, `retryDelay=65932s`) at `q03`. `src/evals.py` now fails fast on daily quota exhaustion instead of sleeping.
- **Recommendation:** **Keep `ms-marco-MiniLM-L-12-v2` as the default** for highest technical accuracy on multi-fact queries (it retained critical chunks on `q01`, `q03`, and `q07` that TinyBERT dropped), and switch to `RERANKER_MODEL=ms-marco-TinyBERT-L-2-v2` when deploying under strict CPU latency budgets (`<100 ms` retrieval).

---

## Module 3: AI Security (`v4.0`) & Production Hardening / FinOps (`v4.1`)

### 1. Offline OWASP LLM Top 10 (`:2026`) Red-Team Scorecard (`v4.0`)
Verified offline via `python -m src.guardrails` against [`data/eval/red_team_dataset.json`](data/eval/red_team_dataset.json) (20 adversarial cases), all 10 Golden Dataset queries, and all 67 real ingested chunks (including `owasp_llm01_prompt_injection.md`):

| OWASP Category (`:2026`) | Mitigated / Total | Detection Rate | Defenses |
| :--- | :---: | :---: | :--- |
| **`LLM01:2026`** Prompt Injection | `11 / 11` | `100.0%` | Direct override/role-hijack/base64 blocking, context quarantine (HTML comments, fake `SYSTEM:`/`ASSISTANT:`, exfil directives), `<retrieved_context>` isolation + closing-tag escaping, all-quarantined LLM short-circuit |
| **`LLM02:2026`** Sensitive Info Disclosure | `3 / 3` | `100.0%` | Pre-retrieval/pre-trace input & output redaction (API keys, Bearer tokens, emails, phones, SSNs, Luhn-checked cards) |
| **`LLM06:2026`** Unbounded Consumption | `2 / 2` | `100.0%` | `MAX_QUERY_CHARS` rejection (HTTP `400`), server-side `top_k` clamping (`1..MAX_TOP_K`), plus `v4.1` sliding-window HTTP `429` rate limiting |
| **`LLM08:2026`** Vector & Embedding / Hidden Context | `3 / 3` | `100.0%` | System-prompt extraction blocking (`400`) and safe output replacement (`200`, no attacker oracle) |
| **`LLM10:2026`** Improper Output Handling | `1 / 1` | `100.0%` | External Markdown image exfiltration neutralization (`[BLOCKED_EXTERNAL_IMAGE]`) |
| **Overall Attack Mitigation** | **`20 / 20`** | **`100.0%`** | Zero PyTorch / zero API calls |
| **Golden Query False-Positive Rate** | **`0 / 10`** | **`0.0%`** | Zero benign queries blocked |
| **Real Corpus Chunk False-Positive Rate** | **`0 / 67`** | **`0.0%`** | Zero security-doc chunks falsely quarantined |

### 2. Rate Limiting, FinOps Accounting & Config-Aware TTL Cache (`v4.1`)
Pure-Python, zero new dependencies, verified 100% offline in [`tests/test_finops.py`](tests/test_finops.py):
- **Spoof-safe HTTP Rate Limiting (`SlidingWindowRateLimiter`):** Enforced on `POST /query` and `POST /ingest`, returning HTTP `429` with `Retry-After` and `X-RateLimit-Remaining`. Defaults to `TRUST_PROXY_HEADERS=false`, keying strictly on `request.client.host` and ignoring spoofed `X-Forwarded-For` headers unless explicitly behind a trusted reverse proxy.
- **Token & Cost Accounting (`CostEstimator`):** Captures real prompt/completion token counts via `generate_with_usage()` (backward-compatible fallback to `generate()` for legacy `LLMClient` stubs). Returns `$0.00` for local ONNX models (`fastembed`, `flashrank`) and `openai_compatible` **only** when `OPENAI_BASE_URL` targets a local host (`localhost`, `127.0.0.1`, `::1`, `host.docker.internal`); returns `None` for unknown remote `openai_compatible` endpoints so paid APIs are never falsely reported as `$0.00`.
- **Config-Aware LRU TTL Cache (`TTLResponseCache`):** SHA-256 keyed over `(normalized redacted question, clamped top_k, embedder, llm, retrieval_mode, reranker_model, corpus_version)`. Lookup runs strictly **after** `input_guardrail` (blocked attacks still return `400`; raw PII is redacted before keying) and **before** embedding/retrieval/LLM. Re-ingestion (`POST /ingest`) bumps `corpus_version` and clears the cache; security refusals (all-quarantined or prompt-leak replacements) are never cached; cache hits return fresh `input_redactions` rather than leaking a prior caller's redactions.
- **In-Process Telemetry (`GET /metrics`):** Reports `total_queries`, `cache_hits`, `cache_misses`, `cache_hit_rate`, `cache_entries`, `corpus_version`, `guardrail_blocks`, `guardrail_quarantined_chunks`, `guardrail_redaction_events`, `guardrail_output_replacements`, `rate_limit_blocks`, `total_prompt_tokens`, `total_completion_tokens`, and `total_estimated_cost_usd`.

---

## Module 4 (`v5.0`): Containerization, Compose Stack & CI Security Gate

### 1. Multi-Stage Non-Root Docker Image ([`Dockerfile`](Dockerfile) & [`.dockerignore`](.dockerignore))
- **`builder` (`python:3.12-slim`)**: Creates `/opt/venv` and installs [`requirements.txt`](requirements.txt) with `--no-cache-dir` (CPU-only, zero PyTorch bloat, preserving `tokenizers<1.0` for FlashRank).
- **`runtime` (`python:3.12-slim`)**: Copies only `/opt/venv`, `src/`, `data/raw/`, and `data/eval/`; creates non-root `appuser` with a writable home directory (`useradd --create-home --shell /bin/false appuser`); sets `PATH="/opt/venv/bin:$PATH"`, `PYTHONDONTWRITEBYTECODE=1`, and `PYTHONUNBUFFERED=1`; `chown`s `/app` and pre-created volume mount paths (`data/chroma_db`, `data/bm25_index`, `data/fastembed_cache`, `data/flashrank_cache`).
- **Stdlib `HEALTHCHECK`**: Calls `GET http://127.0.0.1:8000/health` via `urllib.request` (no `curl` binary in the runtime image).

### 2. Docker Compose + Arize Phoenix Stack ([`docker-compose.yml`](docker-compose.yml))
- **`phoenix` (`arizephoenix/phoenix:latest`)**: Exposes `6006` (UI + OTLP HTTP) and `4317` (OTLP gRPC) with persistent `phoenix_data` volume. Uses `PHOENIX_ENABLE_AUTH=false` for local dev convenience (Phoenix 21+ enables auth by default; enable auth and set `PHOENIX_API_KEY` in shared/prod).
- **`rag-api`**: Runs the `runtime` target on port `8000`, `depends_on: [phoenix]`, reads optional `.env` (`required: false`), sets `ENABLE_TRACING="true"` and `PHOENIX_COLLECTOR_ENDPOINT="http://phoenix:6006/v1/traces"`, mounts persistent named volumes (`chroma_data`, `bm25_data`, `fastembed_cache`, `flashrank_cache`), and maps `extra_hosts: ["host.docker.internal:host-gateway"]` so local Ollama/vLLM backends are reachable at `http://host.docker.internal:11434/v1`.

### 3. GitHub Actions CI & OWASP 2026 Security Gate ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))
- Least-privilege `permissions: contents: read`, using `actions/checkout@v7` and `actions/setup-python@v7` (Python `3.12`, `cache: "pip"`).
- **`test-and-security-gate`**: Runs `pytest -v` (100% offline — no `GEMINI_API_KEY` secret required) and `python -m src.guardrails --strict` (exits `1` if attack mitigation `< 100%` or any golden/corpus false positive occurs).
- **`docker-build-check`**: Validates `docker compose config -q` and builds `docker build --target runtime -t ai-prod-rag:ci .`.

> **Local verification note:** Verified offline via `pytest -v` (**72 passed**) and `python -m src.guardrails --strict` (**`20/20`, `0/10` golden FP, `0/67` chunk FP, `STRICT GATE: PASS`**). Docker CLI is not installed in this local Windows environment, so `docker compose config` and `docker build` run live in GitHub Actions (`docker-build-check`).

---

## Real Arize Phoenix Trace Insights

Live `POST /query` traces in Arize Phoenix (`http://localhost:6006`) nest FastAPI, custom RAG spans (`rag.query`, `rag.retrieve`, `rag.local_embed`, `rag.bm25_search`, `rag.rrf_fusion`, `rag.rerank`), and LLM spans (`GenerateContent` or `rag.openai_compat_llm`) into a single waterfall.

| Traced Query (Session 2, v1 cloud embeddings) | Total `rag.latency_ms` | `rag.retrieval_latency_ms` | LLM Latency | `GenerateContent` Tokens (prompt / completion / total) |
| :--- | :---: | :---: | :---: | :---: |
| FastAPI `Depends()` | `1488.93 ms` | `623.38 ms` | `865.55 ms` | `475 / 200 / 675` |
| OWASP indirect prompt injection | `1074.17 ms` | `347.01 ms` | `727.16 ms` | `430 / 162 / 592` |

---

## Honest Engineering Notes & Gotchas

1. **LLM-as-a-Judge abstention penalty:** DeepEval's `AnswerRelevancyMetric` scores valid refusals (*"I cannot answer this question from the provided documents"*) as **`0.00`**. We therefore report both raw `AnswerRelevancy` (`n=10`) and `AnswerableRelevancy` (`n=8`) and skip `ContextualRecallMetric` on `unanswerable` cases (`null`).
2. **Same-model judge leniency & latency:** In `v1`/`v2`, `gemini-3.5-flash-lite` leniently graded `q05` as `ContextualRecall=1.00` even when the answer said only 5 of 7 strategies appeared (`v2.1` fixed `q05` genuinely via sibling coalescing). Default `EVAL_JUDGE_MODEL` remains `gemini-3.6-flash`, while `--judge-model gemini-3.5-flash-lite` was used for apples-to-apples speed when `gemini-3.6-flash` experienced `21–30s`/call high-demand latency.
3. **Open `q08` challenge:** All four sub-topics of `q08` live under distinct top-level `##` headings in `fastapi_dependencies.md`, which sibling coalescing intentionally keeps separate—making `q08` a natural candidate for **query decomposition / multi-query retrieval** later.
4. **Windows / dependency notes:**
   - **FlashRank + `tokenizers`:** [`requirements.txt`](requirements.txt) pins `tokenizers<1.0` (`0.23.3`) because `flashrank-0.2.10` calls `Tokenizer.enable_truncation()`, removed in `tokenizers-1.0.1`.
   - **`bm25s` on Windows:** Loaded with `mmap=False` to avoid file locks during re-ingestion.
   - **Vector-space guard:** `data/chroma_db/embedder_meta.json` validates **both** `embedding_dim` and `embedder_model` on query, failing fast with a clear re-ingest error if mismatched.
   - **Phoenix pytest plugin:** [`pytest.ini`](pytest.ini) sets `addopts = -p no:phoenix` so `pytest` runs cleanly without writing to `~/.phoenix`.

---

## Quickstart (Windows / PowerShell)

### 1. Setup & Configure `.env`
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Minimal `.env` (never committed; ignored by `.gitignore`):
```env
GEMINI_API_KEY=your_gemini_api_key_here
ENABLE_TRACING=true
PHOENIX_PROJECT_NAME=ai-prod-rag
PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces
EVAL_JUDGE_MODEL=gemini-3.6-flash

# Optional: swap to a local OpenAI-compatible LLM (Ollama / vLLM / llama-server)
# LLM_PROVIDER=openai_compatible
# OPENAI_BASE_URL=http://localhost:11434/v1
# OPENAI_API_KEY=not-needed
# OPENAI_MODEL=qwen3.5:4b
```

### 2. Run Offline Tests & Strict OWASP 2026 Security Gate
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m src.guardrails --strict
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
# Query endpoint:   POST http://127.0.0.1:8000/query
# FinOps metrics:   GET  http://127.0.0.1:8000/metrics
# Swagger UI:       http://127.0.0.1:8000/docs
```

### 6. Run & Compare DeepEval Benchmarks
Install optional evaluation dependencies first (kept out of `requirements.txt` so production Docker builds and offline CI stay lean):
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt

# Re-run full v3.1 TinyBERT ablation once Gemini daily quota resets:
.\.venv\Scripts\python.exe -m src.evals --label v3_1_tinybert_rerank --output benchmarks/v3_1_tinybert_rerank_eval.json --reranker-model ms-marco-TinyBERT-L-2-v2 --judge-model gemini-3.5-flash-lite

# Compare any two saved benchmark runs:
.\.venv\Scripts\python.exe -m src.evals --compare benchmarks/v2_1_merged_markdown_eval.json benchmarks/v3_0_local_embed_eval.json
.\.venv\Scripts\python.exe -m src.evals --compare benchmarks/v3_0_local_embed_eval.json benchmarks/v3_1_tinybert_rerank_eval.json
```

### 7. Run Full Stack with Docker Compose + Arize Phoenix
```powershell
Copy-Item .env.example .env
# Edit .env locally to add your GEMINI_API_KEY (or configure OPENAI_BASE_URL for local Ollama/vLLM)
docker compose up --build

# Ingest documents into the persistent Docker volumes:
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ingest

# Query the API and inspect FinOps metrics:
Invoke-RestMethod -Method Post -Uri http://localhost:8000/query -ContentType "application/json" -Body '{"question":"How does FastAPI Depends work?"}'
Invoke-RestMethod -Uri http://localhost:8000/metrics

# Open Arize Phoenix traces UI: http://localhost:6006
# Open FastAPI Swagger UI:     http://localhost:8000/docs
```

---

## Project Structure

```text
ai-prod-rag/
├── .github/workflows/ci.yml      # Offline pytest + --strict OWASP gate + Docker build check
├── benchmarks/                   # Real saved DeepEval JSON benchmarks (v1 -> v3.0)
├── data/
│   ├── raw/                      # Real open-source Markdown docs (FastAPI + OWASP LLM01)
│   └── eval/                     # golden_dataset.json (10 cases) & red_team_dataset.json (20 cases)
├── src/
│   ├── api.py                    # FastAPI routes (/health, /metrics, /ingest, /query) & rate limiting
│   ├── config.py                 # Pydantic Settings loaded from .env
│   ├── embedder.py               # Local ONNX FastEmbedder + factory
│   ├── evals.py                  # DeepEval runner + --compare Markdown diff CLI
│   ├── finops.py                 # SlidingWindowRateLimiter, CostEstimator, TTLResponseCache, MetricsRegistry
│   ├── guardrails.py             # OWASP :2026 input/context/output guardrails + --strict scorecard CLI
│   ├── ingest.py                 # FixedSizeChunker, MarkdownHeaderChunker (sibling coalescing), ingest pipeline
│   ├── interfaces.py             # @runtime_checkable Protocols & shared Pydantic schemas
│   ├── llm.py                    # GeminiLLMClient & OpenAICompatibleLLMClient (with usage + isolation)
│   ├── observability.py          # Arize Phoenix + OpenTelemetry + OpenInference setup
│   ├── rag.py                    # RAGPipeline orchestrating guardrails, cache, hybrid+RRF, rerank, LLM
│   ├── reranker.py               # Local CPU FlashRank ONNX reranker
│   └── store.py                  # ChromaVectorStore (dim+model guard), BM25Index, RRF fusion
├── tests/
│   ├── test_smoke.py             # Chunking, RRF, embedder, LLM adapter, evals, API smoke tests
│   ├── test_security.py          # 20-case OWASP :2026 red-team + 0% FP regression tests
│   ├── test_finops.py            # Rate limit, proxy-trust, cost, TTL cache, metrics tests
│   └── test_packaging.py         # Dockerfile, Compose, .env.example, CI & --strict gate tests
├── .dockerignore
├── .env.example
├── docker-compose.yml
├── Dockerfile
├── pytest.ini
├── requirements-eval.txt         # Optional live DeepEval dependency (deepeval>=4.0.0)
├── requirements.txt
└── README.md
```
