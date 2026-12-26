# Project Rules: Production AI Engineering Lab

## Project Goal
We are building a single production-grade RAG system across 5 stages:
1. Baseline RAG + LLM Evaluation & Observability
2. Local Inference Optimization & Quantization
3. AI Security & Red Teaming
4. High-Performance Rust/Go Backend Acceleration
5. MLOps & GPU FinOps Deployment

## Learning & Architecture Rules (Strictly Follow)
1. **Explain Before Coding:** In every plan, briefly explain *why* you chose each tool or design pattern and mention at least one tradeoff.
2. **No Fake Metrics:** Never mock evaluation scores, latency numbers, or retrieval results. Every benchmark must come from real runs.
3. **Keep Modules Swappable:** Always put the LLM client, embedding function, chunker, and vector store behind clean Python interfaces/modules so we can swap them in later stages (e.g., swapping API calls for local vLLM or swapping the Python chunker for Rust).
4. **Python Standards:** Use type hints everywhere, Pydantic for API schemas, and load all secrets from `.env` (never hardcode API keys).
5. **Verify Your Work:** After writing code, run tests or a smoke check in the terminal to verify it actually runs before reporting done.
