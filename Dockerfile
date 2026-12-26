# Multi-stage CPU-only production image (zero PyTorch bloat).
FROM python:3.12-slim AS builder

WORKDIR /app

RUN python -m venv /opt/venv
COPY requirements.txt .
RUN /opt/venv/bin/pip install --no-cache-dir -r requirements.txt


FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --shell /bin/false appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY src/ ./src/
COPY data/raw/ ./data/raw/
COPY data/eval/ ./data/eval/

RUN mkdir -p /app/data/chroma_db /app/data/bm25_index /app/data/fastembed_cache /app/data/flashrank_cache \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
