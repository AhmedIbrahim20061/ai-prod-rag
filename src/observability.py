"""OpenTelemetry tracing setup backed by Arize Phoenix and OpenInference."""

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

from src.config import Settings, get_settings

_tracer_provider: TracerProvider | None = None


def init_tracing(settings: Settings | None = None) -> TracerProvider | None:
    """Register OpenTelemetry tracing with Phoenix when `ENABLE_TRACING` is True.

    Safe to call multiple times: returns `None` when disabled and reuses the
    existing `TracerProvider` once registered.
    """
    global _tracer_provider

    cfg = settings or get_settings()
    if not cfg.enable_tracing:
        return None

    if _tracer_provider is not None:
        return _tracer_provider

    from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
    from phoenix.otel import register

    tracer_provider = register(
        project_name=cfg.phoenix_project_name,
        endpoint=cfg.phoenix_collector_endpoint,
        protocol="http/protobuf",
        batch=False,
        auto_instrument=True,
    )

    instrumentor = GoogleGenAIInstrumentor()
    if not instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.instrument(tracer_provider=tracer_provider)

    _tracer_provider = tracer_provider
    return _tracer_provider


def get_tracer(name: str = "ai-prod-rag") -> trace.Tracer:
    """Return a vendor-neutral OpenTelemetry tracer (NoOp when tracing is disabled)."""
    return trace.get_tracer(name)


def flush_tracing() -> None:
    """Force-flush any buffered spans if a TracerProvider is active."""
    if _tracer_provider is not None:
        _tracer_provider.force_flush()
