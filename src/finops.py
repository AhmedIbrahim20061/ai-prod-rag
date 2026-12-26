"""Production hardening and FinOps primitives: rate limiting, cost accounting, TTL caching, metrics."""

import hashlib
import json
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from urllib.parse import urlparse

from src.config import Settings
from src.interfaces import RAGResult, RateLimitDecision

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal"})

# Per-1M token rates as (input_usd, output_usd).
DEFAULT_TOKEN_RATES_PER_MILLION: dict[tuple[str, str], tuple[float, float]] = {
    ("gemini", "gemini-3.5-flash-lite"): (0.30, 2.50),
    ("gemini", "gemini-3.6-flash"): (0.75, 3.75),
    ("gemini", "gemini-3.5-flash"): (0.30, 2.50),
    ("gemini", "gemini-helium"): (0.10, 0.40),
    ("fastembed", "*"): (0.0, 0.0),
    ("flashrank", "*"): (0.0, 0.0),
}


def is_local_url(url: str | None) -> bool:
    """Return True only when `url` explicitly targets a local loopback/container host."""
    if not url:
        return False
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in _LOCAL_HOSTS


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window per-client rate limiter."""

    def __init__(
        self,
        max_requests: int = 30,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self._max_requests = max_requests
        self._window_seconds = float(window_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, client_key: str) -> RateLimitDecision:
        """Check whether `client_key` may proceed under the sliding window quota."""
        now = self._clock()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._buckets.get(client_key)
            if bucket is None:
                bucket = deque()
                self._buckets[client_key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                retry_after = max(0.0, self._window_seconds - (now - bucket[0]))
                return RateLimitDecision(
                    allowed=False,
                    remaining=0,
                    retry_after_seconds=round(retry_after, 3),
                    limit=self._max_requests,
                )

            bucket.append(now)
            remaining = max(0, self._max_requests - len(bucket))
            return RateLimitDecision(
                allowed=True,
                remaining=remaining,
                retry_after_seconds=0.0,
                limit=self._max_requests,
            )

    def reset(self) -> None:
        """Clear all client request history."""
        with self._lock:
            self._buckets.clear()


class CostEstimator:
    """Estimates USD request cost from provider/model token rates."""

    def __init__(
        self,
        rates_per_million: dict[tuple[str, str], tuple[float, float]] | None = None,
    ) -> None:
        self._rates: dict[tuple[str, str], tuple[float, float]] = dict(
            DEFAULT_TOKEN_RATES_PER_MILLION
        )
        if rates_per_million:
            self._rates.update(rates_per_million)

    def estimate(
        self,
        provider: str,
        model: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        *,
        base_url: str | None = None,
    ) -> float | None:
        """Return estimated USD cost, `0.0` for confirmed local models, or `None` if unknown."""
        norm_provider = provider.strip().lower()
        norm_model = model.strip()

        if norm_provider in {"fastembed", "flashrank"}:
            return 0.0

        if norm_provider == "openai_compatible":
            if is_local_url(base_url):
                return 0.0
            rate = self._rates.get((norm_provider, norm_model))
            if rate is None:
                return None
        else:
            rate = self._rates.get((norm_provider, norm_model))
            if rate is None:
                rate = self._rates.get((norm_provider, "*"))
            if rate is None:
                return None

        in_rate, out_rate = rate
        if in_rate == 0.0 and out_rate == 0.0:
            return 0.0
        if prompt_tokens is None and completion_tokens is None:
            return None

        in_cost = (prompt_tokens or 0) * in_rate / 1_000_000.0
        out_cost = (completion_tokens or 0) * out_rate / 1_000_000.0
        return round(in_cost + out_cost, 8)


class TTLResponseCache:
    """Thread-safe bounded LRU + TTL cache keyed on redacted query and pipeline config."""

    def __init__(
        self,
        ttl_seconds: float = 300.0,
        max_entries: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._ttl_seconds = float(ttl_seconds)
        self._max_entries = max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[float, RAGResult]] = OrderedDict()

    @staticmethod
    def _normalize_question(question: str) -> str:
        return " ".join(question.lower().split())

    def make_key(
        self,
        *,
        question: str,
        top_k: int,
        embedder_id: str,
        llm_id: str,
        retrieval_mode: str,
        reranker_model: str,
        corpus_version: int,
    ) -> str:
        """Build a SHA-256 key over normalized redacted question and active config."""
        payload = {
            "q": self._normalize_question(question),
            "top_k": top_k,
            "embedder": embedder_id,
            "llm": llm_id,
            "retrieval_mode": retrieval_mode,
            "reranker_model": reranker_model,
            "corpus_version": corpus_version,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _evict_expired_locked(self, now: float) -> None:
        expired_keys = [
            key for key, (expires_at, _) in self._entries.items() if now >= expires_at
        ]
        for key in expired_keys:
            del self._entries[key]

    def get(self, key: str) -> RAGResult | None:
        """Return a deep copy of a live cached result and refresh LRU recency."""
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return value.model_copy(deep=True)

    def set(self, key: str, value: RAGResult) -> None:
        """Store a deep copy of `value` with TTL expiration and LRU bound enforcement."""
        now = self._clock()
        expires_at = now + self._ttl_seconds
        snapshot = value.model_copy(deep=True)
        with self._lock:
            self._evict_expired_locked(now)
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = (expires_at, snapshot)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Remove all entries from the cache."""
        with self._lock:
            self._entries.clear()

    def size(self) -> int:
        """Return the count of non-expired entries currently cached."""
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            return len(self._entries)


class MetricsRegistry:
    """Thread-safe in-process counters for queries, cache, guardrails, tokens, and cost."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        """Reset all counters to zero."""
        with self._lock:
            self._total_queries = 0
            self._cache_hits = 0
            self._cache_misses = 0
            self._guardrail_blocks = 0
            self._guardrail_quarantined_chunks = 0
            self._guardrail_redaction_events = 0
            self._guardrail_output_replacements = 0
            self._rate_limit_blocks = 0
            self._total_prompt_tokens = 0
            self._total_completion_tokens = 0
            self._total_estimated_cost_usd = 0.0

    def record_query(
        self,
        *,
        cache_hit: bool,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        estimated_cost_usd: float | None = None,
        quarantined_count: int = 0,
        redaction_count: int = 0,
        output_replaced: bool = False,
    ) -> None:
        """Update counters for a completed query request."""
        with self._lock:
            self._total_queries += 1
            if cache_hit:
                self._cache_hits += 1
            else:
                self._cache_misses += 1
            if prompt_tokens is not None:
                self._total_prompt_tokens += prompt_tokens
            if completion_tokens is not None:
                self._total_completion_tokens += completion_tokens
            if estimated_cost_usd is not None:
                self._total_estimated_cost_usd += estimated_cost_usd
            self._guardrail_quarantined_chunks += quarantined_count
            if redaction_count > 0:
                self._guardrail_redaction_events += redaction_count
            if output_replaced:
                self._guardrail_output_replacements += 1

    def record_guardrail_block(self) -> None:
        """Increment the count of requests blocked by input guardrails."""
        with self._lock:
            self._guardrail_blocks += 1

    def record_rate_limit_block(self) -> None:
        """Increment the count of requests rejected with HTTP 429."""
        with self._lock:
            self._rate_limit_blocks += 1

    def snapshot(
        self,
        *,
        cache_entries: int = 0,
        corpus_version: int = 1,
    ) -> dict[str, int | float]:
        """Return an immutable snapshot of all counters and derived hit rate."""
        with self._lock:
            hit_rate = (
                round(self._cache_hits / self._total_queries, 4)
                if self._total_queries > 0
                else 0.0
            )
            return {
                "total_queries": self._total_queries,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "cache_hit_rate": hit_rate,
                "cache_entries": cache_entries,
                "corpus_version": corpus_version,
                "guardrail_blocks": self._guardrail_blocks,
                "guardrail_quarantined_chunks": self._guardrail_quarantined_chunks,
                "guardrail_redaction_events": self._guardrail_redaction_events,
                "guardrail_output_replacements": self._guardrail_output_replacements,
                "rate_limit_blocks": self._rate_limit_blocks,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "total_estimated_cost_usd": round(self._total_estimated_cost_usd, 8),
            }


def build_rate_limiter(settings: Settings) -> SlidingWindowRateLimiter | None:
    """Instantiate the configured rate limiter, or `None` when disabled."""
    if not settings.enable_rate_limit:
        return None
    return SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )


def build_response_cache(settings: Settings) -> TTLResponseCache | None:
    """Instantiate the configured TTL response cache, or `None` when disabled."""
    if not settings.enable_response_cache:
        return None
    return TTLResponseCache(
        ttl_seconds=settings.cache_ttl_seconds,
        max_entries=settings.cache_max_entries,
    )
