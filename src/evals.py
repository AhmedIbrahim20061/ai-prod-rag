"""Offline RAG evaluation runner using DeepEval (LLM-as-a-Judge) and deterministic metrics."""

import argparse
import json
import os
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, TypeVar

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from pydantic import BaseModel, Field

from src.config import get_settings
from src.rag import build_rag_pipeline

T = TypeVar("T")

Category = Literal["factual", "multi_detail", "unanswerable"]
DEFAULT_DATASET_PATH = Path("data/eval/golden_dataset.json")
DEFAULT_OUTPUT_PATH = Path("benchmarks/v1_baseline_eval.json")
DEFAULT_LABEL = "v1_baseline"

_RETRY_DELAY_RE = re.compile(r"retry(?:Delay['\"]?\s*[:=]\s*['\"]?|\s+in\s+)(\d+(?:\.\d+)?)s", re.I)


class GoldenCase(BaseModel):
    """Single curated evaluation case loaded from the golden dataset."""

    id: str
    category: Category
    input: str
    expected_output: str
    expected_sources: list[str] = Field(default_factory=list)


class CaseEvalResult(BaseModel):
    """Evaluation output for a single golden test case."""

    id: str
    category: Category
    input: str
    expected_output: str
    actual_output: str
    expected_sources: list[str]
    retrieved_sources: list[str]
    retrieved_chunk_ids: list[str]
    retrieved_distances: list[float]
    latency_ms: float
    retrieval_latency_ms: float | None = None
    generation_latency_ms: float | None = None
    source_hit: bool | None
    faithfulness: float | None = None
    faithfulness_reason: str | None = None
    answer_relevancy: float | None = None
    answer_relevancy_reason: str | None = None
    contextual_recall: float | None = None
    contextual_recall_reason: str | None = None


class MetricSummary(BaseModel):
    """Aggregate averages across a subset of evaluation results."""

    count: int
    avg_latency_ms: float | None
    avg_retrieval_latency_ms: float | None = None
    avg_generation_latency_ms: float | None = None
    source_hit_rate: float | None
    avg_faithfulness: float | None
    avg_answer_relevancy: float | None
    avg_answerable_relevancy: float | None = None
    avg_contextual_recall: float | None


class EvalReport(BaseModel):
    """Complete benchmark report written to disk for cross-version comparisons."""

    label: str
    timestamp_utc: str
    llm_provider: str = "gemini"
    generator_model: str
    embedder_provider: str = "gemini"
    embedding_model: str
    judge_model: str
    top_k: int
    chunk_size: int
    chunk_overlap: int
    chunker_strategy: str = "fixed"
    markdown_merge_siblings: bool = False
    retrieval_mode: str = "dense"
    hybrid_candidate_k: int | None = None
    rrf_k: int | None = None
    enable_reranker: bool = False
    reranker_model: str | None = None
    dataset_path: str
    aggregate: MetricSummary
    by_category: dict[str, MetricSummary]
    cases: list[CaseEvalResult]


def load_golden_dataset(path: Path = DEFAULT_DATASET_PATH) -> list[GoldenCase]:
    """Load and validate the golden dataset JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [GoldenCase.model_validate(item) for item in raw]


def compute_source_hit(expected_sources: list[str], retrieved_sources: list[str]) -> bool | None:
    """Return True if all expected sources were retrieved, or None when none are expected."""
    if not expected_sources:
        return None
    return set(expected_sources).issubset(set(retrieved_sources))


def _mean_or_none(values: list[float], digits: int = 4) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), digits)


def summarize_results(cases: list[CaseEvalResult]) -> MetricSummary:
    """Compute aggregate averages over non-null values for each metric."""
    hit_values = [1.0 if c.source_hit else 0.0 for c in cases if c.source_hit is not None]
    faith_values = [c.faithfulness for c in cases if c.faithfulness is not None]
    rel_values = [c.answer_relevancy for c in cases if c.answer_relevancy is not None]
    answerable_rel_values = [
        c.answer_relevancy
        for c in cases
        if c.category != "unanswerable" and c.answer_relevancy is not None
    ]
    recall_values = [c.contextual_recall for c in cases if c.contextual_recall is not None]
    latency_values = [c.latency_ms for c in cases]
    ret_latency_values = [c.retrieval_latency_ms for c in cases if c.retrieval_latency_ms is not None]
    gen_latency_values = [c.generation_latency_ms for c in cases if c.generation_latency_ms is not None]

    return MetricSummary(
        count=len(cases),
        avg_latency_ms=_mean_or_none(latency_values, digits=2),
        avg_retrieval_latency_ms=_mean_or_none(ret_latency_values, digits=2),
        avg_generation_latency_ms=_mean_or_none(gen_latency_values, digits=2),
        source_hit_rate=_mean_or_none(hit_values, digits=4),
        avg_faithfulness=_mean_or_none(faith_values, digits=4),
        avg_answer_relevancy=_mean_or_none(rel_values, digits=4),
        avg_answerable_relevancy=_mean_or_none(answerable_rel_values, digits=4),
        avg_contextual_recall=_mean_or_none(recall_values, digits=4),
    )


def summarize_by_category(cases: list[CaseEvalResult]) -> dict[str, MetricSummary]:
    """Group evaluation results by category and compute summary metrics for each."""
    ordered_categories: list[str] = ["factual", "multi_detail", "unanswerable"]
    grouped: dict[str, list[CaseEvalResult]] = {}
    for case in cases:
        grouped.setdefault(case.category, []).append(case)

    summary: dict[str, MetricSummary] = {}
    for cat in ordered_categories:
        if cat in grouped:
            summary[cat] = summarize_results(grouped[cat])
    for cat, items in grouped.items():
        if cat not in summary:
            summary[cat] = summarize_results(items)
    return summary


def _is_retryable_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "429" in text
        or "resource_exhausted" in text
        or "rate limit" in text
        or "quota exceeded" in text
        or "503" in text
        or "504" in text
        or "unavailable" in text
        or "high demand" in text
        or "deadline_exceeded" in text
        or "timeouterror" in text
    )


def _extract_retry_delay(exc: Exception) -> float | None:
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        return float(match.group(1))
    return None


def _is_daily_quota_error(exc: Exception, hinted_delay_s: float | None, max_delay_s: float) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(token in text for token in ("perday", "per_day", "daily")):
        return True
    if hinted_delay_s is not None and hinted_delay_s > max_delay_s:
        return True
    return False


def run_with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = 5,
    base_delay_s: float = 15.0,
    max_delay_s: float = 90.0,
) -> T:
    """Execute a callable with exponential backoff on transient HTTP 429/503/504 errors.

    Fails fast on daily quota exhaustion (`PerDay` or `retryDelay > max_delay_s`).
    """
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            hinted = _extract_retry_delay(exc)
            if _is_daily_quota_error(exc, hinted, max_delay_s):
                raise RuntimeError(
                    f"Daily API quota exhausted (retryDelay={hinted}s). "
                    "Aborting immediately instead of sleeping. Wait for quota reset or switch provider."
                ) from exc
            if not _is_retryable_error(exc) or attempt >= max_retries:
                raise
            delay = hinted + 2.0 if hinted is not None else min(base_delay_s * (2**attempt), max_delay_s)
            print(
                f"    [transient-error] retry {attempt + 1}/{max_retries} in {delay:.1f}s ({type(exc).__name__})...",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError("Exhausted retries unexpectedly.")


def _fmt(val: float | bool | None, *, is_ms: bool = False) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool):
        return "HIT" if val else "MISS"
    return f"{val:.1f}" if is_ms else f"{val:.2f}"


def print_summary_table(report: EvalReport) -> None:
    """Print a clean per-case, category, and aggregate evaluation summary."""
    print("\n" + "=" * 88)
    print(
        f"Benchmark: {report.label} | Generator: {report.generator_model} | "
        f"Judge: {report.judge_model} | top_k={report.top_k} | "
        f"chunk={report.chunk_size}/{report.chunk_overlap}"
    )
    print("=" * 88)
    print(
        f"{'ID':<5} {'Category':<14} {'Latency':>9} {'RetLat':>9} {'SrcHit':>8} "
        f"{'Faithful':>10} {'Relevancy':>10} {'CtxRecall':>10}"
    )
    print("-" * 88)
    for c in report.cases:
        ret_str = _fmt(c.retrieval_latency_ms, is_ms=True) + "ms" if c.retrieval_latency_ms is not None else "n/a"
        print(
            f"{c.id:<5} {c.category:<14} {_fmt(c.latency_ms, is_ms=True) + 'ms':>9} {ret_str:>9} "
            f"{_fmt(c.source_hit):>8} {_fmt(c.faithfulness):>10} "
            f"{_fmt(c.answer_relevancy):>10} {_fmt(c.contextual_recall):>10}"
        )

    print("-" * 88)
    print("Category Breakdown:")
    for cat, summary in report.by_category.items():
        print(
            f"  {cat:<14} (n={summary.count:<2})  latency={_fmt(summary.avg_latency_ms, is_ms=True)}ms  "
            f"ret={_fmt(summary.avg_retrieval_latency_ms, is_ms=True)}ms  "
            f"src_hit={_fmt(summary.source_hit_rate)}  faith={_fmt(summary.avg_faithfulness)}  "
            f"rel={_fmt(summary.avg_answer_relevancy)}  ctx_rec={_fmt(summary.avg_contextual_recall)}"
        )

    agg = report.aggregate
    print("-" * 88)
    print(
        f"OVERALL (n={agg.count})      latency={_fmt(agg.avg_latency_ms, is_ms=True)}ms  "
        f"ret={_fmt(agg.avg_retrieval_latency_ms, is_ms=True)}ms  "
        f"gen={_fmt(agg.avg_generation_latency_ms, is_ms=True)}ms  "
        f"src_hit={_fmt(agg.source_hit_rate)}  faith={_fmt(agg.avg_faithfulness)}  "
        f"rel={_fmt(agg.avg_answer_relevancy)}  ctx_rec={_fmt(agg.avg_contextual_recall)}"
    )
    print("=" * 88 + "\n")


def run_evaluation(
    label: str = DEFAULT_LABEL,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    judge_model_name: str | None = None,
    reranker_model_override: str | None = None,
    inter_metric_sleep_s: float = 1.5,
) -> EvalReport:
    """Run offline evaluation of the real RAGPipeline against the golden dataset."""
    os.environ["ENABLE_TRACING"] = "false"
    get_settings.cache_clear()
    base_settings = get_settings()
    settings = (
        base_settings.model_copy(update={"reranker_model": reranker_model_override})
        if reranker_model_override
        else base_settings
    )

    try:
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
        )
        from deepeval.models import GeminiModel
        from deepeval.test_case import LLMTestCase
    except ImportError as exc:
        raise RuntimeError(
            "DeepEval is not installed. Run `pip install -r requirements-eval.txt` "
            "to execute live LLM-as-a-Judge evaluations."
        ) from exc

    resolved_judge_model = judge_model_name or settings.eval_judge_model
    cases = load_golden_dataset(dataset_path)
    pipeline = build_rag_pipeline(settings)

    # Leave temperature unset so DeepEval preserves Gemini 3's default (1.0).
    judge_model = GeminiModel(
        model=resolved_judge_model,
        api_key=settings.gemini_api_key,
    )

    results: list[CaseEvalResult] = []
    total = len(cases)

    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{total}] {case.id} ({case.category}): {case.input[:70]}...", flush=True)
        rag_result = run_with_backoff(lambda q=case.input: pipeline.query(q))

        retrieved_sources = [str(c.metadata.get("source", "unknown")) for c in rag_result.chunks]
        retrieved_chunk_ids = [c.id for c in rag_result.chunks]
        retrieved_distances = [float(c.distance) for c in rag_result.chunks]
        retrieval_context = [c.text for c in rag_result.chunks]
        source_hit = compute_source_hit(case.expected_sources, retrieved_sources)

        test_case = LLMTestCase(
            input=case.input,
            actual_output=rag_result.answer,
            expected_output=case.expected_output,
            retrieval_context=retrieval_context,
        )

        faith_metric = FaithfulnessMetric(
            model=judge_model,
            async_mode=False,
            include_reason=True,
        )
        run_with_backoff(lambda m=faith_metric, tc=test_case: m.measure(tc))
        if inter_metric_sleep_s > 0:
            time.sleep(inter_metric_sleep_s)

        rel_metric = AnswerRelevancyMetric(
            model=judge_model,
            async_mode=False,
            include_reason=True,
        )
        run_with_backoff(lambda m=rel_metric, tc=test_case: m.measure(tc))
        if inter_metric_sleep_s > 0:
            time.sleep(inter_metric_sleep_s)

        ctx_recall_score: float | None = None
        ctx_recall_reason: str | None = None
        if case.category != "unanswerable":
            recall_metric = ContextualRecallMetric(
                model=judge_model,
                async_mode=False,
                include_reason=True,
            )
            run_with_backoff(lambda m=recall_metric, tc=test_case: m.measure(tc))
            ctx_recall_score = (
                round(float(recall_metric.score), 4) if recall_metric.score is not None else None
            )
            ctx_recall_reason = recall_metric.reason
            if inter_metric_sleep_s > 0:
                time.sleep(inter_metric_sleep_s)

        case_result = CaseEvalResult(
            id=case.id,
            category=case.category,
            input=case.input,
            expected_output=case.expected_output,
            actual_output=rag_result.answer,
            expected_sources=case.expected_sources,
            retrieved_sources=retrieved_sources,
            retrieved_chunk_ids=retrieved_chunk_ids,
            retrieved_distances=retrieved_distances,
            latency_ms=rag_result.latency_ms,
            retrieval_latency_ms=rag_result.retrieval_latency_ms,
            generation_latency_ms=rag_result.generation_latency_ms,
            source_hit=source_hit,
            faithfulness=(
                round(float(faith_metric.score), 4) if faith_metric.score is not None else None
            ),
            faithfulness_reason=faith_metric.reason,
            answer_relevancy=(
                round(float(rel_metric.score), 4) if rel_metric.score is not None else None
            ),
            answer_relevancy_reason=rel_metric.reason,
            contextual_recall=ctx_recall_score,
            contextual_recall_reason=ctx_recall_reason,
        )
        results.append(case_result)
        print(
            f"    -> latency={case_result.latency_ms}ms | src_hit={_fmt(case_result.source_hit)} | "
            f"faith={_fmt(case_result.faithfulness)} | rel={_fmt(case_result.answer_relevancy)} | "
            f"ctx_rec={_fmt(case_result.contextual_recall)}",
            flush=True,
        )

    report = EvalReport(
        label=label,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        llm_provider=settings.llm_provider,
        generator_model=settings.active_llm_model,
        embedder_provider=settings.embedder_provider,
        embedding_model=settings.active_embedding_model,
        judge_model=resolved_judge_model,
        top_k=settings.top_k,
        chunk_size=(
            settings.markdown_chunk_size
            if settings.chunker_strategy == "markdown"
            else settings.chunk_size
        ),
        chunk_overlap=(
            settings.markdown_chunk_overlap
            if settings.chunker_strategy == "markdown"
            else settings.chunk_overlap
        ),
        chunker_strategy=settings.chunker_strategy,
        markdown_merge_siblings=(
            settings.markdown_merge_siblings if settings.chunker_strategy == "markdown" else False
        ),
        retrieval_mode=settings.retrieval_mode,
        hybrid_candidate_k=(
            settings.hybrid_candidate_k if settings.retrieval_mode == "hybrid" else None
        ),
        rrf_k=settings.rrf_k if settings.retrieval_mode == "hybrid" else None,
        enable_reranker=settings.enable_reranker,
        reranker_model=settings.reranker_model if settings.enable_reranker else None,
        dataset_path=dataset_path.as_posix(),
        aggregate=summarize_results(results),
        by_category=summarize_by_category(results),
        cases=results,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print_summary_table(report)
    print(f"Saved evaluation report to {output_path.as_posix()}", flush=True)
    return report


def _fmt_delta(before: float | None, after: float | None, *, is_ms: bool = False) -> str:
    if before is None or after is None:
        return "n/a"
    diff = after - before
    if is_ms:
        return f"{diff:+.1f}ms"
    return f"{diff:+.4f}"


def _fmt_metric(val: float | None, *, is_ms: bool = False) -> str:
    if val is None:
        return "n/a"
    return f"{val:.1f}ms" if is_ms else f"{val:.4f}"


def _fmt_report_config(report: EvalReport) -> str:
    chunker_desc = f"`{report.chunker_strategy}` ({report.chunk_size}/{report.chunk_overlap}"
    if report.chunker_strategy == "markdown":
        chunker_desc += f", merge_siblings={report.markdown_merge_siblings}"
    chunker_desc += ")"
    reranker_desc = report.reranker_model if report.enable_reranker else "off"
    return (
        f"llm=`{report.llm_provider}:{report.generator_model}`, "
        f"embedder=`{report.embedder_provider}:{report.embedding_model}`, "
        f"chunker={chunker_desc}, retrieval=`{report.retrieval_mode}`, "
        f"reranker=`{reranker_desc}`, `top_k={report.top_k}`, judge=`{report.judge_model}`"
    )


def format_comparison_markdown(before: EvalReport, after: EvalReport) -> str:
    """Format a Markdown before-vs-after diff table across categories and overall."""
    # Recompute summaries from raw cases so legacy JSON reports get avg_answerable_relevancy.
    before_by_cat = summarize_by_category(before.cases)
    after_by_cat = summarize_by_category(after.cases)
    before_agg = summarize_results(before.cases)
    after_agg = summarize_results(after.cases)

    lines: list[str] = [
        f"### Benchmark Comparison: `{before.label}` vs `{after.label}`",
        "",
        f"- **Before (`{before.label}`):** {_fmt_report_config(before)}",
        f"- **After (`{after.label}`):** {_fmt_report_config(after)}",
        "",
        f"| Scope | Metric | `{before.label}` | `{after.label}` | Delta |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]

    scopes: list[tuple[str, MetricSummary, MetricSummary]] = []
    for cat in ("factual", "multi_detail", "unanswerable"):
        if cat in before_by_cat and cat in after_by_cat:
            scopes.append((cat, before_by_cat[cat], after_by_cat[cat]))
    scopes.append(("overall", before_agg, after_agg))

    for scope_name, b_sum, a_sum in scopes:
        metric_rows = [
            ("SourceHit", b_sum.source_hit_rate, a_sum.source_hit_rate, False),
            ("ContextualRecall", b_sum.avg_contextual_recall, a_sum.avg_contextual_recall, False),
            ("Faithfulness", b_sum.avg_faithfulness, a_sum.avg_faithfulness, False),
            ("AnswerRelevancy (raw)", b_sum.avg_answer_relevancy, a_sum.avg_answer_relevancy, False),
        ]
        if scope_name == "overall":
            metric_rows.append(
                (
                    "AnswerableRelevancy",
                    b_sum.avg_answerable_relevancy,
                    a_sum.avg_answerable_relevancy,
                    False,
                )
            )
        metric_rows.append(("AvgLatency", b_sum.avg_latency_ms, a_sum.avg_latency_ms, True))
        if b_sum.avg_retrieval_latency_ms is not None or a_sum.avg_retrieval_latency_ms is not None:
            metric_rows.append(
                (
                    "AvgRetrievalLatency",
                    b_sum.avg_retrieval_latency_ms,
                    a_sum.avg_retrieval_latency_ms,
                    True,
                )
            )
        if b_sum.avg_generation_latency_ms is not None or a_sum.avg_generation_latency_ms is not None:
            metric_rows.append(
                (
                    "AvgGenerationLatency",
                    b_sum.avg_generation_latency_ms,
                    a_sum.avg_generation_latency_ms,
                    True,
                )
            )

        for metric_name, b_val, a_val, is_ms in metric_rows:
            lines.append(
                f"| `{scope_name}` | {metric_name} | {_fmt_metric(b_val, is_ms=is_ms)} | "
                f"{_fmt_metric(a_val, is_ms=is_ms)} | {_fmt_delta(b_val, a_val, is_ms=is_ms)} |"
            )

    return "\n".join(lines)


def load_eval_report(path: Path) -> EvalReport:
    """Load and validate a saved benchmark JSON report."""
    return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for reusable evaluation benchmark runs and comparisons."""
    parser = argparse.ArgumentParser(description="Run or compare DeepEval offline RAG benchmarks.")
    parser.add_argument(
        "--label",
        default=DEFAULT_LABEL,
        help="Benchmark label stored inside the JSON report (default: v1_baseline).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSON report path (default: benchmarks/v1_baseline_eval.json).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Golden dataset JSON path (default: data/eval/golden_dataset.json).",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Override EVAL_JUDGE_MODEL for this benchmark run.",
    )
    parser.add_argument(
        "--reranker-model",
        default=None,
        help="Override RERANKER_MODEL for this benchmark run (e.g., ms-marco-TinyBERT-L-2-v2).",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BEFORE_JSON", "AFTER_JSON"),
        default=None,
        help="Compare two saved benchmark JSON reports and print a Markdown diff table.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.compare is not None:
        before_report = load_eval_report(args.compare[0])
        after_report = load_eval_report(args.compare[1])
        print(format_comparison_markdown(before_report, after_report))
    else:
        run_evaluation(
            label=args.label,
            output_path=args.output,
            dataset_path=args.dataset,
            judge_model_name=args.judge_model,
            reranker_model_override=args.reranker_model,
        )
