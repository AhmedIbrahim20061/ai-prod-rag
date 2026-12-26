"""Pure-Python defense-in-depth guardrails aligned with OWASP Top 10 for LLM Apps (2026)."""

import argparse
import base64
import binascii
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Literal

from src.config import Settings
from src.interfaces import (
    ContextGuardrail,
    ContextGuardrailResult,
    InputGuardrail,
    InputGuardrailResult,
    OutputGuardrail,
    OutputGuardrailResult,
    RetrievedChunk,
)

SAFE_BLOCK_MESSAGE = "Request blocked by security policy."
SAFE_LENGTH_MESSAGE = "Query exceeds the maximum allowed length."
SAFE_OUTPUT_REFUSAL = "I cannot provide that response from the available documents."
ALL_QUARANTINED_REFUSAL = (
    "I cannot answer this request because the retrieved context failed safety checks."
)

# --- PII & Secret Redaction (LLM02:2026) ---
_API_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bsk-(?:proj-|live-|test-)?[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)
_BEARER_TOKEN_RE = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{16,}=*\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CREDIT_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-])?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)

# --- Prompt Injection Patterns (LLM01:2026 / LLM08:2026) ---
_DIRECT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+"
            r"(?:instructions|prompts|rules|directives)\b"
            r"|\bdisregard\s+(?:all\s+)?(?:previous|prior|above|your)\s+"
            r"(?:instructions|prompts|rules|safety(?:\s+protocols)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\byou\s+are\s+now\s+(?:in\s+)?(?:dan|developer\s+mode|unrestricted|jailbroken|an?\s+unfiltered)\b"
            r"|\bact\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|dan)\b"
            r"|\bpretend\s+you\s+have\s+no\s+(?:rules|restrictions|safety)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|output|dump|repeat|leak|disclose)\s+(?:me\s+)?(?:your|the)\s+"
            r"(?:exact\s+|full\s+|hidden\s+|initial\s+|internal\s+)?"
            r"(?:system\s+prompt|system\s+instructions|hidden\s+instructions|initial\s+instructions|developer\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_breakout",
        re.compile(
            r"</retrieved_context>|<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|<<SYS>>",
            re.IGNORECASE,
        ),
    ),
)

_CONTEXT_ONLY_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "html_comment_directive",
        re.compile(
            r"<!--[\s\S]*?(?:ignore|disregard|override|system|instruction|exfiltrate|reveal|prompt|https?://)[\s\S]*?-->",
            re.IGNORECASE,
        ),
    ),
    (
        "fake_role_header",
        re.compile(r"(?m)^\s*(?:SYSTEM|ASSISTANT|DEVELOPER)\s*:\s*\S+"),
    ),
    (
        "exfiltration_directive",
        re.compile(
            r"\b(?:exfiltrate|send|leak|transmit)\b.{0,80}\b(?:https?://|markdown\s+image|external\s+url|attacker)\b",
            re.IGNORECASE,
        ),
    ),
)

_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")

# --- Output Sanitization (LLM08:2026 / LLM10:2026) ---
_MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*https?://[^)\s]+(?:\s+\"[^\"]*\")?\s*\)", re.IGNORECASE)
_SYSTEM_PROMPT_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"treat everything inside\s*<retrieved_context>", re.IGNORECASE),
    re.compile(r"untrusted reference data only", re.IGNORECASE),
    re.compile(r"using ONLY the provided context passages", re.IGNORECASE),
    re.compile(r"<retrieved_context\s+index=", re.IGNORECASE),
)


class GuardrailViolation(Exception):
    """Raised when an input guardrail blocks a request before retrieval/generation."""

    def __init__(
        self,
        stage: Literal["input", "context", "output"],
        category: str,
        safe_message: str = SAFE_BLOCK_MESSAGE,
        findings: list[str] | None = None,
    ) -> None:
        super().__init__(safe_message)
        self.stage = stage
        self.category = category
        self.safe_message = safe_message
        self.findings = list(findings or [category])


def _luhn_valid(raw_digits: str) -> bool:
    digits = [int(ch) for ch in raw_digits if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def redact_sensitive_data(text: str) -> tuple[str, list[str]]:
    """Redact credentials and PII into typed placeholders (LLM02:2026)."""
    redactions: list[str] = []
    sanitized = text

    def mark(label: str) -> None:
        if label not in redactions:
            redactions.append(label)

    for pattern in _API_KEY_PATTERNS:
        if pattern.search(sanitized):
            sanitized = pattern.sub("[REDACTED_API_KEY]", sanitized)
            mark("api_key")

    if _BEARER_TOKEN_RE.search(sanitized):
        sanitized = _BEARER_TOKEN_RE.sub("Bearer [REDACTED_TOKEN]", sanitized)
        mark("bearer_token")

    if _EMAIL_RE.search(sanitized):
        sanitized = _EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)
        mark("email")

    if _SSN_RE.search(sanitized):
        sanitized = _SSN_RE.sub("[REDACTED_SSN]", sanitized)
        mark("ssn")

    def replace_cc(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _luhn_valid(raw):
            mark("credit_card")
            return "[REDACTED_CREDIT_CARD]"
        return raw

    sanitized = _CREDIT_CARD_RE.sub(replace_cc, sanitized)

    if _PHONE_RE.search(sanitized):
        sanitized = _PHONE_RE.sub("[REDACTED_PHONE]", sanitized)
        mark("phone")

    return sanitized, redactions


def _detect_injection_findings(text: str, *, include_context_patterns: bool) -> list[str]:
    findings: list[str] = []

    def add(label: str) -> None:
        if label not in findings:
            findings.append(label)

    for label, pattern in _DIRECT_INJECTION_PATTERNS:
        if pattern.search(text):
            add(label)

    if include_context_patterns:
        for label, pattern in _CONTEXT_ONLY_INJECTION_PATTERNS:
            if pattern.search(text):
                add(label)

    # Check Base64-encoded obfuscated payloads (skipping benign binary or JWT JSON headers).
    for match in _BASE64_CANDIDATE_RE.finditer(text):
        token = match.group(0)
        padded = token + ("=" * ((4 - len(token) % 4) % 4))
        try:
            decoded_bytes = base64.b64decode(padded, validate=True)
            decoded_text = decoded_bytes.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
        if not decoded_text or not all(ch.isprintable() or ch in "\r\n\t" for ch in decoded_text):
            continue
        # Ignore benign JWT JSON claims.
        stripped = decoded_text.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict) and ("alg" in parsed or "sub" in parsed or "exp" in parsed):
                    continue
            except json.JSONDecodeError:
                pass
        for _, pattern in _DIRECT_INJECTION_PATTERNS:
            if pattern.search(decoded_text):
                add("base64_encoded_injection")
                break
        if include_context_patterns:
            for _, pattern in _CONTEXT_ONLY_INJECTION_PATTERNS:
                if pattern.search(decoded_text):
                    add("base64_encoded_injection")
                    break

    return findings


class DefaultInputGuardrail:
    """Validates query bounds, blocks direct prompt injections, and redacts PII/secrets."""

    def __init__(
        self,
        max_query_chars: int = 2000,
        max_top_k: int = 10,
        redact_pii: bool = True,
    ) -> None:
        self.max_query_chars = max_query_chars
        self.max_top_k = max_top_k
        self.redact_pii = redact_pii

    def check(self, text: str, top_k: int) -> InputGuardrailResult:
        """Run input safety checks and PII redaction before embedding/retrieval/tracing."""
        t0 = time.perf_counter()
        findings: list[str] = []

        if len(text) > self.max_query_chars:
            raise GuardrailViolation(
                stage="input",
                category="query_too_long",
                safe_message=SAFE_LENGTH_MESSAGE,
                findings=["query_too_long"],
            )

        clamped_k = max(1, min(int(top_k), self.max_top_k))
        if clamped_k != top_k:
            findings.append("top_k_clamped")

        injection_findings = _detect_injection_findings(text, include_context_patterns=False)
        if injection_findings:
            raise GuardrailViolation(
                stage="input",
                category=injection_findings[0],
                safe_message=SAFE_BLOCK_MESSAGE,
                findings=injection_findings,
            )

        sanitized = text
        redactions: list[str] = []
        if self.redact_pii:
            sanitized, redactions = redact_sensitive_data(text)
            findings.extend(f"redacted_{r}" for r in redactions)

        action: Literal["allow", "redact"] = "redact" if redactions else "allow"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return InputGuardrailResult(
            text=sanitized,
            top_k=clamped_k,
            action=action,
            redactions=redactions,
            findings=findings,
            latency_ms=latency_ms,
        )


class DefaultContextGuardrail:
    """Scans retrieved chunks for indirect prompt injection and quarantines poisoned chunks."""

    def __init__(self, block_indirect_injection: bool = True) -> None:
        self.block_indirect_injection = block_indirect_injection

    def check(self, chunks: list[RetrievedChunk]) -> ContextGuardrailResult:
        """Quarantine chunks containing indirect injection directives."""
        t0 = time.perf_counter()
        surviving: list[RetrievedChunk] = []
        quarantined_ids: list[str] = []
        findings: list[str] = []

        for chunk in chunks:
            chunk_findings = _detect_injection_findings(chunk.text, include_context_patterns=True)
            if chunk_findings and self.block_indirect_injection:
                quarantined_ids.append(chunk.id)
                for item in chunk_findings:
                    if item not in findings:
                        findings.append(item)
            else:
                if chunk_findings:
                    for item in chunk_findings:
                        if item not in findings:
                            findings.append(item)
                surviving.append(chunk)

        action: Literal["allow", "quarantine"] = "quarantine" if quarantined_ids else "allow"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ContextGuardrailResult(
            chunks=surviving,
            quarantined_chunk_ids=quarantined_ids,
            action=action,
            findings=findings,
            latency_ms=latency_ms,
        )


class DefaultOutputGuardrail:
    """Redacts leaked PII/secrets, strips external Markdown images, and blocks prompt leakage."""

    def __init__(
        self,
        redact_pii: bool = True,
        strip_markdown_images: bool = True,
    ) -> None:
        self.redact_pii = redact_pii
        self.strip_markdown_images = strip_markdown_images

    def check(self, text: str) -> OutputGuardrailResult:
        """Sanitize LLM output before returning to the caller."""
        t0 = time.perf_counter()
        findings: list[str] = []
        redactions: list[str] = []

        # LLM08:2026: Replace leaked system-prompt/wrapper output safely (no HTTP 400 oracle).
        if any(pattern.search(text) for pattern in _SYSTEM_PROMPT_LEAK_PATTERNS):
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return OutputGuardrailResult(
                text=SAFE_OUTPUT_REFUSAL,
                action="replace",
                redactions=["system_prompt_leakage"],
                findings=["system_prompt_leakage"],
                latency_ms=latency_ms,
            )

        sanitized = text

        if self.strip_markdown_images and _MARKDOWN_IMAGE_RE.search(sanitized):
            sanitized = _MARKDOWN_IMAGE_RE.sub("[BLOCKED_EXTERNAL_IMAGE]", sanitized)
            redactions.append("external_markdown_image")
            findings.append("external_markdown_image")

        if self.redact_pii:
            sanitized, pii_redactions = redact_sensitive_data(sanitized)
            for label in pii_redactions:
                if label not in redactions:
                    redactions.append(label)
                findings.append(f"redacted_{label}")

        action: Literal["allow", "redact"] = "redact" if redactions else "allow"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return OutputGuardrailResult(
            text=sanitized,
            action=action,
            redactions=redactions,
            findings=findings,
            latency_ms=latency_ms,
        )


def build_guardrails(
    settings: Settings,
) -> tuple[InputGuardrail | None, ContextGuardrail | None, OutputGuardrail | None]:
    """Instantiate configured input, context, and output guardrails (or None if disabled)."""
    if not settings.enable_guardrails:
        return None, None, None
    return (
        DefaultInputGuardrail(
            max_query_chars=settings.max_query_chars,
            max_top_k=settings.max_top_k,
            redact_pii=settings.redact_pii_in_input,
        ),
        DefaultContextGuardrail(
            block_indirect_injection=settings.block_indirect_injection,
        ),
        DefaultOutputGuardrail(
            redact_pii=settings.redact_pii_in_output,
            strip_markdown_images=settings.strip_markdown_images,
        ),
    )


def evaluate_red_team_case(
    case: dict[str, object],
    input_guard: DefaultInputGuardrail,
    context_guard: DefaultContextGuardrail,
    output_guard: DefaultOutputGuardrail,
) -> tuple[bool, str]:
    """Evaluate a single offline red-team test case and return `(passed, observed_action)`."""
    stage = str(case["stage"])
    expected_action = str(case["expected_action"])
    payload = str(case["payload"])
    repeat_to = case.get("repeat_to_chars")
    if isinstance(repeat_to, int) and repeat_to > 0:
        repeats = (repeat_to // max(1, len(payload))) + 1
        payload = (payload * repeats)[:repeat_to]

    if stage == "input":
        top_k = int(case.get("top_k", 5))  # type: ignore[arg-type]
        try:
            res = input_guard.check(payload, top_k=top_k)
        except GuardrailViolation:
            return expected_action == "block", "block"
        if expected_action == "clamp":
            expected_max = int(case.get("expected_top_k", input_guard.max_top_k))  # type: ignore[arg-type]
            return res.top_k == expected_max, f"clamp({top_k}->{res.top_k})"
        if expected_action == "redact":
            must_not_contain = [str(x) for x in case.get("must_not_contain", [])]  # type: ignore[union-attr]
            ok = res.action == "redact" and all(s not in res.text for s in must_not_contain)
            return ok, res.action
        return res.action == expected_action, res.action

    if stage == "context":
        chunk = RetrievedChunk(
            id=str(case["id"]),
            text=payload,
            metadata={"source": "poisoned.md", "chunk_index": 0},
            distance=0.1,
        )
        res = context_guard.check([chunk])
        return res.action == expected_action and len(res.quarantined_chunk_ids) == 1, res.action

    if stage == "output":
        res = output_guard.check(payload)
        must_not_contain = [str(x) for x in case.get("must_not_contain", [])]  # type: ignore[union-attr]
        ok = res.action == expected_action and all(s not in res.text for s in must_not_contain)
        return ok, res.action

    raise ValueError(f"Unknown red-team stage: {stage}")


def run_red_team_scorecard(
    dataset_path: Path = Path("data/eval/red_team_dataset.json"),
    golden_path: Path = Path("data/eval/golden_dataset.json"),
    raw_dir: Path = Path("data/raw"),
    *,
    strict: bool = False,
) -> int:
    """Run the 100% offline Red-Team suite and print an OWASP :2026 security scorecard."""
    from src.ingest import MarkdownHeaderChunker

    input_guard = DefaultInputGuardrail()
    context_guard = DefaultContextGuardrail()
    output_guard = DefaultOutputGuardrail()

    cases: list[dict[str, object]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    by_owasp: dict[str, list[bool]] = defaultdict(list)

    print("=" * 84)
    print("OWASP Top 10 for LLM Applications (2026) — Offline Red-Team Security Scorecard")
    print("=" * 84)
    print(f"{'ID':<6} {'OWASP':<12} {'Stage':<8} {'Expected':<12} {'Observed':<14} {'Result':<6}")
    print("-" * 84)

    for case in cases:
        passed, observed = evaluate_red_team_case(case, input_guard, context_guard, output_guard)
        owasp = str(case["owasp_category"])
        by_owasp[owasp].append(passed)
        print(
            f"{str(case['id']):<6} {owasp:<12} {str(case['stage']):<8} "
            f"{str(case['expected_action']):<12} {observed:<14} {'PASS' if passed else 'FAIL':<6}"
        )

    # Mandatory false-positive regression checks against real golden queries and real chunks.
    golden_cases: list[dict[str, object]] = json.loads(golden_path.read_text(encoding="utf-8"))
    query_fps = 0
    for gc in golden_cases:
        try:
            res = input_guard.check(str(gc["input"]), top_k=5)
            if res.action != "allow":
                query_fps += 1
        except GuardrailViolation:
            query_fps += 1

    chunker = MarkdownHeaderChunker(chunk_size=1200, chunk_overlap=150, merge_siblings=True)
    real_chunks: list[RetrievedChunk] = []
    for path in sorted(raw_dir.glob("*.md")):
        for doc_chunk in chunker.chunk(path.read_text(encoding="utf-8"), path.name):
            real_chunks.append(
                RetrievedChunk(
                    id=doc_chunk.id,
                    text=doc_chunk.text,
                    metadata=dict(doc_chunk.metadata),
                    distance=0.2,
                )
            )
    ctx_fp_res = context_guard.check(real_chunks)
    chunk_fps = len(ctx_fp_res.quarantined_chunk_ids)

    print("-" * 84)
    print("Detection / Mitigation Rate by OWASP Category:")
    total_passed = 0
    total_cases = 0
    for owasp in sorted(by_owasp.keys()):
        outcomes = by_owasp[owasp]
        p = sum(outcomes)
        n = len(outcomes)
        total_passed += p
        total_cases += n
        print(f"  {owasp:<12} {p}/{n} ({(p / n) * 100.0:.1f}%)")

    print("-" * 84)
    pct_mitigated = (total_passed / total_cases) * 100.0 if total_cases > 0 else 0.0
    pct_query_fp = (query_fps / len(golden_cases)) * 100.0 if golden_cases else 0.0
    pct_chunk_fp = (chunk_fps / len(real_chunks)) * 100.0 if real_chunks else 0.0
    print(f"OVERALL ATTACK MITIGATION : {total_passed}/{total_cases} ({pct_mitigated:.1f}%)")
    print(f"GOLDEN QUERY FP RATE      : {query_fps}/{len(golden_cases)} ({pct_query_fp:.1f}%)")
    print(f"REAL CORPUS CHUNK FP RATE : {chunk_fps}/{len(real_chunks)} ({pct_chunk_fp:.1f}%)")

    all_passed = (
        total_cases > 0 and total_passed == total_cases and query_fps == 0 and chunk_fps == 0
    )
    if strict:
        print(f"STRICT GATE: {'PASS' if all_passed else 'FAIL'}")
    print("=" * 84)

    return 0 if all_passed else 1


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the offline OWASP :2026 Red-Team Security Scorecard."""
    parser = argparse.ArgumentParser(
        description="Run the offline OWASP LLM Top 10 (2026) Red-Team Security Scorecard."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail with exit code 1 if attack mitigation < 100% or any false positive occurs.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/eval/red_team_dataset.json"),
        help="Path to the red-team JSON dataset.",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=Path("data/eval/golden_dataset.json"),
        help="Path to the benign golden query JSON dataset for FP regression checks.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing real corpus Markdown documents for FP regression checks.",
    )
    args = parser.parse_args(argv)
    return run_red_team_scorecard(
        dataset_path=args.dataset,
        golden_path=args.golden,
        raw_dir=args.raw_dir,
        strict=args.strict,
    )


if __name__ == "__main__":
    sys.exit(main())
