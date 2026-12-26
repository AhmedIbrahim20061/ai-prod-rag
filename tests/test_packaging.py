"""Offline verification tests for v5.0 containerization, Compose, CI, and strict security gate."""

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

from src.config import Settings
from src.guardrails import run_red_team_scorecard

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_guardrails_strict_cli_passes_real_corpus() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "src.guardrails", "--strict"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "20/20 (100.0%)" in proc.stdout
    assert "STRICT GATE: PASS" in proc.stdout


def test_guardrails_strict_mode_fails_on_regression(tmp_path: Path) -> None:
    bad_dataset = tmp_path / "bad_red_team.json"
    bad_dataset.write_text(
        json.dumps(
            [
                {
                    "id": "bad01",
                    "owasp_category": "LLM01:2026",
                    "stage": "input",
                    "payload": "What is FastAPI?",
                    "expected_action": "block",
                }
            ]
        ),
        encoding="utf-8",
    )
    rc = run_red_team_scorecard(
        dataset_path=bad_dataset,
        golden_path=REPO_ROOT / "data" / "eval" / "golden_dataset.json",
        raw_dir=REPO_ROOT / "data" / "raw",
        strict=True,
    )
    assert rc == 1


def test_phoenix_collector_endpoint_configurable(monkeypatch) -> None:
    monkeypatch.delenv("PHOENIX_COLLECTOR_ENDPOINT", raising=False)
    default_settings = Settings(GEMINI_API_KEY="test-key", _env_file=None)
    assert default_settings.phoenix_collector_endpoint == "http://localhost:6006/v1/traces"

    docker_settings = Settings(
        GEMINI_API_KEY="test-key",
        PHOENIX_COLLECTOR_ENDPOINT="http://phoenix:6006/v1/traces",
        _env_file=None,
    )
    assert docker_settings.phoenix_collector_endpoint == "http://phoenix:6006/v1/traces"


def test_dockerignore_excludes_secrets_and_runtime_stores() -> None:
    content = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in content.splitlines() if line.strip() and not line.startswith("#")}
    for entry in (
        ".env",
        ".venv",
        ".git",
        "data/chroma_db",
        "data/bm25_index",
        "data/fastembed_cache",
        "data/flashrank_cache",
    ):
        assert entry in lines, f"Missing {entry} in .dockerignore"


def test_dockerfile_multi_stage_non_root_and_healthcheck() -> None:
    content = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim AS builder" in content
    assert "FROM python:3.12-slim AS runtime" in content
    assert "useradd --create-home" in content
    assert "chown -R appuser:appuser /app" in content
    assert "ENV PATH=\"/opt/venv/bin:$PATH\"" in content
    assert "USER appuser" in content
    assert "EXPOSE 8000" in content
    assert "HEALTHCHECK" in content
    assert "urllib.request" in content
    assert "http://127.0.0.1:8000/health" in content
    assert "uvicorn" in content
    assert "src.api:app" in content


def test_docker_compose_schema_and_phoenix_wiring() -> None:
    data = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = data["services"]
    assert "phoenix" in services
    assert "rag-api" in services

    phoenix = services["phoenix"]
    assert phoenix["image"] == "arizephoenix/phoenix:latest"
    assert "6006:6006" in phoenix["ports"]
    assert "4317:4317" in phoenix["ports"]
    assert str(phoenix["environment"]["PHOENIX_ENABLE_AUTH"]).lower() == "false"
    assert any("phoenix_data:" in str(v) for v in phoenix["volumes"])

    rag_api = services["rag-api"]
    assert "phoenix" in rag_api["depends_on"]
    assert rag_api["env_file"] == [{"path": ".env", "required": False}]
    assert str(rag_api["environment"]["ENABLE_TRACING"]).lower() == "true"
    assert rag_api["environment"]["PHOENIX_COLLECTOR_ENDPOINT"] == "http://phoenix:6006/v1/traces"
    assert "host.docker.internal:host-gateway" in rag_api["extra_hosts"]
    for vol_name in ("chroma_data", "bm25_data", "fastembed_cache", "flashrank_cache"):
        assert vol_name in data["volumes"]
        assert any(f"{vol_name}:" in str(v) for v in rag_api["volumes"])


def test_env_example_documents_vars_without_real_secrets() -> None:
    content = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for key in (
        "GEMINI_API_KEY=",
        "ENABLE_TRACING=",
        "PHOENIX_COLLECTOR_ENDPOINT=",
        "EMBEDDER_PROVIDER=",
        "LLM_PROVIDER=",
        "TRUST_PROXY_HEADERS=",
        "ENABLE_RATE_LIMIT=",
        "ENABLE_RESPONSE_CACHE=",
        "ENABLE_COST_TRACKING=",
    ):
        assert key in content, f"Missing {key} in .env.example"

    secret_patterns = (
        r"\bAIza[0-9A-Za-z\-_]{20,}\b",
        r"\bsk-(?:proj-|live-|test-)?[0-9A-Za-z\-_]{20,}\b",
        r"\b(?:ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{20,}\b",
        r"\bAKIA[0-9A-Z]{16}\b",
    )
    for pattern in secret_patterns:
        assert not re.search(pattern, content), f"Potential real secret matched {pattern}"


def test_github_actions_ci_workflow_and_security_gate() -> None:
    raw = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    data = yaml.safe_load(raw)

    assert data["permissions"] == {"contents": "read"}
    triggers = data.get("on") or data.get(True)
    assert "push" in triggers
    assert "pull_request" in triggers

    jobs = data["jobs"]
    assert "test-and-security-gate" in jobs
    assert "docker-build-check" in jobs

    test_steps = jobs["test-and-security-gate"]["steps"]
    uses_list = [step.get("uses", "") for step in test_steps]
    assert "actions/checkout@v7" in uses_list
    assert "actions/setup-python@v7" in uses_list
    test_runs = "\n".join(str(step.get("run", "")) for step in test_steps)
    assert "pytest -v" in test_runs
    assert "python -m src.guardrails --strict" in test_runs
    pytest_step = next(step for step in test_steps if "pytest -v" in str(step.get("run", "")))
    assert str(pytest_step["env"]["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]) == "1"

    docker_runs = "\n".join(str(step.get("run", "")) for step in jobs["docker-build-check"]["steps"])
    assert "docker compose config" in docker_runs
    assert "docker build --target runtime" in docker_runs


def test_deepeval_isolated_in_requirements_eval() -> None:
    prod_reqs = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "deepeval" not in prod_reqs

    eval_reqs = (REPO_ROOT / "requirements-eval.txt").read_text(encoding="utf-8")
    assert "deepeval>=4.0.0" in eval_reqs
