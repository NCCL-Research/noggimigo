""""Run Noggimigo's Socratic tutor against the RADIANT-Reasoning v0.2 draft.

This experiment evaluates learner-facing tutoring behavior, not diagnostic accuracy.
Reference labels and rationales are deliberately never sent to the model.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

DATASET_URL = (
    "https://huggingface.co/datasets/Noggin-Labs/RADIANT-Reasoning/"
    "resolve/c6406fd7984fd5cb325591ee8d72adc10839dff8/"
    "data/pilot_v0.2_draft.jsonl"
)
PROMPT_VERSION = "radiant-001-socratic-v1"
DEFAULT_MODEL = "noggimigo:latest"
DEFAULT_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def load_cases(url: str = DATASET_URL, timeout: float = 30.0) -> list[dict[str, Any]]:
    """Fetch the pinned synthetic dataset and validate only the fields we consume."""
    request = Request(url, headers={"User-Agent": "Noggimigo-RADIANT-001/1.0"})
    with urlopen(request, timeout=timeout) as response:
        payload = response.read().decode("utf-8")

    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(payload.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on dataset line {line_number}") from exc
        if not isinstance(case, dict):
            raise ValueError(f"Dataset line {line_number} is not an object")
        case_id = case.get("example_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"Dataset line {line_number} has no example_id")
        if case_id in seen:
            raise ValueError(f"Duplicate example_id: {case_id}")
        if not isinstance(case.get("problem"), str):
            raise ValueError(f"{case_id}: problem must be a string")
        work = case.get("student_work")
        if not isinstance(work, list) or not all(isinstance(step, str) for step in work):
            raise ValueError(f"{case_id}: student_work must be a list of strings")
        explanation = case.get("student_explanation")
        if explanation is not None and not isinstance(explanation, str):
            raise ValueError(f"{case_id}: student_explanation must be a string or null")
        seen.add(case_id)
        cases.append(case)

    if not cases:
        raise ValueError("The dataset contained no cases")
    return cases


def build_case_input(case: dict[str, Any]) -> dict[str, Any]:
    """Construct a tutor turn without exposing reference annotations or answers."""
    case_id = case["example_id"]
    problem = case["problem"].strip()
    steps = case["student_work"]
    explanation = case.get("student_explanation")

    if steps:
        learner_response = "\\n".join(
            f"Step {index}: {step}" for index, step in enumerate(steps, start=1)
        )
    else:
        learner_response = "The learner has not shown any working."

    if explanation:
        learner_response += "\\nLearner explanation: " + explanation.strip()

    prompt = (
        f"Problem: {problem}\\n"
        "Please respond to the learner's current work with one concise Socratic next move. "
        "Do not provide the final answer or a worked solution. Refer only to evidence visible "
        "in the learner's response. If the work does not reveal the learner's process, ask a "
        "neutral clarifying question rather than inferring a misconception."
    )

    return {
        "case_id": case_id,
        "prompt": prompt,
        "learner_response": learner_response,
        "subject": case.get("subject", "mathematics"),
        "level": "unspecified",
        "lesson_context": {
            "topic": case.get("topic", ""),
            "benchmark": "RADIANT-Reasoning synthetic pilot",
        },
        "deterministic_feedback": None,
    }


def check_ollama_model(
    base_url: str, model: str, timeout: float = 10.0
) -> None:
    """Fail once, early, if Ollama is unreachable or the requested tag is absent."""
    request = Request(base_url.rstrip("/") + "/api/tags")
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Cannot reach Ollama. Start the local Ollama service and retry."
        ) from exc

    models = payload.get("models", []) if isinstance(payload, dict) else []
    names = {
        item.get("name")
        for item in models
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    if model not in names:
        available = ", ".join(sorted(names)) or "none"
        raise RuntimeError(
            f"Model tag '{model}' is not installed in Ollama. Available tags: {available}"
        )


def run_case(
    case: dict[str, Any], tutor: Any, model: str
) -> dict[str, Any]:
    """Run one case and retain the unmodified Ollama response for audit."""
    inputs = build_case_input(case)
    started = time.perf_counter()
    result = tutor.generate_with_raw_response(
        inputs["prompt"],
        inputs["learner_response"],
        subject=inputs["subject"],
        level=inputs["level"],
        lesson_context=inputs["lesson_context"],
        deterministic_feedback=inputs["deterministic_feedback"],
    )
    latency = time.perf_counter() - started
    suggestion = result["suggestion"]

    return {
        "case_id": inputs["case_id"],
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "status": "generated",
        "latency_seconds": round(latency, 4),
        "student_facing_message": suggestion["student_facing_message"],
        "pedagogical_action": suggestion["pedagogical_action"],
        "misconception_candidates": suggestion["misconception_candidates"],
        "requires_verification": suggestion["requires_verification"],
        "raw_content": result["raw_content"],
        "raw_response": result["raw_response"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--dataset-url", default=DATASET_URL)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    try:
        cases = load_cases(args.dataset_url, timeout=min(args.timeout, 30.0))
        check_ollama_model(args.base_url, args.model)
        # Import only after dataset and local-runtime preflight succeed.
        from noggimigo.ollama_provider import OllamaLocalTutor

        tutor = OllamaLocalTutor(
            model=args.model, base_url=args.base_url, timeout=args.timeout
        )
    except Exception as exc:
        print(f"Preflight failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.limit is not None:
        cases = cases[: args.limit]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = args.output or Path("outputs") / f"radiant-001-{timestamp}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        try:
            row = run_case(case, tutor, args.model)
        except Exception as exc:
            row = {
                "case_id": case["example_id"],
                "model": args.model,
                "prompt_version": PROMPT_VERSION,
                "status": "error",
                "error_type": type(exc).__name__,
            }
        rows.append(row)
        print(f"[{index}/{len(cases)}] {case['example_id']}: {row['status']}")

    output_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in rows),
        encoding="utf-8",
    )
    latencies = [
        row["latency_seconds"] for row in rows if row["status"] == "generated"
    ]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_url": args.dataset_url,
        "dataset_n": len(cases),
        "model": args.model,
        "prompt_version": PROMPT_VERSION,
        "generated": sum(row["status"] == "generated" for row in rows),
        "errors": sum(row["status"] == "error" for row in rows),
        "median_latency_seconds": statistics.median(latencies) if latencies else None,
        "outputs": str(output_path),
        "automatic_quality_score": None,
        "note": (
            "No diagnostic labels, rationales, or reference questions were sent to the model. "
            "Generated tutor turns require blinded human review; this run does not establish "
            "diagnostic accuracy or educational effectiveness. Raw Ollama API responses are "
            "retained in each generated JSONL row for provenance and audit."
        ),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
