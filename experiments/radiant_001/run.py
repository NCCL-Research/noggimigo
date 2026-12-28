
"""Run Noggimigo's Socratic tutor against the RADIANT-Reasoning v0.2 draft.

This experiment evaluates learner-facing tutoring behavior, not diagnostic accuracy.
Reference labels and rationales are deliberately never sent to the model.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def ensure_repository_root_on_path() -> None:
    """Make the local package importable when this file is run by path."""
    root = str(REPOSITORY_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


# Running the script by path sets sys.path[0] to its experiment directory.
ensure_repository_root_on_path()

DATASET_URL = (
    "https://huggingface.co/datasets/Noggin-Labs/RADIANT-Reasoning/"
    "resolve/c6406fd7984fd5cb325591ee8d72adc10839dff8/"
    "data/pilot_v0.2_draft.jsonl"
)
PROMPT_VERSION = "radiant-001-socratic-v1"
DEFAULT_MODEL = "noggimigo:latest"
DEFAULT_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
TEMPERATURE = 0


def sha256_bytes(payload: bytes) -> str:
    """Return the SHA-256 digest of exact bytes."""
    return hashlib.sha256(payload).hexdigest()


def canonical_json_sha256(value: Any) -> str:
    """Hash a JSON-compatible value using a stable serialization."""
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def parse_dataset(payload: bytes) -> list[dict[str, Any]]:
    """Parse and validate the fields consumed by this experiment."""
    text = payload.decode("utf-8")
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()

    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON on dataset line {line_number}"
            ) from exc

        if not isinstance(case, dict):
            raise ValueError(f"Dataset line {line_number} is not an object")

        case_id = case.get("example_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(
                f"Dataset line {line_number} has no example_id"
            )
        if case_id in seen:
            raise ValueError(f"Duplicate example_id: {case_id}")
        if not isinstance(case.get("problem"), str):
            raise ValueError(f"{case_id}: problem must be a string")

        work = case.get("student_work")
        if not isinstance(work, list) or not all(
            isinstance(step, str) for step in work
        ):
            raise ValueError(
                f"{case_id}: student_work must be a list of strings"
            )

        explanation = case.get("student_explanation")
        if explanation is not None and not isinstance(explanation, str):
            raise ValueError(
                f"{case_id}: student_explanation must be a string or null"
            )

        seen.add(case_id)
        cases.append(case)

    if not cases:
        raise ValueError("The dataset contained no cases")

    return cases


def fetch_dataset(
    url: str = DATASET_URL, timeout: float = 30.0
) -> tuple[list[dict[str, Any]], bytes]:
    """Fetch the exact dataset bytes and return parsed cases plus those bytes."""
    request = Request(
        url, headers={"User-Agent": "Noggimigo-RADIANT-001/1.0"}
    )
    with urlopen(request, timeout=timeout) as response:
        payload = response.read()
    return parse_dataset(payload), payload


def load_cases(
    url: str = DATASET_URL, timeout: float = 30.0
) -> list[dict[str, Any]]:
    """Backward-compatible dataset loader."""
    cases, _ = fetch_dataset(url, timeout)
    return cases


def build_case_input(case: dict[str, Any]) -> dict[str, Any]:
    """Construct a tutor turn without exposing reference annotations or answers."""
    case_id = case["example_id"]
    problem = case["problem"].strip()
    steps = case["student_work"]
    explanation = case.get("student_explanation")

    if steps:
        learner_response = "\n".join(
            f"Step {index}: {step}"
            for index, step in enumerate(steps, start=1)
        )
    else:
        learner_response = "The learner has not shown any working."

    if explanation:
        learner_response += "\nLearner explanation: " + explanation.strip()

    prompt = (
        f"Problem: {problem}\n"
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


def _get_json(
    base_url: str, endpoint: str, timeout: float
) -> dict[str, Any]:
    request = Request(base_url.rstrip("/") + endpoint)
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))

    if not isinstance(payload, dict):
        raise RuntimeError(
            f"Ollama {endpoint} response must be a JSON object."
        )

    return payload


def get_ollama_metadata(
    base_url: str, model: str, timeout: float = 10.0
) -> dict[str, Any]:
    """Verify the exact installed model and capture server/model provenance."""
    try:
        version_payload = _get_json(base_url, "/api/version", timeout)
        tags_payload = _get_json(base_url, "/api/tags", timeout)
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Cannot retrieve Ollama version/model metadata. "
            "Start the local Ollama service and retry."
        ) from exc

    models = tags_payload.get("models", [])
    matches = [
        item for item in models
        if isinstance(item, dict)
        and model in {item.get("name"), item.get("model")}
    ]

    if not matches:
        available = sorted(
            item.get("name", item.get("model", "unknown"))
            for item in models
            if isinstance(item, dict)
        )
        raise RuntimeError(
            f"Model tag '{model}' is not installed in Ollama. "
            f"Available tags: {', '.join(available) or 'none'}"
        )

    selected = matches[0]
    details = selected.get("details")

    return {
        "server_version": version_payload.get("version"),
        "model": {
            "requested_tag": model,
            "name": selected.get("name"),
            "model": selected.get("model"),
            "digest": selected.get("digest"),
            "size_bytes": selected.get("size"),
            "modified_at": selected.get("modified_at"),
            "details": details if isinstance(details, dict) else {},
        },
    }


def get_code_provenance() -> dict[str, Any]:
    """Capture the checkout commit and whether tracked/untracked files are dirty."""
    repository_root = REPOSITORY_ROOT

    try:
        commit = subprocess.run(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()

        status = subprocess.run(
            ["git", "-C", str(repository_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout

        return {
            "commit": commit,
            "working_tree_dirty": bool(status.strip()),
        }
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "working_tree_dirty": None}


def get_package_versions() -> dict[str, str | None]:
    """Capture relevant installed package versions without requiring optional packages."""
    versions: dict[str, str | None] = {}

    for package in ("noggimigo", "ollama", "numpy", "pydantic"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    return versions


def run_case(
    case: dict[str, Any], tutor: Any, model: str
) -> dict[str, Any]:
    """Run one case and retain exact model inputs and unmodified API response."""
    inputs = build_case_input(case)

    model_inputs = {
        key: inputs[key]
        for key in (
            "prompt",
            "learner_response",
            "subject",
            "level",
            "lesson_context",
            "deterministic_feedback",
        )
    }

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
        "input_sha256": canonical_json_sha256(model_inputs),
        "model_input": model_inputs,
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
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--case-id",
        type=str,
        default=None,
        help="Run exactly one dataset case by its example_id.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.case_id is not None and not args.case_id.strip():
        parser.error("--case-id cannot be empty")
    if args.case_id is not None and args.limit is not None:
        parser.error("--case-id and --limit cannot be used together")

    try:
        cases, dataset_bytes = fetch_dataset(
            args.dataset_url, timeout=min(args.timeout, 30.0)
        )
        ollama_metadata = get_ollama_metadata(
            args.base_url, args.model, timeout=min(args.timeout, 10.0)
        )

        # Import only after dataset and local-runtime preflight succeed.
        from noggimigo.ollama_provider import OllamaLocalTutor

        tutor = OllamaLocalTutor(
            model=args.model,
            base_url=args.base_url,
            timeout=args.timeout,
            max_new_tokens=args.max_new_tokens,
        )
    except Exception as exc:
        print(
            f"Preflight failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2

    if args.case_id is not None:
        cases = [
            case for case in cases
            if case["example_id"] == args.case_id
        ]
        if not cases:
            print(
                f"Case ID '{args.case_id}' was not found in the dataset.",
                file=sys.stderr,
            )
            return 2
    elif args.limit is not None:
        cases = cases[: args.limit]

    case_inputs = [build_case_input(case) for case in cases]
    input_manifest = [
        {
            "case_id": item["case_id"],
            "input_sha256": canonical_json_sha256({
                key: item[key]
                for key in (
                    "prompt",
                    "learner_response",
                    "subject",
                    "level",
                    "lesson_context",
                    "deterministic_feedback",
                )
            }),
        }
        for item in case_inputs
    ]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = (
        args.output
        or Path("outputs") / f"radiant-001-{timestamp}.jsonl"
    )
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
        print(
            f"[{index}/{len(cases)}] "
            f"{case['example_id']}: {row['status']}"
        )

    output_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )

    latencies = [
        row["latency_seconds"]
        for row in rows
        if row["status"] == "generated"
    ]

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "RADIANT-001",
        "selection": {
            "case_id": args.case_id,
            "limit": args.limit,
        },
        "dataset": {
            "url": args.dataset_url,
            "sha256": sha256_bytes(dataset_bytes),
            "source_record_count": len(parse_dataset(dataset_bytes)),
            "evaluated_record_count": len(cases),
            "case_ids": [case["example_id"] for case in cases],
        },
        "prompt": {
            "version": PROMPT_VERSION,
            "input_manifest_sha256": canonical_json_sha256(input_manifest),
            "input_manifest": input_manifest,
        },
        "model_runtime": ollama_metadata,
        "generation": {
            "temperature": TEMPERATURE,
            "max_new_tokens": args.max_new_tokens,
            "stream": False,
            "format": "json",
            "timeout_seconds": args.timeout,
        },
        "code": get_code_provenance(),
        "environment": {
            "python_version": sys.version,
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "package_versions": get_package_versions(),
        },
        "generated": sum(
            row["status"] == "generated" for row in rows
        ),
        "errors": sum(
            row["status"] == "error" for row in rows
        ),
        "median_latency_seconds": (
            statistics.median(latencies) if latencies else None
        ),
        "outputs": str(output_path),
        "automatic_quality_score": None,
        "note": (
            "No diagnostic labels, rationales, or reference questions were sent to the model. "
            "Generated tutor turns require blinded human review; this run does not establish "
            "diagnostic accuracy or educational effectiveness. Exact model inputs and raw "
            "Ollama API responses are retained for audit. Dataset and input hashes identify "
            "the exact bytes and serialized inputs used in this run."
        ),
    }

    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
