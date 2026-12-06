"""Run the NGM-EXP-003 synthetic misconception-localization pilot."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from noggimigo.hf_provider import build_messages as build_tutor_messages
from noggimigo.hf_provider import parse_model_output

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "cases.jsonl"
OUT = ROOT / "outputs"
LABELS = {
    "correct_reasoning", "inverse_operation_error", "sign_preservation_error",
    "shaded_unshaded_confusion", "componentwise_fraction_addition",
    "denominator_as_quantity_error", "operation_order_error",
    "insufficient_reasoning", "unknown",
}


def load_cases():
    cases = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs")
    for case in cases:
        if case["expected_label"] not in LABELS:
            raise ValueError(f"Unknown target label in {case['id']}")
        required = {"problem", "student_response", "final_answer", "reference_answer", "rationale"}
        if not required.issubset(case):
            raise ValueError(f"Missing fields in {case['id']}")
    return cases


def answer_only(case):
    """Final-answer baseline: correctness only, never a misconception label."""
    normalise = lambda value: " ".join(value.casefold().split())
    if normalise(case["final_answer"]) == normalise(case["reference_answer"]):
        return "correct_reasoning"
    return "unknown"


def build_messages(case, structured):
    system = (
        "Diagnose a synthetic learner response. Never infer a misconception from the final "
        "answer alone. Use only the supplied work. If the reasoning is not established, choose "
        "insufficient_reasoning or unknown. Do not reveal the answer. "
    )
    if structured:
        system += (
            "Return only JSON with keys predicted_label, evidence_quote, confidence, abstain. "
            "predicted_label must be one of: " + ", ".join(sorted(LABELS)) + ". "
            "Quote the shortest exact phrase supporting the diagnosis. Confidence is 0 to 1."
        )
    else:
        system += (
            "Respond with exactly one label from this set and no other text: "
            + ", ".join(sorted(LABELS)) + "."
        )
    user = (
        f"Problem: {case['problem']}\nStudent response: {case['student_response']}\n"
        f"Final answer: {case['final_answer']}\nIdentify the most defensible reasoning diagnosis."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_ordinary_messages(case):
    """Use Noggimigo's existing tutor prompt, with no diagnostic-label instruction."""
    return build_tutor_messages(
        case["problem"], case["student_response"], subject="mathematics",
        level="unspecified", lesson_context={}, deterministic_feedback=None,
    )


def ollama_chat(model, messages, timeout, structured):
    body = {
        "model": model, "messages": messages, "stream": False,
        "options": {"temperature": 0},
    }
    if structured:
        body["format"] = "json"
    request = Request(
        os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/api/chat",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload["message"]["content"]


def ordinary_prediction(case, model, timeout):
    started = time.perf_counter()
    raw = ollama_chat(model, build_ordinary_messages(case), timeout, structured=True)
    latency = time.perf_counter() - started
    try:
        parsed = parse_model_output(raw)
        error = None
    except ValueError as exc:
        parsed, error = None, str(exc)
    return {
        "raw_output": raw, "parsed_output": parsed, "prediction": None,
        "scored": False, "manual_coding_required": True,
        "latency_seconds": round(latency, 4), "parse_error": error,
    }


def model_prediction(case, model, structured, timeout):
    started = time.perf_counter()
    raw = ollama_chat(model, build_messages(case, structured), timeout, structured)
    latency = time.perf_counter() - started
    try:
        if structured:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("structured output must be a JSON object")
            label = parsed.get("predicted_label")
            raw_confidence = parsed.get("confidence")
            quote = parsed.get("evidence_quote")
            abstain = parsed.get("abstain")
            if not isinstance(label, str):
                raise ValueError("predicted_label must be a string")
            if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float)):
                raise ValueError("confidence must be a number")
            confidence = float(raw_confidence)
            if not 0 <= confidence <= 1:
                raise ValueError("confidence outside [0, 1]")
            if not isinstance(quote, str):
                raise ValueError("evidence_quote must be a string")
            if quote and quote not in case["student_response"]:
                raise ValueError("evidence_quote must be an exact substring of the student response")
            if not isinstance(abstain, bool):
                raise ValueError("abstain must be a boolean")
        else:
            label, confidence, quote = raw.strip().casefold(), None, ""
            abstain = label in {"unknown", "insufficient_reasoning"}
        if label not in LABELS:
            raise ValueError("prediction outside allowed label set")
        return {"raw_output": raw, "prediction": label, "evidence_quote": quote,
                "confidence": confidence, "abstain": abstain, "scored": True,
                "latency_seconds": round(latency, 4), "parse_error": None}
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return {"raw_output": raw, "prediction": "unknown", "evidence_quote": "",
                "confidence": None, "abstain": True, "scored": True,
                "latency_seconds": round(latency, 4), "parse_error": str(exc)}


def summarize(rows):
    scored = [row for row in rows if row.get("scored", True)]
    n = len(scored)
    correct = sum(row["prediction"] == row["expected_label"] for row in scored)
    return {
        "n_attempted": len(rows), "n_scored": n, "exact_matches": correct,
        "accuracy": correct / n if n else None,
        "abstentions": sum(bool(row.get("abstain")) for row in scored),
        "parse_failures": sum(bool(row.get("parse_error")) for row in rows),
        "manual_coding_required": sum(bool(row.get("manual_coding_required")) for row in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Local Ollama model tag")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    if not args.baseline_only and not args.model:
        parser.error("provide --model or --baseline-only")
    cases = load_cases()
    OUT.mkdir(exist_ok=True)
    all_rows = []
    for case in cases:
        prediction = answer_only(case)
        all_rows.append({
            "case_id": case["id"], "condition": "answer_only",
            "expected_label": case["expected_label"], "prediction": prediction,
            "abstain": prediction == "unknown", "scored": True, "parse_error": None,
        })
    if args.model:
        for case in cases:
            try:
                ordinary = ordinary_prediction(case, args.model, args.timeout)
            except Exception as exc:
                ordinary = {
                    "raw_output": None, "parsed_output": None, "prediction": None,
                    "scored": False, "manual_coding_required": True,
                    "latency_seconds": None, "parse_error": f"{type(exc).__name__}: {exc}",
                }
            all_rows.append({
                "case_id": case["id"], "condition": "ollama_ordinary_tutor",
                "expected_label": case["expected_label"], **ordinary,
            })
            for structured in (False, True):
                condition = "ollama_structured" if structured else "ollama_label_only"
                try:
                    pred = model_prediction(case, args.model, structured, args.timeout)
                except Exception as exc:
                    pred = {"raw_output": None, "prediction": "unknown", "evidence_quote": "",
                            "confidence": None, "abstain": True, "scored": True,
                            "latency_seconds": None, "parse_error": f"{type(exc).__name__}: {exc}"}
                all_rows.append({
                    "case_id": case["id"], "condition": condition,
                    "expected_label": case["expected_label"], **pred,
                })
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_path = OUT / f"predictions-{stamp}.jsonl"
    raw_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_rows), encoding="utf-8")
    summaries = {}
    for condition in sorted({row["condition"] for row in all_rows}):
        rows = [row for row in all_rows if row["condition"] == condition]
        summaries[condition] = summarize(rows)
        latencies = [r["latency_seconds"] for r in rows if r.get("latency_seconds") is not None]
        if latencies:
            summaries[condition]["median_latency_seconds"] = statistics.median(latencies)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(), "model": args.model,
        "dataset_n": len(cases), "synthetic_data": True, "conditions": summaries,
        "raw_predictions": raw_path.name,
    }
    (OUT / f"summary-{stamp}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
