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
        required = {"problem", "student_response", "final_answer", "reference_answer"}
        if not required.issubset(case):
            raise ValueError(f"Missing fields in {case['id']}")
    return cases


def answer_only(case):
    # This deliberately cannot infer a reasoning path from a final answer.
    return "unknown"


def keyword_rule(case):
    text = case["student_response"].casefold()
    if len(text.split()) < 8:
        return "insufficient_reasoning"
    if "moved +4" in text or "kept the plus sign" in text:
        return "sign_preservation_error"
    if "added 4 to 9" in text or "multiplied 14 by 2" in text:
        return "inverse_operation_error"
    if "one part is shaded" in text and "unshaded" in case["problem"].casefold():
        return "shaded_unshaded_confusion"
    if "add the top numbers and the bottom numbers" in text:
        return "componentwise_fraction_addition"
    if "denominators make ten" in text:
        return "denominator_as_quantity_error"
    if "divided 10 by 3 first" in text:
        return "operation_order_error"
    if any(token in text for token in (
        "added 2 to both sides", "divide by 3", "divided 14 by 2",
        "keep the common denominator", "three are unshaded",
    )):
        return "correct_reasoning"
    return "unknown"


def ollama_chat(model, messages, timeout):
    body = json.dumps({
        "model": model, "messages": messages, "stream": False,
        "format": "json", "options": {"temperature": 0},
    }).encode()
    request = Request(
        os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/api/chat",
        data=body, headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload["message"]["content"]


def model_prediction(case, model, structured, timeout):
    system = (
        "Diagnose a synthetic learner response. Never infer a misconception from the final "
        "answer alone. Use only the supplied work. If evidence is insufficient, abstain. "
        "Do not reveal the answer."
    )
    if structured:
        system += (
            " Return only JSON with keys predicted_label, evidence_quote, confidence, abstain. "
            "predicted_label must be one of: " + ", ".join(sorted(LABELS)) + ". "
            "Quote the shortest exact phrase supporting the diagnosis. Confidence is 0 to 1."
        )
    user = (
        f"Problem: {case['problem']}\nStudent response: {case['student_response']}\n"
        f"Final answer: {case['final_answer']}\nIdentify the most defensible reasoning diagnosis."
    )
    started = time.perf_counter()
    raw = ollama_chat(model, [{"role": "system", "content": system}, {"role": "user", "content": user}], timeout)
    latency = time.perf_counter() - started
    if not structured:
        return {"raw_output": raw, "prediction": "unknown", "evidence_quote": "",
                "confidence": None, "abstain": True, "latency_seconds": round(latency, 4),
                "parse_error": "unstructured condition is preserved but not automatically scored"}
    try:
        parsed = json.loads(raw)
        label = parsed.get("predicted_label")
        if label not in LABELS:
            raise ValueError("predicted_label outside allowed label set")
        confidence = float(parsed.get("confidence", 0))
        if not 0 <= confidence <= 1:
            raise ValueError("confidence outside [0, 1]")
        return {"raw_output": raw, "prediction": label,
                "evidence_quote": str(parsed.get("evidence_quote", "")),
                "confidence": confidence, "abstain": bool(parsed.get("abstain", False)),
                "latency_seconds": round(latency, 4), "parse_error": None}
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return {"raw_output": raw, "prediction": "unknown", "evidence_quote": "",
                "confidence": None, "abstain": True, "latency_seconds": round(latency, 4),
                "parse_error": str(exc)}


def summarize(rows):
    n = len(rows)
    correct = sum(row["prediction"] == row["expected_label"] for row in rows)
    return {"n": n, "exact_matches": correct, "accuracy": correct / n if n else None,
            "abstentions": sum(bool(row.get("abstain")) for row in rows),
            "parse_failures": sum(bool(row.get("parse_error")) for row in rows)}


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
    for condition, predict in (
        ("answer_only", answer_only),
        ("keyword_rule", keyword_rule),
    ):
        for case in cases:
            prediction = predict(case)
            all_rows.append({
                "case_id": case["id"], "condition": condition,
                "expected_label": case["expected_label"], "prediction": prediction,
                "abstain": prediction in {"unknown", "insufficient_reasoning"},
                "parse_error": None,
            })
    if args.model:
        for case in cases:
            for structured in (False, True):
                condition = "ollama_structured" if structured else "ollama_unstructured"
                try:
                    pred = model_prediction(case, args.model, structured, args.timeout)
                except Exception as exc:
                    pred = {"raw_output": None, "prediction": "unknown", "evidence_quote": "",
                            "confidence": None, "abstain": True, "latency_seconds": None,
                            "parse_error": f"{type(exc).__name__}: {exc}"}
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
