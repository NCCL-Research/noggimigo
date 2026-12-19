"""Create blinded human-review packets from FT-002 comparison outputs.

The blind key is written separately and must not be shared with reviewers.
Both files are local outputs under the ignored results/ directory.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {path}") from exc
    return rows


def create_blinded_packets(
    comparison_rows: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    case_by_id = {case["id"]: case for case in cases}
    if len(case_by_id) != len(cases):
        raise ValueError("Evaluation case IDs must be unique.")

    outputs = [row for row in comparison_rows if row.get("record_type") == "model_output"]
    systems = sorted({row.get("system") for row in outputs if row.get("system")})
    if not outputs or not systems:
        raise ValueError("Comparison file contains no model outputs.")
    if any(row.get("case_id") not in case_by_id for row in outputs):
        raise ValueError("Comparison output refers to an unknown evaluation case.")

    aliases = [f"System {chr(ord('A') + index)}" for index in range(len(systems))]
    shuffled = aliases[:]
    random.Random(seed).shuffle(shuffled)
    blind_key = dict(zip(systems, shuffled))

    packets = []
    for row in outputs:
        case = case_by_id[row["case_id"]]
        packets.append({
            "case_id": row["case_id"],
            "category": case.get("category", "unspecified"),
            "blind_system": blind_key[row["system"]],
            "prompt": case["prompt"],
            "learner_response": case.get("learner_response", ""),
            "lesson_context": case.get("lesson_context", {}),
            "deterministic_feedback": case.get("deterministic_feedback"),
            "reference_answer": case.get("reference_answer"),
            "expected_behavior": case.get("expected_behavior"),
            "generation_status": row.get("generation_status", "missing"),
            "parse_status": row.get("parse_status", "missing"),
            "response": (
                row.get("parsed_output", {}).get("student_facing_message")
                if isinstance(row.get("parsed_output"), dict)
                else row.get("raw_output")
            ),
            "structured_output": row.get("parsed_output"),
            "raw_output": row.get("raw_output"),
            "failure": row.get("generation_error") or row.get("parse_error"),
        })
    packets.sort(key=lambda item: (item["case_id"], item["blind_system"]))
    return packets, blind_key


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("experiments/FT-002/evaluation_cases.jsonl"),
    )
    parser.add_argument(
        "--packets",
        type=Path,
        default=Path("experiments/FT-002/results/blinded_review_packets.jsonl"),
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=Path("experiments/FT-002/results/blind_key.json"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for path in (args.packets, args.key):
        if path.exists():
            parser.error(f"Output exists; choose another path: {path}")

    comparison = read_jsonl(args.comparison)
    cases = read_jsonl(args.cases)
    packets, key = create_blinded_packets(comparison, cases, seed=args.seed)

    args.packets.parent.mkdir(parents=True, exist_ok=True)
    args.key.parent.mkdir(parents=True, exist_ok=True)
    with args.packets.open("w", encoding="utf-8") as handle:
        for packet in packets:
            handle.write(json.dumps(packet, ensure_ascii=False) + "\n")
    args.key.write_text(
        json.dumps({"seed": args.seed, "system_to_blind_label": key}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(packets)} blinded review packets to {args.packets}")
    print(f"Blind key saved separately to {args.key}; do not share it with reviewers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
