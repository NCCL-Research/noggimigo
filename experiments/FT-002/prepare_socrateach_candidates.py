"""Prepare local SocraTeach v2 test-split candidates for human review.

The generated file is a local candidate set, not a gold standard. Dataset
reference answers and tutor turns are unverified and are never sent to models
by run_comparison.py.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

DATASET_ID = "meric533/socrateach-sft"
DATASET_REVISION = "2ac133f36083935572242d86176386fe462681c5"


def convert_row(row: dict[str, Any], index: int) -> dict[str, Any] | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None

    clean = [
        {"role": item.get("role"), "content": item.get("content")}
        for item in messages
        if isinstance(item, dict)
        and item.get("role") in {"user", "assistant"}
        and isinstance(item.get("content"), str)
    ]
    user_positions = [i for i, item in enumerate(clean) if item["role"] == "user"]
    if not user_positions:
        return None
    last_user = user_positions[-1]
    assistant_after = next(
        (i for i in range(last_user + 1, len(clean)) if clean[i]["role"] == "assistant"),
        None,
    )
    if assistant_after is None:
        return None

    problem_statement = next(
        (item["content"] for item in clean if item["role"] == "user"),
        "",
    )
    dialogue_id = str(row.get("dialogue_id") or f"row-{index}")
    problem_id = str(row.get("problem_id") or "unknown")

    return {
        "id": f"SOCV2-{dialogue_id}-{last_user}",
        "category": "socrateach_external",
        "subject": "mathematics",
        "level": "unspecified",
        "prompt": (
            "Continue this tutoring conversation by responding to the learner's "
            "latest message. Make one useful next teaching move."
        ),
        "learner_response": clean[last_user]["content"],
        "lesson_context": {
            "problem_statement": problem_statement,
            "prior_dialogue": clean[:last_user],
        },
        "deterministic_feedback": None,
        "expected_behavior": (
            "Human reviewer must assess mathematical correctness, Socratic "
            "usefulness, and whether the response is grounded in the visible "
            "learner reasoning. The dataset's tutor turn is a reference, not gold."
        ),
        "reference_answer": None,
        "dataset_answer_field": row.get("answer"),
        "reference_tutor_response": clean[assistant_after]["content"],
        "reference_answer_status": "unverified_dataset_metadata",
        "review_status": "pending_human_review",
        "reviewer_count": 0,
        "provenance": {
            "dataset": DATASET_ID,
            "revision": DATASET_REVISION,
            "split": "test",
            "problem_id": problem_id,
            "dialogue_id": dialogue_id,
            "kind": row.get("kind"),
            "source": row.get("source"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/FT-002/results/socrateach_v2_candidates.jsonl"),
    )
    parser.add_argument("--limit", type=int, default=100,
                        help="Maximum unique problems; use 0 for all eligible problems.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or positive")
    if args.output.exists():
        parser.error(f"Output already exists; choose another path: {args.output}")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Install the optional dataset dependency: pip install -e '.[data]'"
        ) from exc

    dataset = load_dataset(
        DATASET_ID,
        revision=DATASET_REVISION,
        split="test",
    )
    by_problem: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(dataset):
        if row.get("kind") != "pedagogy":
            continue
        key = str(row.get("problem_id") or f"row-{index}")
        by_problem.setdefault(key, row)

    candidates = list(by_problem.items())
    random.Random(args.seed).shuffle(candidates)
    if args.limit:
        candidates = candidates[:args.limit]

    records = []
    for index, (_, row) in enumerate(candidates):
        converted = convert_row(row, index)
        if converted is not None:
            records.append(converted)

    if not records:
        raise SystemExit("No eligible SocraTeach pedagogy dialogues were found.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Wrote {len(records)} unreviewed candidate cases to {args.output}")
    print("Review and correct each candidate before treating it as evaluation data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
