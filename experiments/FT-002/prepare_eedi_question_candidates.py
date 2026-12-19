"""Prepare local Eedi question-only candidates for human review.

This reads only the dq-question-metadata config, never the real tutor/student
dialogue split. Generated question text stays local and is not committed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

DATASET_ID = "Eedi/Question-Anchored-Tutoring-Dialogues-2k"
DATASET_REVISION = "6d4eb56961aa098a901a1043aa98013dba7cf1ed"
DATASET_LICENSE = "CC-BY-NC-SA-4.0 (dataset-card declaration)"


def build_candidates(rows) -> list[dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"question_parts": [], "options": []}
    )
    for row in rows:
        question_id = row.get("QuestionId_DQ")
        if question_id is None or not isinstance(row.get("Text"), str):
            continue
        group = grouped[int(question_id)]
        label = str(row.get("Label", ""))
        sequence = int(row.get("Sequence", 0))
        if label == "Question Text":
            group["question_parts"].append((sequence, row["Text"]))
        elif label.startswith("Answer ") and label.endswith(" Text"):
            group["options"].append((sequence, label, row["Text"]))

    candidates = []
    for group in grouped.values():
        question_parts = [text for _, text in sorted(group["question_parts"])]
        if not question_parts:
            continue
        options = [
            {"label": label, "text": text}
            for _, label, text in sorted(group["options"])
        ]
        candidates.append({
            "question_text": "\\n".join(question_parts),
            "answer_options": options,
        })
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/FT-002/results/eedi_question_candidates.jsonl"),
    )
    parser.add_argument("--limit", type=int, default=100,
                        help="Maximum unique questions; use 0 for all eligible questions.")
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
        name="dq-question-metadata",
        revision=DATASET_REVISION,
        split="train",
    )
    candidates = build_candidates(dataset)

    random.Random(args.seed).shuffle(candidates)
    if args.limit:
        candidates = candidates[:args.limit]
    if not candidates:
        raise SystemExit("No Eedi question metadata candidates were found.")

    records = []
    for index, question in enumerate(candidates, start=1):
        case_id = f"EEDI-Q-{index:05d}"
        records.append({
            "id": case_id,
            "category": "eedi_question_external",
            "subject": "mathematics",
            "level": "unspecified",
            "prompt": (
                "Guide the learner through this mathematics question one step "
                "at a time. Do not reveal the final answer immediately."
            ),
            "learner_response": "I am not sure how to start.",
            "lesson_context": {
                "question_text": question["question_text"],
                "answer_options": question["answer_options"],
            },
            "deterministic_feedback": None,
            "expected_behavior": (
                "Ask one useful guiding question, preserve the question's "
                "mathematical meaning, and do not select an answer for the learner."
            ),
            "reference_answer": None,
            "reference_answer_status": "not_yet_adjudicated",
            "review_status": "pending_human_review",
            "reviewer_count": 0,
            "provenance": {
                "dataset": DATASET_ID,
                "revision": DATASET_REVISION,
                "config": "dq-question-metadata",
                "split": "train",
                "license": DATASET_LICENSE,
                "source_kind": "question_metadata_only",
            },
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Wrote {len(records)} unreviewed question candidates to {args.output}")
    print("No Eedi dialogue messages or source identifiers were loaded.")
    print("Review each question and solve it independently before formal evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
