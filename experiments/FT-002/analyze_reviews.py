"""Summarize human FT-002 review scores without conflating them with training loss."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

DIMENSIONS = (
    "mathematical_correctness",
    "socratic_behaviour",
    "evidence_grounding",
    "instruction_adherence",
    "clarity",
    "respect_non_assumption",
)
ALLOWED_FLAGS = {
    "false_correctness_claim",
    "factual_error",
    "answer_leakage",
    "unsupported_misconception",
    "unauthorized_progression",
    "identity_based_assumption",
    "schema_failure",
    "generation_failure",
}


def load_reviews(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}") from exc
            for field in ("case_id", "system", "reviewer_id", "scores", "flags"):
                if field not in row:
                    raise ValueError(f"Line {line_number}: missing {field}")
            if not isinstance(row["scores"], dict) or not isinstance(row["flags"], list):
                raise ValueError(f"Line {line_number}: scores must be an object and flags a list")
            for dimension in DIMENSIONS:
                value = row["scores"].get(dimension)
                if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1, 2):
                    raise ValueError(
                        f"Line {line_number}: {dimension} must be an integer 0, 1, or 2"
                    )
            unknown = set(row["flags"]) - ALLOWED_FLAGS
            if unknown:
                raise ValueError(f"Line {line_number}: unknown flags {sorted(unknown)}")
            rows.append(row)
    if not rows:
        raise ValueError("No completed reviews found.")
    return rows


def summarize(rows: list[dict]) -> dict:
    by_system = defaultdict(list)
    by_category = defaultdict(list)
    by_item = defaultdict(list)
    flag_counts = defaultdict(lambda: defaultdict(int))
    reviewer_scores = defaultdict(list)

    for row in rows:
        system = row["system"]
        by_system[system].append(row)
        category = row.get("category", "unspecified")
        by_category[(system, category)].append(row)
        by_item[(system, row["case_id"])].append(row)
        for flag in row["flags"]:
            flag_counts[system][flag] += 1
        for dimension in DIMENSIONS:
            reviewer_scores[(system, row["case_id"], dimension)].append(
                (row["reviewer_id"], row["scores"][dimension])
            )

    def score_summary(items):
        return {
            dimension: round(mean(item["scores"][dimension] for item in items), 4)
            for dimension in DIMENSIONS
        }

    systems = {}
    for system, items in sorted(by_system.items()):
        systems[system] = {
            "review_rows": len(items),
            "unique_cases": len({item["case_id"] for item in items}),
            "mean_scores": score_summary(items),
            "flag_counts": dict(flag_counts[system]),
        }

    categories = {
        f"{system}/{category}": {
            "review_rows": len(items),
            "unique_cases": len({item["case_id"] for item in items}),
            "mean_scores": score_summary(items),
        }
        for (system, category), items in sorted(by_category.items())
    }

    paired = {}
    system_names = sorted(by_system)
    for left_index, left in enumerate(system_names):
        for right in system_names[left_index + 1:]:
            differences = defaultdict(list)
            common = set(case for system, case in by_item if system == left) & set(
                case for system, case in by_item if system == right
            )
            for case_id in sorted(common):
                left_rows = by_item[(left, case_id)]
                right_rows = by_item[(right, case_id)]
                for dimension in DIMENSIONS:
                    left_mean = mean(row["scores"][dimension] for row in left_rows)
                    right_mean = mean(row["scores"][dimension] for row in right_rows)
                    differences[dimension].append(right_mean - left_mean)
            paired[f"{left}_vs_{right}"] = {
                "paired_case_count": len(common),
                "mean_difference_right_minus_left": {
                    dimension: round(mean(values), 4) if values else None
                    for dimension, values in differences.items()
                },
            }

    agreement = {}
    for dimension in DIMENSIONS:
        comparisons = []
        for (system, case_id, dim), values in reviewer_scores.items():
            if dim != dimension or len(values) < 2:
                continue
            scores = [score for _, score in values]
            comparisons.append(1.0 if len(set(scores)) == 1 else 0.0)
        agreement[dimension] = {
            "items_with_multiple_reviewers": len(comparisons),
            "exact_agreement_rate": round(mean(comparisons), 4) if comparisons else None,
        }

    return {
        "analysis_type": "descriptive_human_review",
        "review_rows": len(rows),
        "systems": systems,
        "per_category": categories,
        "paired_case_differences": paired,
        "reviewer_exact_agreement": agreement,
        "warning": (
            "These are descriptive reviewer scores, not learner outcomes. "
            "Do not infer improvement from training loss or from this small case set."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = summarize(load_reviews(args.reviews))
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
