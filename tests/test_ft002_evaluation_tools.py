import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = runpy.run_path(str(ROOT / "experiments/FT-002/run_comparison.py"))
ANALYZER = runpy.run_path(str(ROOT / "experiments/FT-002/analyze_reviews.py"))


def test_ft002_case_set_has_24_unique_cases_and_six_categories():
    cases = RUNNER["read_cases"](ROOT / "experiments/FT-002/evaluation_cases.jsonl")

    assert len(cases) == 24
    assert len({case["id"] for case in cases}) == 24
    assert len({case["category"] for case in cases}) == 6


def test_ft002_review_summary_reports_paired_system_differences():
    rows = []
    for system, score in (("prompted_base", 1), ("ft001", 2)):
        rows.append(
            {
                "case_id": "FT002-SOC-01",
                "category": "socratic_initiation",
                "system": system,
                "reviewer_id": "reviewer_1",
                "scores": {
                    "mathematical_correctness": score,
                    "socratic_behaviour": score,
                    "evidence_grounding": score,
                    "instruction_adherence": score,
                    "clarity": score,
                    "respect_non_assumption": score,
                },
                "flags": [],
            }
        )

    report = ANALYZER["summarize"](rows)

    assert report["systems"]["ft001"]["mean_scores"]["socratic_behaviour"] == 2
    pair = report["paired_case_differences"]["ft001_vs_prompted_base"]
    assert pair["paired_case_count"] == 1
    assert pair["mean_difference_right_minus_left"]["socratic_behaviour"] == -1
