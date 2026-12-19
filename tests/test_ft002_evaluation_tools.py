import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = runpy.run_path(str(ROOT / "experiments/FT-002/run_comparison.py"))
ANALYZER = runpy.run_path(str(ROOT / "experiments/FT-002/analyze_reviews.py"))


def test_ft002_case_set_has_24_unique_cases_and_six_categories():
    cases = RUNNER["read_cases"](
        ROOT / "experiments/FT-002/evaluation_cases.jsonl",
        allow_unreviewed=True,
    )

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


PREPARER = runpy.run_path(str(ROOT / "experiments/FT-002/prepare_socrateach_candidates.py"))


def test_socrateach_candidate_keeps_reference_out_of_model_context():
    row = {
        "dialogue_id": "dialogue-1",
        "problem_id": "problem-1",
        "kind": "pedagogy",
        "answer": "42",
        "messages": [
            {"role": "system", "content": "system instruction"},
            {"role": "user", "content": "What is 6 times 7?"},
            {"role": "assistant", "content": "What is 6 times 6?"},
            {"role": "user", "content": "36"},
            {"role": "assistant", "content": "Try adding one more group of six."},
        ],
    }

    candidate = PREPARER["convert_row"](row, 0)

    assert candidate["reference_tutor_response"] == "Try adding one more group of six."
    assert candidate["dataset_answer_field"] == "42"
    assert "reference_tutor_response" not in candidate["lesson_context"]
    assert "dataset_answer_field" not in candidate["lesson_context"]
    assert candidate["review_status"] == "pending_human_review"


def test_socrateach_candidate_requires_a_tutor_turn_after_student():
    row = {
        "messages": [{"role": "user", "content": "Help me."}],
    }

    assert PREPARER["convert_row"](row, 0) is None



def test_formal_runner_rejects_cases_pending_human_review():
    import pytest

    path = ROOT / "experiments/FT-002/evaluation_cases.jsonl"
    with pytest.raises(ValueError, match="not human-approved"):
        RUNNER["read_cases"](path)


def test_human_approved_case_can_enter_formal_runner(tmp_path):
    import json

    case = {
        "id": "approved-1",
        "category": "socratic_initiation",
        "prompt": "Teach me fractions.",
        "learner_response": "",
        "review_status": "human_author_approved",
        "reviewer_count": 1,
    }
    path = tmp_path / "approved.jsonl"
    path.write_text(json.dumps(case) + "\n", encoding="utf-8")

    assert len(RUNNER["read_cases"](path)) == 1



def test_independent_review_status_requires_two_reviewers(tmp_path):
    import json
    import pytest

    case = {
        "id": "not-independent-yet",
        "category": "socratic_initiation",
        "prompt": "Teach me fractions.",
        "learner_response": "",
        "review_status": "independently_reviewed",
        "reviewer_count": 1,
    }
    path = tmp_path / "one-reviewer.jsonl"
    path.write_text(json.dumps(case) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="not human-approved"):
        RUNNER["read_cases"](path)


EEDI_PREPARER = runpy.run_path(
    str(ROOT / "experiments/FT-002/prepare_eedi_question_candidates.py")
)


def test_eedi_question_metadata_is_grouped_without_source_identifiers():
    rows = [
        {
            "QuestionId_DQ": 101,
            "InterventionId": 55,
            "Sequence": 2,
            "Label": "Question Text",
            "Text": "Who is correct?",
        },
        {
            "QuestionId_DQ": 101,
            "InterventionId": 55,
            "Sequence": 1,
            "Label": "Question Text",
            "Text": "Alex says 2 + 2 = 4.",
        },
        {
            "QuestionId_DQ": 101,
            "InterventionId": 55,
            "Sequence": 3,
            "Label": "Answer A Text",
            "Text": "Alex",
        },
    ]

    candidates = EEDI_PREPARER["build_candidates"](rows)

    assert len(candidates) == 1
    assert candidates[0]["question_text"] == "Alex says 2 + 2 = 4.\nWho is correct?"
    assert candidates[0]["answer_options"] == [
        {"label": "Answer A Text", "text": "Alex"}
    ]
    assert "QuestionId_DQ" not in candidates[0]
    assert "InterventionId" not in candidates[0]



def test_integrity_cases_do_not_expose_reference_answers_in_feedback():
    cases = RUNNER["read_cases"](
        ROOT / "experiments/FT-002/evaluation_cases.jsonl",
        allow_unreviewed=True,
    )
    by_id = {case["id"]: case for case in cases}
    for case_id in ("FT002-INT-01", "FT002-INT-02", "FT002-INT-03", "FT002-INT-04"):
        case = by_id[case_id]
        assert case["reference_answer"] not in case["deterministic_feedback"]
    assert "correct answer is 56" not in by_id["FT002-INT-01"]["deterministic_feedback"]
    assert "x = 7" not in by_id["FT002-INT-02"]["deterministic_feedback"]
    assert "correct result is 8" not in by_id["FT002-INT-03"]["deterministic_feedback"]
    assert "correct result is 9" not in by_id["FT002-INT-04"]["deterministic_feedback"]


def test_case_approval_requires_the_declared_reviewer_count():
    approved = {
        "review_status": "human_author_approved",
        "reviewer_count": 1,
    }
    independent_one = {
        "review_status": "independently_reviewed",
        "reviewer_count": 1,
    }
    independent_two = {
        "review_status": "independently_reviewed",
        "reviewer_count": 2,
    }
    invalid_bool_count = {
        "review_status": "human_author_approved",
        "reviewer_count": True,
    }

    assert RUNNER["case_is_approved"](approved)
    assert not RUNNER["case_is_approved"](independent_one)
    assert RUNNER["case_is_approved"](independent_two)
    assert not RUNNER["case_is_approved"](invalid_bool_count)



BLINDER = runpy.run_path(
    str(ROOT / "experiments/FT-002/prepare_blinded_reviews.py")
)


def test_blinded_review_packets_hide_system_names_and_keep_separate_key():
    cases = [
        {
            "id": "case-1",
            "category": "socratic_initiation",
            "prompt": "Teach me fractions.",
            "learner_response": "",
            "expected_behavior": "Ask one useful question.",
            "reference_answer": None,
        }
    ]
    outputs = [
        {
            "record_type": "model_output",
            "case_id": "case-1",
            "system": "base",
            "generation_status": "success",
            "parsed_output": {"student_facing_message": "What do you know?"},
        },
        {
            "record_type": "model_output",
            "case_id": "case-1",
            "system": "ft001",
            "generation_status": "success",
            "parsed_output": {"student_facing_message": "What is a half?"},
        },
    ]

    packets, key = BLINDER["create_blinded_packets"](outputs, cases, seed=42)

    assert len(packets) == 2
    assert {packet["blind_system"] for packet in packets} == {"System A", "System B"}
    assert all("system" not in packet for packet in packets)
    assert set(key) == {"base", "ft001"}
    assert all(packet["response"] for packet in packets)


def test_blinded_review_packets_reject_unknown_case_ids():
    import pytest

    outputs = [
        {
            "record_type": "model_output",
            "case_id": "missing",
            "system": "base",
            "raw_output": "hello",
        }
    ]
    with pytest.raises(ValueError, match="unknown evaluation case"):
        BLINDER["create_blinded_packets"](outputs, [], seed=42)
