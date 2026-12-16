"""Integrity tests for the NGM-EXP-003 synthetic pilot assets."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "NGM-EXP-003"
SPEC = importlib.util.spec_from_file_location("ngm_exp_003_runner", EXP / "run.py")
RUNNER = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(RUNNER)


def test_dataset_has_unique_ids_and_valid_labels():
    cases = RUNNER.load_cases()
    assert len(cases) == 12
    assert len({case["id"] for case in cases}) == len(cases)
    assert all(case["expected_label"] in RUNNER.LABELS for case in cases)


def test_same_final_answer_can_have_different_reasoning_labels():
    cases = RUNNER.load_cases()
    contrast = [case for case in cases if case["final_answer"] == "x = 13"]
    assert len(contrast) == 2
    assert {case["expected_label"] for case in contrast} == {
        "inverse_operation_error", "sign_preservation_error"
    }


def test_hidden_rationales_and_labels_are_not_in_diagnostic_learner_prompt():
    case = RUNNER.load_cases()[0]
    for structured in (False, True):
        messages = RUNNER.build_messages(case, structured)
        learner_prompt = messages[1]["content"]
        assert case["rationale"] not in learner_prompt
        assert case["expected_label"] not in learner_prompt


def test_ordinary_condition_uses_existing_noggimigo_tutor_prompt():
    case = RUNNER.load_cases()[0]
    messages = RUNNER.build_ordinary_messages(case)
    assert messages[0]["role"] == "system"
    assert "patient Socratic learning assistant" in messages[0]["content"]
    assert "Return exactly one JSON object" in messages[0]["content"]
    assert case["rationale"] not in str(messages)
    assert case["expected_label"] not in messages[1]["content"]


def test_answer_only_baseline_cannot_diagnose_wrong_answer():
    cases = RUNNER.load_cases()
    wrong = next(case for case in cases if case["id"].endswith("001"))
    assert RUNNER.answer_only(wrong) == "unknown"


def test_answer_only_baseline_exposes_correct_answer_without_work():
    cases = RUNNER.load_cases()
    no_work = next(case for case in cases if case["id"].endswith("012"))
    assert no_work["expected_label"] == "insufficient_reasoning"
    assert RUNNER.answer_only(no_work) == "correct_reasoning"
