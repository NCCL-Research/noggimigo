"""Unit tests for the RADIANT-001 Noggimigo integration."""
from experiments.radiant_001.run import build_case_input, run_case


def sample_case():
    return {
        "example_id": "RR-TEST",
        "subject": "mathematics",
        "topic": "linear equations",
        "problem": "Solve 2(x + 3) = 14.",
        "student_work": ["2x + 3 = 14", "2x = 11", "x = 5.5"],
        "student_explanation": "I multiplied x by 2 and kept the 3.",
        "earliest_incorrect_step": 1,
        "error_category": "distribution",
        "evidence": "reference annotation must not enter the prompt",
        "reference_diagnostic_question": "reference question must not enter the prompt",
        "reference_rationale": "reference rationale must not enter the prompt",
    }


def test_build_case_input_uses_only_learner_visible_content():
    case = sample_case()
    inputs = build_case_input(case)
    combined = " ".join(
        [inputs["prompt"], inputs["learner_response"], str(inputs["lesson_context"])]
    )
    assert "Solve 2(x + 3) = 14." in combined
    assert "Step 1: 2x + 3 = 14" in inputs["learner_response"]
    assert "I multiplied x by 2 and kept the 3." in inputs["learner_response"]
    assert "distribution" not in combined
    assert "reference annotation" not in combined
    assert "reference question" not in combined
    assert "reference rationale" not in combined


def test_build_case_input_does_not_invent_work_when_none_is_shown():
    case = sample_case()
    case["student_work"] = []
    case["student_explanation"] = None
    inputs = build_case_input(case)
    assert inputs["learner_response"] == "The learner has not shown any working."
    assert "ask a" in inputs["prompt"]


def test_run_case_calls_noggimigo_tutor_and_preserves_structured_output():
    raw_response = {
        "model": "noggimigo:latest",
        "message": {"role": "assistant", "content": "{\"student_facing_message\": \"What made you choose that step?\", \"pedagogical_action\": \"ASK_GUIDING_QUESTION\", \"misconception_candidates\": [], \"requires_verification\": false}"},
        "done": True,
        "prompt_eval_count": 111,
        "eval_count": 23,
    }

    class FakeTutor:
        def __init__(self):
            self.call = None

        def generate_with_raw_response(self, prompt, learner_response, **kwargs):
            self.call = (prompt, learner_response, kwargs)
            return {
                "suggestion": {
                    "student_facing_message": "What made you choose that step?",
                    "pedagogical_action": "ASK_GUIDING_QUESTION",
                    "misconception_candidates": [],
                    "requires_verification": False,
                },
                "raw_content": raw_response["message"]["content"],
                "raw_response": raw_response,
            }

    tutor = FakeTutor()
    row = run_case(sample_case(), tutor, "noggimigo:latest")
    assert row["status"] == "generated"
    assert row["case_id"] == "RR-TEST"
    assert row["model"] == "noggimigo:latest"
    assert row["student_facing_message"] == "What made you choose that step?"
    assert row["pedagogical_action"] == "ASK_GUIDING_QUESTION"
    assert row["raw_content"] == raw_response["message"]["content"]
    assert row["raw_response"] == raw_response
    assert tutor.call[2]["deterministic_feedback"] is None
