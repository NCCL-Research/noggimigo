import pytest

from noggimigo.intent import Intent, IntentRecognizer
from noggimigo.session import NoggimigoSession


@pytest.mark.parametrize(
    "message, expected",
    [
        ("Can I have a hint?", Intent.HINT_REQUEST),
        ("I'm confused", Intent.CONFUSION),
        ("Why do we subtract?", Intent.QUESTION),
        ("Explain this another way", Intent.EXPLANATION_REQUEST),
        ("1/4", Intent.ANSWER_SUBMISSION),
        ("hint", Intent.HINT_REQUEST),
        ("help", Intent.HINT_REQUEST),
        ("?", Intent.HINT_REQUEST),
        ("", Intent.UNCERTAIN),
    ],
)
def test_intent_recognizer_routes_common_learner_messages(message, expected):
    assert IntentRecognizer().classify(message).intent is expected


def test_hint_request_is_not_graded_as_an_answer_or_counted_as_mastery():
    session = NoggimigoSession()
    mastery_before = session.mastery_snapshot()

    result = session.handle_message("Can I have a hint?")

    assert result["intent"]["intent"] == Intent.HINT_REQUEST.value
    assert result["status"] == "HINT_REQUESTED"
    assert result["advanced"] is False
    assert session.current_prompt()["progress"] == "1/2"
    assert session.mastery_snapshot() == mastery_before


def test_confusion_request_does_not_update_mastery_or_progress():
    session = NoggimigoSession()
    mastery_before = session.mastery_snapshot()

    result = session.handle_message("I'm confused")

    assert result["intent"]["intent"] == Intent.CONFUSION.value
    assert result["status"] == "SUPPORT_REQUESTED"
    assert result["advanced"] is False
    assert result["feedback"]
    assert session.current_prompt()["progress"] == "1/2"
    assert session.mastery_snapshot() == mastery_before


def test_explanation_request_returns_one_curriculum_scaffold_without_grading():
    session = NoggimigoSession()
    result = session.handle_message("Please explain this")

    assert result["status"] == "SUPPORT_REQUESTED"
    assert result["intent"]["intent"] == Intent.EXPLANATION_REQUEST.value
    assert result["feedback"] == session.lesson["nodes"][0]["hint"]
    assert session.current_prompt()["progress"] == "1/2"


def test_answer_message_still_uses_authoritative_verifier():
    session = NoggimigoSession()
    result = session.handle_message("1/4")

    assert result["status"] == "CORRECT"
    assert result["advanced"] is True
    assert result["intent"]["intent"] == Intent.ANSWER_SUBMISSION.value
    assert session.current_prompt()["progress"] == "2/2"


def test_uncertain_message_requests_clarification_without_mastery_update():
    session = NoggimigoSession()
    mastery_before = session.mastery_snapshot()

    result = session.handle_message("???")

    assert result["intent"]["intent"] == Intent.UNCERTAIN.value
    assert result["status"] == "SUPPORT_REQUESTED"
    assert result["advanced"] is False
    assert session.mastery_snapshot() == mastery_before


def test_non_string_message_is_rejected():
    with pytest.raises(TypeError, match="text must be a string"):
        NoggimigoSession().handle_message(None)
