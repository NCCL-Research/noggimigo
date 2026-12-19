from noggimigo.hf_provider import HuggingFaceLocalTutor


class FakeModel:
    def __init__(self):
        self.eval_called = False

    def eval(self):
        self.eval_called = True


def test_peft_adapter_loader_receives_base_and_adapter_ids():
    tokenizer = object()
    model = FakeModel()
    calls = []

    def adapter_loader(base_model_id, adapter_id):
        calls.append((base_model_id, adapter_id))
        return tokenizer, model

    tutor = HuggingFaceLocalTutor(
        "Qwen/Qwen3-0.6B",
        adapter_id="Noggin-Labs/Noggimigo",
        adapter_loader=adapter_loader,
    )

    tutor._load()
    tutor._load()

    assert calls == [("Qwen/Qwen3-0.6B", "Noggin-Labs/Noggimigo")]
    assert tutor._tokenizer is tokenizer
    assert tutor._model is model
    assert model.eval_called


def test_base_loader_remains_compatible():
    tokenizer = object()
    model = FakeModel()
    calls = []

    def loader(model_id):
        calls.append(model_id)
        return tokenizer, model

    tutor = HuggingFaceLocalTutor("Qwen/Qwen3-0.6B", loader=loader)
    tutor._load()

    assert calls == ["Qwen/Qwen3-0.6B"]
    assert tutor.adapter_id is None
    assert tutor._model is model


def test_adapter_loader_and_base_loader_cannot_be_combined():
    def loader(_model_id):
        return object(), object()

    def adapter_loader(_model_id, _adapter_id):
        return object(), object()

    import pytest

    with pytest.raises(ValueError, match="Use loader or adapter_loader"):
        HuggingFaceLocalTutor(
            adapter_id="adapter",
            loader=loader,
            adapter_loader=adapter_loader,
        )


def test_adapter_cannot_use_legacy_base_loader():
    import pytest

    with pytest.raises(ValueError, match="Use adapter_loader"):
        HuggingFaceLocalTutor(adapter_id="adapter", loader=lambda _model_id: (object(), object()))
