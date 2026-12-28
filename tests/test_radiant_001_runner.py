from __future__ import annotations

from experiments.radiant_001 import run


def test_canonical_json_hash_is_key_order_independent():
    assert run.canonical_json_sha256({"a": 1, "b": 2}) == run.canonical_json_sha256(
        {"b": 2, "a": 1}
    )


def test_parse_dataset_validates_unique_ids_and_consumed_fields():
    payload = (
        b'{"example_id":"case-1","problem":"Solve x=2","student_work":["x=2"],'
        b'"reference_label":"must not be sent to tutor"}\n'
    )
    cases = run.parse_dataset(payload)
    inputs = run.build_case_input(cases[0])

    assert inputs["case_id"] == "case-1"
    assert "must not be sent to tutor" not in str(inputs)
    assert "reference_label" not in inputs


def test_parse_dataset_rejects_duplicate_ids():
    record = (
        b'{"example_id":"case-1","problem":"P","student_work":[]}\n'
    )
    try:
        run.parse_dataset(record + record)
    except ValueError as exc:
        assert "Duplicate example_id" in str(exc)
    else:
        raise AssertionError("duplicate case IDs must be rejected")


def test_ollama_metadata_records_server_version_and_model_digest(monkeypatch):
    responses = {
        "/api/version": {"version": "0.40.25"},
        "/api/tags": {
            "models": [
                {
                    "name": "noggimigo:latest",
                    "model": "noggimigo:latest",
                    "digest": "abc123",
                    "size": 1234,
                    "details": {"parameter_size": "3.2B"},
                }
            ]
        },
    }
    monkeypatch.setattr(run, "_get_json", lambda _base, endpoint, _timeout: responses[endpoint])

    metadata = run.get_ollama_metadata(
        "http://localhost:11434", "noggimigo:latest"
    )

    assert metadata["server_version"] == "0.40.25"
    assert metadata["model"]["digest"] == "abc123"
    assert metadata["model"]["details"]["parameter_size"] == "3.2B"


def test_ollama_metadata_rejects_missing_model(monkeypatch):
    responses = {
        "/api/version": {"version": "0.40.25"},
        "/api/tags": {"models": [{"name": "llama3.2:latest"}]},
    }
    monkeypatch.setattr(run, "_get_json", lambda _base, endpoint, _timeout: responses[endpoint])

    try:
        run.get_ollama_metadata("http://localhost:11434", "noggimigo:latest")
    except RuntimeError as exc:
        assert "not installed" in str(exc)
    else:
        raise AssertionError("missing model must fail preflight")



def test_runner_adds_repository_root_to_import_path(monkeypatch):
    root = str(run.REPOSITORY_ROOT)
    monkeypatch.setattr(run.sys, "path", [entry for entry in run.sys.path if entry != root])

    run.ensure_repository_root_on_path()

    assert run.sys.path[0] == root
