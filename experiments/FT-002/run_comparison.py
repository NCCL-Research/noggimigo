"""Run paired local comparisons for Qwen3 base, prompted base, and FT-001.

This script performs inference only. It never trains, uploads data, or starts
cloud compute. Raw generations are written before any manual scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from noggimigo.hf_provider import (
    DEFAULT_MODEL_ID,
    SYSTEM_PROMPT,
    build_messages,
    parse_model_output,
)


BASELINE_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the learner's message clearly and accurately."
)
VALID_SYSTEMS = {"base", "prompted_base", "ft001"}
DEFAULT_BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_cases(path: Path, *, allow_unreviewed: bool = False) -> list[dict[str, Any]]:
    cases = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}") from exc
            required = {"id", "category", "prompt", "learner_response"}
            if not required.issubset(case):
                raise ValueError(
                    f"Line {line_number} is missing fields: {sorted(required - set(case))}"
                )
            cases.append(case)
    if not cases:
        raise ValueError("The evaluation case file is empty.")
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation case IDs must be unique.")
    unreviewed = []
    for case in cases:
        status = case.get("review_status")
        reviewer_count = case.get("reviewer_count", 0)
        required_reviewers = 2 if status == "independently_reviewed" else 1
        if (
            status not in {"human_author_approved", "independently_reviewed"}
            or not isinstance(reviewer_count, int)
            or isinstance(reviewer_count, bool)
            or reviewer_count < required_reviewers
        ):
            unreviewed.append(case["id"])
    if unreviewed and not allow_unreviewed:
        preview = ", ".join(unreviewed[:5])
        raise ValueError(
            f"{len(unreviewed)} cases are not human-approved (e.g. {preview}). "
            "Review the cases and set review_status to human_author_approved, "
            "or use --allow-unreviewed for a clearly exploratory run."
        )
    return cases


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def load_model(model_id: str, revision: str | None, *, adapter_id: str | None, device_map: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer_kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
    model_kwargs = {"torch_dtype": "auto", "device_map": device_map}
    if revision:
        model_kwargs["revision"] = revision
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    if adapter_id:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError("Install the optional dependencies with: pip install -e '.[hf,peft]'") from exc
        model = PeftModel.from_pretrained(model, adapter_id)

    model.eval()
    return tokenizer, model


def generate_one(
    tokenizer: Any,
    model: Any,
    case: dict[str, Any],
    *,
    system_prompt: str,
    max_new_tokens: int,
) -> tuple[str, list[dict[str, str]]]:
    import torch

    messages = build_messages(
        case["prompt"],
        case["learner_response"],
        subject=case.get("subject", "mathematics"),
        level=case.get("level", "unspecified"),
        lesson_context=case.get("lesson_context"),
        deterministic_feedback=case.get("deterministic_feedback"),
    )
    messages[0]["content"] = system_prompt
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    device = getattr(model, "device", None)
    if device is not None:
        encoded = encoded.to(device)

    with torch.inference_mode():
        generated = model.generate(
            **dict(encoded),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_length = encoded["input_ids"].shape[-1]
    raw_output = tokenizer.decode(
        generated[0][prompt_length:],
        skip_special_tokens=True,
    )
    return raw_output, messages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("experiments/FT-002/evaluation_cases.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/FT-002/results/comparison.jsonl"),
    )
    parser.add_argument("--base-model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--base-revision", default=DEFAULT_BASE_REVISION)
    parser.add_argument("--adapter", default="models/FT-001")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument(
        "--systems",
        default="base,prompted_base,ft001",
        help="Comma-separated subset of: base,prompted_base,ft001",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-unreviewed",
        action="store_true",
        help="Permit exploratory inference on cases that have not been human-approved.",
    )
    args = parser.parse_args()

    systems = [item.strip() for item in args.systems.split(",") if item.strip()]
    if not systems or len(systems) != len(set(systems)) or not set(systems) <= VALID_SYSTEMS:
        parser.error("--systems must be a non-empty, duplicate-free subset of base,prompted_base,ft001")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not args.cases.is_file():
        parser.error(f"Evaluation cases not found: {args.cases}")
    if args.output.exists() and not args.overwrite:
        parser.error(f"Output exists; choose another path or pass --overwrite: {args.output}")

    cases = read_cases(args.cases, allow_unreviewed=args.allow_unreviewed)
    review_statuses = sorted({case.get("review_status", "missing") for case in cases})
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # One base instance is shared by the two base conditions. The adapter is
    # loaded over a separately loaded copy so the base weights remain unchanged.
    needs_base = "base" in systems or "prompted_base" in systems
    base_pair = load_model(
        args.base_model, args.base_revision, adapter_id=None, device_map=args.device_map
    ) if needs_base else None
    resolved_base_revision = args.base_revision
    if base_pair is not None:
        resolved_base_revision = (
            getattr(base_pair[1].config, "_commit_hash", None)
            or getattr(base_pair[0], "init_kwargs", {}).get("_commit_hash")
            or args.base_revision
        )
    adapter_pair = load_model(
        args.base_model,
        resolved_base_revision,
        adapter_id=args.adapter,
        device_map=args.device_map,
    ) if "ft001" in systems else None

    adapter_weight_path = Path(args.adapter) / "adapter_model.safetensors"
    adapter_config_path = Path(args.adapter) / "adapter_config.json"
    adapter_weight_sha256 = (
        sha256_file(adapter_weight_path) if adapter_weight_path.is_file() else None
    )
    adapter_config_sha256 = (
        sha256_file(adapter_config_path) if adapter_config_path.is_file() else None
    )
    manifest = {
        "record_type": "run_metadata",
        "experiment": "FT-002",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_file": str(args.cases),
        "case_file_sha256": sha256_file(args.cases),
        "case_count": len(cases),
        "case_review_statuses": review_statuses,
        "evaluation_set_approved": all(
            case.get("review_status") == "human_author_approved"
            and isinstance(case.get("reviewer_count"), int)
            and not isinstance(case.get("reviewer_count"), bool)
            and case["reviewer_count"] >= 1
            or case.get("review_status") == "independently_reviewed"
            and isinstance(case.get("reviewer_count"), int)
            and not isinstance(case.get("reviewer_count"), bool)
            and case["reviewer_count"] >= 2
            for case in cases
        ),
        "base_model": args.base_model,
        "requested_base_revision": args.base_revision,
        "resolved_base_revision": (
            resolved_base_revision
            or (
                getattr(adapter_pair[1].get_base_model().config, "_commit_hash", None)
                if adapter_pair else None
            )
        ),
        "tokenizer_revision": (
            getattr(base_pair[0], "init_kwargs", {}).get("_commit_hash")
            if base_pair else
            getattr(adapter_pair[0], "init_kwargs", {}).get("_commit_hash")
            if adapter_pair else None
        ),
        "adapter": args.adapter if "ft001" in systems else None,
        "adapter_weights_sha256": adapter_weight_sha256,
        "adapter_config_sha256": adapter_config_sha256,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "baseline_prompt_sha256": hashlib.sha256(
            BASELINE_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "systems": systems,
        "generation": {
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
            "seed": 42,
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device_map": args.device_map,
        },
        "packages": {
            name: package_version(name)
            for name in ("torch", "transformers", "peft", "accelerate")
        },
        "training_loss_is_not_a_tutoring_metric": True,
    }

    import torch
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        manifest["runtime"]["cuda_available"] = True
        manifest["runtime"]["cuda_device_names"] = [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ]
    else:
        manifest["runtime"]["cuda_available"] = False

    with args.output.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, ensure_ascii=False) + "\n")
        for case in cases:
            for system in systems:
                pair = adapter_pair if system == "ft001" else base_pair
                tokenizer, model = pair
                system_prompt = BASELINE_SYSTEM_PROMPT if system == "base" else SYSTEM_PROMPT
                record: dict[str, Any] = {
                    "record_type": "model_output",
                    "case_id": case["id"],
                    "category": case["category"],
                    "system": system,
                }
                try:
                    raw, input_messages = generate_one(
                        tokenizer, model, case,
                        system_prompt=system_prompt,
                        max_new_tokens=args.max_new_tokens,
                    )
                    record["input_messages"] = input_messages
                    record["raw_output"] = raw
                    try:
                        record["parsed_output"] = parse_model_output(raw)
                        record["parse_status"] = "valid"
                    except (ValueError, TypeError) as exc:
                        record["parse_status"] = "invalid"
                        record["parse_error"] = str(exc)
                except Exception as exc:  # Preserve failures as outcomes.
                    record["generation_status"] = "error"
                    record["generation_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    record["generation_status"] = "success"
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()

    print(f"Wrote {len(cases) * len(systems)} model-output records to {args.output}")
    print("No human scores or tutoring-performance conclusions were generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
