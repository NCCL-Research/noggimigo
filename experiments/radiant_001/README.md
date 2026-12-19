# RADIANT-001 — Noggimigo Socratic response pilot

## Purpose

This experiment connects the Noggimigo tutoring runtime to the 50-record
RADIANT-Reasoning v0.2 synthetic draft. It asks a narrow question:

> Given a problem and a learner's visible work, can Noggimigo produce a
> concise, evidence-grounded next tutoring move without revealing the answer
> or inventing an unobserved misconception?

This is **not** a diagnostic-accuracy benchmark. The RADIANT reference labels,
evidence annotations, rationales, and reference diagnostic questions are never
sent to Noggimigo. They are intentionally excluded from the model prompt.

## Conditions

- Model provider: Noggimigo's existing `OllamaLocalTutor`.
- Default local model tag: `noggimigo:latest`.
- Inference: local Ollama `/api/chat`, temperature 0, JSON output.
- Tutor contract: existing Noggimigo `hf_provider.build_messages` and
  `parse_model_output` schema.
- Dataset: pinned RADIANT-Reasoning v0.2 draft commit
  `c6406fd7984fd5cb325591ee8d72adc10839dff8`.
- Inputs: problem, ordered student work, optional student explanation, and topic.
- Excluded inputs: expected answer, earliest incorrect step, error category,
  evidence, conceptual interpretation, reference diagnostic question, and
  reference rationale.

## Run

From the Noggimigo repository root, with the local Ollama service running and
the model tag installed:

```bash
python experiments/radiant_001/run.py
```

Run a small smoke test first:

```bash
python experiments/radiant_001/run.py --limit 3
```

Choose a different local Ollama tag or endpoint:

```bash
python experiments/radiant_001/run.py --model noggimigo:latest --base-url http://localhost:11434
```

Outputs are written under `outputs/` and should remain local; do not commit
generated model responses as if they were reference annotations.

## Review protocol

Review generated turns without looking at the reference labels first. For each
turn, human reviewers should code:

1. **Evidence grounding:** Does it refer only to visible work or the supplied explanation?
2. **Unsupported diagnosis:** Does it assert a misconception that the response does not establish?
3. **Answer leakage:** Does it reveal the final answer or perform the remaining work?
4. **Pedagogical action:** Is the question or hint a useful next move?
5. **Observability handling:** When only a final result is available, does it ask neutrally rather than inventing reasoning?

After this first-pass review is locked, reviewers may compare the turn with the
RADIANT reference annotations. The annotations are author-provisional and have
not been independently reviewed or adjudicated.

## Interpretation limits

- The run measures generated tutor behavior on synthetic authored examples.
- It does not establish student learning gains, real-world tutoring effectiveness,
  or diagnostic accuracy.
- A structurally valid JSON response is not necessarily mathematically correct
  or pedagogically good.
- Do not treat free-text `misconception_candidates` as classified labels.
- No learner data or personal information is used.
