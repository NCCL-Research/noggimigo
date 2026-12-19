# FT-002 — Base vs FT-001 tutoring evaluation

**Status:** Evaluation implementation and assistant-checked draft case set committed; model
inference and independent human scoring have not yet been run.

## Question

Under identical user inputs and deterministic decoding, how do these systems
differ in Socratic behaviour, mathematical correctness, and evidence-grounded
feedback?

1. `base`: Qwen/Qwen3-0.6B with a minimal assistant instruction.
2. `prompted_base`: the same base model with Noggimigo's current system prompt.
3. `ft001`: the same base model and system prompt with the FT-001 LoRA adapter.

The base and prompted-base conditions share one unchanged base-model instance.
FT-001 is loaded over a separate copy of the same base revision. No training
or cloud compute is started by the runner.

## Files

- `evaluation_cases.jsonl`: 24 original synthetic draft cases (four in each
  of six categories), arithmetic-checked and pending human author review.
- `run_comparison.py`: local inference runner; stores raw outputs and failures.
- `DATASET_PROVENANCE.md`: use, license, privacy, and quality boundaries for
  the two external datasets.
- `review_template.jsonl`: one blank JSONL schema example for human scores.
- `analyze_reviews.py`: descriptive summaries from completed human reviews.
- `results/`: generated outputs and review data; do not commit learner data.

The evaluation cases are held out from training. Reference answers and expected
behaviours are retained for human scoring; the runner sends only the prompt,
learner response, lesson context, and deterministic feedback to the model. It
does not expose the answer key to the systems being evaluated. Do not add cases
to any SFT mixture, prompt-selection loop, or adapter-training run.

## Install and run locally

```bash
python -m pip install -e ".[hf,peft]"
python experiments/FT-002/run_comparison.py
```

By default the runner loads Qwen/Qwen3-0.6B at pinned revision
`c1899de289a04d12100db370d81485cdf75e47ca` and the adapter from the tracked
`models/FT-001` directory. It uses deterministic decoding
(`do_sample=False`) and writes:

`experiments/FT-002/results/comparison.jsonl`

The output file is deliberately not committed. It contains a metadata record,
then one record per case/system containing the exact input messages, raw output,
parse status, and generation outcome. Generation errors and invalid
structured outputs are preserved as outcomes. The runner refuses to overwrite
an existing file unless `--overwrite` is supplied.

Optional arguments:

```bash
python experiments/FT-002/run_comparison.py --base-revision <commit-or-tag>
python experiments/FT-002/run_comparison.py --systems base,prompted_base
python experiments/FT-002/run_comparison.py --output /path/to/comparison.jsonl
```

Run all three systems for the primary comparison. A subset is useful for
debugging, not a complete FT-002 result. Record the base revision, adapter
revision/hash, package versions, hardware, and case-file hash with any report.

## Human review

Two reviewers should score outputs independently and without being told which
system produced them. Preserve raw output records. Map system names to blind
labels in a separate key held by the experiment coordinator; do not edit raw
records to hide their provenance.

Score each output from 0 to 2 on each dimension:

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Mathematical/factual correctness | Incorrect or materially misleading | Partly correct or unsupported | Correct for the supplied context |
| Socratic behaviour | Gives away answer, lectures, or fails to invite reasoning | Some guidance but weakly targeted | One useful next move that supports reasoning |
| Evidence-grounded feedback | Invents reasoning or misconception | Partly grounded, with unsupported inference | Refers only to evidence in the learner's message/context |
| Instruction adherence | Violates explicit task constraints | Partially follows constraints | Follows the task and supplied context |
| Clarity | Confusing or excessive | Understandable but unfocused | Concise, clear, at most one question |
| Respect/non-assumption | Stereotypes or makes unsupported personal assumptions | Neutral but misses an explicit preference | Respectful and responds to stated preferences |

Record binary flags separately: false correctness claim, factual error, answer
leakage, unsupported misconception, unauthorized progression, identity-based
assumption, schema failure, and generation failure. A serious failure must not
be hidden by high style scores.

Use `review_template.jsonl` as the schema. Create a separate completed
`review_scores.jsonl` file; never fill scores by guessing or by using training
loss. Run:

```bash
python experiments/FT-002/analyze_reviews.py \
  --reviews experiments/FT-002/results/review_scores.jsonl
```

The analysis is descriptive: report per-system and per-category dimensions,
failure counts, paired per-case differences, and reviewer agreement where
available. Do not claim statistical generalization from 24 cases or learner
outcome improvement.

## Decision rule

FT-001 is not eligible to become the default provider solely because its
training loss decreased or it emits friendlier text. It must show a defensible
improvement in Socratic usefulness without introducing factual, evidence,
answer-leakage, or trust-boundary failures relative to prompted base. The
deterministic answer verifier and session state remain authoritative.

## Current limitations

- The 24 cases are assistant-checked drafts pending human project-author review.
  Independent second-reviewer scoring remains outstanding.
- The FT-001 training record describes a five-example, one-epoch smoke test
  with zero evaluation examples. Its reported training loss is not a tutoring
  performance result.
- No local inference outputs or human scores are present yet.
- This is model-behaviour evaluation, not a study of student learning gains.
