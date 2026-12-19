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
- `prepare_socrateach_candidates.py`: loads the pinned SocraTeach v2 test split
  and writes local, unreviewed candidate cases without copying them into GitHub.
- `prepare_eedi_question_candidates.py`: loads only Eedi question metadata,
  strips source identifiers, and writes local question-only candidates.
- `DATASET_PROVENANCE.md`: use, license, privacy, and quality boundaries for
  the two external datasets.
- `EEDI_TALK_MOVE_CROSSWALK.md`: a cautious mapping from Eedi's talk-move
  vocabulary to Noggimigo's response-evaluation dimensions.
- `review_template.jsonl`: one blank JSONL schema example for human scores.
- `analyze_reviews.py`: descriptive summaries from completed human reviews.
- `prepare_blinded_reviews.py`: creates reviewer packets with randomized system
  labels and saves the decoding key separately.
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

Before a formal run, review all cases and change each `review_status` to
`human_author_approved` with `reviewer_count: 1`. Use
`independently_reviewed` only when at least two distinct reviewers have scored
the case. The current committed synthetic cases are drafts, so
the runner intentionally refuses to treat them as a gold set until you approve
them. `--allow-unreviewed` is available only for exploratory smoke tests and
the run manifest will record that the set was not approved.

By default the runner loads Qwen/Qwen3-0.6B at pinned revision
`c1899de289a04d12100db370d81485cdf75e47ca` and the adapter from the tracked
`models/FT-001` directory. FT-001 did not record its training-time base
revision, so the pinned comparison revision improves reproducibility but cannot
prove exact training-base identity. The runner records the requested and
resolved inference revision. It uses deterministic decoding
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


### Optional SocraTeach external-corpus candidates

Install the optional data dependency and prepare a local candidate set:

```bash
python -m pip install -e ".[data]"
python experiments/FT-002/prepare_socrateach_candidates.py --limit 100
```

The script pins the corrected SocraTeach v2 commit, selects at most one dialogue
per problem from the test split, and writes to the ignored `results/` directory.
The generated cases retain the source tutor turn and dataset answer field only
for human review. The comparison runner does **not** pass either field to the
models. Every candidate is marked `pending_human_review`; the dataset's tutor
turn and answer field are not gold labels. After reviewing and editing the
candidate file, set approved records to `human_author_approved` before a
formal run, then run:

```bash
python experiments/FT-002/run_comparison.py \
  --cases experiments/FT-002/results/socrateach_v2_candidates.jsonl \
  --output experiments/FT-002/results/socrateach_comparison.jsonl
```

This is an optional external-corpus analysis, reported separately from the
24-case synthetic suite. Do not merge the two result sets without preserving
their different provenance and review status.


### Optional Eedi question-only candidates

The Eedi helper reads only the `dq-question-metadata` config. It does not load
the tutor/student dialogue split or retain source identifiers. The dataset card
declares CC-BY-NC-SA-4.0, while the Hugging Face metadata tag conflicts; the
provenance file explains why this project follows the more restrictive card
declaration. Generated question text remains local and must not be redistributed
under the repository's general MIT license.

```bash
python experiments/FT-002/prepare_eedi_question_candidates.py --limit 100
```

The generated cases are marked `pending_human_review` and have no answer key.
Solve and review each question independently, add its reference answer, and
approve it before a formal run. The script creates candidates from question
metadata only; it does not use Eedi student responses.

### Blinded review packet preparation

After a comparison run, prepare blinded packets before scoring:

```bash
python experiments/FT-002/prepare_blinded_reviews.py \
  --comparison experiments/FT-002/results/comparison.jsonl
```

Give reviewers only `blinded_review_packets.jsonl`. Keep
`blind_key.json` private until all reviewers have submitted their scores.
The packets retain the same case context and reference material for each system,
but replace system names with randomized labels. Reviewers should score each
response independently and should not receive the model-to-label key.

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
