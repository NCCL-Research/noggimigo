# FT-002 dataset provenance and use boundaries

This experiment consults two public Hugging Face datasets as external research
sources. The committed evaluation cases are independently authored and do not
contain copied dialogue turns, student messages, user identifiers, or dataset
rows.

## SocraTeach SFT

- Repository: https://huggingface.co/datasets/meric533/socrateach-sft
- Dataset card license: ODC-BY
- Revision used for inspection: `v2` (the dataset card identifies this as the
  corrected revision).
- Reported split sizes on the inspected main revision: train 30,000,
  validation 1,724, test 1,743.
- Relevant structure: multi-turn `messages`, `problem_id`, `dialogue_id`,
  `answer`, `source`, and `kind`.

The dataset card explicitly documents an arithmetic-labeling erratum in the
older revision: 225 dialogues in `main` contain a tutor affirming an incorrect
student calculation. New training work must pin `revision="v2"`; reproducing
older published training requires the exact older revision and an explicit
warning. We did not treat the dataset's `answer` field or tutor messages as
automatically correct. A small inspection of the old/main test split also
showed a dialogue whose worked arithmetic and answer metadata did not agree.
This is why no SocraTeach dialogue is copied into the gold evaluation set.

SocraTeach informs the evaluation's Socratic one-step, mistake-handling,
answer-withholding, and final-confirmation dimensions. It is not silently
added to FT-001 training data, and its test split is not represented as an
independently adjudicated gold standard.

## Eedi Question-Anchored Tutoring Dialogues 2k

- Repository: https://huggingface.co/datasets/Eedi/Question-Anchored-Tutoring-Dialogues-2k
- Dataset card license: CC-BY-NC-SA-4.0.
- The card describes real tutor-student conversations from Eedi, including
  learners around age 12, and reports privacy review and anonymization while
  warning that residual sensitive content may remain.
- Relevant schema: intervention-level message sequence, tutor/student role,
  message text, and model-predicted talk-move labels; separate question and
  subject metadata.

We use the public schema and talk-move taxonomy to inform evaluation categories
(e.g. asking for reasoning, revoicing, keeping the learner engaged, and pressing
for accuracy). We do not copy or redistribute dialogue text, user identifiers,
or question records into this repository. This avoids turning anonymized
conversations involving minors into a new public training/evaluation corpus.
Any future row-level use must remain consistent with the dataset's
non-commercial share-alike terms, privacy constraints, and Eedi's stated
out-of-scope uses. This repository is not a commercial-use authorization.

## Evaluation-set provenance

`evaluation_cases.jsonl` contains original, synthetic cases authored for
FT-002. They are not sampled from either dataset and are not derived from
specific student conversations. Their mathematical reference values were
checked by the author when the file was created. The review status is therefore
`author_checked`, not independently adjudicated. Independent second-reviewer
scoring is still required before making a multi-reviewer claim.

## Reproducibility

Record the exact dataset revisions, package versions, model revision, adapter
revision/hash, tokenizer revision, generation settings, and evaluation-case
file hash in each run. Never use the held-out cases to select training examples,
tune prompts, or make another adapter. If any case is changed after outputs are
generated, assign a new evaluation-set version and rerun all systems.
