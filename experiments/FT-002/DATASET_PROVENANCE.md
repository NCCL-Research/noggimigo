# FT-002 dataset provenance and use boundaries

This experiment consults two public Hugging Face datasets as external research
sources. The committed evaluation cases are independently authored and do not
contain copied dialogue turns, student messages, user identifiers, or dataset
rows.

## SocraTeach SFT

- Repository: https://huggingface.co/datasets/meric533/socrateach-sft
- Dataset card license: ODC-BY.
- Corrected revision: `v2`, pinned at commit
  `2ac133f36083935572242d86176386fe462681c5`.
- v2 split sizes reported in its card: train 29,809, validation 1,710,
  test 1,723.
- Relevant structure: multi-turn `messages`, `problem_id`, `dialogue_id`,
  `answer`, `source`, and `kind`.

The dataset card states that v2 removes 225 dialogues (0.67%) where a tutor
affirmed an incorrect student arithmetic result. It also explicitly warns that
the arithmetic scan does not make the data clean: prose errors, incorrect
problem setup, and multi-step reasoning errors may remain. The `main` revision
still points to v1. A small inspection of the v1/main test split showed an
example where the worked arithmetic and answer metadata did not agree. This
reinforces that neither tutor messages nor the `answer` field should be treated
as automatically correct.

The candidate-preparation script loads the corrected test split at
`meric533/socrateach-sft@2ac133f36083935572242d86176386fe462681c5`, never the
moving `main` branch. It selects at most one dialogue per problem and writes
local candidate cases for human review. The dataset answer field and source
tutor turn are retained only as reviewer context; the comparison runner does
not pass them to the evaluated models. Candidates remain pending until a human
approves them. SocraTeach informs the evaluation's Socratic one-step,
mistake-handling, answer-withholding, and final-confirmation dimensions. It is
not silently added to FT-001 training data, and its test split is not
represented as an independently adjudicated gold standard.

## Eedi Question-Anchored Tutoring Dialogues 2k

- Repository: https://huggingface.co/datasets/Eedi/Question-Anchored-Tutoring-Dialogues-2k
- Dataset card declares CC-BY-NC-SA-4.0; Hugging Face metadata currently
  exposes a conflicting `cc-by-nc-4.0` tag. We conservatively follow the
  dataset-card's more restrictive CC-BY-NC-SA-4.0 declaration and do not
  redistribute its dialogue or question rows.
- The card describes real tutor-student conversations from Eedi, including
  learners around age 12, and reports privacy review and anonymization while
  warning that residual sensitive content may remain.
- Relevant schema: intervention-level message sequence, tutor/student role,
  message text, and model-predicted talk-move labels; separate question and
  subject metadata.

We use the public schema and talk-move taxonomy to inform evaluation categories
(e.g. asking for reasoning, revoicing, keeping the learner engaged, and pressing
for accuracy). The optional candidate-preparation script loads only the
question-metadata config, not the real tutor/student dialogue split. It strips
source identifiers and writes local, unreviewed question candidates; the output
is ignored by Git. We do not copy or redistribute dialogue text, user
identifiers, or question records into this repository. This avoids turning anonymized
conversations involving minors into a new public training/evaluation corpus.
Any future row-level use must remain consistent with the dataset's
non-commercial share-alike terms, privacy constraints, and Eedi's stated
out-of-scope uses. This repository is not a commercial-use authorization.

## Evaluation-set provenance

`evaluation_cases.jsonl` contains original, synthetic cases authored for
FT-002. They are not sampled from either dataset and are not derived from
specific student conversations. Their mathematical reference values and expected behaviours were checked for
internal consistency during drafting. The file marks these cases
`assistant_checked_pending_human_review`: the human project author must review
and approve them before they are treated as a frozen gold set. Independent
second-reviewer scoring is also required before making a multi-reviewer claim.

## Reproducibility

Record the exact dataset revisions, package versions, model revision, adapter
revision/hash, tokenizer revision, generation settings, hardware, and
evaluation-case file hash in each run. Never use the held-out cases to select
training examples, tune prompts, or make another adapter. If any case is
changed after outputs are generated, assign a new evaluation-set version and
rerun all systems.
