# NGM-EXP-003 — Misconception localization pilot

**Status:** Benchmark, runner, and answer-only baseline implemented; local model execution pending.
**Data:** 12 synthetic, manually authored mathematics responses. No real student data.

## Research question
Can Noggimigo distinguish reasoning paths that produce the same final answer, and abstain when the response does not contain enough evidence?

## Exploratory hypotheses
- H1: Explicit diagnostic prompting will produce more exact misconception-label matches than Noggimigo's ordinary tutor prompt.
- H2: The model will distinguish the two x = 13 responses because their stated reasoning differs.
- H3: The model will identify a correct answer with no working as insufficient evidence rather than claiming a verified reasoning path.

These are pilot hypotheses, not confirmatory claims.

## Design
- Unit: one synthetic response to one mathematics problem.
- Sample: 12 authored cases, deliberately balanced for diagnostic contrasts rather than population representativeness.
- Input: problem statement, full learner response, and extracted final answer.
- Hidden target: expected_label and rationale; neither is included in model prompts.
- Conditions: (1) final-answer-only correctness baseline; (2) existing Noggimigo tutor prompt with no diagnostic-label instruction; (3) local Ollama with a label-only diagnostic prompt; (4) the same local Ollama model with structured evidence-grounded output.
- Primary outcome: exact label accuracy for automatically scored conditions. The ordinary tutor condition requires blinded manual coding because it produces natural tutor text, not a diagnostic label.
- Secondary outcomes: accuracy on same-final-answer contrasts, abstention on insufficient-evidence cases, valid output rate, evidence-quote presence, and latency.
- Controlled variables: dataset, model tag, temperature (0), and runner version.
- Independent variable: diagnostic condition.
- Dependent variables: predicted label, abstention, evidence quote, parse success, and latency.
- Known confounds: small hand-authored dataset; narrow mathematics domain; label boundaries may overlap; local model quantization/runtime may affect output.
- Sample-size justification: implementation pilot to expose pipeline defects and case-level failure modes, not estimate general tutoring accuracy or support inferential statistics.

## Baseline
The answer-only baseline compares the final answer with the reference answer. It predicts correct_reasoning when the strings match and unknown otherwise. This intentionally tests the limitation of answer correctness: a correct final answer does not establish a correct reasoning path.

## Execution
From the repository root:

    python experiments/NGM-EXP-003/run.py --baseline-only
    python experiments/NGM-EXP-003/run.py --model llama3.2:latest

The first command evaluates the answer-only baseline. The second queries local Ollama at http://localhost:11434 using the existing Noggimigo tutor prompt and two diagnostic prompt variants. Raw text, parsed outputs, errors, timestamps, model tag, and latency are saved under outputs/.

Do not edit held-out cases after inspecting model outputs. Do not train or tune on this dataset.

## Analysis and integrity
Report each condition separately with denominators. The ordinary tutor condition must be scored by blinded human coding; do not treat unscored free-text outputs as zero accuracy. Include case-level errors and inspect the same-final-answer contrast. Do not treat synthetic cases as independent learners. No p-values or classroom-effectiveness claims are warranted.

## Current result status
The final-answer-only baseline was evaluated on all 12 synthetic cases. It achieved 4/12 exact label matches (33.3%), abstained on 7/12, and made one unsupported correct_reasoning prediction for a correct final answer with no working. Raw predictions and descriptive analysis are saved under results/. No Noggimigo/Ollama model outputs have been collected, so no model comparison or model-performance claim is available. The committed runner has not yet been invoked from a local repository checkout.