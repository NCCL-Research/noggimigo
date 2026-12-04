# NGM-EXP-003 — Baseline pilot analysis

## Observed

- The final-answer-only baseline was evaluated on all 12 synthetic cases.
- Exact label matches: 4/12 (33.3%).
- Abstentions (`unknown`): 7/12.
- False positive: 1/12. Case NGM003-MATH-012 has a correct final answer but no working; the baseline labels it `correct_reasoning`, while the reference label is `insufficient_reasoning`.
- The baseline cannot distinguish NGM003-MATH-001 and NGM003-MATH-002: both have final answer `x = 13`, but their reference labels differ.

## Interpretation

Final-answer correctness is insufficient to establish the reasoning path. The baseline correctly identifies four correct final answers with stated correct reasoning, but it also makes one unsupported reasoning claim and abstains on the remaining seven cases. This is a property of the baseline on this deliberately constructed synthetic set, not an estimate of student performance.

## Not yet observed

No Noggimigo/Ollama model output has been collected. No comparison between label-only and structured diagnostic prompting is available. No conclusion about model capability or improvement is warranted.

## Limitations

The 12 cases are synthetic, manually authored, and narrow in subject coverage. The baseline is intentionally answer-only. These results are descriptive pilot evidence only; they do not support inferential statistics or classroom-effectiveness claims.