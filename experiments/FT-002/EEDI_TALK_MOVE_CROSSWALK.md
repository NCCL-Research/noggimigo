# Eedi talk-move crosswalk for FT-002

Source: [Eedi/Question-Anchored-Tutoring-Dialogues-2k](https://huggingface.co/datasets/Eedi/Question-Anchored-Tutoring-Dialogues-2k).

The Eedi dataset card describes GPT-applied talk-move predictions, including
Keep Together, Revoicing, Press for Accuracy, Press for Reasoning, Restating,
and Getting Student to Relate. These labels are useful as a vocabulary for
tutoring actions, but they are not treated as ground-truth labels for Noggimigo.

| Eedi talk move | FT-002 evaluation connection | Important distinction |
|---|---|---|
| Press for Reasoning | Socratic behaviour; ask the learner to explain or justify a step | A question is useful only when it follows from the learner's actual work |
| Press for Accuracy | Mathematical correctness and misconception correction | The model must not agree with an incorrect answer to maintain rapport |
| Revoicing | Evidence-grounded feedback | Restate only what the learner actually said; do not invent a reasoning path |
| Restating | Clarity and checking shared understanding | Repetition alone is not a useful next teaching move |
| Keep Together | Conversational continuity and acknowledgement | Warmth is not a substitute for correct mathematics |
| Getting Student to Relate | Optional use of concrete examples and connections | The dataset card discusses a known limitation of this label in 1:1 tutoring |

The crosswalk is a design aid, not a label conversion table. Eedi's
`TalkMovePrediction` values were model-applied annotations and should not be
treated as independently adjudicated truth. FT-002 scores the generated
response against its own rubric and the evidence available in the prompt.

No Eedi dialogue text, intervention identifiers, user identifiers, or question
records are included in this file or the committed evaluation cases.
