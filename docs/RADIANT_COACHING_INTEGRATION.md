# RADIANT Coaching Integration Contract

**Status:** Proposed interface, version 0.1.0  
**Purpose:** Define the advisory boundary between Noggimigo and RADIANT.

## Roles

- **Noggimigo** is the tutor and remains authoritative for answer verification, lesson state, and progression.
- **RADIANT** is Noggimigo's Mega Coach, containing Values, Reasoning, and Coherence sub-coaches.
- RADIANT assessments are advisory. They do not directly modify learner records, mark answers correct, or advance lessons.

## Initial data flow

`NoggimigoSession` (or a future export adapter) produces a minimized, structured attempt record. RADIANT evaluates that record and returns a versioned coaching report. The first integration is offline/advisory; it does not alter live tutoring behaviour.

## Attempt record: required concepts

The first schema should capture:
- schema version and unique attempt ID
- task/lesson identifier where safe to share
- prompt shown to the learner
- learner response and visible intermediate work, when available
- deterministic answer-verification outcome, clearly marked as Noggimigo's result
- feedback actually shown
- pedagogical action, if any
- relevant curriculum/knowledge-component identifiers
- provenance and timestamps where needed

Do not export names, contact details, school identifiers, or other direct identifiers. Avoid exporting raw session history by default. The export must support field minimization and explicit omission.

## Assessment report

RADIANT returns:
- one independent assessment from each of Values, Reasoning, and Coherence
- each assessment's coach ID/version, status, criterion-level findings, evidence references, uncertainty, and recommendations
- a Mega Coach summary that preserves disagreement and missing outputs
- schema and evaluation versions

## Safety and authority invariants

1. RADIANT cannot override Noggimigo's deterministic answer verifier.
2. RADIANT cannot change lesson progression or mastery state.
3. No coach output is treated as ground truth.
4. No missing, malformed, or failed assessment is treated as a pass.
5. A polished explanation does not establish mathematical correctness.
6. A values flag cannot be erased by another coach's score.
7. Raw learner data is minimized; synthetic fixtures are used for initial integration.
8. Recommendations are not automatically applied in the initial milestone.

## Implementation plan

1. Add versioned schema definitions and validation tests in RADIANT.
2. Add a synthetic attempt fixture matching Noggimigo's existing result fields.
3. Implement deterministic fixture sub-coaches to test orchestration, not model quality.
4. Add an export adapter in Noggimigo only after mapping actual session/result structures.
5. Add an end-to-end synthetic integration test.
6. Keep model-backed coaching and automatic recommendation adoption out of scope until separately specified and evaluated.
