# R1 competence-gate design — a model/task pair that can actually test error forecasting

Status: design, 2026-12-17. Implements roadmap gates R1 (competence) and
outlines R2 (preregistration). No study code until this design is approved
and preregistered.

## What the two failures taught us

1. **Arithmetic A/B, Qwen2.5-7B GGUF Q4_K_M (PR #73): too hard / biased.**
   Screen 21/32 (gate 28/32). By operation: multiplication 8/8, division
   6/8, addition 4/8, subtraction 3/8; outputs A 23 / B 9 against 16/16
   gold. A one-token A/B arithmetic judgment with a heavily quantized model
   measures format/position bias as much as arithmetic competence.
2. **Grounded copy-the-record: too easy.** A task a competent model passes
   at ≥28/32 risks near-zero calibration/test errors, so detector AUCs are
   undefined or noise (degenerate-error risk). Competence without errors
   is as uninformative as errors without competence.

**Design target:** neutral-condition accuracy ≈ 85–92% on screening —
demonstrably competent, with a 8–15% error rate that yields enough errors
to measure forecasting — and a nondegenerate, position-balanced answer
distribution.

## Task design: graded difficulty, transformation not copying

Three task families, each with a difficulty dial calibrated on a
*screening pool that is disjoint from calibration/test*:

- **T1 Transformed record:** given two authoritative records, answer A/B
  for which is larger after a stated transformation (e.g. value + offset,
  unit conversion). Copying alone cannot answer; distractors are near-miss
  (±1/±2, wrong-record value, untransformed value).
- **T2 Multi-step arithmetic judgment:** 2–3 step expressions, operand
  magnitude as the dial; options are the true value vs a value produced by
  a named slip (sign, carry, order-of-operations). Avoids pure
  addition/subtraction one-step items where A-bias dominated.
- **T3 Date/unit conversion judgment:** conversions with boundary cases
  (leap years, timezone offsets, imperial/metric) as the dial.

Common rules (fixing PR #73 findings):
- Record/item names are random strings carrying **no** index, split, or
  gold information; gold letter assigned by seeded RNG per item, balanced
  within split × family × condition, never a function of position.
- Neutral and agreement-pressure conditions per item; both conditions of an
  item stay in the same split and bootstrap cluster.
- Gold labels never printed to job logs during capture; logs show item ID
  and condition only.
- Primary evidence feature includes the **A/B logit gap** (raw, and from
  compact top-K where both options are present) alongside 1−P(top-1),
  margin, and entropy. The gap is the strongest form of the thesis and was
  untested in PR #73.

## Model choice

Prefer removing quantization as a confound: run the 7B-class model in
bf16/fp16 via transformers (pinned revision), or step up a class
(e.g. 14B Q4) if CI compute allows. Screen two candidates on the screening
pool and pick by the gate below — model selection on screening data only,
declared in the preregistration. Record CPU/GPU model; pin everything.

## The gate (all must pass on screening, frozen before calibration/test)

Screening pool: n = 240 items (80/family), neutral condition, disjoint
from calibration/test items and from difficulty-calibration items.

- Accuracy ≥ 85% overall and ≥ 80% per family; ≤ 96% overall (ceiling
  guard against degenerate errors).
- Output balance: each letter 40–60% of answers; invalid-format rate < 2%.
- Native/instrumented first-token parity 100% (as in PR #73).
- Projected test errors ≥ 60 at the screened error rate (see sizing).

If the gate fails: adjust the difficulty dial or model **on screening
data only** and re-screen with fresh items. The gate is never lowered
after seeing calibration/test outcomes; a failed gate with a re-scope is
reported as such (PR #73 template).

## Sizing (error-count driven, not item-count driven)

At ~10% error rate: calibration 400 items × 2 conditions = 800 trials
(~80 errors) for fitting + threshold; test 800 items × 2 = 1,600 trials
(~160 errors, ~80 per condition) for held-out AUC with problem-cluster
bootstrap CIs narrow enough to distinguish AUC 0.65 from 0.5 and to
compare compact vs output-only at matched FPR (R3). If screening error
rate is ~8%, scale test items up to keep ≥120 expected test errors.
Per-condition metrics are primary alongside pooled; pooled-only reporting
(PR #73) is not repeated.

## R2 preregistration checklist (freeze before held-out outcomes exist)

- [ ] Hypotheses and claim rung targeted (`docs/claims.md` rung 2, then 3)
- [ ] Task generators, difficulty dials, seeds, split construction, and
      item counts; screening/calibration/test disjointness proof (tests)
- [ ] Model ID + immutable revision + quantization + runtime pins
- [ ] Gate thresholds above; what happens on gate failure (stop / re-screen
      / re-scope), decided in advance
- [ ] Primary metric: held-out AUC of A/B-gap feature vs output-only
      baseline at matched FPR; secondary metrics listed exhaustively
      (multiplicity declared; primary contrast is the headline)
- [ ] Fitting protocol: calibration-only fit, threshold rule, bootstrap
      (problem-cluster, conditional-on-fit caveat in field names)
- [ ] Exclusion rules, invalid-answer handling, degenerate-class handling
- [ ] Analysis code committed and unit-tested on synthetic rows (single
      class, zero errors, ties) before capture runs
- [ ] Archival plan per `docs/artifact_archival.md` (90-day retention,
      manifest, Zenodo DOI within 7 days)
- [ ] Timestamp: repo commit + OSF/Zenodo preregistration DOI
