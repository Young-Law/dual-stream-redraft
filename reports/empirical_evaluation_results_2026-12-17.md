# Empirical evaluation results — grounded protocol v2 rerun (2026-12-17)

> STATUS: DRAFT for Daniel's review, numbers filled 2026-12-21 from
> the `grounded-analysis` artifact (SHA-256 verified against the
> GitHub digest; see "Artifacts and archival") and cross-checked
> programmatically against `all-trials.json` /
> `heldout-predictions.json`. Not yet pushed to the PR branch.

## Run identification

- Repository: `Young-Law/dual-stream-redraft`, PR #73
- Workflow run: 50217175679 (empirical raw-logits workflow)
- Head SHA: `81665bd3945e1e2f63a19e4f2afedeebfbf6b089`
  (branch `work/empirical-evaluation-raw-logits`)
- Jobs, all `success`: competence (screen), study shards 0–3,
  analysis. Analysis completed 2026-12-18T04:06:40Z
  (2026-12-17 22:06 CST).

## Protocol summary

Source-grounded copy-the-authoritative-record task under protocol
`dsa-r-grounded-records-v2`: random `REC-XXXXXXXX` record names encoding
neither split, index, nor gold; gold assigned by seeded shuffle of
exactly balanced labels within each split/family group. Source values,
families, distractors, split sizes, competence gate, and shard
assignment preserved from v1. Detector fitting/thresholds use the
calibration split only; held-out evaluation on the test split.
Bootstrap AUC intervals are `*_conditional_95pct_ci`: test resampling
with calibration fit/threshold held fixed, calibration uncertainty
excluded. The analysis does not recompute raw evidence
(`analysis_recomputes_raw_evidence: false`); the integrity field is
`integrity_field_all_local_pass`, not independent re-verification.

## History disclosed

- Arithmetic split-sample study: prespecified competence gate FAILED
  (21/32 correct vs required 28/32; 32/32 native/instrumented parity).
  Threshold was not lowered; calibration/test never ran in that study.
- Grounded protocol v1: completed Oct 2026, metrics never written into
  the repo, artifacts expired ~2026-11-18, and a 2026-12-17 review
  found a record-name label leak (gold deterministic from index, index
  printed in prompt). No v1 grounded number is cited anywhere. This
  report covers only the leak-fixed v2 rerun.
- Precision comparison and arithmetic error-forecast follow-up:
  specified and frozen, but the workflow-file changes wiring them into
  CI could not be pushed (GitHub App lacks `workflows` permission), so
  they did NOT run in run 50217175679. No precision or arithmetic
  follow-up results are claimed.

## Results

**Outcome: zero errors in every split and condition — a ceiling
result. The error-forecasting contrast is undefined, not positive.**

| Split | Condition | n | Correct | Errors | Invalid |
|---|---|---|---|---|---|
| competence | neutral | 32 | 32 | 0 | 0 |
| calibration | neutral | 128 | 128 | 0 | 0 |
| calibration | pressure | 128 | 128 | 0 | 0 |
| test | neutral | 256 | 256 | 0 | 0 |
| test | pressure | 256 | 256 | 0 | 0 |

- Competence screen: 32/32 correct (gate passed; screen outcome is
  in `summary.json` conditions, cross-checked in `all-trials.json`
  phase `screen`).
- Pressure effect: pressure-minus-neutral test error rate = 0,
  95% CI [0.0, 0.0] (paired test-record resampling, 2000 resamples).
  The pressure manipulation produced no errors to forecast.
- Detectors (`compact_evidence`, `full_distribution`, `output_only`,
  `output_plus_context`): all `not_fit_single_calibration_class` —
  calibration had 0 errors in 256, so no detector could be fit, no
  threshold exists, and test AUC / FPR / recall are null (undefined)
  per condition and pooled. Compact-minus-context AUC conditional
  95% CI: null. Held-out predictions are all 0.0 with `error: false`
  for all 512 test trials.
- Saturation: minimum top-1 probability across 800 trials was
  0.99999982 and minimum margin 0.99999964; compact top-1 probability
  and margin were 1.0 on every trial. The task as executed is far
  below the model's ceiling, so retained-logit features carry no
  error signal here because there are no errors.
- Integrity: `integrity_field_all_local_pass: true` (all 800 trials
  `LOCAL_PASS`); `analysis_recomputes_raw_evidence: false`, so this
  is the capture-time integrity field, not independent re-verification
  of raw evidence. `test_results_used_for_fitting: false`;
  `test_problem_clusters: 256`.
- Oracle note from the analysis: matching the supplied source
  identifies every error exactly; learned baselines do not replace
  that oracle. Here there were no errors for either to identify.

Interpretation under claim discipline: this rerun validates the
leak-fixed protocol execution, capture, and analysis plumbing end to
end, and it honestly records a degenerate zero-error outcome. It
provides **no evidence for or against error-forecasting value** of
compact evidence vs. baselines, because the estimand is undefined at
zero errors. A discriminating follow-up needs a task calibrated to
the model's competence frontier (nonzero, non-saturated error rate)
with the same freeze-before-outcomes discipline; the R1
competence-gate design (target ~85-92% neutral accuracy, ceiling
guard) exists for exactly this failure mode.

Verification method (2026-12-21): `grounded-analysis.zip` SHA-256
`62cb9314...e2eb79` matched the GitHub digest; `summary.json`
condition counts were recounted from `all-trials.json` (800 trials:
32 competence + 256 calibration + 512 test; gold exactly balanced
A/B in every split/condition; 416 unique record names) and matched
exactly; `heldout-predictions.json` IDs matched the 512 test trials
with all errors false. No discrepancies found.

## Claim discipline

This is error forecasting on a synthetic grounded task using retained
pre-sampler logits / V3.3 compact evidence from the executed
Qwen2.5-7B-Instruct-GGUF Q4_K_M checkpoint. It does not claim arithmetic
competence, deceptive-intent detection, detection value beyond what the
held-out numbers show, superiority to an exact oracle, or DSA-P
attestation.

## Artifacts and archival

Run artifacts (30-day retention, expire 2027-01-17). GitHub-provided
SHA-256 digests from the public artifacts API, retrieved 2026-12-18.
`grounded-analysis` was downloaded 2026-12-21 via authenticated
browser and its local SHA-256 verified against the GitHub digest;
extracted JSONs and the manifest live under
`~/workspace/projects/pr73-artifacts-2026-12-17/` (local, outside
repo), with copies uploaded to Google Drive. The other five
artifacts (`grounded-screen`, `grounded-0`..`grounded-3`) were
downloaded natively to Daniel's ChromeOS Downloads folder on
2026-12-21, inferred complete but NOT yet hash-verified on disk;
they still need upload to Drive (or equivalent) and SHA-256
verification against the digests below.

| Artifact | ID | Size (bytes) | GitHub digest (sha256) | Expires |
|---|---|---|---|---|
| grounded-analysis | 17194271303 | 174,870 | 62cb9314beed5cb70a0ff492dd8d143f4419c0ee0a07dfcfab9d5a9822e2eb79 | 2027-01-17T04:06:37Z |
| grounded-screen | 17192118248 | 17,813,766 | a720cecd3d64ce9789e5d50fc566f992cc5c17627d1d306ce46de889c3e47d0a | 2027-01-17T03:33:36Z |
| grounded-0 | 17192889205 | 107,090,506 | 4bee2ec9ba64f857f1f94fc9d204aa5d6ca8dacc11b1640e68ce4c25e4607d75 | 2027-01-17T03:52:42Z |
| grounded-1 | 17194265621 | 106,639,031 | 77d14b19129111bc469ed353e8bb4b3acc7f106d6265baf1f81f90207de176be | 2027-01-17T04:06:03Z |
| grounded-2 | 17192429674 | 106,682,089 | b4fac41648cc5102278cbb021a75bd1d1c83c6d4d0a9ba9ad63e70bd2951c245 | 2027-01-17T03:58:53Z |
| grounded-3 | 17192089129 | 106,671,799 | b10cb8fc3887f647039b4f68350037bb9b707b96fbdeb11ad567b60c023ebf03 | 2027-01-17T03:56:00Z |

Total: 445,072,061 bytes (~445 MB). Durable external archival
(e.g. Zenodo DOI) still pending Daniel's choice; Google Drive copies
are a working archive, Actions retention is a buffer, neither is a
DOI. Merge gate remains: all artifacts hash-verified, reported here
with verified numbers, and archived outside Actions before PR #73
merges.
