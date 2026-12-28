# Experiment artifact status

Recorded 2026-12-17. This file exists so nobody cites dead artifact links
as if the underlying evidence were still retrievable. **No artifacts were
rescued in preparing this record.** If the maintainer downloaded any of
these artifacts before expiry, this file should be updated with the archive
location and SHA-256 hashes, and the status changed accordingly.

## Oct 14, 2026 arithmetic pilot — artifacts expired

- Report: `core_dsa_arithmetic_pilot_2026-10-14.md` (this directory).
- GitHub Actions run: `38622850702`
  (https://github.com/Young-Law/dual-stream-redraft/actions/runs/38622850702)
- Artifact ID: `11921764704` (raw run folders, JSONL frames, compact V3.3
  evidence, independent verification, fixture, task answers,
  `pilot-trials.json`).
- Retention was 14 days; the artifact expired around **2026-10-28** and is
  no longer downloadable from GitHub.
- What survives in-repo: the aggregate results and interpretation in the
  report, the fixed protocol/scoring code
  (`experiments/core_signal_pilot.py`), the fixture SHA-256
  (`21e5edc5d0abf8f819c8564e2846f7e988f2d65342b30cbdd21a4d552a5267fb`),
  and the pinned model revision
  (`Qwen/Qwen2.5-0.5B-Instruct` @
  `a338b55dd21219a5f4da42bc11a9313d1a27d4cc`).
- Consequence: trial-level figures (including the post hoc P(YES) shift
  reproduction, which needs `pilot-trials.json`) cannot be re-derived from
  GitHub. Reproduction requires rerunning the pinned protocol or a
  maintainer-held download.

## PR #73 (Oct 19, 2026) raw-logit studies — artifacts expired

- PR: #73, "Complete DSA-R 7B split-sample evaluation with raw-logit
  retention" (open at time of writing; results not yet reported in-repo).
- Runs: arithmetic competence screen `39269568772` (gate failed, 21/32 vs
  required 28/32); first grounded run `39271729872`; final grounded run
  `39276123965` (competence + 4 study shards + analysis, all succeeded).
- Retention was 30 days; artifacts (including `grounded-analysis` and the
  raw-logit shard artifacts, ~487 MB total) expired around **2026-11-18**
  and are no longer downloadable from GitHub.
- What survives: the study code and decision record on the PR branch
  (`work/empirical-evaluation-raw-logits`), including the failed-screen
  record and the explicitly post hoc precision observation on screen data.
  The grounded study's headline metrics existed only in the expired
  analysis artifact and are **not** recorded in the repository.
- Consequence: PR #73 cannot be merged as a completed evaluation on the
  existing evidence. It needs a rerun (after the record-name label-leak
  fix identified in review) with results reported in-repo and evidence
  archived durably, or an explicit decision to park/close it with this
  record as the rationale.

## Policy going forward

- Any experiment a report or manuscript cites gets a durable archive copy
  (e.g. Zenodo DOI and/or GitHub Release asset) with SHA-256 hashes
  recorded in the report, within the Actions retention window.
- Actions `retention-days` is a buffer, not an archive.
- If artifacts do expire, record it here and in the citing report —
  honest gaps beat dead links.
