# Documentation index

Status key: **current** = describes the implementation as of the v2.10
baseline on `main`; **historical** = preserved for provenance, superseded by
later documents. Where documents disagree, the conformance matrix is
authoritative for per-requirement implementation status.

## Spec & conformance (current)

- [v2.10 conformance matrix](v2.10_conformance_matrix.md) — authoritative
  per-requirement status (Phase 1 scope; not complete v2.10 conformance).
- [v2.10 implementation notes](v2.10_implementation.md)
- [v2.10 migration](v2.10_migration.md) — legacy V3.1/V3.2 artifacts are
  decoded, never silently upgraded to V3.3.
- [v2.10 portable verifier work contract](v2.10_portable_verifier_work.md)
- [v2.10.1 review corrections](v2.10_review_corrections.md)
- [Security model](security_model.md) — DSA-R software assurance scope;
  DSA-P requires external device-bound evidence.
- [Portable verifier](portable_verifier.md)
- [Retention assurance](retention_assurance.md) — software retention
  lifecycle implemented; complete end-to-end assurance with independent
  validation not yet implemented.
- [Hybrid adaptive evidence](hybrid_adaptive_evidence.md)

## Operations

- [DSA v2.5 operational clarifications](dsa_operational_clarifications.md) —
  historical; parts superseded by the v2.10 documents above.

## ARC sidecar (heuristic, not probe-backed)

- [ARC-DSA trace schema](arc_dsa_trace_schema.md)
- [ARC solver](arc_solver.md)
- [Kaggle submission output](kaggle_submission.md)

## Experiments

- [H4-C model-in-the-loop preregistration](h4c_model_in_loop_preregistration.md)
- [H4-C tiny GPT-2 smoke record](h4c_tiny_gpt2_smoke.md)
- [H4-B schedule-aware evasion evidence](jss_h4b_evidence.md)
- [JSS submission package notes](jss_submission_package.md)

## History

- [Repository baseline before v2.10 alignment](repository_baseline.md) —
  historical.
- [v2.6 pipeline alignment](v2.6_pipeline_alignment.md) — historical.
- [history/](history/) — critique issue matrix, reviewer response memo, and
  the v2.6 adversarial operational revision.
- [changelog/](changelog/) — per-version changelogs for v2.6 and v2.9.
  The going-forward changelog is [`../CHANGELOG.md`](../CHANGELOG.md).

## Reports

Experiment reports live in [`../reports/`](../reports/), including the
artifact-status record for expired GitHub Actions artifacts.
