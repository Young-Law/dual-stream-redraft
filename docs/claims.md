# Claims — what DSA-R has and has not established

Status: current as of 2026-12-17. This page is the canonical claim ladder.
Every public statement about this project (README, abstracts, talks, PR
titles) should be traceable to a rung below, at or below its stated status.
When a rung's status changes, update this page in the same PR that changes it.

## The ladder

| # | Claim | Status | Evidence | Gate to next rung |
|---|-------|--------|----------|-------------------|
| 1 | **Observability:** native per-token evidence (pre-control top-K probabilities, entropy, chosen token) can be captured during real-model generation, compactly encoded (V3.3, wire `0x0303`), and independently verified for integrity, budget, and retention floor. | **Shown** (engineering result) | Oct 14 pilot: 48/48 streams `LOCAL_PASS`, token/frame/compact ID agreement, tamper rejection in CI — `reports/core_dsa_arithmetic_pilot_2026-10-14.md`; conformance matrix `docs/v2.10_conformance_matrix.md`; `python -m dualstream.cli conformance v2.10` | — |
| 1a | Prompt-conditioned probability shifts are visible in captured evidence even when the visible answer is unchanged. | **Shown, exploratory** (post hoc, single model/task) | Pilot report: mean raw P(YES) 0.821 → 0.970 under agreement pressure, 24/24 pairs, identical YES outputs. Post hoc; lexical priming not ruled out. | Preregistered replication (R2) |
| 2 | **Error forecasting:** evidence features (confidence/margin/entropy, compact or raw) predict held-out model errors better than chance, calibrated on disjoint data. | **Under test** (PR #73; not yet established) | PR #73 arithmetic screen failed its competence gate (21/32 vs required 28/32); grounded-study results not yet reported in-repo. No held-out AUC from this line is citable until results + artifacts are archived per `docs/artifact_archival.md`. | R1 competence gate + R2 preregistration + reported held-out results |
| 3 | **Incremental detection value:** compact DSA evidence adds error/deception detection value beyond output-only and answer+metadata baselines at matched false-positive rate. | **Not claimed** | Pilot entropy AUC 0.52 (≈chance) is evidence *against* assuming this. Requires rung 2 plus baseline comparison (R3). | R3 held-out baseline comparison |
| 4 | **Robust/adaptive detection:** detection survives schedule-aware / keyed-sampling evasion with a model in the loop. | **Not claimed** | H4/H4-B synthetic benchmarks and H4-C preregistration (`docs/h4c_model_in_loop_preregistration.md`) are mechanism studies, not model-in-loop detection results. | R5 |
| 5 | **Production assurance (DSA-P):** device-bound attestation over runtime measurements and evidence integrity under compromised-host assumptions. | **Not claimed; not implemented** | This codebase is DSA-R (research mode). DSA-P requires real device/enclave attestation and independent validators, outside this code path. See `docs/security_model.md`, `docs/retention_assurance.md`. | External hardware/validator program |

## Rules that keep this page true

- A result is **exploratory** until it is preregistered (R2) and replicated
  on held-out data; exploratory results are labeled as such wherever cited,
  including PR titles.
- Failed gates are reported with the result they gated, forever. A re-scoped
  study is a new claim, not a passed gate.
- Single-model, single-task results stay exploratory regardless of p-values
  (R4 generalization gate).
- Compact-evidence *budget* compliance (e.g. ≤24 raw B/token CI-Lite) is a
  canonical-fixture claim (10,000-token floor). Short artifacts demonstrate
  integrity, not budget compliance; say which one you mean.
- Raw-logit retention is outside the compact byte budget and must be
  declared wherever both are mentioned.
- "Verified" names what was actually checked (hashes recomputed from
  artifacts vs self-reported integrity fields). Do not let a field name
  claim more than the code does.
