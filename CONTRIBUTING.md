# Contributing

This is a research reference implementation (DSA-R). Contributions are
welcome, but the claim discipline below is not optional: this repository's
credibility rests on saying exactly what has and has not been established.

## Setup

Requires Python >= 3.10 (CI tests 3.11; a compile check runs on 3.10).

```bash
python -m pip install -e ".[test]"
```

For CPU-only torch (avoids the multi-GB CUDA build), install the pinned CPU
wheel first, as the real-model workflow does:

```bash
python -m pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
```

## Checks before opening a PR

```bash
python -m dualstream.cli conformance v2.10
python -m pytest
```

Both must pass. The conformance command is the deterministic v2.10 Phase 1
check; the test suite uses local fixtures/mocks and should not download
large models.

## Claim discipline

- **DSA-R vs DSA-P.** This codebase implements DSA-R (research/software
  assurance). It does not implement DSA-P device/enclave attestation,
  independent-validator deployment, or compromised-host resistance. Do not
  add language implying otherwise.
- **Wire compatibility is forever.** V3.1 (`0x0301`) and V3.2 (`0x0302`)
  artifacts must remain decodable by their version-specific decoders and
  must never be silently reinterpreted or upgraded as V3.3 (`0x0303`).
  New generation defaults to V3.3.
- **Experiments:** freeze protocol, splits, and analysis before observing
  held-out outcomes; label post hoc findings as post hoc; preserve failed
  gates and negative results in the record rather than tuning around them.
  A competence gate that fails stays failed in the write-up.
- **Artifacts:** GitHub Actions artifacts expire (14–30 days in current
  workflows). Anything a report cites needs a durable archive copy with
  SHA-256 hashes recorded in the report within that window. See
  `reports/ARTIFACT_STATUS.md` for why this rule exists.
- **Docs:** if implementation status changes, update
  `docs/v2.10_conformance_matrix.md` (authoritative) and the
  [docs index](docs/README.md) in the same PR. Mark superseded documents
  as superseded instead of deleting them.

## Pull requests

- Keep PRs scoped to one concern; experiment PRs should not carry
  unrelated refactors, and refactors of the evidence core should be
  move-only with byte-exact tests.
- Describe what was verified and how (commands run, results), and state
  explicitly what the change does *not* establish where relevant.
