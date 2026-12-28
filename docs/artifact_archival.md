# Artifact archival policy and procedure

Status: adopted 2026-12-17 (Phase S). Applies to every experiment whose
results are cited in a report, PR, manuscript, or `docs/claims.md`.

## Why

GitHub Actions artifacts expire (14–30 days in current workflows; 90 days
maximum). Two cited evidence sets — the Oct 14 2026 pilot and PR #73's
grounded study — passed their retention windows before being archived
elsewhere. For a provenance project, expired evidence is a broken claim.

## Policy

1. **Permanent home within 7 days of the run.** Zenodo (DOI, versioned) is
   primary; a GitHub Release asset is the mirror. Bulk data >2 GB (raw
   logits, full frames) may live on Zenodo/Hugging Face Datasets with the
   DOI/URL recorded in the manifest.
2. **Manifest in-repo, bulk data in archive.** Each cited experiment gets
   `reports/<study>/manifest.json` (template:
   `reports/manifest.template.json`) plus aggregate results and analysis
   code in the repo. The manifest records: protocol ID and preregistration
   pointer, git commit, model ID + immutable revision, dependency lock
   hash, seeds, every artifact filename + SHA-256 + size, archive DOI/URL,
   ephemeral-copy expiry, and claim status (exploratory/confirmatory,
   gate outcomes including failures).
3. **Actions retention is a buffer, not storage.** Workflows that produce
   citable evidence set `retention-days: 90` and print a manifest skeleton
   (filenames, sizes, SHA-256) in the job summary so archiving is
   copy-paste, not archaeology.
4. **Honest gaps.** If artifacts expire before archival, the manifest
   records `"status": "artifacts_expired"`, what aggregate numbers/hashes
   survive in reports, and which claims are downgraded as a result.
   Dead links are replaced by that record, never left to rot.

## Procedure (per experiment, ~1 hour)

1. Download all run artifacts before the retention window closes; verify
   SHA-256 against any hashes printed in job logs/reports.
2. Assemble the archive bundle: raw evidence, compact artifacts, trial
   tables, analysis outputs, protocol/decision record, environment capture
   (package versions, CPU model, workflow run IDs/URLs).
3. Upload to Zenodo as a new versioned record (or new version of the
   project record); reserve/record the DOI. Mirror to a GitHub Release if
   size permits.
4. Write `reports/<study>/manifest.json` from the template; link the DOI
   from the report and from `docs/claims.md` if a claim rung cites it.
5. In the PR that reports results, confirm: manifest present, DOI resolves,
   hashes in manifest match the archived bundle, claim status matches
   `docs/claims.md`.

## Backfill queue

- Oct 14 2026 pilot (`reports/core_dsa_arithmetic_pilot_2026-10-14.md`):
  artifacts past 14-day retention; recover from any local download or mark
  `artifacts_expired` with surviving aggregates/hashes.
- PR #73 grounded study: same, past 30-day retention; if unrecoverable,
  the rerun (with record-name leak fixed) becomes the citable run and is
  archived under this policy from day one.
