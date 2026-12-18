# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Historical per-version changelogs (v2.6, v2.9) live in
[`docs/changelog/`](docs/changelog/). Note that three version concepts
coexist in this repository and are not interchangeable: the package version
(`pyproject.toml`), the DSA spec version (v2.10), and the compact-evidence
wire version (`0x0303`).

## [Unreleased]

### Added

- Documentation index (`docs/README.md`), `CONTRIBUTING.md`, and this
  changelog.
- Artifact-status record for expired GitHub Actions experiment artifacts
  (`reports/ARTIFACT_STATUS.md`).

### Changed

- Historical changelogs and memos moved from the repository root into
  `docs/changelog/` and `docs/history/`.
- Documentation status contradictions corrected (portable verifier /
  tension-map / retention lifecycle status; v2.9 vs v2.10 encoder default).
- CI: widened real-model workflow path filter, added concurrency groups,
  pinned GitHub Actions to commit SHAs.
- `.gitignore` covers `runs/`, `results/`, archives, model caches, and
  `.env*` files.
