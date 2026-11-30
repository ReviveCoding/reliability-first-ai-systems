# v0.13.3 research preview

This documentation and evidence edition publishes a 71-page comprehensive technical report and a 9-page resume brief in Markdown, PDF, and DOCX. The brief provides 17 resume bullet options and 58 skill rows across 9 categories. Supporting assets and evidence accompany the documents under `docs/reports/v0.13.3/`, and the repository entry points now lead to this edition.

The evidence baseline is commit `3d7a6c3` (`v0.13.2-research-preview`). No new experiments were run, and the original report, frozen research results, pilot evidence, and scientific claim limits remain preserved. Publication checks cover the new edition, existing integrity contracts, contract and smoke tests, archived evidence, release checksums, and final-commit/tag CI.

The [published release assets](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/tag/v0.13.3-research-preview) comprise the individual report documents, a report package, updated source package, standalone Git bundle, verification records, and checksums. [Release verification](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/download/v0.13.3-research-preview/RELEASE_VERIFICATION.json) records the exact commit, successful CI runs, and package checks.

See [detailed release notes](docs/releases/v0.13.3-research-preview.md), [current reports](README.md#current-reports), and [current project status](docs/PROJECT_STATUS.md).

# v0.13.2 research preview

The portability release added configurable runtime paths, standalone Git-bundle restoration, byte-verified original archive transfer, and offline environment setup. It expanded the suite to 328 checks and added Windows and Linux CI. Archived research files and pilot evidence retained their original bytes.

See [portability release notes](docs/releases/v0.13.2-research-preview.md) and the [portable handoff guide](docs/PORTABLE_HANDOFF.md).

# v0.13.1 research preview

This release integrates the audited external-validation pilots and recovery-log intake tools with the v13 research snapshot. The two model arms each completed 13 scheduled episodes. Both had 0/6 benign task successes; confirmed attack exposure was 0/6 and 2/6. The 3B arm had 0/2 attacker successes among exposed trials. These are engineering feasibility findings, and the guarded comparison remains unexecuted.

The release adds the complete evidence archives, corrected exposure audit, 100,000-image metadata candidate pool, and structural recovery-log validator. The integrated test suite contains 301 tests. Both CI workflows cover main and version tags, and evidence checks do not run model inference.

The English report publication package uses relative validation paths. Its 35 unaffected package members, including DOCX, PDF, Markdown, figures, and equations, retain their original bytes. The publication receipt records the new package hash and its source identity.

See [detailed release notes](docs/releases/v0.13.1-research-preview.md), [external evaluation](external_validation/README.md), and [current project status](docs/PROJECT_STATUS.md).

# v0.13.0 research preview

The v13 research snapshot now includes its original English report figures and equation images. All 33 image references resolve to the 30 recovered original files, and CI checks their exact hashes together with the original report text.

The release attaches the complete frozen v13 archive, original English report package, individual DOCX and PDF files, verification records, and checksums. The full archive preserves the three compressed raw-result files excluded from Git history.

The current task register records the risk-matched baseline experiment as complete, supported by the seven-seed results. Archived task registers and all frozen experiment files remain byte-identical for reproducibility.

Research CI verifies the original source and baseline data, report assets, all 277 contract tests, and the compact smoke checks. The full-result verification record covers 5,467,000 rows and 1,078 aggregate comparisons.

The original algorithms, evaluation protocols, numerical results, and claim limits are unchanged. The prior v0.10.0 tag and draft remain available. Further external validation is tracked separately from this frozen release.

See [detailed release notes](docs/releases/v0.13.0-research-preview.md) and [current project status](docs/PROJECT_STATUS.md).
