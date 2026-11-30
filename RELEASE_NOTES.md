# Source restoration for the v13 research snapshot

This update restores the experiment implementations, analysis programs, test suite, baseline data, frozen protocols, and result summaries that were missing from the repository.

The original v13 algorithms and recorded results are unchanged. A source-integrity check verifies the restored files against the frozen package manifest. Research CI installs the verified Python 3.12 environment and runs all 277 contract tests and the v13 smoke checks.

The comprehensive English technical report is included under `docs/`. The previous v10 documentation remains available as a historical archive, and the existing v0.10.0 tag and draft release are unchanged.

The three compressed confirmatory row files remain in the full frozen v13 package. This commit does not claim that the complete binary package has been attached to a new GitHub Release.

The reported findings retain their original limits: controlled synthetic studies, unmet practical or fallback thresholds, and diagnostic external checks rather than production safety validation.
