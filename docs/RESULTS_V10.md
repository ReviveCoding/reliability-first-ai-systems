# v10 Results Summary

## Executive finding

The v10 campaign improved reproducibility and clarified the gap between model scores, certification, and deployed-system value. None of the four tracks met every preregistered promotion criterion, but three produced bounded, useful findings.

## Track-level results

### Agent verification

Status: `UNCERTIFIED`

The conditional partial-feedback policy substantially reduced stops and increased safe completion, but direct certification failed in every seed. Relative to the partial-feedback baseline, safe completion increased by 29.145 percentage points, while harm increased by 0.310 percentage point and cost increased by 0.6879. Content-fault harm rose sharply, showing that refresh-oriented behavior did not reliably protect against source-content errors.

### Prognostics

Status: `CERTIFIED_NO_GAIN`

A development-selected weak amplitude policy reduced synthetic premature-maintenance waste from 0.082216 to 0.078785, a 4.17% relative reduction, while preserving the preregistered relative-risk guardrail. The gain did not meet the 7% practical-effect threshold, so the final protocol retained the constant policy. Public C-MAPSS subset results did not establish generalization.

### Box correction

Status: `CERTIFIED_NO_GAIN`

The object-structured incremental-risk router produced the cleanest v10 result. Relative to scalar correction, it reduced image risk from 5.502% to 4.555%, reduced excess area by 5.76%, and improved F1 by 1.496% relative while applying per-edge correction to 69.25% of images. It passed calibration-time whole-risk and incremental-risk gates, but missed the preregistered 7% excess-reduction threshold and narrowly missed the 1.5% relative-F1 threshold.

### Recovery adaptation

Status: `CERTIFIED_NO_GAIN`

Cross-fitted feature-family selection improved mixture-shift utility by approximately 0.019 to 0.023 and safe completion by approximately 2.4 to 2.6 percentage points, depending on verifier condition. Gains did not generalize to response shift. Reversible execution increased cost without producing a consistent utility advantage, and low-recoverability conditions remained structurally infeasible under the tested action set.

### Integrated agent verification and recovery

Status: `SKIPPED_PREREQUISITE`

The factorial A-C integration was not run because both standalone tracks failed their promotion prerequisites. This was a protocol decision rather than an engineering failure.

## Verification record

- 248 regression and contract tests passed
- 2,567 aggregate-value checks passed
- 4,161,200 raw result rows were re-aggregated
- Maximum absolute aggregate mismatch: 8.88e-16
- Clean-directory quick reproduction: passed
- Release ZIP CRC check: passed

The quick reproduction is a smoke-level contract check, not an independent full rerun of every v10 numerical claim.