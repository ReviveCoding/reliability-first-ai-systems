# Limitations and Non-Claims

## Scope

This repository is a controlled research archive. It does not establish production safety or deployment readiness.

## Shared limitations

- Most agent-verification and recovery experiments use synthetic state machines.
- Historical v10 results use five seeds; the primary v13 confirmatory results use seven. These support the declared comparisons, not broad population generalization.
- Certification statements apply only to the declared candidate family, split, sample size, and loss definition.
- A certified absolute-risk policy is not necessarily risk-noninferior to another certified policy.
- Negative or inconclusive results are retained and must not be omitted when summarizing the work.

## Agent verification

- Frozen v13 agent-control findings use controlled simulators. The separate [live AgentDojo baseline pilots](../external_validation/README.md) execute model calls and in-memory tools, not real financial or production services.
- Both live baseline arms had 0/6 benign task successes. The two exposed 3B attack trials are insufficient evidence of useful attack resistance, and the guarded comparison was not run.
- In v10, the conditional policy increased completion partly by executing requests that the baseline stopped.
- Source-content and stale-state failures require different evidence and actions.
- Direct certification failed in all five v10 seeds for the proposed conditional policy. The v13 policy passed direct certification in seven seeds, but its mean and worst-seed redirection limits were not met.

## Prognostics

- The primary experiments use simulated C-MAPSS-style run-to-failure data.
- The Python three-LSTM implementation is paper-inspired, not an exact reproduction of the original MATLAB/Simulink implementation.
- Public-subset experiments reuse finite engines across seed splits and do not establish future-fleet guarantees.
- Maintenance waste and safety risk remain separate decision metrics.

## Box correction

- The main study uses synthetic fixed-correspondence geometry.
- The main correction experiment does not couple a trained real detector with missing detections, class errors, proposal competition, or NMS changes. The KITTI proposal audit is diagnostic and does not establish full correction performance.
- Region recall and precision refer to bounding rectangles, not instance-mask coverage.
- Calibration-time certification and held-out re-estimation are distinct quantities.

## Recovery adaptation

- Diagnostic features are synthetic observables and may not be measurable with equal quality in real systems.
- Partial-feedback estimators can choose the wrong feature family under limited target samples.
- Low-recoverability failures indicate limits of the tested action set, not only model estimation error.
- Difficulty-correlated verifier errors remain unresolved.

## External validation still required

- A live tool-agent model with adequate benign utility and a meaningful guarded comparison
- A demonstrably untouched image cohort and compatible real detector/correction models
- Authentic recovery outcomes and action-time behavior probabilities
- Exact original MATLAB PHT checkpoint evaluation
- Pretrained real detector plus NMS experiment
- Production latency, reliability, or fleet-level operational study
