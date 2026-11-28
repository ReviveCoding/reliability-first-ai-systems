# Limitations and Non-Claims

## Scope

This repository is a controlled research archive. It does not establish production safety or deployment readiness.

## Shared limitations

- Most agent-verification and recovery experiments use synthetic state machines.
- Five random seeds support stability analysis but not broad population generalization.
- Certification statements apply only to the declared candidate family, split, sample size, and loss definition.
- A certified absolute-risk policy is not necessarily risk-noninferior to another certified policy.
- Negative or inconclusive results are retained and must not be omitted when summarizing the work.

## Agent verification

- No live LLM or real external-tool execution is included.
- The conditional policy increased completion partly by executing requests that the baseline stopped.
- Source-content and stale-state failures require different evidence and actions.
- Direct certification failed in all five v10 seeds for the proposed conditional policy.

## Prognostics

- The primary experiments use simulated C-MAPSS-style run-to-failure data.
- The Python three-LSTM implementation is paper-inspired, not an exact reproduction of the original MATLAB/Simulink implementation.
- Public-subset experiments reuse finite engines across seed splits and do not establish future-fleet guarantees.
- Maintenance waste and safety risk remain separate decision metrics.

## Box correction

- The main study uses synthetic fixed-correspondence geometry.
- It does not include a pretrained real detector, missing detections, class errors, proposal competition, or NMS changes.
- Region recall and precision refer to bounding rectangles, not instance-mask coverage.
- Calibration-time certification and held-out re-estimation are distinct quantities.

## Recovery adaptation

- Diagnostic features are synthetic observables and may not be measurable with equal quality in real systems.
- Partial-feedback estimators can choose the wrong feature family under limited target samples.
- Low-recoverability failures indicate limits of the tested action set, not only model estimation error.
- Difficulty-correlated verifier errors remain unresolved.

## External validation not performed

- Live AgentDojo or equivalent tool-agent benchmark
- Exact original MATLAB PHT checkpoint evaluation
- Pretrained real detector plus NMS experiment
- Production latency, reliability, or fleet-level operational study