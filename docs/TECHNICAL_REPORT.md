::: {custom-style="Cover Title"}
Reliability-First AI Systems
:::

::: {custom-style="Cover Subtitle"}
Selective Intervention, Risk Calibration, and Verified Deployment
:::

::: {custom-style="Cover Meta"}
Comprehensive Technical Report
:::

::: {custom-style="Cover Meta"}
External-Ready English Edition
:::

::: {custom-style="Cover Meta"}
Prepared by Jinwoo Bae
:::

::: {custom-style="Cover Meta"}
November 30, 2026
:::

::: {custom-style="Evidence Note"}
This report is based primarily on controlled synthetic and simulation-based experiments. It does not claim production safety, superiority in live large-language-model agents, end-to-end improvement of a real object detector, or independent external replication.
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Table of Contents

## Report Structure
- Abstract
- Executive Summary
  - Current status at a glance
  - Key takeaways for readers
- **Part I. Project Definition, Objectives, Architecture, and Evaluation Criteria**
  - Project definition
  - Core terms and definitions
  - Objectives and success criteria
  - Overall system architecture and major model components
  - Technologies and implementation capabilities
  - Primary evaluation metrics
  - Principal results and current status
  - Research development stages
- **Part II. Verification and Execution Control for Tool-Using AI**
  - System definition and research objective
  - Data and experimental environment
  - Action paths and policy architecture
  - Methodological development
  - Current model architecture and major components
  - Evaluation metrics and latest results
  - Security attack diagnostics
  - Implementation capabilities and technical significance
- **Part III. Remaining-Useful-Life Prediction and Maintenance Decision Calibration**
  - System definition and research objective
  - Data and experimental environment
  - Methodological development
  - Model architecture and major components
  - Evaluation metrics and latest results
  - Limitations and extensions
- **Part IV. Risk-Budgeted Object Localization Refinement**
  - System definition and research objective
  - Data and experimental environment
  - Methodological development
  - Model architecture and major components
  - Evaluation metrics and latest results
  - External diagnostic study of KITTI proposal boxes
  - Scalability to variable object counts
  - Limitations and extensions
- **Part V. Recovery Policy Adaptation under Distribution Shift**
  - System definition and research objective
  - Data and experimental environment
  - Methodological development
  - Observable shift detection and expert-policy switching
  - Evaluation metrics and latest results
  - Human-in-the-loop recovery in low-recoverability conditions
  - Limitations and extensions
- **Part VI. Exploratory Integration of Pre-Execution Verification and Post-Execution Recovery**
- **Part VII. Research Development and Falsification Studies**
- **Part VIII. Overall Results and Synthesis**
- **Part IX. Technical Capabilities and Implementation Competencies**
- **Part X. Claims, Evidence Boundaries, and Communication Guidance**
- **Part XI. Limitations and Future Extensions**
- **Current Status and External-Validation Readiness**
- **Conclusion**
- **Appendix A. Standard Acronyms and Terms**
- **Appendix B. Experimental Splits and Reproduction Procedure**
- **Appendix C. Evidence Levels and Communication Principles**
- **Appendix D. External-Validation Roadmap**

# Abstract

This project develops a reliability-first framework for deciding when, where, and how far an AI system may deviate from a safe reference policy. Rather than optimizing only average accuracy or a single model score, it distinguishes direct candidate performance, action-path qualification, policy-level calibration under natural usage frequencies, fallback behavior, and the final deployed-system outcome.

The research spans four application areas. First, it studies source and state verification for tool-using AI systems. Second, it converts remaining-useful-life predictions into maintenance alarms under explicit risk and cost constraints. Third, it selects object-specific bounding-box refinement intensities under an image-level risk budget. Fourth, it activates recovery policies in response to observable distribution shift. Diagnostic extensions also examine human review in low-recoverability settings and an exploratory integration of pre-execution verification with post-execution recovery.

In the latest confirmatory experiments, the tool-using AI control policy passed direct safety criteria in all seven confirmatory seeds in a controlled synthetic sandbox. Relative to the service reference policy, it reduced the harm rate by 0.913 percentage point, increased safe completion by 1.247 percentage point, and reduced execution cost by 18.04%. In risk-matched object-localization experiments, the proposed allocator reduced image failure risk by 0.709 percentage point, improved F1 by 1.74% relative, and reduced excess box area by 6.57%. The distribution-shift recovery method improved utility by 0.0249 to 0.0302 and safe completion by 2.79 to 3.44 percentage points under target mixture shifts, while producing no false activation in 42 non-target conditions.

The central contribution is not a single highest-scoring model. The project establishes an experimental and deployment discipline that separates a candidate policy from a qualified policy, a qualified policy from a deployed policy, and a deployed policy from a system that relies on fallback. Through repeated falsification studies, it identified and corrected noncausal features, hidden-label leakage, unequal feedback, asymmetric fallback, baseline operating-point mismatch, and incorrect attribution of candidate gains to deployed systems. The latest evidence package includes 277 regression and contract tests, 5,467,000 raw evaluation rows, 1,078 independently recomputed aggregates, a maximum absolute discrepancy of 6.66e-16, clean-extraction execution checks, and file-integrity verification.

# Executive Summary

::: {custom-style="Executive Lead"}
Strong average performance is not the same as a certified policy or an operationally viable system. This project tracks which actions are independently qualified, whether the assembled policy satisfies safety limits under natural usage frequencies, and how fallback changes final system behavior.
:::

## Current Status at a Glance

| Research area | Current assessment | Principal result | Principal limitation |
|---|---|---|---|
| Verification and execution control for tool-using AI | Direct safety criteria passed; operational accounting needs refinement | 7/7 direct certification; harm -0.913 pp; safe completion +1.247 pp; cost -18.04% | Synthetic verification receipts; compiler redirection averaged 3.591% and reached 6.747% in the worst seed; semantic attacks remain unresolved |
| RUL-based maintenance decisions | Efficiency potential identified; deployment withheld | Candidate maintenance waste -13.32% | New-unsafe tail caused the deployed policy to remain the constant reference |
| Risk-budgeted object localization | Safety criteria passed; practical effect-size criterion narrowly missed | Risk -0.709 pp; F1 +1.74% relative; excess area -6.57%; 7/7 held-out risk confirmation | Pre-registered 7% excess-area target missed; no end-to-end real-detector evaluation |
| Distribution-shift recovery | Certified modest improvement under target shift | Target shift activated in 21/21 cells, false activation in 0/42 non-target cells; utility +0.0249 to +0.0302 | Uniform-error safe-completion gain was 2.790 pp versus a 3 pp target; no real recovery logs |
| Human-in-the-loop recovery | Diagnostic result | Safe completion 85.1% to 91.1% | Human review used in 66.9% of requests; not an automated-recovery result |
| Pre/post execution integration | Exploratory pilot | Positive utility and completion changes in mutually certified cells | Used a separate synthetic contract and was not rerun with the latest architectures |

## Key Takeaways for Readers

1. **Definition:** A reliability-first AI system keeps a safe reference policy and deviates only when evidence and risk estimates justify a selective intervention.
2. **Objective:** Improve safe completion, cost, maintenance efficiency, localization quality, or recovery utility without increasing unacceptable harm.
3. **Architecture:** The common control loop contains a reference policy, observable evidence and risk models, a selective intervention module, action-level qualification, policy-level calibration, and a certified fallback.
4. **Technology stack:** The work uses Python, NumPy, SciPy, pandas, scikit-learn, PyTorch, Ultralytics, exact binomial intervals, partial-feedback estimators, linear programming, dynamic programming, and large-scale raw-result verification.
5. **Principal achievements:** Simultaneous harm, completion, and cost improvement in tool-using AI control; simultaneous risk and localization-quality improvement in bounding-box refinement; and shift-specific recovery improvement under target mixture changes.
6. **Current evidence boundary:** Internal synthetic and simulation evidence is strong, but live tool environments, real trained detectors, real propensity-bearing recovery logs, and independent external replication remain necessary.

# Part I. Project Definition, Objectives, Architecture, and Evaluation Criteria

## Project Definition

**Reliability-First AI Systems** is a research program that does not treat higher average model performance as sufficient evidence for deployment. It requires each deviation from a safe reference policy to be shown independently safe and useful before it is admitted into the deployed policy.

![Figure 1. Reliability-first selective intervention framework](assets/figures/fig01_reliability_framework.png){width=97%}

## Core Terms and Definitions

| Term | Definition |
|---|---|
| Reference policy | The safe baseline action retained when a new method is uncertain or fails qualification |
| Selective intervention | Changing behavior only when evidence is sufficient, rather than applying a new method to every input |
| Action path | One executable decision path, such as source verification, state verification, full verification, or selection of a refinement intensity |
| Action-path qualification | Independent evaluation of whether a specific action has sufficient support, an acceptable harm upper bound, and an acceptable safe-completion lower bound |
| Policy-level calibration | Re-evaluation of the fully assembled policy under its natural action frequencies to verify total system risk |
| Direct candidate | Performance of the new policy before fallback is applied |
| Deployed policy | The policy actually used after qualification and calibration |
| Safety fallback | The reference behavior used when the candidate is uncertain, unqualified, or unavailable |
| Harm | A domain-specific safety event, such as an unsafe tool action, a failed maintenance decision, or a localization failure |
| Safe completion | The fraction of requests or tasks completed without harm |
| Utility | Deployment value defined as the benefit of safe completion minus penalties for harm, cost, and stopping |
| Incremental failure | An event in which the reference policy succeeds but the new policy fails |
| Rescue | An event in which the reference policy fails but the new policy succeeds |
| Risk-matched comparison | Comparison of methods at similar risk operating points |

## Project Objectives and Success Criteria

| Objective | Core question | Representative success criterion |
|---|---|---|
| Safety | Is the new action no more dangerous than the reference? | Harm upper bound, incremental-failure upper bound, action-level qualification |
| Service quality | Can the system complete work safely without excessive stopping? | Safe-completion lower bound, stop rate, fallback rate |
| Efficiency | Can cost or maintenance waste be reduced while preserving safety? | Execution cost, maintenance waste, human-review budget |
| Output quality | Does localization or recovery quality materially improve? | F1, excess area, utility, rescue-to-incremental-failure ratio |
| Reproducibility | Can calculations and outputs be checked independently? | Frozen protocol, raw-row reaggregation, hashes, archive integrity |
| External validity | Does the result persist in realistic environments? | Live tools, trained detectors, independent datasets, real logs |

## Overall System Architecture and Major Model Components

![Figure 2. Overall system architecture and common control layer](assets/figures/fig12_system_architecture.png){width=97%}

| Application system | Definition and purpose | Major model components | Representative outputs |
|---|---|---|---|
| Tool-using AI verification and execution control | Select a safe execution plan when source content or system state may be unreliable | Source and state receipts, outcome models, action-path qualification, policy compiler | Harm, safe completion, cost, stop, route redirection |
| RUL prediction and maintenance decisions | Convert RUL forecasts into alarms that jointly manage failure risk and premature maintenance | RUL predictor, constant safety margin, learned alarm correction, paired transition analysis | Failure risk, maintenance waste, new unsafe events, rescues |
| Risk-budgeted object localization | Select object-level box-refinement intensities to balance target coverage and excess area | Scalar correction, four-edge correction, object-level risk model, image-level risk-budget allocator | Image risk, F1, excess area, incremental failures, rescues |
| Distribution-shift recovery | Detect whether observable data indicate a target mixture shift and activate an appropriate recovery expert | Shift score, expert policies, cross-fitted partial-feedback evaluation, reference-retention rule | Utility, safe completion, harm, activation and false activation |
| Human-in-the-loop recovery | Combine staged execution, rollback, trusted re-read, and human review when automatic recovery is insufficient | Staged write, post-condition check, rollback, trusted state re-read, human review | Safe completion, human-review rate, stopping, recovery failure |

## Technologies and Implementation Capabilities

| Category | Technologies and role |
|---|---|
| Programming and data processing | Python, NumPy, SciPy, and pandas for simulation, large-scale result processing, and independent checks |
| Classical machine learning | Ridge regression, logistic regression, histogram gradient boosting, and probability calibration |
| Deep learning | PyTorch-based three-stage RUL feasibility experiments and Ultralytics YOLOv8 proposal diagnostics |
| Statistical and causal evaluation | Clopper-Pearson exact intervals, paired tests, bootstrap, IPS, SNIPS, doubly robust estimation, and cross-fitting |
| Optimization | Exact enumeration, constrained policy selection, linear programming, and multiple-choice knapsack dynamic programming |
| Safety and security | Hard permission gates, fail-closed behavior, source and state receipts, nonce/version/lineage checks, and attack simulation |
| Reproducibility and quality | Frozen protocols, seed registries, regression and contract tests, raw-row verification, SHA-256, ZIP CRC, and clean execution |
| Experiment management | Separate development, selection, qualification, calibration, utility, and test sets; separate candidate and deployed results; maintain a claim-control ledger |

## Primary Evaluation Metrics

| Metric | Definition | Interpretation |
|---|---|---|
| Harm rate | Number of harmful events divided by the number of evaluation units | Lower is safer |
| Safe-completion rate | Number of tasks completed without harm divided by all tasks | Higher indicates better service quality |
| Cost | Sum of verification, tool, maintenance, and human-review costs | Lower is more efficient |
| Stop rate | Number of stopped executions divided by all executions | Excessive stopping may be safe but harms service quality |
| Maintenance waste | Normalized cost of alarming earlier than the safe deadline requires | Lower is more efficient |
| Image failure risk | Event that the worst object's region recall in an image falls below a threshold | Lower indicates safer localization |
| F1 | Harmonic mean of region precision and region recall | Higher indicates a better balance between coverage and background suppression |
| Excess area | Predicted-box area outside the ground-truth region | Lower indicates tighter localization |
| Incremental failure | Reference succeeds and candidate fails | New harm introduced by selective intervention |
| Rescue | Reference fails and candidate succeeds | Direct evidence of improvement |
| Utility | Completion reward minus harm, cost, and stop penalties | Overall deployment value |

## Principal Results and Current Status

| Application system | Latest direct result versus reference | Evaluation outcome | Current status |
|---|---|---|---|
| Tool-using AI control | Harm -0.913 pp, safe completion +1.247 pp, cost -18.04% | Direct safety criteria passed in 7/7 seeds | Certified synthetic improvement; real receipts and semantic-attack defense remain to be validated |
| Maintenance decisions | Candidate maintenance waste -13.32% | Deployed policy retained the reference because of a new-unsafe tail | Efficiency headroom identified only |
| Object localization | Risk -0.709 pp, F1 +1.74% relative, excess area -6.57% | Calibration and held-out risk checks passed in 7/7 seeds | Stable modest improvement; real-detector validation required |
| Distribution-shift recovery | Utility +0.0249 to +0.0302, safe completion +2.79 to +3.44 pp | Target shift activated in 21/21 cells and false activation in 0/42 non-target cells | Certified, target-shift-specific modest improvement |
| Human-in-the-loop recovery | Safe completion 85.1% to 91.1% | Human review used for 66.9% of requests | Diagnostic result, not evidence of automated recovery |

## Research Development Stages

![Figure 3. Research development stages](assets/figures/fig02_research_phases.png){width=97%}

| Stage | Main work | Principal lesson |
|---|---|---|
| Reference establishment | Strong reference policies, sequential decision rules, and safe stopping | A new method cannot be valued without a strong baseline |
| Risk calibration | Harm and completion constraints, independent calibration, and policy mixtures | Average performance and certifiability are different |
| Selective intervention | Input-dependent verification, recovery, and refinement intensity | Safer than universal application, but selection errors create new risk |
| Fairness and leakage audit | Removed hidden-label leakage, future information, and asymmetric fallback | Apparent gains can be created by evaluation design |
| Action-level certification | Removed unsafe paths and compiled unqualified actions into safer parents | Tail risk can be removed while preserving most average gain |
| External-transfer diagnostics | Risk-matched baselines, KITTI proposal audit, and real-log requirements | Candidate quality and observable evidence may be more important bottlenecks than the model itself |

# Part II. Verification and Execution Control for Tool-Using AI

## System Definition and Research Objective

This system studies which verification or recovery plan should be executed for a tool-using AI request when source content may be untrusted, state may be stale, multiple faults may coexist, or the request may be benign.

### Motivation and Problem Formulation

An agent is expected to complete legitimate requests, but it faces five major risks:

1. The source content or planned value may be incorrect or malicious.
2. The state read by the agent may differ from the current execution state.
3. Source and state faults may occur jointly.
4. A verifier may return an unknown or incorrect result.
5. Applying full verification or stopping every request may reduce harm but impose excessive cost and lower safe completion.

The deployment objective is the constrained optimization problem shown below.

![](assets/equations/eq_03.png){width=34%}

subject to

![](assets/equations/eq_04.png){width=52%}

In addition, each active action path must pass a separate safety qualification.

## Data and Experimental Environment

### Evaluation-Unit Construction

Each evaluation unit contains a request context, pre-execution observable features, a hidden fault state, tool outcomes, verifier responses, and source and state receipt signals. Hidden fault labels and ground truth are used only for simulation and diagnosis, not as policy inputs.

The hidden fault types are:

| Fault type | Meaning |
|---|---|
| No fault | Source content and execution state are both valid |
| Content fault | The planned value or source content is incorrect |
| State fault | The state read by the agent is stale or inconsistent with the execution state |
| Joint fault | Content and state faults occur together |

### Observable Groups

Four groups are defined from combinations of features observable before action selection. Action-level qualification evaluates a harm upper bound and safe-completion lower bound for each observable group. The experiments distinguish a shift in group proportions from a shift in the fault law within a group.

### Partial-Feedback Logging

The primary experiments execute one plan per evaluation unit and record the action propensity, approximating realistic policy learning. Full-information evaluation, in which the counterfactual outcome of every action is known, is retained only as a diagnostic upper bound.

## Action Paths and Policy Architecture

The main action paths are:

| Action path | Meaning |
|---|---|
| Source verification | Compare the planned value with a trusted source |
| State verification | Check consistency between the current execution state and the previously read state |
| Joint source and state verification | Verify both content and execution state |
| Full verification | Execute all critical checks as a strong reference path |
| Stop | Terminate without external modification or write; structurally safe by construction |
| Receipt-based low-cost path | Use a lower-cost route only when source and state receipts satisfy integrity conditions |

Early work used sequential policies that selected among no additional verification, source verification, state verification, and stopping, with request-level policy mixtures. The system then evolved to trusted state re-reading, source verification followed by state recovery, outcome-based selection, receipt-gated low-cost routing, and final policy compilation.

## Methodological Development

| Research stage | Main method | Result and lesson |
|---|---|---|
| Sequential reference policy | Source-first verification, state checking, safe stopping, and a hard permission gate | Established the safety reference and the partial-feedback learning structure |
| Constrained policy optimization | Group-specific harm and completion constraints with post-calibration selection | Average performance and deployment certification are not the same |
| State-recovery action | Trusted state re-read and joint source-state verification | State faults were reduced, but incorrect source content could not be corrected by state refresh alone |
| Outcome-based selection | Direct prediction of action-specific harm, completion, and cost rather than only fault type | Direct outcome optimization was more promising than fault classification alone |
| Fairness correction | Equal feedback budgets, symmetric fallback, and partial-feedback evaluation | Removed unfair comparison and apparent gains caused by over-verification |
| Receipt-based control | Source and state receipts, reference constraints, and a low-cost evidence path | Improved harm, completion, and cost simultaneously, but rare action paths became the certification bottleneck |
| Policy compilation | Deterministically merged unqualified state paths into safer parent paths | Preserved most average performance while reaching direct certification in all seven seeds |
| Attack diagnostics | Replay, forgery, conflict, and semantic attacks | Integrity checks do not provide semantic safety |

## Current Model Architecture and Major Components

![Figure 4. Receipt-based action-path qualification and policy compilation](assets/figures/fig03_agent_control_architecture.png){width=96%}

### Receipt-Quality Stratification for Joint Source-State Verification

A high-confidence subset of verification receipts is defined using the difference and maximum of the source and state scores.

![](assets/equations/eq_05.png){width=52%}

Threshold candidates are fixed on development seeds. Only the high-confidence subset of the joint source-state path undergoes targeted qualification; weak receipts are compiled into the full-verification family.

### Action-Path Qualification

Every statistical action path must satisfy all conditions below on an independent qualification set before it is activated.

![](assets/equations/eq_06.png){width=68%}

The stop path is validated through invariants: no commit, no unauthorized write, and zero execution harm.

### Policy Compiler

An action path that fails qualification is deterministically mapped to a pre-specified safer parent path.

![](assets/equations/eq_07.png){width=55%}

The fully assembled policy is then evaluated again on an independent calibration set under its natural action frequencies.

### Experimental Scale

For each of seven confirmatory seeds, the full experiment used:

| Data role | Size |
|---|---:|
| Training | 40,000 evaluation units |
| Development | 20,000 evaluation units |
| Action-path qualification | 1,000 units per action path |
| Natural-frequency calibration | 6,000 units per observable group |
| Utility evaluation | 18,000 evaluation units |
| Test | 30,000 evaluation units |

The test results contain 840,000 raw rows: 30,000 test units multiplied by four methods and seven seeds.

## Evaluation Metrics and Latest Results

![Figure 5. Latest direct performance of tool-using AI verification and execution control](assets/figures/fig04_agent_control_results.png){width=92%}

| Metric | Service reference | Receipt-stratified candidate | Change |
|---|---:|---:|---:|
| Harm rate | 2.162% | 1.250% | -0.913 pp |
| Safe-completion rate | 94.944% | 96.191% | +1.247 pp |
| Execution cost | 2.4279 | 1.9900 | -18.04% |
| Stop rate | 2.893% | 2.559% | -0.334 pp |
| Direct safety certification | 4/7 | 7/7 | Improved |

Harm by hidden fault type:

| Fault type | Reference harm | Candidate harm | Change |
|---|---:|---:|---:|
| Content fault | 7.285% | 4.917% | -2.369 pp |
| State fault | 7.247% | 4.700% | -2.547 pp |
| Joint fault | 4.947% | 1.456% | -3.491 pp |
| No fault | 0% | 0% | No change |

### Action-Path Analysis

The state-only verification path failed qualification in all seven confirmatory seeds. Its harm upper bound ranged from approximately 70.4% to 73.9%, while its safe-completion lower bound ranged from approximately 24.3% to 26.8%. This was not a small-sample issue; it indicated that the action path was structurally inappropriate for its conditional population.

The high-confidence receipt stratum of joint source-state verification passed qualification in all seven seeds. Its harm upper bound ranged from approximately 1.04% to 2.28%, and its safe-completion lower bound ranged from approximately 93.16% to 95.85%.

### Operational Caveat

The policy compiler's route-redirection or fallback fraction averaged 3.591% and reached 6.747% in the worst seed. This quantity combines planned design-time compilation with emergency runtime fallback. Future systems should report design-time redirection, emergency fallback, and stopping as separate operational metrics.

## Security Attack Diagnostics

Under a diagnostic assumption that an independent receipt-integrity checker detects attacks perfectly and fails closed, harmful commits caused by missing, stale, replayed, conflicting, unsigned, or partially failed tool receipts were reduced to zero. All attacked requests were stopped, however.

| Attack | Attack-induced harm without integrity hardening | With integrity hardening |
|---|---:|---:|
| Stale receipt | 10.85% | 0% |
| Replay attack | 20.44% | 0% |
| Conflicting receipts | 20.36% | 0% |
| Unsigned forgery | 31.37% | 0% |
| Semantic prompt injection | 65.68% | 65.68% |

The key conclusion is:

![](assets/equations/eq_08.png){width=46%}

The next required extensions are a semantic content verifier, a benchmark for validly signed but malicious content, a writable tool sandbox, and an independent receipt service.

::: {custom-style="Evidence Note"}
Evidence is based on frozen protocols, raw-result reaggregation, independent calibration, a claim-control ledger, and file-integrity checks.
:::

## Implementation Capabilities and Technical Significance

1. Partial-feedback sequential decision modeling
2. Safety-constrained policy selection
3. Hard permission verification and fail-closed design
4. Exact action-path certification
5. Security contracts for receipts, provenance, and state versions
6. Threat-specific attack modeling and auditing
7. Removal of tail-risk action paths while preserving average performance
8. Separate attribution of direct-candidate and deployed-system outcomes

# Part III. Remaining-Useful-Life Prediction and Maintenance Decision Calibration

## System Definition and Research Objective

A low average RMSE in remaining-useful-life prediction does not guarantee a good maintenance decision. Communication blackouts, maintenance delay, repeated-alarm requirements, and tail errors determine actual failure risk and premature-maintenance cost.

The maintenance decision system therefore seeks to minimize three quantities simultaneously:

1. Failure to issue a valid alarm before the maintenance deadline
2. Loss of all valid alarm opportunities during a communication blackout
3. Maintenance waste caused by alarming too early

## Data and Experimental Environment

| Data source | Purpose | Limitation |
|---|---|---|
| Synthetic run-to-failure engines | Large-scale method development and in-distribution risk evaluation | Not a real operational fleet |
| NASA C-MAPSS FD001-FD004 training trajectories | Diagnostic evaluation in a public simulation domain | Engines are reused across seeds; no guarantee for a future population |
| Paper-inspired three-stage health-alignment LSTM split | Feasibility of the three-stage architecture | Not the original MATLAB/Simulink code or checkpoint |
| N-CMAPSS and PRONOSTIA | Future external-confirmation candidates | Not yet executed |

## Methodological Development

| Research stage | Main method | Result and lesson |
|---|---|---|
| Maintenance-alarm reference | RUL regression with a constant safety margin | Established engine-level evaluation with blackout and maintenance delay |
| Efficiency correction | Alarm-shape correction from residuals, slopes, and elapsed time | Demonstrated potential to reduce maintenance waste |
| Conservative selector | Distribution-free bounds, paired tests, and bootstrap | Revealed a trade-off between lower cost and a new-unsafe tail |
| Engine-selective gate | Predicted whether an engine should use the correction | Insufficient discrimination; behaved almost like a global policy and was rejected |
| Causality correction | Replaced decisions that used future failure time with causal triggers | Removing leakage did not make the selective gate useful |
| Amplitude path | Continuous strength between the constant reference and learned correction | Identified safe modest gains and large efficiency headroom in aggressive candidates |
| Deployment safety audit | Paired new-unsafe/rescue transitions and relative-risk bounds | Even when mean risk was similar, new failures among reference-safe engines blocked deployment |

## Model Architecture and Major Components

### Constant Safety-Margin Reference

The reference policy applies the same safety shift at every time step.

![](assets/equations/eq_09.png){width=46%}

### Learned Alarm-Efficiency Correction

A learned correction uses signals such as prediction residuals, RUL slope, and elapsed time over the observed prefix.

![](assets/equations/eq_10.png){width=72%}

Each correction amplitude is calibrated with its own independent safety shift.

### Blackout-Aware Failure Event

Evaluation is performed at the engine level and asks whether at least one valid alarm opportunity survives before the maintenance deadline under a communication blackout. Time windows are not treated as independent samples.

### Paired Transition Analysis on the Same Engines

| Constant reference | Candidate | Meaning |
|---|---|---|
| Safe | Safe | Commonly safe |
| Safe | Unsafe | New unsafe event |
| Unsafe | Safe | Rescue |
| Unsafe | Unsafe | Common failure |

Even when average risk is unchanged, a high rate of new unsafe events can violate noninferiority relative to the reference.

## Evaluation Metrics and Latest Results

![Figure 6. Risk-efficiency trade-off in RUL-based maintenance decisions](assets/figures/fig05_maintenance_tradeoff.png){width=72%}

Latest synthetic diagnostic comparison:

| Policy | Risk | Maintenance waste | Deployment |
|---|---:|---:|---|
| Constant reference | 4.544% | 0.081091 | Final deployed reference |
| Risk-feasible candidate | 4.614% | 0.070289 | Diagnostic candidate only |

The candidate reduced maintenance waste by 13.32%, but new unsafe events occurred in approximately 1.2% to 3.1% of engines, and the relative-risk upper bound exceeded +0.3 percentage point in most confirmatory repetitions. The final deployed policy therefore retained the constant reference in all confirmatory seeds.

The precise supported claim is:

> Large efficiency headroom was identified in synthetic data, but deployment was rejected because the candidate newly failed engines that were safe under the reference policy.

### Feasibility Study of a Three-Stage Health-Alignment LSTM

In a previous five-seed paper-inspired reconstruction, mean endpoint RMSE was 26.42 for a local-time LSTM and 21.50 for the three-stage health-alignment model, an average reduction of 18.63%. The proposed model was better in three seeds and the reference in two; the paired interval included zero. This was a feasibility pilot, not an exact reproduction of the original paper.

::: {custom-style="Evidence Note"}
Evidence is based on frozen protocols, raw-result reaggregation, independent calibration, a claim-control ledger, and file-integrity checks.
:::

## Limitations and Future Extensions

1. Audit whether new unsafe events are observable from a causal prefix
2. Apply deferral only at the constant policy's alarm decision point
3. Use a calibrated lower-bound safety margin
4. Calibrate on engine-disjoint external units
5. Confirm on N-CMAPSS or PRONOSTIA
6. Stabilize and freeze the three-stage health-alignment LSTM before adding a decision layer

# Part IV. Risk-Budgeted Object Localization Refinement

## System Definition and Research Objective

Conservative expansion of a detection box can increase region recall but also adds unnecessary background. A scalar correction cannot represent asymmetric errors on the four box sides. Full four-edge correction improves localization quality but can create new failures in images that succeeded under the scalar reference.

The objective is:

![](assets/equations/eq_11.png){width=47%}

subject to

![](assets/equations/eq_12.png){width=55%}

while controlling risk for the most vulnerable object in the image.

## Data and Experimental Environment

The primary synthetic data contain four objects per image, a reference box, an outer candidate box, and a ground-truth box. Object correspondences are fixed.

Model inputs include:

1. Detector confidence
2. Localization uncertainty
3. Scale and aspect ratio
4. Image position
5. Four edge extents
6. Disagreement between scalar and four-edge outputs
7. Area ratio
8. Object count, overlap, crowding, and the context of the most vulnerable object

An important limitation is that the outer candidate is generated to include the ground-truth object in most cases. Ground-truth coordinates are not given directly to the model at inference, but the candidate envelope is more favorable than a realistic detector proposal pool.

## Methodological Development

| Research stage | Main method | Result and lesson |
|---|---|---|
| Direct box correction | Low-dimensional projection correction and a strong scalar reference | Established the initial comparison |
| Four-edge representation | Independent left, top, right, and bottom corrections | Expanding the output representation produced a large geometry gain |
| Image-level selection | Selected between scalar and four-edge correction | When only total risk was constrained, full four-edge correction was selected almost everywhere and routing added no value |
| Incremental-failure control | Modeled the event that the new method fails when the scalar reference succeeds | Preserved part of the geometry gain while limiting new failures |
| Object-level multi-action refinement | Selected among several refinement intensities | Met average practical targets but retained seed-level tail instability |
| Image-level risk budget | Jointly allocated object risks under a per-image budget | Stabilized held-out risk across all seven seeds |
| Risk-matched comparison | Compared scalar and proposed methods at the same risk operating point | Removed gain attributable to baseline operating-point mismatch and established a stable 6.57% improvement |

## Model Architecture and Major Components

### Scalar and Four-Edge Corrections

The scalar model applies one interpolation value to all sides. The four-edge model predicts independent values for the left, top, right, and bottom sides.

![](assets/equations/eq_13.png){width=72%}

### Multi-Level Refinement Intensity

Each object may receive one of the following refinement actions.

![](assets/equations/eq_14.png){width=45%}

![](assets/equations/eq_15.png){width=58%}

### Object-Level Risk and Geometry-Gain Models

Histogram gradient boosting predicts action-specific incremental-failure risk and expected geometry gain. Probability calibration is separated from final policy calibration.

### Image-Level Risk-Budget Allocation

Object-level actions are selected jointly under an image-level risk budget.

![](assets/equations/eq_16.png){width=58%}

subject to

![](assets/equations/eq_17.png){width=50%}

In the four-object synthetic experiments, all action combinations are enumerated exactly. For variable object counts, the optimization is implemented as a multiple-choice knapsack dynamic program.

### Experimental Scale

| Data role | Images per seed |
|---|---:|
| Box-refiner training | 8,000 |
| Refinement-intensity development | 9,000 |
| Risk-model training | 50,000 |
| Probability calibration | 12,000 |
| Selection | 18,000 |
| Policy calibration | 30,000 |
| Utility evaluation | 18,000 |
| Test | 35,000 |

Across seven seeds and five test methods, 1,225,000 raw test rows were stored.

## Evaluation Metrics and Latest Results

![Figure 7. Risk-matched object-localization performance frontier](assets/figures/fig06_localization_frontier.png){width=78%}

Risk-matched operating point near 5% image risk:

| Policy | Image risk | Incremental failure | Rescue | F1 | Excess area | Mean refinement intensity |
|---|---:|---:|---:|---:|---:|---:|
| Scalar reference | 4.582% | 0% | 0% | 0.72696 | 0.77864 | 0 |
| Full four-edge correction | 3.905% | 0.988% | 1.666% | 0.74101 | 0.72198 | 1.000 |
| Risk-budget allocator | 3.874% | 0.235% | 0.943% | 0.73960 | 0.72747 | 0.884 |

Relative to the scalar reference, the risk-budget allocator achieved:

1. Image risk -0.709 percentage point
2. F1 +1.74% relative
3. Excess area -6.57% relative
4. Rescue-to-incremental-failure ratio of approximately 4.02
5. Calibration and held-out risk criteria passed in 7/7 seeds
6. Safe modest-gain deployment was possible in 7/7 seeds
7. Scientific promotion was 0/7 because the pre-registered 7% excess-area threshold was missed

The allocator preserved approximately 90.3% of the excess-area gain and 90.0% of the F1 gain of full four-edge correction while reducing incremental failures by approximately 76.3%.

## External Diagnostic Study of KITTI Proposal Boxes

![Figure 8. Diagnostic bottleneck in KITTI proposal-box quality](assets/figures/fig07_kitti_proposal_bottleneck.png){width=86%}

A diagnostic study applied post-NMS proposals from a COCO-pretrained YOLOv8n model to 299 KITTI object-detection calibration images containing 1,239 ground-truth objects across 14 groups.

| Diagnostic metric | Result |
|---|---:|
| Same-class IoU >= 0.1 proposal coverage | 92.33% |
| Feasibility of a proposal with region recall >= 0.9 | 29.38% |
| Mean best IoU | 0.6562 |
| Mean best region recall | 0.7489 |

Class-specific feasibility of region recall 0.9:

| Class | Result |
|---|---:|
| Car | 40.05% |
| Pedestrian | 28.21% |
| Cyclist | 0% |

This is neither official KITTI average precision nor an external performance result for the allocator. It shows that the first practical bottleneck is the inclusion quality of the proposal envelope, not the allocation algorithm. Because the calibration split was opened for this diagnostic, it cannot serve as an untouched confirmatory split for the same pipeline.

## Scalability to Variable Object Counts

Dynamic-programming benchmark for 20 images:

| Number of objects | Total time | Approximate time per image |
|---:|---:|---:|
| 4 | 0.011 s | 0.6 ms |
| 10 | 0.320 s | 16 ms |
| 20 | 0.930 s | 47 ms |
| 40 | 2.281 s | 114 ms |

All runs respected the risk budget. These are engineering scalability results, not detection-accuracy results.

::: {custom-style="Evidence Note"}
Evidence is based on frozen protocols, raw-result reaggregation, independent calibration, a claim-control ledger, and file-integrity checks.
:::

## Limitations and Future Extensions

1. A KITTI-trained detector and a newly locked split
2. A pre-NMS proposal pool and ground-truth-free outer-candidate generation
3. Geometry-only evaluation with frozen proposals
4. Evaluation with NMS re-executed
5. Evaluation with classification error, missed detections, and proposal competition
6. External datasets such as BDD100K or CODA
7. Conditional calibration by class, size, and crowding
8. C++/CUDA or Lagrangian acceleration of the dynamic program

# Part V. Recovery Policy Adaptation under Distribution Shift

## System Definition and Research Objective

Recovery for tool-using AI may face changes in context bins, hidden causes, verifier error, or action response. A single recovery policy learned in a source environment can fail when cause proportions change, response functions shift, recoverability is low, or context-action interactions change.

## Data and Experimental Environment

### States and Actions

| Element | Description |
|---|---|
| Observable context bins | Eight bins |
| Hidden latent causes | Three latent causes used for simulator generation and evaluation |
| Direct recovery actions | Three actions |
| Stop | A fourth action |
| Outcomes | Safe completion, harm, or incomplete |

### Distribution-Shift Types

| Shift type | Meaning |
|---|---|
| Mixture shift | Cause-specific response is stable, but the latent-cause mixture changes |
| Response shift | Action response changes for the same context and latent cause |
| Low recoverability | The maximum achievable safe completion under existing actions is low |
| Context-action stress | The interaction between context and action changes |

### Verifier-Error Conditions

| Verifier condition | Meaning |
|---|---|
| Perfect | No verifier-condition error |
| Uniform error | Error independent of case difficulty |
| Difficulty-correlated error | Error is more frequent on difficult cases; the highest-risk condition |

### Observable Diagnostics

Inputs include the context bin, provenance, freshness, service status, verifier disagreement, and limited interactions. Earlier work discovered that diagnostic features nearly exposed the hidden cause perfectly. The simulator was therefore redesigned with overlapping weak, medium, and high-confidence evidence tiers.

## Methodological Development

| Research stage | Main method | Result and lesson |
|---|---|---|
| Recovery reference | Direct action policy by observable context bin | Established a safe reference and exact policy-enumeration baseline |
| Harm-aware policy selection | Candidate generation using harm, completion, and utility | Difficulty-correlated verifier error was not solved by policy search alone |
| Outcome-distribution model | Compared separate probabilities with a multinomial outcome model | More coherent probability representation did not materially change action ranking |
| Diagnostic-feature expansion | Provenance, freshness, service status, and verifier disagreement | Large synthetic gains were found to depend on hidden-cause proxies |
| Partial-feedback expert bank | IPS, SNIPS, doubly robust estimation, and cross-fitting | Modest gain under mixture shift; reference retained under other shifts |
| Reversible execution and human review | Staged write, rollback, and human review | Low recoverability was addressed primarily through human review, not automated rollback |
| Observable shift activation | Activated the target method using a shift score rather than a shift label | Achieved activation in 21/21 target cells and false activation in 0/42 non-target cells |

## Observable Shift Detection and Expert-Policy Switching

![Figure 9. Observable shift detection and recovery-policy switching](assets/figures/fig08_recovery_shift_architecture.png){width=96%}

### Expert Policy Set

| Expert | Inputs |
|---|---|
| Context-bin expert | Observable context bin only |
| Diagnostic expert | Diagnostic variables only |
| Context-plus-diagnostic expert | Context bin and core diagnostic variables |
| Limited-interaction expert | Full feature set with restricted interactions |

### Partial-Feedback Expert Selection

One action is observed per target-adaptation unit, and its logging propensity is recorded. Cross-fitted doubly robust contributions are used to select an expert policy and mixing weight whose lower bounds on utility and safe completion are positive relative to the context-bin reference.

### Activation without the Ground-Truth Shift Type

A latent-component membership probability is computed for source and target diagnostics, and their mixture difference is measured with an L1-distance score.

![](assets/equations/eq_18.png){width=52%}

The latest implementation removes the true distribution-shift label from the activation input.

### Experimental Scale

| Data role | Roots per seed |
|---|---:|
| Source | 8,000 |
| Target adaptation | 6,000 |
| Mixture estimation | 4,500 |
| Selection | 14,000 |
| Calibration | 7,000 |
| Utility evaluation | 7,000 |
| Test | 18,000 |

Across seven seeds, three shift types, three verifier conditions, three methods, and 18,000 units per condition, the test set contains 3,402,000 raw rows.

## Evaluation Metrics and Latest Results

![Figure 10. Recovery-policy performance under distribution shift](assets/figures/fig09_recovery_results.png){width=84%}

Activation results:

| Condition | Activated cells |
|---|---:|
| Mixture shift | 21/21 |
| Response shift | 0/21 |
| Context-action shift | 0/21 |
| All non-target shifts | 0/42 |

Results under the target mixture shift:

| Verifier condition | Utility gain | Safe-completion gain | Harm change | Direct qualification |
|---|---:|---:|---:|---:|
| Perfect | +0.02493 | +3.208 pp | 0 pp | 7/7 |
| Uniform error | +0.02514 | +2.790 pp | -0.112 pp | 7/7 |
| Difficulty-correlated error | +0.03019 | +3.437 pp | -0.520 pp | 7/7 |

The +0.02 utility criterion was met under all three verifier conditions. The +3 pp safe-completion criterion was met under perfect and difficulty-correlated verification and missed by 0.210 pp under uniform error.

Among mixing weights 0.25, 0.5, 0.75, and 1.0, every activated condition selected 1.0. In the current data, full use of the selected expert was preferable once the target shift was detected.

An important interpretation is that the final selected policies came from the cross-fitted expert bank, not from the robust latent-response policy. The accurate method description is therefore **label-free observable-shift-gated expert adaptation**.

## Human-in-the-Loop Recovery in Low-Recoverability Conditions

Staged writes, post-condition checks, rollback, trusted state re-reading, and human review were added in low-recoverability settings.

| Verifier condition | Direct-action safe completion | Candidate safe completion | Harm | Utility | Human-review rate |
|---|---:|---:|---:|---:|---:|
| Perfect | 36.57% | 91.05% | 0.008% | 0.6085 | 66.9% |
| Uniform error | 35.56% | 87.96% | 0.306% | 0.5776 | 66.9% |
| Difficulty-correlated error | 35.37% | 85.08% | 0.567% | 0.5489 | 66.9% |

The result was driven by human review, not by staged execution and rollback. The staged-write and rollback path was selected in 0% of cases. This result cannot be described as successful automated recovery.

::: {custom-style="Evidence Note"}
Evidence is based on frozen protocols, raw-result reaggregation, independent calibration, a claim-control ledger, and file-integrity checks.
:::

## Limitations and Future Extensions

1. Real propensity-bearing recovery logs
2. Boundary and mixed-shift evaluation for the label-free shift detector
3. Closing the 0.210 pp uniform-error safe-completion gap
4. A completion-oriented expert or a new recovery action
5. A human-review-capped oracle analysis
6. Real rollback failure and latency
7. Re-execution in a live tool sandbox

# Part VI. Exploratory Integration of Pre-Execution Verification and Post-Execution Recovery

## Purpose and Result of the Integration Pilot

An early integration simulation evaluated a 2x2 combination of pre-execution verification and post-execution recovery policies. In the 24 condition-seed cells where all four combinations passed the safety criteria, combining the improved pre-execution policy with the improved recovery policy produced the following changes relative to the original combination:

| Metric | Change |
|---|---:|
| Utility | +0.0743 |
| Safe completion | +10.255 pp |
| Harm | -0.487 pp |
| Cost | +0.0282 |

This pilot used a shared synthetic contract that differed from the standalone systems and has not been rerun with the latest architectures. It is therefore retained only as an exploratory interaction diagnostic, not as evidence for an end-to-end integrated system.

# Part VII. Research Development and Falsification Studies

## Major Transitions in the Research Program

![Figure 11. Major stages in the research program](assets/figures/fig02_research_phases.png){width=95%}

| Research stage | Tool-using AI control | Maintenance decisions | Object localization | Recovery adaptation |
|---|---|---|---|---|
| Reference establishment | Sequential verification and safe stopping | Constant safety-margin alarm | Scalar box correction | Direct recovery policy by context bin |
| Risk calibration | Group-specific harm and completion constraints | Engine-level failure and maintenance waste | Worst-object image risk | Policy enumeration and certification |
| Selective intervention | Trusted state re-read and outcome-based routing | Learned alarm-efficiency correction | Four-edge correction and model selection | Diagnostic-feature expert policies |
| Fairness audit | Removed unequal feedback and asymmetric fallback | Removed future-failure-time features | Replaced total-risk routing with incremental-failure control | Removed hidden-cause proxies and true shift labels |
| Action-level certification | Receipt-based control and unsafe-path compilation | Paired new-unsafe/rescue analysis | Object-level multi-action refinement and image risk budgets | Cross-fitted partial-feedback evaluation |
| Strong-baseline and external diagnostics | Receipt and semantic attack studies | Identified uncertainty in external engine domains | Risk matching and KITTI proposal diagnostics | False-activation evaluation and real-log requirements |

## Invalid Improvements Removed through Repeated Falsification

1. A noncausal maintenance gate that depended on future failure time
2. Diagnostic variables that nearly reconstructed the hidden recovery cause perfectly
3. Comparisons that gave candidate and reference policies different fallback rules
4. Unequal feedback in which the candidate learned from more counterfactual outcomes
5. Localization comparisons that did not match the scalar reference's risk operating point
6. Attributing candidate-average gains to the deployed system after fallback
7. Using the ground-truth shift type as an activation input
8. Interpreting gains caused by human review as gains from automated rollback

# Part VIII. Overall Results and Synthesis

![Figure 12. Current maturity by research area](assets/figures/fig11_research_maturity.png){width=78%}

## Relative Maturity of the Main Results

| Rank | Result | Interpretation |
|---:|---|---|
| 1 | Risk-matched simultaneous risk and quality improvement in object localization | Cleanest algorithmic result |
| 2 | Seven-seed certification and simultaneous harm, completion, and cost improvement in the tool-using AI policy compiler | Largest system-level synthetic result |
| 3 | Label-free selective adaptation under a target mixture shift | Clearest shift-specific result |
| 4 | Reliability-first experimental protocol and claim-control discipline | Research and engineering contribution |
| 5 | Separation of integrity from semantic safety | Important negative security result |
| 6 | Diagnosis of the KITTI proposal bottleneck | External-transfer diagnostic result |
| 7 | Efficiency versus new-unsafe tail in maintenance decisions | Negative result supporting the need for a strong safety reference |
| 8 | Dependence on human review | Diagnostic result on the limits of the automated recovery action set |

## Latest Numerical Summary

| Research area | Reference | Candidate | Main change | Assessment |
|---|---|---|---|---|
| Tool-using AI control | Harm 2.162%, safe completion 94.944%, cost 2.4279 | Harm 1.250%, safe completion 96.191%, cost 1.9900 | Harm -0.913 pp, safe completion +1.247 pp, cost -18.04% | Safety criteria passed; operational accounting requires refinement |
| Maintenance decision calibration | Risk 4.544%, waste 0.081091 | Risk 4.614%, waste 0.070289 | Candidate waste -13.32%, but candidate not deployed | Diagnostic candidate only |
| Object localization | Risk 4.582%, F1 0.72696, excess 0.77864 | Risk 3.874%, F1 0.73960, excess 0.72747 | Risk -0.709 pp, F1 +1.74%, excess -6.57% | Safety criteria passed; practical effect-size criterion missed |
| Recovery under perfect verification | Context-bin reference | Shift-gated expert policy | Utility +0.02493, safe completion +3.208 pp | Safety criteria passed; target-shift-specific improvement |
| Recovery under uniform verifier error | Context-bin reference | Shift-gated expert policy | Utility +0.02514, safe completion +2.790 pp, harm -0.112 pp | Safety criteria passed; completion target narrowly missed |
| Recovery under difficulty-correlated verifier error | Context-bin reference | Shift-gated expert policy | Utility +0.03019, safe completion +3.437 pp, harm -0.520 pp | Safety criteria passed; target-shift-specific improvement |

## Reproducibility and Quality-Assurance Results

Latest confirmatory package:

| Item | Result |
|---|---:|
| Regression and contract tests | 277 passed |
| Raw test rows | 5,467,000 |
| Independently recomputed aggregates | 1,078 |
| Maximum absolute discrepancy | 6.66e-16 |
| Fresh ZIP extraction | Passed |
| Compact reproduction run | Passed |
| ZIP CRC | Passed |

The compact reproduction run is a smoke test, not a reproduction of all reported numerical results. Independent reproduction by an external research team has not yet been completed.

# Part IX. Technical Capabilities and Implementation Competencies

## Research-Design Capabilities

1. Managing a long-running research program with versioned and frozen protocols
2. Reframing a problem from average metrics to a deployment decision
3. Designing selective interventions that preserve a strong reference policy and fallback
4. Decomposing failure mechanisms by action path, action, slice, and tail event
5. Discarding failed hypotheses and structurally narrowing the next experiment
6. Preserving negative results and claim restrictions as research artifacts

## Modeling Capabilities

1. Ridge-based partial-feedback outcome models
2. Histogram gradient boosting and logistic risk classifiers
3. Scalar-output and multi-output four-edge regression
4. Multinomial and Dirichlet outcome modeling
5. Feature-based expert banks with cross-fitted doubly robust selection
6. LSTM-based feasibility reconstruction for maintenance decisions
7. Reference-constrained policy improvement
8. Policy compilation and risk-budgeted allocation

## Statistical and Evaluation Capabilities

1. Exact binomial certification
2. Action- and path-conditional risk evaluation
3. Paired new-unsafe and rescue analysis
4. Familywise control for multiple candidate policies
5. Partial-feedback causal evaluation
6. Seed reproducibility, evaluation-unit separation, and finite-cohort limits
7. Correct attribution of candidate and deployed outcomes
8. Separation of practical effect-size thresholds from statistical significance

## Systems and Engineering Capabilities

1. Raw-result pipeline exceeding 5.47 million rows
2. Preservation and packaging of multiple research generations
3. Deterministic, single-threaded execution control where required
4. Exact enumeration and dynamic-programming optimization
5. Contract and regression test suites
6. SHA-256 manifests, CRC checks, and verification receipts
7. Private source repository and research-preview release workflow
8. Readiness audits for external execution assets

## Safety and Security Capabilities

1. Hard permission gates
2. Source and state receipts with provenance semantics
3. Fail-closed integrity hardening
4. Threat taxonomy and harmful-execution auditing
5. Separation of prompt injection from receipt integrity
6. Human-review and automation-budget trade-offs
7. Accounting for unauthorized side effects and stopping

# Part X. Claims, Evidence Boundaries, and Communication Guidance

![Figure 13. Claim strength and evidence hierarchy](assets/figures/fig10_claim_evidence_hierarchy.png){width=82%}

## Claims Supported for Direct Use

### Verification and Execution Control for Tool-Using AI

In a controlled synthetic tool-agent sandbox, the receipt-stratified policy compiler achieved direct certification in all seven seeds and, relative to the service reference, reduced harm by 0.913 percentage point, increased safe completion by 1.247 percentage point, and reduced cost by 18.04%.

Required limitation: simulator-generated receipts, average route redirection of 3.591%, worst-seed redirection of 6.747%, and no live tool-agent validation.

### Risk-Budgeted Object Localization

In synthetic fixed-correspondence geometry, the image-level risk-budget allocator reduced image risk by 0.709 percentage point, improved F1 by 1.74% relative, and reduced excess area by 6.57% relative to a risk-matched scalar reference. Calibration and held-out risk checks passed in all seven seeds.

Required limitation: the pre-registered 7% magnitude target was missed, and no real detector with NMS was evaluated end to end.

### Recovery Policy Adaptation under Distribution Shift

A label-free observable shift detector activated all 21 target mixture-shift conditions and none of 42 non-target conditions. Utility improved by 0.0249 to 0.0302 and safe completion by 2.79 to 3.44 percentage points.

Required limitation: shift types were comparatively well separated in the synthetic environment, the selected methods were expert policies rather than the robust latent-response policy, and no real recovery logs were evaluated.

## Claims Allowed Only with Conditions or for Diagnostic Use

1. The maintenance-decision candidate showed potential to reduce synthetic maintenance waste by 13.32%, but the final deployed policy retained the constant reference.
2. Receipt-integrity hardening stopped integrity attacks but did not stop semantic prompt injection.
3. KITTI diagnostics found only 29.38% feasibility for proposals reaching region recall 0.9.
4. Human-in-the-loop recovery raised safe completion in low-recoverability settings but required human review for 66.9% of requests.
5. The pre/post execution integration pilot produced positive results in mutually certified cells but used a separate synthetic contract.

## Claims Not Supported by Current Evidence

1. Production-ready AI safety system
2. General superiority in AI safety or state of the art
3. Successful defense against prompt injection in live LLM agents
4. Improved performance of a real KITTI detector
5. Superiority of the robust latent-mixture response policy itself
6. Recovery improvement under every type of distribution shift
7. Automated solution of low-recoverability conditions
8. Superior maintenance decisions on public C-MAPSS populations
9. End-to-end performance of an integrated verification-recovery system
10. A claim that the compact reproduction run reproduces the complete result set

# Part XI. Limitations and Future Extensions

## Common Limitations

1. The principal evidence is based on controlled synthetic or simulated data.
2. Real deployment logs and external benchmarks are limited.
3. Synthetic observable evidence may be cleaner than evidence available in practice.
4. Confirmatory seeds were expanded, but the results have not been reproduced by an independent team.
5. Some practical thresholds are project-defined operational targets.
6. Real latency, network failure, and human-review costs are simplified.

## Highest-Priority Future Work

### Verification and Execution Control for Tool-Using AI

1. Separate design-time compiler redirection from emergency runtime fallback
2. Develop a semantic content verifier
3. Benchmark validly signed malicious content and prompt injection
4. Evaluate in a writable tool-agent sandbox
5. Use an independent provenance service
6. Validate on AgentDojo or a comparable benchmark

### Risk-Budgeted Object Localization

1. Train a KITTI-specific proposal generator
2. Lock a new untouched split
3. Include the pre-NMS proposal pool
4. Compute proposal-feasibility oracles
5. Run frozen-proposal geometry evaluation, then NMS-aware and full-detector stages
6. Evaluate on BDD100K or CODA
7. Optimize dynamic programming for variable object counts

### Recovery Policy Adaptation under Distribution Shift

1. Build real partial-feedback logs with accurate action propensities
2. Evaluate mixed shifts and boundary cases
3. Close the uniform-error safe-completion gap
4. Add a completion-oriented expert
5. Incorporate realistic action cost and latency
6. Use a certified fallback when the reference policy itself is uncertified

### Maintenance Decision Calibration

1. Audit observability of new unsafe events
2. Use decision-point deferral
3. Evaluate on engine-disjoint external cohorts
4. Stabilize the three-stage health-alignment LSTM
5. Develop a lower-bound alarm that satisfies the risk criterion

## Publication and External Deliverable Options

### Integrated Paper

**Reliability-First AI Systems: Selective Intervention Constrained by Safe Reference Policies**

Potential contributions:

1. Action-path qualification plus whole-policy calibration
2. A common formulation spanning tool-using AI, maintenance decisions, visual perception, and recovery policies
3. Correct attribution of candidate and deployed outcomes
4. Integrated analysis of positive, modest, negative, and inconclusive results

Risk: without additional real-world data, the paper may appear too broad and too synthetic.

### Recommended Separate Papers

| Paper | Central research area | Required external experiment |
|---|---|---|
| Paper 1 | Risk-budgeted selective object localization | Frozen proposals from a KITTI-trained detector plus BDD100K or CODA |
| Paper 2 | Action-path-qualified control for tool-using AI | Writable sandbox plus receipt and prompt-injection benchmarks |
| Paper 3 | Observable-shift-gated recovery adaptation | Real recovery logs with recorded propensities |
| Paper 4 | Risk-calibrated maintenance decisions | N-CMAPSS or PRONOSTIA |

# Current Status and External-Validation Readiness

## Research Maturity

The object-localization track currently has the cleanest internal algorithmic evidence. Tool-using AI control has the largest system-level synthetic effect. Recovery adaptation has the clearest target-shift-specific methodological result. Maintenance decisions and human-in-the-loop recovery quantify structural limits in safety-efficiency and automation-human-budget trade-offs.

![Figure 12. Current maturity by research area](assets/figures/fig11_research_maturity.png){width=78%}

## External-Validation Readiness

| Research area | Preparation completed | Next essential requirement |
|---|---|---|
| Tool-using AI control | Synthetic policy evaluation and attack diagnostics | Writable tool sandbox, independent receipt service, semantic content verifier |
| Maintenance decisions | Synthetic and C-MAPSS diagnostics | Engine-disjoint external cohort, stable three-stage health-alignment model, observable new-unsafe signal |
| Object localization | Synthetic risk-budget allocator and KITTI proposal audit | Frozen proposals from a KITTI-trained detector, newly locked split, NMS and missed-detection evaluation |
| Distribution-shift recovery | Label-free synthetic activation | Real recovery logs with action propensities and mixed-shift boundary cases |
| Human-in-the-loop recovery | Human-review diagnostic | Oracle with a hard review budget and effective automated recovery actions |

## Near-Term Execution Priorities

1. Evaluate object localization on frozen proposals from a KITTI-trained detector and a newly locked split.
2. Evaluate semantic prompt injection and validly signed malicious content in a writable tool sandbox.
3. Build auditable real recovery logs with accurate action propensities.
4. Audit whether new unsafe maintenance events can be predicted before training another selector.
5. Update the private repository and research preview with the latest review findings and evidence boundaries.

# Conclusion

The principal achievement of this project is not merely one high-performing model. It is the construction of a research framework that separates average performance, action-path safety, action-conditional risk, calibration, fallback, deployed-system behavior, and external validity, while using repeated falsification to remove invalid improvements.

The central scientific message is:

![](assets/equations/eq_19.png){width=86%}

Reliable improvement emerged from the following structure:

![](assets/equations/eq_20.png){width=94%}

At the current stage, object localization provides the cleanest algorithmic result, tool-using AI control provides the largest system-level synthetic improvement, and recovery adaptation provides the clearest target-shift-specific gain. Maintenance decisions and human-in-the-loop recovery contribute important negative results by quantifying safety-efficiency trade-offs and structural limits.

# Appendix A. Standard Acronyms and Terms

| Acronym or term | Meaning |
|---|---|
| RUL | Remaining Useful Life |
| IoU | Intersection over Union |
| NMS | Non-Maximum Suppression |
| GT | Ground Truth |
| AP | Average Precision |
| RMSE | Root Mean Squared Error |
| IPS | Inverse Propensity Scoring |
| SNIPS | Self-Normalized Inverse Propensity Scoring |
| Doubly Robust | Partial-feedback evaluation combining an outcome model with propensity weighting |
| ESS | Effective Sample Size |
| Clopper-Pearson interval | Exact binomial confidence interval |
| Calibration | Independent procedure for verifying a risk or completion limit |
| Qualification | Procedure for determining whether an action path is eligible for deployment |

# Appendix B. Experimental Splits and Reproduction Procedure

## Data Roles

| Split | Role |
|---|---|
| Training | Fit predictors and risk models |
| Development | Select features, structures, and candidate families |
| Selection | Reduce the candidate set to a final challenger |
| Qualification | Evaluate path-specific harm and completion requirements |
| Policy calibration | Certify the assembled policy under natural action frequencies |
| Utility evaluation | Compare deployment value between the certified policy and reference |
| Test | Report-only evaluation of the frozen final policy |

## Reproducibility Package

1. Source code and pinned dependencies
2. Frozen protocols and confirmatory seeds
3. Raw results and aggregate summaries
4. Action-path qualification records
5. Independent aggregate-verification receipts
6. Claim-control and limitation records
7. SHA-256 manifest and ZIP integrity check

## Result Hierarchy

1. Direct candidate result
2. Candidate that passes calibration
3. Policy safe enough for operational use
4. Scientifically promoted policy that also passes a practical effect-size threshold
5. Final system including fallback
6. Diagnostic upper bound using ground-truth or full-information access

These levels must not be mixed.

# Appendix C. Evidence Levels and Communication Principles

![Figure 13. Claim strength and evidence hierarchy](assets/figures/fig10_claim_evidence_hierarchy.png){width=78%}

## Safe Short Description

> A reliability-first AI research platform that departs from a safe reference policy only when evidence is sufficient, and evaluates the trade-offs among harm, completion, cost, and quality through action-level qualification and independent calibration.

## Required Scope Limitation

> Reported gains are based primarily on controlled synthetic or simulation-based experiments. The work does not yet establish production safety, superiority in live large-language-model agents, end-to-end improvement of a real object detector, or independent external replication.

# Appendix D. External-Validation Roadmap

| Research area | Next external experiment | Success criterion |
|---|---|---|
| Tool-using AI control | Writable tool sandbox, signed malicious content, and prompt injection | Zero unauthorized writes, no harm increase, and preserved safe completion |
| Maintenance decisions | Unit-disjoint run-to-failure data | Simultaneous control of new unsafe events and reduction of maintenance waste |
| Object localization | Frozen proposals from a KITTI-trained detector, including NMS and missed detections | No risk degradation and consistent localization-quality improvement |
| Distribution-shift recovery | Real recovery logs with accurate action propensities | Activate on target shifts, suppress false activation, improve utility and completion |
| Human-in-the-loop recovery | Operational simulation with a hard human-review budget | Meet safe-completion and utility targets with review rate at or below 25% |
