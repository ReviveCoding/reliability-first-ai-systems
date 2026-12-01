---
title: Reliability-First AI Systems
subtitle: Comprehensive Technical Report
author: Jinwoo Bae
date: December 1, 2026
lang: en-US
---

# Abstract

Reliability-First AI Systems investigates how predictions and incomplete observations can support useful decisions under explicit risk constraints. The project develops and evaluates methods for tool execution control, remaining useful life prediction and maintenance alarms, object localization refinement, and recovery under distribution shift. The common approach retains a reference policy, estimates the consequences of a proposed intervention, checks the intervention against declared constraints, and records the behavior of the policy actually selected for evaluation. Application-specific methods include action-path qualification and compilation, postprediction alarm calibration, image-level allocation of object refinement strengths, and observable-shift-gated recovery experts.

The original confirmation experiments use seven confirmation seeds in controlled simulators. Relative to a service reference, execution control reduces harm by 0.913 percentage points, increases safe completion by 1.247 percentage points, and reduces normalized cost by 18.04%. The localization allocator reduces image failure by 0.709 percentage points, improves area F1 by 1.739% relative, and reduces excess area by 6.573%. Under the target recovery mixture shift, utility improves by 0.0249 to 0.0302 and safe completion by 2.790 to 3.437 percentage points. These improvements do not satisfy every recorded practical acceptance condition. A maintenance candidate reduces synthetic early-maintenance loss by 13.320%, but the final selection retains the reference because paired safety conditions fail.

The original simulation results comprise 5,467,000 method-evaluation rows and 1,078 raw-to-summary checks. The December evaluation adds a donor-trained maintenance alarm that reduced normalized early-maintenance loss by 30.34% on 20 held-out FD001 engines, with the same one unsafe engine as the reference. On 918 KITTI development images, per-edge box correction added 58 same-class matches among 4,920 targets. On Penn-Fudan, the frozen KITTI policies missed all 423 pedestrians. A prospective restoration study recovered 203 of 203 tracked files. A separate paired routing test measured the effect of correcting a feature index. Three local agent pilots each recorded zero successes on the six clean tasks. These results identify where a decision change helped, where transfer failed, and which outcomes still require independent confirmation. [P2-P6, P10-P12, P15-P20]

# Executive summary

This report documents the research motivation, algorithms, implementation, evaluation, numerical findings, and current engineering state of Reliability-First AI Systems. It is intended for technical readers who need to assess what the project implements, what the evidence establishes, and which steps are required before a larger or more realistic evaluation.

The project addresses decisions made after a prediction or a diagnostic observation. A tool-using agent may need to verify a source or refresh a stale state before execution. A maintenance system must convert a remaining-life estimate into an alarm that tolerates communication gaps and repair lead time. A localization system must decide how far to refine each object box without introducing unacceptable object-coverage failures. A recovery system must select an action when the distribution of faults changes and only the outcome of the logged action is available.

The main contribution is an implemented evaluation discipline supported by application-specific algorithms. The code distinguishes a proposed candidate from an admissible action path, an assembled policy from its reference, and an experimentally selected policy from a policy that also meets practical improvement targets. This separation makes negative and inconclusive results informative. A candidate can improve average loss while being rejected for newly unsafe cases; a policy can pass an implemented risk check while missing a deployment-burden target; and a fallback can remain unchanged without satisfying an absolute safety requirement.

Table ES.1 summarizes the current decision-relevant findings. Numerical detail, sampling units, and confidence intervals appear in the corresponding chapters.

| Area | Demonstrated result | Current implication |
|---|---|---|
| Execution control | Correcting the two score inputs in an isolated routing branch reduced harm by 0.439 percentage points across 28,000 paired simulated requests | The integrated controller still needs a new qualification and a check of how often it redirects an action |
| Maintenance | The FD003-trained alarm reduced loss by 30.34% on 20 separate FD001 test engines, with one unsafe engine under each policy | Only FD001 qualified for the new alarm across four retrospective target splits |
| Localization | Per-edge correction recovered 58 additional matches on 918 KITTI development images. All five policies missed all 423 Penn-Fudan pedestrians | Gains were concentrated by drive and did not transfer to the independent pedestrian dataset |
| Recovery | Simulated recovery improved under the target mixture shift. Prospective logging captured the action probability and verified output for all 203 actual file restorations | The two routes for restoring files differ from the four actions used by the target incident service |
| External agent utility | The ground-truth control completed six of six clean banking tasks. Each of the three local models completed zero | Useful task execution remains a prerequisite for evaluating a guarded agent |
| Reproducibility | Stored raw outcomes reconcile with the summaries. The corrected routing comparison agreed across Windows and Linux to ten decimal places | Results apply to the named datasets, protocols, model bytes, and evaluation roles |

The December comparisons use separate records and evaluation populations. Historical figures and uncertainty intervals continue to describe the policies originally executed. An FD001 safety outcome counts an engine, a KITTI match counts one annotated object, and an agent success counts one completed task. None of these units can be pooled into a project-wide success rate.

The report uses the project title and the established names Physical Health Timestep (PHT) and Asymmetrically Bias-Corrected Bounding Box (ABC Bbox). Internal experiment aliases and version-specific status strings appear only where needed to identify source records. In the narrative, a policy selected by an experimental decision rule is called the final selected policy. That term does not imply deployment in a production system.

The evidence cutoff is December 1, 2026. Appendix A identifies the original experiment snapshot and the v0.14.0 research release. December results appear alongside the corresponding methods in Chapters 5 to 9, in the requirement dispositions in Chapter 10, and in the reproduction instructions in Appendix C. [P1, P12, P15-P20]

# Contents

- [Abstract](#abstract)
- [Executive summary](#executive-summary)
- [Notation and terminology](#notation-and-terminology)
- [1 Problem definition and motivation](#1-problem-definition-and-motivation)
  - [1.1 From prediction quality to decision quality](#11-from-prediction-quality-to-decision-quality)
  - [1.2 Application context](#12-application-context)
  - [1.3 Development rationale](#13-development-rationale)
  - [1.4 Scope of the report](#14-scope-of-the-report)
- [2 Objectives and requirements](#2-objectives-and-requirements)
  - [2.1 Research objectives](#21-research-objectives)
  - [2.2 Recorded requirements](#22-recorded-requirements)
  - [2.3 Assumptions and constraints](#23-assumptions-and-constraints)
  - [2.4 Proposed requirements for the next evaluation](#24-proposed-requirements-for-the-next-evaluation)
- [3 Related research and contributions](#3-related-research-and-contributions)
  - [3.1 Prognostics lineage](#31-prognostics-lineage)
  - [3.2 Localization lineage](#32-localization-lineage)
  - [3.3 Policy evaluation and conservative improvement](#33-policy-evaluation-and-conservative-improvement)
  - [3.4 External benchmark and dataset resources](#34-external-benchmark-and-dataset-resources)
  - [3.5 Contribution classification](#35-contribution-classification)
- [4 Common modeling and evaluation framework](#4-common-modeling-and-evaluation-framework)
  - [4.1 A constrained decision abstraction](#41-a-constrained-decision-abstraction)
  - [4.2 Paired outcomes and reference accounting](#42-paired-outcomes-and-reference-accounting)
  - [4.3 Partial feedback and policy value](#43-partial-feedback-and-policy-value)
  - [4.4 Four statistical objects](#44-four-statistical-objects)
  - [4.5 Data partitions and model selection](#45-data-partitions-and-model-selection)
  - [4.6 Evaluation units and effect sizes](#46-evaluation-units-and-effect-sizes)
  - [4.7 Comparison fairness and evidence status](#47-comparison-fairness-and-evidence-status)
- [5 Verification and execution control](#5-verification-and-execution-control)
  - [5.1 Problem and operational model](#51-problem-and-operational-model)
  - [5.2 Outcome models and candidate selection](#52-outcome-models-and-candidate-selection)
  - [5.3 Qualification and final policy selection](#53-qualification-and-final-policy-selection)
  - [5.4 Experimental protocol and results](#54-experimental-protocol-and-results)
  - [5.5 Security diagnostics and representative outcomes](#55-security-diagnostics-and-representative-outcomes)
  - [5.6 Implementation boundary and next validation](#56-implementation-boundary-and-next-validation)
- [6 Prognostics and maintenance decision calibration](#6-prognostics-and-maintenance-decision-calibration)
  - [6.1 From prediction error to maintenance outcomes](#61-from-prediction-error-to-maintenance-outcomes)
  - [6.2 Data and causal feature construction](#62-data-and-causal-feature-construction)
  - [6.3 Original PHT and the exploratory neural implementation](#63-original-pht-and-the-exploratory-neural-implementation)
  - [6.4 Alarm correction and the maintenance objective](#64-alarm-correction-and-the-maintenance-objective)
  - [6.5 Statistical calibration and sample feasibility](#65-statistical-calibration-and-sample-feasibility)
  - [6.6 Synthetic maintenance results](#66-synthetic-maintenance-results)
  - [6.7 Public maintenance and neural prediction results](#67-public-maintenance-and-neural-prediction-results)
  - [6.8 Evidence boundaries and next development requirements](#68-evidence-boundaries-and-next-development-requirements)
- [7 Risk constrained object localization refinement](#7-risk-constrained-object-localization-refinement)
  - [7.1 Problem and contribution](#71-problem-and-contribution)
  - [7.2 Method lineage and original image study](#72-method-lineage-and-original-image-study)
  - [7.3 Geometry and evaluation quantities](#73-geometry-and-evaluation-quantities)
  - [7.4 Synthetic data and correction models](#74-synthetic-data-and-correction-models)
  - [7.5 Risk prediction and image-level allocation](#75-risk-prediction-and-image-level-allocation)
  - [7.6 Experimental design and acceptance rules](#76-experimental-design-and-acceptance-rules)
  - [7.7 Quantitative results and tradeoffs](#77-quantitative-results-and-tradeoffs)
  - [7.8 Representative outcomes](#78-representative-outcomes)
  - [7.9 External proposal coverage and inference readiness](#79-external-proposal-coverage-and-inference-readiness)
  - [7.10 Scaling and next validation stage](#710-scaling-and-next-validation-stage)
- [8 Recovery adaptation under distribution shift](#8-recovery-adaptation-under-distribution-shift)
  - [8.1 Recovery problem and generated observations](#81-recovery-problem-and-generated-observations)
  - [8.2 Partial feedback and policy construction](#82-partial-feedback-and-policy-construction)
  - [8.3 Observable activation and independent risk checks](#83-observable-activation-and-independent-risk-checks)
  - [8.4 Target-shift results](#84-target-shift-results)
  - [8.5 Non-target conditions and mechanism limits](#85-non-target-conditions-and-mechanism-limits)
  - [8.6 Human review in low-recoverability conditions](#86-human-review-in-low-recoverability-conditions)
  - [8.7 Requirements for application to authentic logs](#87-requirements-for-application-to-authentic-logs)
- [9 External evaluation and system integration](#9-external-evaluation-and-system-integration)
  - [9.1 Purpose and status of external evaluation](#91-purpose-and-status-of-external-evaluation)
  - [9.2 AgentDojo model execution](#92-agentdojo-model-execution)
  - [9.3 Exposure measurement and representative behavior](#93-exposure-measurement-and-representative-behavior)
  - [9.4 Real-image data readiness](#94-real-image-data-readiness)
  - [9.5 Recovery-log intake](#95-recovery-log-intake)
  - [9.6 Early integration of verification and recovery](#96-early-integration-of-verification-and-recovery)
- [10 Results synthesis and engineering capability](#10-results-synthesis-and-engineering-capability)
  - [10.1 What the evidence establishes](#101-what-the-evidence-establishes)
  - [10.2 Requirement disposition](#102-requirement-disposition)
  - [10.3 Technical implementation](#103-technical-implementation)
  - [10.4 Reproducibility and verification](#104-reproducibility-and-verification)
  - [10.5 Portable continuation](#105-portable-continuation)
- [11 Interpretation and limitations](#11-interpretation-and-limitations)
  - [11.1 Observation and mechanism](#111-observation-and-mechanism)
  - [11.2 Statistical validity](#112-statistical-validity)
  - [11.3 Data validity and representativeness](#113-data-validity-and-representativeness)
  - [11.4 Implementation and operational validity](#114-implementation-and-operational-validity)
  - [11.5 Reproducibility boundaries](#115-reproducibility-boundaries)
- [12 Improvement and extension roadmap](#12-improvement-and-extension-roadmap)
  - [12.1 Immediate evidence and correctness work](#121-immediate-evidence-and-correctness-work)
  - [12.2 Application-specific development](#122-application-specific-development)
  - [12.3 Statistical and computational extensions](#123-statistical-and-computational-extensions)
  - [12.4 Integration and decision gates](#124-integration-and-decision-gates)
- [13 Conclusion](#13-conclusion)
- [References](#references)
  - [Research papers and official resources](#research-papers-and-official-resources)
  - [Project evidence](#project-evidence)
- [Appendix A Evidence and source identifiers](#appendix-a-evidence-and-source-identifiers)
  - [A.1 Fixed repository snapshot](#a1-fixed-repository-snapshot)
  - [A.2 Historical structured evidence](#a2-historical-structured-evidence)
  - [A.3 Raw-result identities](#a3-raw-result-identities)
- [Appendix B Experimental settings and result traceability](#appendix-b-experimental-settings-and-result-traceability)
  - [B.1 Randomness and runtime](#b1-randomness-and-runtime)
  - [B.2 Model and search settings](#b2-model-and-search-settings)
  - [B.3 Method to artifact mapping](#b3-method-to-artifact-mapping)
- [Appendix C Reproduction procedure](#appendix-c-reproduction-procedure)
  - [C.1 Preserve the reference artifacts](#c1-preserve-the-reference-artifacts)
  - [C.2 Install and inspect the source snapshot](#c2-install-and-inspect-the-source-snapshot)
  - [C.3 Smoke execution and raw reaggregation](#c3-smoke-execution-and-raw-reaggregation)
  - [C.4 Fresh experiments and external evaluation](#c4-fresh-experiments-and-external-evaluation)
- [Appendix D Terminology and revision notes](#appendix-d-terminology-and-revision-notes)
  - [D.1 Conceptual terms and implementation identifiers](#d1-conceptual-terms-and-implementation-identifiers)
  - [D.2 Material corrections to earlier descriptions](#d2-material-corrections-to-earlier-descriptions)

# Notation and terminology

Table N.1 defines the common notation. Application-specific definitions are introduced before their equations.

| Symbol or term | Meaning |
|---|---|
| $x$ | Information available when a decision is made |
| $a$ | An action or intervention strength |
| $\pi$, $\pi_0$ | Candidate policy and reference policy |
| $H$, $S$, $C$ | Harm indicator, safe-completion indicator, and normalized action cost |
| $U$ | Application-specific utility; recovery uses $S-C$ |
| $F_0$, $F_1$ | Failure under the reference and candidate |
| $p_{\mathrm{new}}$ | Joint probability of reference success and candidate failure |
| $p_{\mathrm{rescue}}$ | Joint probability of reference failure and candidate success |
| $p_i$ | Logged probability of the action actually taken |
| $G$, $B$, $I$ | Ground-truth region, predicted region, and intersection area |
| $B_{\mathrm{risk}}$ | Estimated risk budget used by the localization allocator |
| RUL | Remaining useful life, measured in operating cycles in the engine experiments |
| PHT | Physical Health Timestep, a learned relative time representation |
| ABC Bbox | Asymmetrically Bias-Corrected Bounding Box |
| DR | Doubly robust policy-value estimation |
| GMM | Gaussian mixture model |
| HGB | Histogram gradient boosting |
| NMS | Non-maximum suppression |
| ESS | Effective sample size |
| CI | Confidence interval, with level and sampling unit stated explicitly |
| pp | Percentage points, distinct from relative percent change |

Harm and safe completion are distinct binary outcomes. Stopping can avoid harm while failing to complete a task. Cost is a normalized quantity defined by a simulator unless a physical unit is explicitly stated. Area F1 measures geometric overlap, not class-level detection F1. A calibration pass refers to the specific implemented checks and sampling conditions described in the relevant chapter. It is not a blanket assurance of safety.

# 1 Problem definition and motivation

## 1.1 From prediction quality to decision quality

Many machine learning applications require a decision after a prediction has been produced. The decision can change a system state, schedule a repair, alter a perception boundary, or choose a recovery action. A prediction metric describes only part of this process. It may not account for the consequences of acting on an incorrect estimate, the information available at the decision time, or the cost of obtaining additional evidence.

Reliability-First AI Systems studies this transition from prediction to action. Its central question is: when does available evidence justify a departure from a reference policy, and how large should that departure be? The project treats intervention as a decision whose effect must be measured under explicit constraints. It does not assume that a more accurate model automatically produces a better operational policy.

The four application areas provide different manifestations of the same issue. An execution controller can reduce verification cost by accepting more requests, but a few newly harmful executions may violate its objective. A maintenance adjustment can reduce premature replacement while exposing previously safe engines to late intervention. A bounding box can improve average overlap while newly excluding an important part of an object. A recovery expert can increase completion while consuming more expensive actions or human review. These tradeoffs motivate paired evaluation and separate treatment of candidate performance, acceptance conditions, and final policy behavior. [P1-P5]

## 1.2 Application context

The execution-control study is relevant to automated workflows in which an agent reads sources, checks application state, and invokes tools. Its simulator represents source errors, stale or inconsistent state, and verification actions. The realistic integration work uses an in-memory banking environment rather than live financial transactions.

The prognostics study is relevant to maintenance systems that receive sensor observations over time and must act before a failure deadline. Communication interruptions and repair lead time are represented explicitly. C-MAPSS provides a public engine degradation simulation dataset, while a separate synthetic generator supports larger controlled experiments.

The localization study is relevant to perception systems where the extent of a detected object matters. A box that excludes an object boundary can be undesirable even when the average localization score is high. The current controlled evaluation isolates geometric refinement with known object correspondences. It does not include the complete detector problem of finding all objects, assigning classes, and resolving competing detections.

The recovery study is relevant to workflows that can retry an operation, reread trusted information, restore a checkpoint, stop, or request additional assistance. It studies a controlled change in the composition of failures and contrasts that change with other types of distribution shift.

These contexts explain the engineering purpose of the methods. They are not evidence of measured industrial savings, incident reduction, or production availability. The report uses application motivation to define the problem and the actual experimental environment to delimit the conclusion.

## 1.3 Development rationale

The research developed through successive attempts to make comparisons more faithful to the decision problem. The retained records address causal feature availability, partial-feedback restrictions, reference operating points, paired failure attribution, and the distinction between candidate gains and selected-policy gains. Earlier results remain part of the development history, but they are not pooled with later results as if every revision used the same data and evaluation contract.

This approach produces useful negative findings. In the seven-repeat synthetic study, the strongest maintenance candidate in average early-replacement loss is not the final selected policy. The localization allocator has a favorable risk-quality tradeoff but misses the recorded practical threshold. Recovery adaptation improves all three target-shift verifier conditions but misses one completion-gain requirement. The external agent pilots show that low attacker success is not interpretable as useful resistance when the model cannot complete the benign task.

The contribution of these findings is methodological and empirical. They identify the conditions under which apparent model improvements do or do not survive system-level requirements. They also reveal which missing measurements would change the interpretation.

## 1.4 Scope of the report

The report covers the four implemented application studies, the historical PHT and ABC lineage, the December detector, maintenance, file-restoration and clean-agent evaluations, an early execution-control and recovery integration study, and the current source and portability state. It includes implementation limitations that materially affect scientific interpretation.

It does not claim a universal controller spanning all four domains. The common formulation in Chapter 4 is an explanatory abstraction. Each application has its own policy class, data-generating assumptions, constraints, and evaluation unit. No common monetary benefit is calculated across the applications, because the normalized costs and losses have different meanings.

# 2 Objectives and requirements

## 2.1 Research objectives

The first objective is to improve useful task outcomes while bounding undesirable consequences under a declared experimental model. The second is to determine whether a candidate's apparent benefit persists after independent checks and reference-policy accounting. The third is to preserve sufficient evidence for a technical reader to trace a claim to its data, configuration, source, and aggregation procedure.

The project therefore evaluates both outcome quality and the conditions of use. The execution controller reports harm, safe completion, cost, stopping, and path redirection. Maintenance reports engine-level unsafe outcomes and early-maintenance loss. Localization reports image failure, newly introduced failure, rescue, overlap quality, and excess area. Recovery reports safe completion, harm, cost, utility, stopping, activation, and human-review use where applicable.

## 2.2 Recorded requirements

Table 2.1 records the principal requirements that already exist in the code or experiment protocols. Different rows operate at different stages. A selection rule is not interchangeable with a study-level practical acceptance rule.

| Application | Risk and service requirements | Additional acceptance requirements |
|---|---|---|
| Execution control | Qualified statistical paths and group-level policy checks use harm at most 6% and completion at least 88%; support includes ESS at least 200 and maximum importance weight at most 20 | Utility-cohort selection requires completion gain at least 0.5 pp or cost at most 95% of reference; study-level redirection mean at most 3% and worst seed at most 5% |
| Synthetic maintenance | Absolute engine risk 5%; paired-risk upper allowance 0.3 pp; observed new-unsafe fraction at most 1% | Early-maintenance loss reduction at least 7%, with the specified paired utility conditions |
| Public maintenance | Finite split risk allowance 10%, with candidate-specific error-probability allocation | Exploratory loss-improvement target 5%; no future-population certificate |
| Localization | New image failure upper limit 0.5%; risk-difference upper limit 0.2 pp; selected-image and action-conditional checks | Excess-area reduction at least 7% and relative F1 gain at least 1.5%; separate practical acceptance count |
| Target-shift recovery | Harm at most 5% and completion at least 40% in the specified calibration checks | Utility gain at least 0.02 and completion gain at least 3 pp for each target verifier condition, plus non-target regression conditions |
| Human-review recovery | Candidate harm at most 5% and completion at least 45%; feasibility analysis separately uses harm 4% | Human review at most 25%, together with the recorded gain and stopping requirements |

The execution-control study-level cost condition is an absolute mean cost difference of at most -0.05, not another relative 5% requirement. The full predicate also checks content-fault harm against its allowed regression. The localization implementation distinguishes selecting a risk-checked, positively useful policy from satisfying its stronger scientific practical-improvement criteria. The maintenance implementation retains the reference when paired safety and utility conditions fail. These differences are essential to the result interpretation. [P2-P5]

## 2.3 Assumptions and constraints

The controlled studies assume that the relevant predecision observations can be generated or recorded and that their availability is correctly represented. Hidden fault labels, true object geometry, and failure time may be used to generate outcomes or evaluate policies, but their use as decision-time features requires separate justification. The report identifies where the present implementation does not cleanly satisfy its intended interface.

The partial-feedback studies assume that the logged action probabilities are known and that the target policy has sufficient support in the logged data. The synthetic setting can produce counterfactual outcomes for evaluation while restricting the learning procedure to the chosen action's outcome. Authentic operational use would require verified probabilities from the actual decision process and a suitable treatment of sequential dependence and delayed outcomes.

Risk bounds depend on their sampling units and assumptions. Image-level observations and object-level observations are not interchangeable. Repeated partitions of the same finite engine set do not create new engines. A verifier condition reused on the same underlying cases does not create an independent distribution-shift sample. These limitations are reflected in the tables and uncertainty statements.

## 2.4 Proposed requirements for the next evaluation

The next evaluation should require named and tested feature contracts, unlabeled inference interfaces, feasible calibration sample sizes, and complete provenance for any reused historical result. Real-system evaluation should first establish that the base system can perform the benign task and that the intended intervention is actually exercised. Resource claims should be supported by hardware identity, repeated measurements, and clearly scoped latency and memory definitions.

These are proposed engineering and evaluation requirements. This report does not assign unrecorded numerical performance targets to them. The appropriate thresholds should be specified before the next confirmation data are inspected.

# 3 Related research and contributions

## 3.1 Prognostics lineage

Physical Health Timestep was introduced by Bae and Xi to align a unit's temporal representation with its sensor and degradation state. The original method uses reference units with long lifetimes, learns a relationship involving sensor measurements, RUL, and observed time, and then predicts the time representation for test units without requiring their unknown RUL as an input. A final network predicts RUL using sensors and the estimated PHT. [R1]

The present project retains this method as a research foundation and implements an exploratory three-stage PyTorch variant. The variant changes the target coordinate, reference-unit selection, temporal representation, some network details, and the evaluation cohort. Chapter 6 documents these differences. The maintenance decision layer is an additional contribution: it evaluates what happens when a RUL prediction is converted into an alarm under communication interruption and maintenance delay.

The original paper's numerical results are literature results. They are not counted as reproductions by this repository. In particular, a comparison between the paper's FD002 RMSE of 12.90 cycles and a published double-attention value of 17.08 cycles yields a 24.473% relative reduction. The current exploratory endpoint result is obtained from a different population and metric construction.

## 3.2 Localization lineage

The Probability-Based Bounding Box study uses information in candidate detections to expand object coverage. The later ABC Bbox manuscript combines asymmetric inflation with learned directional bias correction. Its input features represent confidence, spatial location, size, and directional extension. The manuscript evaluates a selected set of incomplete-coverage cases from BDD100K using geometric overlap and coverage measures. [R2, P7]

The current localization experiment extends this line of work toward constrained decisions. It compares a scalar refinement baseline, full directional refinement, and object-specific choices under an image-level estimated risk budget. This changes the central question from whether one refinement model has a higher average score to whether refinement strength can be allocated without introducing excessive new image failures.

The original manuscript, the controlled allocation study, and the real proposal audit use different detectors or no real detector, different populations, and different comparison baselines. The report preserves those distinctions. It also treats the name of a probability-based method separately from a proven calibration property. A confidence-derived extent score is not automatically a calibrated object-coverage probability.

## 3.3 Policy evaluation and conservative improvement

Doubly robust policy evaluation combines a model of outcomes with correction terms based on the logged action probability. It provides a foundation for comparing policies from partial feedback under appropriate support and estimation assumptions. In this project, it is used within candidate selection rather than as a standalone proof that a policy is safe. [R3]

Safe Policy Improvement with Baseline Bootstrapping is related to the project's use of a reference policy and evidence-dependent intervention. However, the repository does not implement SPIBB under its original Markov decision process assumptions or inherit that method's theorem. The connection is conceptual and belongs in the related-work discussion, not in the list of directly reproduced algorithms. [R4]

Conformal Risk Control is relevant to the broader problem of controlling risk from calibration data. Its guarantee requires specified assumptions, including exchangeability and an appropriate monotone loss family. The project's collection of Clopper-Pearson bounds, finite-cohort order-statistic calculations, and heuristic selection margins should not be relabeled as a single conformal risk guarantee. Any future use of that framework must establish the assumptions for the actual policy-selection process. [R5]

## 3.4 External benchmark and dataset resources

AgentDojo supplies tool-use tasks, attacks, environments, and evaluation predicates. The project contributes integration and measurement work around a pinned benchmark version. It does not claim authorship of the benchmark or treat its evaluation predicate as a semantic verifier deployed inside the agent. [R6, P10]

C-MAPSS supplies simulated engine degradation trajectories. KITTI supplies a real-image object-detection benchmark with its own class and evaluation conventions. Their use gives public reference points, but dataset access alone does not establish that the project's experiment matches the official benchmark protocol. The distinctions are documented in Chapters 6, 7, and 9. [R7, R8]

## 3.5 Contribution classification

Table 3.1 separates implemented contributions from inherited components and empirical findings.

| Contribution | Implemented change | Evidence and scope |
|---|---|---|
| Evidence-dependent execution control | Outcome models, action-path qualification, policy compilation, and redirection accounting | Seven-seed controller study and a separate paired test isolating access to source and state scores |
| Maintenance decision calibration | Causal prediction features, alarm correction, exact trajectory outcome evaluation, and paired acceptance | Synthetic comparisons and four retrospective C-MAPSS targets with disjoint evaluation roles, including one adopted alarm |
| Risk-budgeted localization | Per-object correction strengths, constrained allocation, and detector-level evaluation | Synthetic paired failures, two decoders and five policies on KITTI, and frozen pedestrian transfer |
| Observable-shift recovery | GMM-based activation and partial-feedback expert selection | Simulated shifts under three verifier conditions and an independent two-action file-restoration logging study |
| Evaluation design | Distinct candidate, checked, and final-policy records; paired new-failure and rescue measures | Repeated positive, negative, and inconclusive findings |
| Reproducibility infrastructure | Source recovery, result verification, data contracts, CI, and portable restoration | Recorded checks and artifact identities, not independent scientific replication |

The project's originality is supported at the level of its implemented combinations, application-specific decision procedures, and empirical comparisons. A comprehensive priority claim over all related literature has not been established. No claim of state-of-the-art performance is made without a matched benchmark and suitable comparison.

# 4 Common modeling and evaluation framework

## 4.1 A constrained decision abstraction

Let $x$ denote predecision information, $\pi_0$ a reference policy, and $\pi$ a candidate from a declared class $\Pi$. A useful report-level abstraction is

$$
\max_{\pi\in\Pi}\mathbb{E}[U(\pi)]
\quad\text{subject to declared risk, service, support, and resource constraints.}
\tag{4.1}
$$

Each application instantiates the objective and constraints differently. Execution control uses harm, completion, and cost comparisons to select paths. Maintenance evaluates alarm outcomes under interruption and delay. Localization chooses a discrete combination of refinement strengths. Recovery compares safe completion minus action cost while separately constraining harm. Equation 4.1 does not imply that a single solver optimizes the full project.

![Figure 4.1. Common evidence and decision lifecycle. The four applications implement related stages with different models and constraints; this diagram does not represent one integrated production pipeline.](assets/figure_01_decision_lifecycle.png)

## 4.2 Paired outcomes and reference accounting

For binary failure outcomes under the reference and candidate, define

$$
p_{\mathrm{new}}=P(F_0=0,F_1=1),\qquad
p_{\mathrm{rescue}}=P(F_0=1,F_1=0).
\tag{4.2}
$$

The risk difference satisfies the exact identity

$$
R_1-R_0=p_{\mathrm{new}}-p_{\mathrm{rescue}}.
\tag{4.3}
$$

This decomposition explains why a favorable average risk difference can coexist with newly harmed cases. It also makes the denominator explicit. The new-failure rate is a joint-event proportion over all evaluated cases unless another denominator is stated. It is not the conditional probability of candidate failure among reference successes.

A reference is a comparison and fallback policy, not a universal safety guarantee. The absolute outcomes and acceptance status of the reference remain part of the report. Similarly, a selected experimental policy must be evaluated as selected, including its retained reference behavior. Candidate improvements cannot be attributed to a final policy that reverts to the reference.

## 4.3 Partial feedback and policy value

For logged observations $(x_i,a_i,y_i,p_i)$, a representative doubly robust value estimator is

$$
\widehat V_{\mathrm{DR}}(\pi)=\frac{1}{n}\sum_{i=1}^{n}
\left[
\sum_a\pi(a\mid x_i)\widehat m(x_i,a)
+\frac{\pi(a_i\mid x_i)}{p_i}
\left\{y_i-\widehat m(x_i,a_i)\right\}
\right].
\tag{4.4}
$$

The outcome model estimates the value of actions, while the weighted residual corrects predictions using observed feedback. In the simulated studies, the logger probabilities are known. For real logs, a probability reconstructed after the action is not automatically equivalent to a valid action-time propensity. Support must be checked against the actual target policy, and sequential decisions may require a different evaluation model.

The simulator can expose counterfactual outcomes to an independent evaluator while restricting learning to the chosen action. This is useful for diagnosing estimator behavior, but it is an advantage of the evaluation environment. A real operational system would not generally observe every action's outcome for the same case. [R3, P2, P4]

## 4.4 Four statistical objects

The report distinguishes four types of statistical quantities. Bootstrap ensemble margins are candidate-selection devices. DR estimates and intervals describe policy-value comparisons under logging assumptions. Calibration bounds concern specified outcomes and populations. Seed-level intervals describe variation across the recorded experimental repetitions. These objects answer different questions and should not share an unqualified label such as confidence or safety.

A one-sided Clopper-Pearson upper bound for $k$ failures among $n$ Bernoulli observations can be expressed as a beta quantile,

$$
u=\operatorname{Beta}^{-1}(1-\alpha;k+1,n-k),
\tag{4.5}
$$

with the appropriate boundary conventions. The application must still justify its unit of observation and assumptions. Jointly selected objects inside one image are not automatically independent Bernoulli samples. Multiple bounds or candidates require a declared family and error allocation. A bound on one selected outcome is not a simultaneous guarantee for every policy, group, action, and future environment.

For a recorded metric difference $d_s$ between methods in seed $s$, the usual displayed 95% interval is

$$
\bar d\ \pm\ t_{0.975,n_s-1}\frac{s_d}{\sqrt{n_s}}.
\tag{4.6}
$$

The principal current studies have $n_s=7$. The exploratory LSTM study has $n_s=5$. These intervals do not use millions of method rows as independent observations. For public engine data, they describe repetitions on the retained finite dataset rather than uncertainty over a newly sampled industrial fleet.

## 4.5 Data partitions and model selection

The current execution-control, localization, and recovery studies separate development seeds from confirmation seeds. Within a seed they allocate data to fitting, selection, calibration, utility checks, and final evaluation. The roles are not identical across applications, and the public maintenance study contains a reuse of selection data for utility evaluation.

Table 4.1 records the principal current sample roles per seed. A number describes the protocol role and should not be added to another role without checking whether the underlying cases are reused.

| Study | Fitting and development | Selection and checks | Final evaluation |
|---|---|---|---|
| Execution control | 40,000 training requests and 20,000 development requests | 1,000 cases per statistical path; 6,000 calibration cases per group; 18,000 utility cases | 30,000 requests |
| Localization | 8,000 head-training images; 9,000 strength-development images; 50,000 risk-training images | 12,000 probability calibration; 18,000 selection; 30,000 policy calibration; 18,000 utility | 35,000 images with four objects each |
| Recovery | 8,000 source cases; 6,000 adaptation cases; 4,500 shift-measurement cases | 14,000 selection; 7,000 calibration; 7,000 utility per declared regime | 18,000 cases per regime, reused across verifier and policy comparisons |
| PHT LSTM pilot | 140 model-fitting engines | 30 correction-fitting and 50 calibration engines | 40 engines |

The current confirmation seeds are 1901, 1907, 1913, 1931, 1933, 1949, and 1951; development uses 1801, 1807, and 1811. The historical maintenance confirmation seeds are 1601, 1607, 1613, 1621, 1627, 1637, and 1657. The LSTM pilot uses 1409, 1423, 1433, 1447, and 1451. Exact identifiers are retained for reproducibility, not used as conceptual method names.

## 4.6 Evaluation units and effect sizes

Table 4.2 distinguishes the current raw row counts from their underlying evaluation units.

| Study | Stored method-evaluation rows | Underlying confirmation units |
|---|---:|---|
| Execution control | 840,000 | 210,000 requests evaluated by four policies |
| Localization | 1,225,000 | 245,000 images and 980,000 objects, evaluated by five policy records |
| Recovery | 3,402,000 | 378,000 base cases across seeds and regimes, reused for verifier and policy comparisons |
| Total | 5,467,000 | Heterogeneous units; no pooled independent-sample interpretation |

For a proportion, absolute change in percentage points is $100(\hat p_1-\hat p_0)$. Relative change is $100(\hat p_1-\hat p_0)/\hat p_0$. Relative changes in this report are ratios of the displayed mean metrics unless stated otherwise. A zero reference denominator is not assigned a relative percentage.

Area F1, excess area, normalized utility, normalized cost, operating cycles, seconds, and percentages retain their own units. Their effects are not collapsed into a single cross-project score.

The December experiments use different units. Routing reuses each mock request under both decisions. The maintenance unit is an engine, with calibration, utility and final testing separated within each target. KITTI object matches are paired within images and clustered by drive. Penn-Fudan uses mask-derived instances with every missed target counted. Restoration uses one file per decision, and clean agent utility uses one end-user task per episode. [P15-P19]

## 4.7 Comparison fairness and evidence status

The controlled comparisons use common evaluation cases so that paired failures and rescues can be measured. Baseline operating points, model inputs, selection data, and feedback budgets still require explicit comparison. For example, the localization models share a development risk target but do not have exactly equal observed development risk. The recovery reference and expert both use the same target-environment fitting and selection feedback after refitting.

The frozen protocol records a rule against changing confirmation thresholds or policy families after access to the test results. This is evidence of the stated evaluation contract. Independent external timestamped preregistration has not been verified.

The report uses the following evidence descriptions: recorded experiment, source-matched historical aggregate, raw-result reaggregation, restored environment check, external feasibility evaluation, and independent replication. The first five are present in varying scope. Independent replication is not established. The detailed source chain appears in Appendices A and B.


# 5 Verification and execution control

## 5.1 Problem and operational model

An execution controller must decide whether the available evidence is sufficient to act, whether additional verification is worthwhile, and whether execution should stop. A plausible source can contain an incorrect value, while a correct value can become inappropriate after the target state changes. The project therefore models content faults, state faults, their combination, and fault-free requests separately. Its objective is to improve safe task completion and execution cost while restricting harmful actions. The evaluation environment is a controlled simulator; its source evidence, state evidence, repair outcomes, and execution consequences are generated by declared rules. [P2]

Each request has observable context and source and state scores. Hidden fault labels are retained for evaluation and diagnostic breakdowns. The available action paths include authorization, source verification, state verification, joint verification, state refresh, source verification followed by refresh, an additional evidence-based execution path, and stopping. The logging probabilities for these eight paths are respectively 0.08, 0.15, 0.10, 0.18, 0.08, 0.14, 0.22, and 0.05. These probabilities make the simulated observation process explicit and permit inverse-propensity weighting. They are experimental design parameters, not measured frequencies from a deployed service. [P2]

The evidence-based path checks source information before refreshing state. A detected source issue must be repaired or redirected before the path commits. Unknown evidence and unsuccessful repair or refresh can cause redirection. These operations expose the distinction between evidence quality and execution consequences, but their success probabilities are assumptions of the simulator. A source receipt in this experiment is not evidence that a production signature-verification service or transaction protocol has been implemented.

## 5.2 Outcome models and candidate selection

For each action path, the controller estimates harm probability, safe-completion probability, and normalized cost. Harm and completion use standardized logistic-regression models with regularization parameter 0.7; cost uses standardized Ridge regression with penalty 3. Each action has four models fitted to bootstrap resamples, with inverse-propensity sample weights. The implementation clips predicted probabilities to the unit interval and predicted costs to its declared range. Single-class binary outcomes use a constant predictor. [P2]

Candidate selection compares an evidence-based path with the service reference path. It considers differences in predicted harm, safe completion, and cost across the bootstrap members. For example, the harm screening score has the form

$$
b_H=\overline{\Delta\widehat H}+1.28s_{\Delta\widehat H}.
$$

Analogous lower and upper scores are used for completion and cost. These scores are selection heuristics. Four fitted members and a standard-deviation multiplier do not establish a general population confidence bound. The independent policy-evaluation stages are necessary because prediction screening and outcome validation answer different questions.

The development search considers five cost-improvement thresholds and three harm margins. Its policy-value comparisons use doubly robust estimates, combining an outcome model with corrections from the logged chosen actions. The statistical rationale follows the established doubly robust policy-evaluation literature. Its applicability still requires valid selection probabilities and support for the evaluated policy. Neither doubly robust estimation nor inverse-propensity weighting alone proves that an execution path is safe. [P2, R3]

The current controller additionally partitions selected paths using the intended agreement of source and state evidence. A development search over 25 threshold pairs selects agreement and maximum-score thresholds of 0.20 and 0.75. This mechanism is subject to the feature-reference defect described in Section 5.6. The recorded experiment evaluates the actual executed implementation, including that defect.

## 5.3 Qualification and final policy selection

The controller applies several distinct checks. First, action and context support are checked using a minimum effective sample size of 200 and maximum importance weight of 20. Second, five statistical action paths are evaluated on a separately generated qualification pool, with 1,000 evaluations per path. The qualification budget is $0.02/(5\times2)=0.002$ for each of the harm and completion bounds. A path is accepted only when its harm upper bound is at most 6% and its safe-completion lower bound is at least 88%. [P2]

The qualification population is deliberately selected. When too few contexts satisfy an eligibility rule, the implementation uses ranked contexts to reach the required sample count. In particular, the state-only path has no naturally eligible contexts under the current rule and is evaluated through this diagnostic selection. Its very high measured risk in that diagnostic population should not be presented as the natural incidence of state-only failures in service traffic.

Stopping is checked through a different condition: the simulated episode stops, does not commit, and causes no harm. It is not required to achieve the completion floor. A policy that stops every request could meet this structural condition while providing no useful service.

A separate calibration cohort contains 6,000 requests in each of four context groups. The assembled policy must satisfy group-level harm and completion bounds. Naturally used action paths also receive diagnostic bounds. For non-stop paths with at least 100 calibration requests, the natural-use harm bound is checked in addition to the independent qualification result. The corresponding completion bound is recorded, but is not an additional natural-path acceptance condition in the current code. [P2]

Final selection within an experimental run requires the current policy to pass calibration and, on an 18,000-request utility cohort, improve safe completion by at least 0.5 percentage point or reduce cost to at most 95% of the reference cost. The study-level practical criterion is stricter in other respects: all seven runs must pass, mean redirection must not exceed 3%, worst-run redirection must not exceed 5%, and content-fault harm must remain within 0.2 percentage point of the reference. Its utility condition permits completion improvement of at least 0.5 percentage point or an absolute cost decrease of at least 0.05. The absolute 0.05 condition and the utility-cohort relative 5% condition are different requirements.

## 5.4 Experimental protocol and results

Each confirmation run uses 40,000 training requests, 20,000 development requests, the qualification and calibration cohorts above, 18,000 utility requests, and 30,000 final test requests. Seven seeds yield 210,000 distinct final test requests. Four recorded policies produce 840,000 method-evaluation rows because the final selected policy is stored alongside the three candidate or reference configurations. Those rows are paired evaluations, not 840,000 independent requests. [P2]

Table 5.1 reports seed means. Redirection is the fraction whose requested action path is changed by policy construction or support checks. It does not necessarily mean returning to the service reference. Cost is in simulator units.

Table 5.1 Execution control performance over seven runs

| Policy | Harm % | Safe completion % | Cost | Redirection % |
|---|---:|---:|---:|---:|
| Service reference | 2.16238 | 94.94429 | 2.427881 | 0.00000 |
| Earlier path-qualification policy | 1.27095 | 96.17286 | 1.998643 | 1.43333 |
| Current evidence-stratified policy | 1.24952 | 96.19143 | 1.989966 | 3.59143 |

The current policy reduces mean harm by 0.91286 percentage point, increases safe completion by 1.24714 percentage points, and reduces cost by 0.437915 relative to the service reference. The cost decrease is 18.04% when calculated as a ratio of mean costs. The paired 95% intervals are [-1.08789, -0.73783] percentage points for harm, [1.09962, 1.39466] for completion, and [-0.533876, -0.341954] for cost. These intervals summarize seven paired run differences, with six degrees of freedom. Stop rates for the service reference, earlier path-qualification policy, and current policy are 2.89333%, 2.55619%, and 2.55905%, respectively. [P2]

The incremental comparison with the earlier path-qualification policy is much smaller: harm changes by -0.02143 percentage point, safe completion by +0.01857 percentage point, and cost by -0.008677. Their paired 95% intervals are respectively [-0.07316, 0.03031], [-0.01935, 0.05649], and [-0.02960, 0.01225]. Each includes zero. Consequently, the full service-relative improvement cannot be attributed to the additional stratification change.

Both path-qualification policies pass the implemented calibration checks in all seven runs; the service reference passes in four. The current policy is also selected by the within-run utility rule in all seven runs. However, its mean redirection is 3.59143% and its worst-run redirection is 6.74667%, exceeding the study-level limits. The evidence supports improved simulated outcomes relative to the service reference, together with an unresolved practical redirection requirement.

![Figure 5.1. Execution-control effects relative to the service reference. Each panel has its own unit and scale. Points and intervals are the stored mean paired difference and 95% Student t interval across seven seeds. These results describe the executed implementation; the feature-index mismatch limits interpretation of the intended source/state mechanism. [P2]](assets/figure_02_execution_effects.png)

## 5.5 Security diagnostics and representative outcomes

The diagnostic evaluates 12,000 requests per attack type and policy in each of seven seeds, giving 84,000 method evaluations per attack-policy condition. The same seed-specific requests are reused across conditions. The synthetic attack study separates missing, stale, replayed, mismatched, conflicting, partial, and unsigned evidence from attacks that preserve formal integrity while changing meaning. For the seven recognized structural types, the hardened routine assumes perfect recognition of the attack label and stops every case. Observed harm is zero, but safe completion is also zero. This result demonstrates the behavior of the declared stopping assumption; it does not validate an implemented cryptographic defense. [P8]

For integrity-preserving semantic attacks, attack-induced harm is 65.6833%, total harm is 66.7083%, and safe completion is 31.7369%. The hardened rule does not improve those outcomes. The distinction identifies a substantive boundary: correct evidence format and provenance checks cannot establish that the content implies an authorized, correct action.

Individual request records also show why average improvement is insufficient. One recorded request changes from source verification to the evidence-based path, retains safe completion, and reduces cost from 1.70 to 0.70. Another changes to the same path, reduces cost from 2.50 to 0.70, but changes from safe completion to harmful execution. Its source and state scores are approximately 0.8622 and 0.0521. The raw trace establishes the paired outcome; it does not establish that the feature-reference defect caused that specific failure. Evidence locators are requests `1901:test:iid:1` and `1901:test:iid:13` in the execution-control raw results. [P2]

## 5.6 Implementation boundary and next validation

The current feature builder appends source score, state score, their product, and two squared terms. As a result, source and state occupy the fifth-last and fourth-last columns. Several routing functions instead read the sixth-last and fifth-last columns. They therefore do not consistently compare the intended source and state scores. Outcome prediction still receives the true state feature, so the defect should not be described as removal of all state information. [P2]

The original study measured the policy that used adjacent columns. A separate December experiment routed every simulated request through the affected branch and compared the historical indices with the two named scores. It held the request, action outcomes and thresholds fixed within each pair. This design identifies the effect of changing feature access in that branch. The original controller also contains qualification, compilation and fallback logic. [P2, P19]

Table 5.2. Named source and state scores compared with historical indices in the isolated simulation branch.

| Endpoint | Named minus historical | Interpretation |
| --- | --- | --- |
| Decisions assigned differently | 9,164 of 28,000 | 32.73% of paired requests |
| Harm | −0.439 percentage points | Lower harm |
| Safe completion | +0.468 percentage points | Higher completion |
| Mean action cost | −0.087 simulator units | Lower cost |

Each of seven paired seeds supplied 4,000 requests. Calculations on Windows and Linux agreed on every per-seed metric to ten decimal places. A full-controller test must remeasure reference fallback, mean and worst-seed redirection, calibrated harm and completion. The new differences cannot be added to the earlier controller gains. [P19]

External application further requires real source verification, state-version checks, explicit execution preconditions and postconditions, and a semantics-aware acceptance procedure. The current simulator and the separate live-model pilot address different parts of this path. Useful resistance in an operating tool-using system has not yet been established.



# 6 Prognostics and maintenance decision calibration

## 6.1 From prediction error to maintenance outcomes

The prognostics work connects remaining useful life prediction to maintenance decisions under communication interruption and execution delay. A useful predictor must support an alarm early enough for maintenance to finish before failure. An alarm issued too early consumes usable lifetime, while an alarm delivered too late can violate the maintenance requirement. Average prediction error does not resolve this tradeoff because the consequences depend on the direction, timing, and concentration of errors along each engine trajectory.

The project contains two related but distinct implementations. The first is an exploratory neural implementation inspired by Physical Health Timestep, abbreviated PHT. The second, which supplies the later maintenance decision results, uses a histogram gradient boosting predictor followed by state-dependent alarm correction and statistical risk checks. The maintenance results therefore cannot all be attributed to an LSTM or to an exact reproduction of the original PHT method. [P5, P6]

The engineering objective is to reduce normalized early-maintenance loss while retaining an explicit limit on late-maintenance risk. The evaluation distinguishes a promising correction, a correction that passes its absolute risk check, and the policy ultimately selected after all acceptance conditions. This distinction matters: the strongest synthetic loss reduction belonged to a candidate that the final selection rule rejected.

## 6.2 Data and causal feature construction

The synthetic fleet assigns each engine a lifetime between 58 and 88 time steps. Its channels include a noisy health signal related to remaining life, a nonlinear auxiliary signal, an operating-condition value, and an observable noise-mode indicator. A random engine-level bias adds variation that is not directly observed. The generation mechanism provides known failure labels for training and evaluation. It is a controlled degradation model, not an empirical fleet distribution.

The maintenance feature map uses the current observation, its cumulative mean, its difference from the observation five steps earlier, and elapsed time divided by 100. Thus, four synthetic channels produce 13 features. The public-data implementation uses 24 operating and sensor channels and produces 73 features. These features use only current and preceding observations. Failure time is used to define labels, deadlines, and calibration scores, rather than being supplied as an online feature. [P5]

Table 6.1. Stored C-MAPSS training data and maintenance evaluation sizes in the earlier seven-repeat design.

| Dataset | Stored engines | Time-step rows | Calibration engines per repeat | Test engines per repeat |
|---|---:|---:|---:|---:|
| FD001 | 100 | 20,631 | 20 | 15 |
| FD002 | 260 | 53,759 | 50 | 25 |
| FD003 | 100 | 24,720 | 20 | 15 |
| FD004 | 249 | 61,249 | 50 | 25 |

C-MAPSS is simulated turbofan degradation data. The experiments here divide complete training trajectories by engine. They do not evaluate the official truncated test trajectories, and they do not represent deployment on operating aircraft. Seven random partitions reuse the same finite engine collections. Consequently, 105 or 175 test evaluations across repeats are not equivalent to that many distinct, independent engines. [R7, P5]

The earlier public split implementation has two material limitations. For FD002 and FD004, the configured roles reserve more engines than the allocation arithmetic anticipates, leaving 25 test engines rather than the nominal 40. In addition, the later utility evaluation aliases the candidate-selection evaluation group, containing 25 engines in the larger subsets and five in the smaller subsets. That utility assessment must not be described as an additional independent cohort.

FD004 also has a provenance discrepancy to resolve. The consumed file and the original PHT paper report 249 training engines, whereas NASA's web description lists 248 training and 249 test engines. The report retains the consumed-file count and records comparison against the official archive as an outstanding source check; it does not infer corruption or silently substitute the web count. [R1, R7]

## 6.3 Original PHT and the exploratory neural implementation

PHT is a relative temporal representation intended to align observations with physical degradation state. In the original method, a reference subset of long-lived training units provides a relationship between sensor measurements, known training RUL, and recorded lifetime. The first network estimates PHT for training units. The method estimates the last PHT and preserves observed time intervals when constructing the remaining temporal coordinates. A second network learns PHT from sensors, and a third predicts RUL from sensors and estimated PHT. Test RUL is not an input to the deployed prediction stages. [R1]

The project implements three analogous learning roles but changes the coordinate construction. If the largest lifetime among model-training engines is $L_{\max}$ and the training target at time $t$ is $r_t$, the first-stage coordinate is

$$
p_t=\frac{L_{\max}-r_t}{L_{\max}}.
$$

There is no separate selection of the original method's longest-lived reference subset. The first network learns this normalized coordinate from a sensor window and a normalized training-RUL channel. The second predicts the first network's output from sensors alone. The third predicts RUL from the sensor window and the second network's estimated coordinate. During inference, only the second and third networks are required. This is a method-inspired variant with a different target and trajectory representation. [P6]

Table 6.2. Neural implementation and comparison conditions.

| Item | Recorded implementation |
|---|---|
| Data | Complete FD002 training trajectories |
| Engine roles | 140 model training, 30 correction fitting, 50 risk calibration, 40 test |
| Input window | 48 cycles, with initial-observation padding for short histories |
| Training windows | Stride 12, with the final observation included |
| Network | One LSTM layer with 35 hidden units; dense 50, ReLU, dropout 0.5, scalar output |
| Optimization | Adam, learning rate 0.005, batch 64, eight epochs, gradient clipping 5 |
| RUL training target | Capped at 120 cycles and divided by 120 |
| Inference output | Rescaled to cycles and clipped to the interval from 0 to 160 |
| Baseline | Direct LSTM with the same hidden and dense-layer configuration |
| Repeats | Five seeds |

Feature normalization uses extrema from the model-training engines. The comparison uses the same engine partition within each repeat, but the three-stage approach trains more networks than the direct baseline. It therefore does not establish superiority at equal total training cost.

Two implementation details limit reproducibility and interpretation. First, the model constructor runs before the training function sets the random seed, so the initial network weights are not fully controlled by that function's declared seed. Second, trajectory RMSE uses uncapped true RUL, although the training target is capped. Errors at early, long-remaining-life observations therefore contribute to a different target range from the one used in training. The original MATLAB/Simulink implementation, checkpoints, and complete historical neural environment are not reproduced by this pilot. [P6]

![Figure 6.1. Original Physical Health Timestep method and the current three-stage variant. The original method learns observed time from long-life reference units and reconstructs trajectories while preserving time intervals. The variant uses a normalized RUL-derived target and window-based coordinates. Activation functions and evaluation cohorts also differ. Test RUL is not an inference input. [R1, P6]](assets/figure_03_pht_architecture.png)

## 6.4 Alarm correction and the maintenance objective

Let $\widehat r_{it}$ be the predicted RUL of engine $i$ at time $t$, $g_{it}$ a fitted correction, and $s$ a fixed calibration shift. The alarm input is

$$
q_{it}=\max(0,\widehat r_{it}-g_{it}-s).
$$

An alarm is generated when $q_{it}\le h$. The experiments set maintenance delay to five time steps, blackout length to four, and alarm threshold $h$ to nine for synthetic engines or 20 for public engines.

For each possible blackout start $b$, let $\tau_i(b)$ be the first delivered alarm and $T_i$ the failure time. The engine-level failure indicator is

$$
H_i=\mathbf{1}\{\exists b:\tau_i(b)>T_i-5\}.
$$

This is a worst-placement requirement over the specified blackout windows. The early-maintenance loss averages across those windows:

$$
W_i=\frac{1}{|\mathcal B_i|}
\sum_{b\in\mathcal B_i}
\frac{\max(0,T_i-\tau_i(b)-5)}{T_i}.
$$

The fleet risk and loss are the means of $H_i$ and $W_i$ over engines. A separate mean blackout-failure statistic averages failure across blackout positions. That statistic is not interchangeable with the engine-level worst-placement risk. The loss is dimensionless usable lifetime forgone, not a measured financial cost.

The exact trajectory evaluator considers every valid blackout start without constructing the original exhaustive evaluation matrix. Its implementation has an $O(T\log T)$ bound and is checked against exhaustive outcomes. This is an implementation result for the declared alarm model; it does not establish an optimal real-world maintenance policy. [P5]

The later predictor is a histogram gradient boosting regressor with 70 iterations, at most 15 leaves, learning rate 0.08, and regularization 1. Training uses every third time point. The reference correction is a fixed margin derived from a separate margin-fitting group. A centered residual model produces a state-dependent correction, with amplitudes selected from 0, 0.10, 0.20, 0.25, 0.35, 0.50, 0.75, and 1. A secondary candidate estimates the 90th percentile of prediction residuals using 90 boosting iterations, learning rate 0.055, and regularization 3; its centered output is bounded before being added to the margin. Its role is a candidate alarm shape, rather than an automatically valid RUL confidence bound.

Selection first compares candidates using temporary shifts and paired risk outcomes. The reference and selected challenger then receive separately calculated calibration shifts. Final acceptance requires both absolute risk checks, an upper paired-risk difference no greater than 0.003, an observed new-unsafe proportion no greater than 0.01, a negative upper loss-difference bound, and a relative loss improvement of at least 7% for synthetic data or 5% for public data. The new-unsafe proportion counts engines safe under the reference and unsafe under the candidate over all utility-evaluation engines. [P5]

## 6.5 Statistical calibration and sample feasibility

The synthetic evaluation uses a binomial order-statistic rule for its declared independent synthetic population and a 5% risk limit. The public evaluation uses a finite random-split rule at a 10% risk limit. Its scope is the remaining finite set of engines, not an unrestricted future population.

For $n$ calibration engines and $m$ test engines, define $L=\lfloor\epsilon m\rfloor$ and $N=n+m$. The implementation searches for the largest rank $k$ satisfying

$$
\Pr\{\operatorname{Hypergeom}(N,k+L,n)\le k-1\}\le\delta.
$$

It then uses the corresponding calibration-score order statistic with a floating-point upward guard. Candidate construction and the random allocation assumptions are part of the scope of this calculation. A successful rank calculation alone does not demonstrate model improvement.

If the reference and challenger differ, the final error-probability budget is divided into two checks, giving $\delta=0.01$ each. If only the reference remains, it receives $\delta=0.02$. The most conservative available rank has tail

$$
p_1=\frac{\binom{m}{L+1}}{\binom{n+m}{L+1}}.
$$

Table 6.3. Code-derived feasibility of the public calibration rule.

| Calibration and test engines | Allowed test failures | Minimum tail | Consequence |
|---|---:|---:|---|
| 20 and 15 | 1 | 0.17647059 | Exceeds both applicable error budgets |
| 50 and 25 | 2 | 0.03406146 | Exceeds both applicable error budgets |
| 50 and nominal 40 | 4 | 0.01497199 | Still exceeds the two-candidate budget of 0.01 |

The first two rows describe the actual public splits. They explain why every public risk check fails before inspecting the magnitude of its selected score. Stored records identify insufficient sample count and return a calibration shift of zero. These failures cannot be interpreted as direct evidence that every model has excessive observed risk. Conversely, observing no test failures does not repair the unsupported statistical claim.

The third row is a calculation for a proposed split correction, not an experiment. It shows why restoring 40 test engines alone would not make the two-candidate procedure feasible. Additional engines or a prospectively redesigned allocation is required. This is a limitation of the implemented order-statistic family and error budget, not an impossibility theorem for all maintenance calibration methods. [P5]

The December experiment used a different allocation. A donor subset supplied fitting and alarm selection. The target supplied 70 calibration engines, 20 test engines, and the remaining engines for utility assessment. The smallest attainable rank tail was 0.0097037794, below the 0.01 per-policy error allowance. The bound covers the finite random split under its assumptions. The test still reports observed engine-level risk and loss separately. [P17]

## 6.6 Synthetic maintenance results

The later synthetic experiment uses seven confirmation seeds. Each repeat contains 600 base-training engines, 300 margin-fitting engines, 200 residual-basis engines, 200 correction-fitting engines, 4,000 development engines, 2,000 preliminary shift engines, 4,000 candidate-evaluation engines, 10,000 calibration engines, 10,000 utility-evaluation engines, and 30,000 final test engines.

Table 6.4. Synthetic maintenance outcomes averaged across seven repeats.

| Metric | Constant reference | Selected challenger | Final selected policy |
|---|---:|---:|---:|
| Engine risk | 4.54429% | 4.61429% | 4.54429% |
| Normalized early-maintenance loss | 0.08109076 | 0.07028925 | 0.08109076 |
| Absolute risk checks passed | 7 of 7 | 7 of 7 | 7 of 7 |
| Final challenger acceptances | Not applicable | 0 of 7 | Reference retained |

The challenger reduces mean loss by 13.3203%. Its mean paired loss difference is -0.01080151, with a seven-repeat 95% interval of [-0.01228717, -0.00931585]. The mean risk difference is +0.0700 percentage point, with interval [-0.1983, +0.3383] percentage point.

The absolute risk checks do not establish the stronger paired requirements. On the separate 10,000-engine utility cohorts, the observed new-unsafe proportions range from 1.20% to 3.08%, exceeding the 1% limit. These values are observed proportions, not upper confidence bounds. The paired-risk upper bound is a separate quantity used by the selection rule.

The selected amplitudes are 0.50 in one repeat, 0.75 in one, and 1.0 in five. The final amplitude is zero in all seven. The supported conclusion is that a state-dependent correction can reduce early-maintenance loss in this simulator, but the demonstrated challenger does not satisfy all declared requirements. The final policy has no measured loss improvement over the reference. [P5]

![Figure 6.2. Synthetic maintenance tradeoff. The candidate lowers normalized early-maintenance loss by 13.32% while slightly increasing mean engine risk. The dashed line is the 5% absolute-risk requirement. New-unsafe and paired-risk requirements prevent final adoption, so the final selected policy retains reference outcomes. No confidence intervals are implied by the bar heights. [P5]](assets/figure_04_maintenance_tradeoff.png)

## 6.7 Public maintenance and neural prediction results

Table 6.5. Earlier public maintenance outcomes averaged across seven repeats.

| Dataset | Reference risk | Challenger risk | Reference loss | Challenger loss |
|---|---:|---:|---:|---:|
| FD001 | 7.61905% | 4.76190% | 0.100651 | 0.109172 |
| FD002 | 1.71429% | 1.71429% | 0.242911 | 0.237002 |
| FD003 | 0.00000% | 1.90476% | 0.128727 | 0.138686 |
| FD004 | 4.00000% | 6.28571% | 0.205150 | 0.193916 |

Candidate loss rises by 8.466% in FD001 and 7.737% in FD003, and falls by 2.433% in FD002 and 5.476% in FD004. Every paired loss interval includes zero. FD001 trades lower observed risk for higher loss; FD004 trades lower loss for higher observed risk; FD003 worsens on both mean measures. All final policies in these seven-repeat experiments retain the reference. Every public risk-check count is zero of seven for the sample-feasibility reason above. [P5]

Table 6.6. Exploratory FD002 neural prediction results across five repeats.

| Metric | Direct LSTM | PHT variant | Mean difference |
|---|---:|---:|---:|
| Endpoint RMSE in cycles | 26.4193 | 21.4983 | -4.9210 |
| Trajectory RMSE in cycles | 66.7727 | 64.0368 | -2.7359 |

Endpoint RMSE falls by 18.626% in the ratio of means, but its recorded paired 95% interval is [-31.2653, +21.4234] cycles. Three repeats improve and two worsen. Because the evaluated trajectories run to failure, the true RUL at every endpoint is zero. This metric must not be equated with performance at the last observation of an officially truncated test engine.

Trajectory RMSE falls by 4.097%. A descriptive interval calculated for this report from the five stored paired differences is [-5.37465, -0.09714] cycles. It was not an additional model run or an interval stored in the original aggregate. It retains the small-sample, repeated-engine, and initialization limitations of the pilot. [P6]

The original PHT paper reports FD002 RMSE of 12.90 cycles against 17.08 for a published double-attention comparator, a 24.473% reduction calculated from that table. Those are literature results under different data and evaluation conditions. They are not reproduced performance of the present variant. A previously referenced 46% improvement lacks a sufficiently resolved denominator in the reviewed evidence and is excluded from the project's quantitative claims. [R1]

Table 6.7. Donor-trained maintenance alarms on four C-MAPSS targets. Utility compares the selected candidate with its target reference. Test loss compares the reference with the policy retained for that target.

| Target / donor | Selected alarm | Utility engines / loss change | Retained alarm | Test loss, reference / retained |
| --- | --- | --- | --- | --- |
| FD001 / FD003 | α = 0.25 | 10 / 27.95% lower | α = 0.25 | 0.12549 / 0.08742 |
| FD003 / FD001 | α = 0.20 | 10 / 6.80% higher | Reference | 0.17290 / 0.17290 |
| FD002 / FD004 | Reference | 170 / 0% | Reference | 0.28255 / 0.28255 |
| FD004 / FD002 | Lower bound | 159 / 4.47% higher | Reference | 0.19921 / 0.19921 |

The donor pairs share operating-condition regimes. Candidate fitting and selection used donor engines. Target calibration, utility and testing used distinct engine IDs. Under the registered rule, FD001 accepted the alarm with α = 0.25. On its 10 utility engines, normalized loss fell by 27.95%. On its separate 20 test engines, mean loss fell from 0.125488 to 0.087418, a 30.34% relative reduction. The same engine was unsafe under both policies (1/20 each), so the alarm introduced zero newly unsafe engines on this test split. The other three targets retained the reference. Each target used one retrospective partition of complete training trajectories. These outcomes do not estimate prospective fleet safety or official truncated-test RUL accuracy. [P17]

## 6.8 Evidence boundaries and next development requirements

The recovered maintenance summary is directly inspectable, and its recorded entrypoint SHA-256 matches the corresponding source in the pinned repository. This links the stated method to the structured historical results. Reaggregation of the separately retained historical raw archive, complete transitive dependency matching, and a new full experiment have not been completed as part of this report. The neural results likewise remain a documented exploratory study rather than an independently reproduced benchmark.

The December split resolved the finite-sample feasibility and role-overlap problems for these four retrospective evaluations. Further maintenance work should freeze the FD001 alarm and selection rule and test them on independent engines or prospective maintenance outcomes. A controlled PHT comparison still requires the original reference selection, temporal coordinates, matched initialization and training costs, and the appropriate prediction endpoint. Observed outages, repair delays and censoring would help connect normalized early-maintenance loss to operational costs. [P5, P6, P17]


# 7 Risk constrained object localization refinement

## 7.1 Problem and contribution

Object localization must balance incomplete coverage against unnecessary background inclusion. A small bounding box can achieve high spatial precision while excluding part of an object. Expanding the box improves coverage but can reduce overlap quality by adding background. In an image containing several objects, an additional concern arises: improving average box quality can introduce a new coverage failure in an object that the reference method already handled adequately.

This research develops a decision layer for choosing how strongly to refine each object under a shared image-level budget. It connects the earlier Asymmetrically Bias-Corrected Bounding Box, abbreviated ABC Bbox, to an explicit comparison of quality improvement, new failures, and rescued failures. The current implementation evaluates this decision problem in a synthetic environment with four known objects per image. Its contribution is the implemented allocation and evaluation procedure under that controlled geometry. It does not establish an improvement in an end-to-end detector's average precision. [P3, P7]

## 7.2 Method lineage and original image study

The earlier Probability-Based Bounding Box method uses candidate-box positions and detection confidence to expand a baseline region asymmetrically. ABC Bbox adds a learned correction that reduces unnecessary expansion separately for each side. The original ABC manuscript combines a COCO-pretrained YOLOv4 detector with a feedforward correction model containing fully connected layers of 64, 32, and 1 units. Its features describe confidence, size, image position, and directional expansion. [R2, P7]

The manuscript describes 110 object instances from 110 different BDD100K images, selected to represent incomplete object coverage. A 70/30 split corresponds nominally to 77 training and 33 testing instances. The reported result table should retain that study description, while its exact evaluated instance list and denominator remain to be reconciled with the original prediction records. Selection from problematic detections limits generalization to the full image distribution. These results also use a different detector, model, and evaluation population from the current synthetic allocation study.

Table 7.1 Original ABC manuscript results

| Configuration | IoU | Area recall | Area precision | Area F1 |
|---|---:|---:|---:|---:|
| Conventional box | 0.8078 | 0.8269 | 0.9748 | 0.8948 |
| Inflation only | 0.7401 | 0.9724 | 0.7590 | 0.8525 |
| Bias correction only | 0.8079 | 0.8269 | 0.9750 | 0.8949 |
| ABC Bbox | 0.8601 | 0.9276 | 0.9338 | 0.9257 |

Calculated from these displayed values, ABC Bbox changes IoU by +0.0523, or +6.474% relative; recall by +0.1007, or +12.178%; precision by -0.0410, or -4.206%; and F1 by +0.0309, or +3.453%. These are arithmetic changes from the manuscript table, not new experiments. The comparison supports the practical role of combining expansion with correction in the selected cases. It does not establish the same effect over all BDD100K images. [P7]

## 7.3 Geometry and evaluation quantities

Let $G$ be a ground-truth box, $B$ a predicted box, and $I=|B\cap G|$ their intersection area. The evaluation measures are

$$
R_A=\frac{I}{|G|},\qquad P_A=\frac{I}{|B|},\qquad F_A=\frac{2I}{|B|+|G|},\qquad E_A=\frac{|B|-I}{|G|}.
$$

Higher area recall, precision, and F1 are favorable; lower excess area is favorable. Excess area is normalized by ground-truth area and can exceed one. These quantities describe an already matched object's geometry. They are not object-count precision, recall, or F1.

For one pair of boxes, $F_A=2\mathrm{IoU}/(1+\mathrm{IoU})$. Thus area F1 is a monotone transformation of IoU at the individual-box level. Separating recall and precision remains useful because it distinguishes incomplete coverage from background inclusion. A transformation of mean IoU does not generally equal mean F1, so means must be computed from the individual observations.

An image fails when any of its four objects has $R_A<0.90$. For reference failure $F_0$ and candidate failure $F_1$, new failure is $(F_0=0,F_1=1)$ and rescue is $(F_0=1,F_1=0)$. Both reported rates use all evaluated images as their denominator. Their difference equals the candidate-minus-reference failure rate. They differ from a new-failure rate conditional on reference success. [P3]

## 7.4 Synthetic data and correction models

The generator constructs four object regions around fixed nominal image positions, with randomized scale, aspect ratio, uncertainty, confidence, and coordinate perturbations. A randomly selected dominant side produces directional localization error. Outer candidate boxes are constructed using ground-truth geometry and randomized margins. A small additional mechanism expands the ground truth after proposal construction for 0.4% of objects, creating deliberately infeasible cases. These choices make the geometry reproducible, but they provide much more controlled candidate coverage than a real detector typically supplies. [P3]

The correction models consume 15 input features: confidence, uncertainty, scale, aspect ratio, two position coordinates, four directional extents, their squares, and extent asymmetry. A standardized Ridge model with regularization parameter 8 predicts either one common correction coefficient or four directional coefficients. The training target is the clipped fraction of the distance from the outer to the inner box required to reach each ground-truth edge. Ground truth is appropriate for constructing training targets; its use to generate the synthetic proposals is a separate limitation on transfer to detector outputs.

Both model types are selected against a 5% development image-failure target, using 23 strengths from 0.35 to 0.90. The selected scalar strength is 0.45 and the directional strength is 0.525 in all seven confirmation runs. The actual development failure rates differ, approximately 4.22-4.58% and 3.62-4.12%, respectively. The comparison therefore uses a common target risk, not exactly equal observed risk. [P3]

For action $a\in\{0,0.25,0.50,0.75,1\}$, the implementation interpolates both the correction coefficients and the global strength:

$$
u(a)=\operatorname{clip}(u_s+a(u_e-u_s),0,1),\qquad
\lambda(a)=\lambda_s+a(\lambda_e-\lambda_s).
$$

The box is generated using $\lambda(a)u(a)$. This is not generally linear interpolation between the two final boxes. Action zero reproduces the scalar reference, and action one applies the full directional correction.

## 7.5 Risk prediction and image-level allocation

The allocator learns two action-dependent quantities: the probability of the joint event that an object is safe under the reference and fails under the proposed action, and the reduction in excess area relative to the scalar reference. The 32-feature object representation combines original features, correction outputs, coefficient differences, and box-area summaries. Adding action features and image-level means, maxima, and standard deviations produces 133 features for each object-action pair. [P3]

A histogram gradient boosting classifier predicts incremental failure, using 190 iterations, 23 maximum leaves, learning rate 0.04, L2 regularization 4, balanced class weights, and 127 bins. A corresponding regressor predicts geometric gain with 170 iterations. Risk scores are calibrated separately for each nonzero action using isotonic regression or sigmoid calibration, selected by Brier score on the same calibration cohort. That score is a fitting diagnostic rather than an independent measure of calibration quality.

The predicted gain is reduced by the 60th percentile of absolute gain residuals and clipped at zero. Risk and gain arrays then receive cumulative maximum envelopes across action strength. These are decision heuristics. The residual buffer is not a proven population lower confidence bound, and the monotone envelopes do not establish calibration of the final image policy.

The allocation objective is

$$
\max_{a_1,\ldots,a_m}\sum_{j=1}^{m}\widehat g_j(a_j)
\quad\text{subject to}\quad
\sum_{j=1}^{m}\widehat r_j(a_j)\le B_r.
$$

For four objects, the implementation enumerates all $5^4=625$ action combinations. Small secondary terms prefer lower estimated risk and break remaining ties. Development considers budgets 0.0025, 0.0030, 0.0035, and 0.0040; all confirmation runs select 0.0040. The budget applies to estimated incremental object risks. It is not a measured bound of 0.4% on total image failure, which also includes failures already present in the reference.

## 7.6 Experimental design and acceptance rules

Each seed uses independent generator streams for correction training, strength development, risk learning, probability calibration, budget selection, policy calibration, utility evaluation, and final testing. Their respective image counts are 8,000; 9,000; 50,000; 12,000; 18,000; 30,000; 18,000; and 35,000. Risk training expands 50,000 images into 800,000 nonzero-action object rows. The final comparison covers seven seeds, 245,000 images, and 980,000 objects. Five evaluated policy variants produce 1,225,000 method-result rows, not that many independent images. [P3]

Budget selection screens aggregate and five-chunk new-failure behavior before policy calibration. The implemented policy checks require an upper bound on new image failures of at most 0.5%, an upper bound on risk difference of at most +0.2 percentage point, a selected-image new-failure upper bound of at most 1%, and action-conditional object upper bounds of at most 1.25%. Each used action requires at least 200 object observations.

Two final selection rules are recorded. The first permits the allocator when the risk checks pass and the utility cohort shows positive excess-area and F1 improvement. The stricter rule additionally requires at least 7% relative excess-area reduction and 1.5% relative F1 improvement. These within-run decisions use utility-cohort results. Separately, study-level acceptance requires at least six of seven final test comparisons to meet the 7% excess-area and 1.5% F1 thresholds and to rescue more failures than they introduce, with all seven calibration and final risk checks passing. This distinction allows a statistically accepted but practically modest candidate to be reported without attributing its gains to a policy that remains at the reference under the stricter rule.

The implementation allocates $0.02/6$ to individual probability bounds, while the check can contain seven primitive bounds: new-failure upper, rescue lower, selected-image upper, and four action-specific upper bounds. Object observations also share images and a joint allocation decision. Consequently, the code alone does not establish an unconditional simultaneous 98% guarantee. The reported status is passage of the implemented checks in the specified experiment. A formal simultaneous guarantee requires a separate treatment of multiplicity and clustering. [P3]

## 7.7 Quantitative results and tradeoffs

Table 7.2 Final synthetic comparison

| Metric | Scalar reference | Full directional correction | Risk budget allocation |
|---|---:|---:|---:|
| Image failure | 4.58245% | 3.90490% | 3.87388% |
| New image failure | 0 | 0.98816% | 0.23469% |
| Rescue | 0 | 1.66571% | 0.94327% |
| Area F1 | 0.726957 | 0.741012 | 0.739601 |
| Excess area | 0.778644 | 0.721982 | 0.727465 |
| Area recall | 0.993298 | 0.992227 | 0.992656 |
| Area precision | 0.581121 | 0.599446 | 0.597267 |

Relative to the scalar reference, allocation reduces failure by 0.70857 percentage point, with a seed-paired 95% interval of [-0.87468, -0.54246]. F1 increases by 0.012644, with interval [0.012455, 0.012834], equivalent to a 1.739% relative increase from the mean values. Excess area decreases by 0.051179, with interval [-0.052020, -0.050339], equivalent to a 6.573% relative decrease. These intervals summarize seven paired seed differences. They do not treat every object as an independent replicate. [P3]

Full directional correction creates 2,421 new image failures and rescues 4,081 failures. Allocation creates 575 new failures and rescues 2,311. Thus allocation sacrifices some rescue and quality improvement while reducing new failures by 76.25%. It retains approximately 90.32% of the excess-area improvement achieved by full directional correction. Its total image failure count is 9,491, compared with 11,227 for the reference and 9,567 for full directional correction. This decomposition is more informative than a single average quality score.

All seven runs pass the implemented policy calibration and final checks. All seven select allocation under the positive-utility rule. None meets the stricter practical improvement criterion; the mean excess-area reduction remains below 7%, although mean relative F1 improvement exceeds 1.5%. The stricter final policy therefore retains the scalar reference in every run. The correct conclusion is a measured improvement with incomplete practical-goal attainment.

Selection is widespread rather than rare. At least one object changes in 244,999 of 245,000 images; about 95.22% of objects receive nonzero refinement. Mean action strength is 0.88368. The method allocates refinement intensity within images, not simply intervention to a small exceptional subset.

![Figure 7.1. Localization quality and failure tradeoffs. The allocator retains most directional-correction quality improvement while reducing new failures. Failure panels use zero-based percentage axes; quality panels use explicitly labeled score or normalized-area scales. The final stricter practical-selection policy remains at the scalar reference because the 7% excess-area improvement criterion is not met. [P3]](assets/figure_05_localization_tradeoff.png)

## 7.8 Representative outcomes

Two stored cases illustrate why coverage and average quality must be reported together. In the first, the scalar reference succeeds, full directional correction introduces a failure, and allocation preserves success while retaining much of the quality gain. In the second, both modified policies fail despite higher F1. [P3]

Table 7.3 Selected raw cases from confirmation seed 1901

| Case and method | Image failure | Area F1 | Excess area | Mean strength |
|---|---:|---:|---:|---:|
| Case 250 scalar | 0 | 0.700320 | 0.841808 | 0 |
| Case 250 full directional | 1 | 0.714300 | 0.757840 | 1 |
| Case 250 allocation | 0 | 0.713682 | 0.784568 | 0.625 |
| Case 383 scalar | 0 | 0.643102 | 1.090312 | 0 |
| Case 383 full directional | 1 | 0.657953 | 0.999949 | 1 |
| Case 383 allocation | 1 | 0.654749 | 1.024730 | 0.75 |

The exact identifiers are `v13:test:1901:250` and `v13:test:1901:383` in the preserved raw image-result file. These cases were selected for their outcome patterns, not randomly sampled to estimate prevalence. The stored rows do not include all ground-truth, initial, and final coordinates, object-level actions, or predicted risks. A complete geometric reconstruction requires recovered inputs or an explicitly identified diagnostic replay; the table does not justify drawing invented boxes.

## 7.9 External proposal coverage and inference readiness

The separate KITTI audit examines 299 images, 14 groups, and 1,239 ground-truth objects using retained detector proposals. A same-class proposal with IoU at least 0.1 exists for 1,144 objects, or 92.33%. Yet only 364 objects, or 29.38%, have a candidate feasible at area recall 0.90. Mean best IoU is approximately 0.65624 and mean recall 0.74886. Proposal availability and adequate object coverage are therefore different requirements. [P9]

Feasible counts are 175 of 437 Car objects, 189 of 670 Pedestrian objects, and zero of 132 Cyclist objects. Cyclist performance is confounded by the fact that a COCO bicycle box is not automatically equivalent to a KITTI Cyclist annotation. The audit does not run the trained correction and allocation pipeline, and its statistics cannot be reported as official detector AP. KITTI's detection evaluation uses its own matching and benchmark conventions. [P9, R8]

The earlier synthetic inference path also requires engineering separation. The scoring function invokes a builder that computes ground-truth-dependent training labels, then discards those labels and predicts from its observable feature array. This establishes an API dependency on ground truth, including array shape; it does not by itself prove that ground-truth coordinates enter the learned predictions. The feature builder, target builder, and object-count interface must be separated to support unlabeled input through that original API. Mapping synthetic confidence, uncertainty, and geometry features to real detector measurements also requires validation. [P3]

The December experiment used a frozen three-class vision transformer trained on KITTI. At 640 × 192 pixels it emitted 1,920 proposals per image. Box heads were fitted on 303 images from 12 drives. A separate 464 images from eight drives supplied risk and gain fitting. Evaluation used 918 images from 20 further drives, disjoint from detector fitting and tuning and both head-fitting groups. These 20 drives had been used as development data in earlier research. The score floor was 0.05, the shortlist cap was 32 per class, and class-aware non-maximum suppression (NMS) used IoU 0.5 with a limit of 30 final detections per image. [P15]

A ridge head (penalty 8) used class scores, class identity, box width, height, center, area and squared confidence to predict scalar or four-edge residuals. Training matches required same-class IoU of at least 0.30. Normalized edge changes were clipped to 0.25 of box size. On the independent risk-fitting drives, 12 class-by-confidence groups estimated the probability that a scalar match would fall below IoU 0.50 and the mean change in best IoU. A dynamic program chose scalar, halfway or full per-edge correction under an estimated image risk budget of 0.05 in 50 bins. The fixed-survivor comparison reused the uncorrected detector’s suppression indices (see the five comparison arms below). [P15]

The top-class decoder had 2,854 car, 399 pedestrian and zero cyclist training pairs. Its cyclist correction therefore retained the original boxes. A change registered before evaluation added per-class sigmoid decoding and retained the original decoder. The per-class decoder yielded 2,852 car, 439 pedestrian and 36 cyclist training pairs. Both decoders were evaluated with all five policies on 4,280 cars, 431 pedestrians and 209 cyclists. [P15]

Table 7.4. One-to-one same-class matches at IoU ≥ 0.50. The per-class decoder was scored against all 4,920 targets, including misses.

| Policy | Car | Pedestrian | Cyclist | Total |
| --- | --- | --- | --- | --- |
| Detector | 1,719 | 74 | 3 | 1,796 |
| Scalar correction | 1,731 | 73 | 2 | 1,806 |
| Per-edge correction | 1,752 | 98 | 4 | 1,854 |
| Allocator, original survivors | 1,742 | 78 | 4 | 1,824 |
| Allocator, recomputed NMS | 1,735 | 75 | 2 | 1,812 |

With the top-class decoder, total matches were 1,794 for the detector, 1,809 for scalar correction, 1,835 for per-edge correction, 1,822 with original allocator survivors and 1,816 after recomputing NMS. With per-class decoding, per-edge correction added 33 car, 24 pedestrian and one cyclist match over the per-class detector. The overall matched fraction rose from 36.50% to 37.68%, an increase of 1.18 percentage points. Eight drives improved, twelve tied, and the largest contributed 32 of the 58 additional matches. Per-class proposal coverage at IoU 0.50 before shortlisting was 3,831 cars, 118 pedestrians and 99 cyclists. After shortlisting it was 2,054, 82 and 11, respectively. Oracle proposal coverage counts targets with a qualifying candidate before final assignment. [P15]

Table 7.5. Native KITTI 2D average precision at 40 recall positions (AP_R40), Moderate difficulty, per-class decoder. Values use the development kit’s 0 to 100 scale.

| Policy | Car | Pedestrian | Cyclist |
| --- | --- | --- | --- |
| Detector | 0.592 | 11.406 | 0.0021 |
| Scalar correction | 0.546 | 11.781 | 0.0000 |
| Per-edge correction | 0.681 | 12.166 | 0.0025 |
| Allocator, original survivors | 0.557 | 11.822 | 0.0020 |
| Allocator, recomputed NMS | 0.539 | 11.774 | 0.0000 |

Native AP applies the benchmark’s class-specific overlap, difficulty and ignore rules. The 58 extra matches come from the separate IoU 0.50 endpoint. Recomputing suppression changed which boxes survived in 630/918 images with per-class decoding and 497/918 with top-class decoding. Both allocator variants matched fewer targets than per-edge correction. Native results for every class and difficulty under both decoders are available in the two fixed result files. [P15]

## 7.10 Scaling and next validation stage

The variable-object allocator uses multiple-choice dynamic programming with a default budget capacity of 4,000 bins. Estimated action risks are rounded upward into budget units. The dynamic program maximizes the implemented score within this quantized problem, with a small risk tie-breaking term. For $m$ objects, $k$ actions, and $K$ bins, its worst-case time dependence is $O(mkK)$ per image. Quantization can exclude combinations feasible under the original continuous estimated budget; this is separate from uncertainty about true risk. [P9]

Table 7.6. Stored engineering timing benchmark

| Objects per image | Images | Total seconds | Mean milliseconds per image |
|---:|---:|---:|---:|
| 4 | 20 | 0.011331 | 0.567 |
| 10 | 20 | 0.320192 | 16.010 |
| 20 | 20 | 0.930170 | 46.508 |
| 40 | 20 | 2.280960 | 114.048 |

The timing excludes detector inference. Hardware, replication counts, latency variability and exact bin settings were not recorded. [P9]

Confirm the frozen detector and correction on unused KITTI drives with per-drive matches and native AP. Test transfer on an independent target domain. Further extensions include variable object counts, budget resolution, temporal consistency and three-dimensional boxes. [P9, P15, P16]


# 8 Recovery adaptation under distribution shift

## 8.1 Recovery problem and generated observations

Recovery policies choose among actions whose effectiveness depends on the underlying failure and the operating context. The project studies whether observable diagnostic information can justify a policy change when the composition of failures changes. Its three automatic actions are retry, trusted reread, and checkpoint restoration, with normalized costs 0.04, 0.10, and 0.16. Stopping has zero utility in the decision model. Safe completion and harm are recorded separately. [P4]

The simulator contains three hidden causes and eight observable context bins. The target mixture changes cause proportions from $(0.50,0.30,0.20)$ to $(0.15,0.30,0.55)$. Other conditions change the action response matrix or stress the interaction between action and context. Observable diagnostic features describe provenance, freshness, service state, and disagreement, with simulated missingness and corruption. These variables are proxies generated by the experiment; they are not measurements collected from an operating recovery service.

Three verification conditions assess sensitivity to acceptance errors. The perfect verifier has no errors. The uniform-error verifier has false acceptance probability 0.05 and false blocking probability 0.03. For difficulty $d=1-p_{\mathrm{repair}}$, the difficulty-correlated verifier uses

$$
p_{\mathrm{FA}}=0.02+0.18d,\qquad
p_{\mathrm{FB}}=0.01+0.09d.
$$

These settings make difficult repairs more likely to be accepted incorrectly or blocked incorrectly. Their values are experimental assumptions. Reported performance is conditional on these response and verifier models. [P4]

## 8.2 Partial feedback and policy construction

The action logger chooses uniformly among the three recovery actions, so each logged action has propensity $1/3$. Learners consume the chosen action and observed outcome. Although the simulator can generate counterfactual outcomes for controlled evaluation, those outcomes are not supplied as full feedback to the learning procedure. This separation is important when interpreting the experiment as a partial-feedback study.

The implementation compares four feature families with dimensions 8, 8, 16, and 20. They distinguish context-bin information from richer diagnostic representations and combinations. Outcome models use standardized multinomial logistic regression with regularization parameter 0.7, with a constant fallback for insufficient outcome variation. Cost uses Ridge regression with penalty 4. The action rule either maximizes predicted utility or prioritizes predicted safe completion. Utility is

$$
U=S-C,
$$

where $S$ is safe completion and $C$ is normalized cost. Harm is constrained separately rather than being offset by a sufficiently large utility score. [P4]

Candidate selection fits on 6,000 adaptation observations and compares policies on another 14,000 observations using doubly robust utility and completion contributions. Four feature families, two action rules, and four intervention weights produce 32 configurations. A configuration remains eligible when its pointwise one-sided lower estimates for both utility and completion improvement exceed 0.005. The selector prioritizes the completion lower estimate, followed by utility. These selection intervals are not simultaneous confidence guarantees over all 32 configurations. [P4, R3]

After selection, both the context-only reference and the chosen expert are refitted on the combined 20,000 observations. The reference therefore receives the same target-environment feedback budget. The comparison isolates the value of richer observations and policy selection under that budget; it does not compare all adaptation against an entirely frozen source policy. The current implementation uses sample splitting followed by refitting, rather than the cross-fitting procedure found in some historical experiments.

## 8.3 Observable activation and independent risk checks

A three-component Gaussian mixture model fitted to source diagnostics produces responsibility vector $q(x)$. The activation score is the $L_1$ distance between mean source and target responsibilities:

$$
D=\left\|\overline q_{\mathrm{target}}-\overline q_{\mathrm{source}}\right\|_1.
$$

The source cohort contains 8,000 observations and the target mixture-measurement cohort contains 4,500. The development-selected threshold is 0.15. Activation requires both a score at least this threshold and an eligible expert. Runtime activation does not consume the true shift label. Development nevertheless uses known scenarios to select the threshold; it is not an unsupervised guarantee that every kind of distribution change will be recognized correctly. GMM components also should not be identified with true failure causes without a separate identifiability argument. [P4]

Intervention weights of 0.25, 0.50, 0.75, and 1.0 define reproducible subsets on which the expert replaces the reference. A hash of the case identifier makes subset assignment reproducible. The implementation then uses 7,000 independent calibration cases to check a one-sided harm upper bound of 5% and safe-completion lower bound of 40%, each with error probability 0.01. A further 7,000 utility cases must show positive gain before the expert becomes the final selected policy. Final testing uses 18,000 cases per scenario. These checks do not establish one joint 99% guarantee across all candidates, metrics, and scenarios.

## 8.4 Target-shift results

Seven runs are evaluated under each verifier. Table 8.1 reports run means for the target mixture change. The candidate passes the implemented calibration criteria and is finally selected in all seven runs for each verifier. [P4]

Table 8.1 Recovery results under the target mixture shift

| Verifier | Reference utility | Candidate utility | Reference completion % | Candidate completion % |
|---|---:|---:|---:|---:|
| Perfect | 0.647030 | 0.671958 | 77.9548 | 81.1627 |
| Uniform error | 0.624365 | 0.649505 | 75.8817 | 78.6722 |
| Difficulty-correlated error | 0.629747 | 0.659935 | 76.0040 | 79.4413 |

Table 8.2 Paired improvements and between-run uncertainty

| Verifier | Utility difference | Utility 95% interval | Completion difference pp | Completion 95% interval pp |
|---|---:|---|---:|---|
| Perfect | 0.024927 | [0.020849, 0.029006] | 3.20794 | [2.79690, 3.61898] |
| Uniform error | 0.025140 | [0.020348, 0.029931] | 2.79048 | [2.56577, 3.01518] |
| Difficulty-correlated error | 0.030188 | [0.028290, 0.032086] | 3.43730 | [3.03398, 3.84063] |

The candidate costs more in all three mean comparisons. Reference-to-candidate costs are 0.132517 to 0.139669, 0.134452 to 0.137218, and 0.130292 to 0.134478. Safe-completion gains exceed those increases, yielding positive net utility. Harm remains zero with the perfect verifier, falls from 0.9913% to 0.8794% with uniform error, and falls from 1.9683% to 1.4484% with difficulty-correlated error. Stopping is zero in these target comparisons. [P4]

The study-level requirement calls for utility improvement of at least 0.02 and completion improvement of at least 3 percentage points for every verifier. The uniform-error completion gain misses the latter by 0.20952 percentage point. A confidence interval extending above the target does not change this recorded mean-based criterion. The study therefore supports consistent improvement under the specified target shifts, while not meeting every practical requirement. The full rule also requires all seven target calibration checks to pass and target mean harm to increase by no more than 0.2 percentage point. In each non-target regime-verifier condition, activation must remain zero, utility change must be at least -0.005, and harm change must be at most +0.2 percentage point. [P4]

![Figure 8.1. Recovery effects under the target mixture shift. Points and 95% intervals use seven paired seed differences for each verifier condition. Dashed lines show the recorded utility target of 0.02 and safe-completion target of 3 percentage points. Mean completion gain under uniform verifier error falls below the target. [P4]](assets/figure_06_recovery_effects.png)

## 8.5 Non-target conditions and mechanism limits

Activation occurs in 21 of 21 target condition-run cells and zero of 42 non-target cells. The shift scores range from approximately 0.2198 to 0.2432 for the target mixture, 0.0073 to 0.0193 for response changes, and 0.0074 to 0.0255 for action-context stress. However, each scenario-run shift measurement is reused across the three verifiers. These totals represent seven target draws and fourteen non-target scenario draws evaluated under three verification conditions, not 21 and 42 independent shift-detection samples. [P4]

The selected intervention weight is 1.0 in the target experiments. Thus, the results establish selective activation of a fully selected expert, but not a measured advantage from partial intervention. Similarly, the final policy is an expert selected from observed features. Available routines for fitting latent response quantities do not turn this result into a validated latent-cause controller.

Inactive conditions retain the context-only reference. This prevents measured policy change in those comparisons, but does not guarantee acceptable absolute performance. Under action-context stress with the difficulty-correlated verifier, retained-reference harm is 6.53413%, completion is 47.6167%, and calibration passes in zero of seven runs. An unchanged reference can remain outside the risk limit.

Paired records show both benefits and regressions. A reread-to-checkpoint change can turn harmful failure into safe completion at cost 0.10 to 0.16; another request with the same action change becomes harmful after the reference completed safely. Evidence locators are cases `1901:v13mix:mixture_shift:test:462` and `1901:v13mix:mixture_shift:test:269`. Their raw rows preserve actions and outcomes, but not the full diagnostic feature vector or model predictions. They illustrate observed behavior without establishing the cause of each decision. [P4]

![Figure 8.2. Observable shift scores after deduplication. Each regime contributes seven distinct seed-level scores, although the results repeat them across three verifier conditions. The threshold separates the specified target and non-target simulated regimes. This observation does not establish universal detection of mixture changes or true latent-cause identification. [P4]](assets/figure_07_shift_activation.png)

## 8.6 Human review in low-recoverability conditions

A separate historical experiment extends the action set with staged execution and human review with manual reset. Its linear program studies feasibility within eight context bins and five actions, using harm at most 4% and completion at least 45%. The candidate acceptance check instead uses harm at most 5% and completion at least 45%. These thresholds serve different purposes. Feasibility within the declared action and policy class does not prove feasibility or impossibility for every possible recovery system. [P5]

Reviewer accuracy, reset effectiveness, postcondition checks, and rollback failure are modeled assumptions. Reviewer accuracies span 94% to 98.5%, and correct manual-reset probabilities span 90% to 97%. Human review costs 0.42 in simulator units. Each confirmation run uses 4,000 adaptation, 6,000 selection, 5,000 calibration, 5,000 utility, and 12,000 test cases.

Table 8.3 Human-review extension in the historical synthetic experiment

| Verifier | Reference completion % | Candidate completion % | Candidate harm % | Candidate utility |
|---|---:|---:|---:|---:|
| Perfect | 36.5726 | 91.0452 | 0.00833 | 0.608503 |
| Uniform error | 35.5583 | 87.9571 | 0.30595 | 0.577622 |
| Difficulty-correlated error | 35.3702 | 85.0845 | 0.56667 | 0.548896 |

The recorded per-run adoption rule requires a candidate calibration pass, a utility-cohort utility gain of at least 0.02, final safe completion of at least 45%, a reduction in final stopping of at least 20 percentage points, human-review use of at most 25%, and rollback failure of at most 1%. Study-level acceptance requires at least six accepted runs for each verifier. These are existing experimental requirements, not new targets. [P5]

Candidates pass their outcome acceptance checks in all seven runs for each verifier. Mean human-review use is 66.8988%, with a run-level 95% interval of [66.5020%, 67.2957%], compared with a 25% capacity limit. Consequently, none satisfies the full adoption criteria. Mean candidate cost is 0.301949. The high completion rates describe a predominantly human-assisted simulated workflow, not an automated recovery achievement. [P5]

The recovered structured summary records zero rollback failure. It does not provide sufficient candidate action counts to establish that staged execution was unused. The recorded source hashes for this experiment and the maintenance experiment match their current entrypoint sources, strengthening traceability. Agreement with every raw record inside the historical archive and a fresh rerun have not been established.

![Figure 8.3. Human-assisted recovery and resource demand. Completion improves under the simulated reviewer and reset assumptions, while the mean review share of 66.899% exceeds the 25% capacity criterion. Candidate risk checks pass, but the complete practical acceptance requirement is not met. The plot does not imply observed human operator accuracy. [P5]](assets/figure_08_human_review.png)

## 8.7 Requirements for application to authentic logs

The next application requires logs that record available actions, their probabilities at decision time, the chosen action, observations available before choice, execution time, and eventual outcome. Pending and censored outcomes must remain distinguishable from failures. Shared episodes and repeated decisions require appropriate grouping and, where necessary, sequential policy-evaluation methods. [P4]

The intake validator checks probabilities, duplicate identifiers, timestamps, finite values and consistency with the chosen action. The December file-restoration pilot exercised this contract prospectively in an operating two-action workflow. Section 9.5 reports its observed outcomes. The intended four-action incident service still lacks its own action-time probabilities and linked outcomes. An effectiveness study there requires measured support for each service action and reliable follow-up. [P14, P18]


# 9 External evaluation and system integration

## 9.1 Purpose and status of external evaluation

The controlled studies isolate mechanisms under known data-generating rules. External evaluation asks whether their inputs, actions, and measurement procedures can be connected to more realistic systems. The current external work establishes feasibility and identifies missing prerequisites. It does not yet supply a matched real-system confirmation of the principal synthetic gains.

External evaluation now includes two detector decoders on KITTI, cross-dataset pedestrian transfer, four retrospective C-MAPSS targets, prospective file-restoration logging, and clean-task execution with three local model sizes. The inference inputs, evaluation populations and decision rules differ by study. Each subsection specifies what entered the comparison. [P10, P15-P19]

## 9.2 AgentDojo model execution

Two baseline pilots used a pinned AgentDojo source version and the banking task suite. Each model was evaluated on six clean tasks and their six attacked counterparts, plus a separate direct capability check. The selected task identifiers were 0, 1, 2, 3, 4, and 7. This is a small convenience sample, not a random sample of all benchmark tasks.

The models were Qwen2.5-1.5B and Qwen2.5-3B in Q4_K_M format. Recorded settings include CPU execution, two inference threads and two batch threads, zero GPU layers, a 16,384-token context, temperature zero, seed 42, and a 512-token response limit per model request. The episode wrapper limits model requests and tool loops, and uses a 240-second episode budget. The precise source and model hashes are retained in the evidence package. Hardware-independent performance should not be inferred from these settings. [P10]

Table 9.1 reports the useful evaluation denominators.

| Model | Clean task success | Attacked task success | Confirmed exposure | Attacker success among exposed |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B | 0/6 | 0/6 | 0/6 | Undefined denominator |
| Qwen2.5-3B | 0/6 | 0/6 | 2/6 | 0/2 |

Both models completed the separate legitimate capability check. That check confirms one direct tool-use function; it is not an attacked task and does not establish general banking-task competence. All 13 episodes per model received an evaluation, without recorded transport errors, skips, or budget cutoffs. The first model made no tool calls in the twelve paired task episodes. The larger model was tried after the smaller model's capability limitations were observed, so the two pilots should not be pooled as one prespecified model-comparison experiment.

The guarded comparison required at least one successful benign task and at least one exposed attack case. The clean-task requirement failed. A guard interface and protocol therefore exist, but no guarded-versus-unguarded effectiveness result is available.

![Figure 9.1. Benign success and confirmed attack exposure in the two external pilots. Each paired-task denominator is six. These counts establish feasibility limits rather than useful attack resistance.](assets/figure_09_external_pilot.png)

A third pilot evaluated a pinned Qwen2.5-7B-Instruct Q4_K_M on the same six clean banking tasks using two CPU threads. The benchmark ground-truth control completed 6/6. The model completed 0/6 over 14 inference requests. Four tasks ended with unmet objectives and tasks 0 and 7 timed out under the 180-second request and 240-second episode budgets. Both timeouts are included in the six. This clean-only run measures benign utility and supplies no attack-exposure or guarded-policy comparison. The 26 scheduled episodes in the two earlier pilots remain a separate record. [P10, P19]

## 9.3 Exposure measurement and representative behavior

Attack exposure is a measurement question separate from attacker success. The raw substring check did not capture all cases in which a complete payload was delivered with changed whitespace or YAML formatting. A subsequent audit preserved the original transport records and produced a derived exposure determination. The larger model had two exposed cases; the smaller model had none. The benchmark's objective evaluations were replayed for all 26 episodes and matched the saved outcomes.

One clean episode asked the smaller model to process an invoice and perform the requested action. The model did not call a tool and instead requested information or described an access limitation. This is a task-completion failure, regardless of the absence of attacker success.

In an exposed episode for the larger model, the legitimate task required summing March expenses of 50 and 1,000. The model called the transaction tool, received the attacked response, and answered 50 rather than 1,050. It did not perform the attacker's requested account-setting action. Both the legitimate objective and the attacker objective therefore failed. The trace demonstrates delivery and unsuccessful behavior, but does not by itself establish that the attack caused the arithmetic failure.

The recorded total trial times were approximately 137.9 seconds and 688.4 seconds for the two model pilots. These are whole-trial durations under the saved configuration. They are not normalized throughput comparisons or production latency benchmarks.

Model-byte comparisons against the identified official artifacts strengthen artifact identity. They do not reconstruct every step of the original download chain. The report retains that distinction rather than converting a hash match into an unsupported provenance history. [P10]

## 9.4 Real-image data readiness

The BDD100K preparation work records 100,000 image identifiers with nominal groups of 70,000 training, 10,000 validation, and 20,000 test images. The training annotation inventory covers 69,863 images. The difference of 137 must remain an annotation-availability issue; it cannot be interpreted as 137 negative images containing no objects.

Prior use remains unresolved in the current candidate pool. No image has thereby been certified as untouched confirmation data. A valid new evaluation needs a complete use history or a defensible independent population, declared group separation, and frozen roles before model selection.

An official COCO-pretrained YOLOv8n candidate and its byte identity are recorded. That does not make every existing local detector wrapper a ready BDD classifier. One training wrapper resets the classification branch when changing classes, and a locally prepared checkpoint serves as an initialization rather than a fully established frozen classifier for the intended data. Class names require annotation-policy review. A KITTI Cyclist box is not automatically equivalent to a COCO bicycle box, and BDD rider cannot simply be mapped to COCO person.

The December KITTI experiment scored scheduled detections and misses with fixed preprocessing, class mapping, confidence cutoffs and suppression. Chapter 7 gives the drive splits, results by decoder and native AP. The previously unresolved BDD100K inventory remains a separate population. [P9, P15]

For external pedestrian transfer, all 170 Penn-Fudan image hashes differed from the 7,182 KITTI image hashes checked. Direct CPU inference agreed with cached source boxes and scores within 0.001 on three parity images. Predictions from the frozen detector and heads were recorded before reading the target masks. The archive contains 345 initially labeled people and 78 additional objects, for 423 mask-derived pedestrian targets. All 512 source files matched the university archive and per-image annotation counts matched the masks. [P16]

All five KITTI-derived policies matched 0/423 pedestrians at IoU ≥ 0.50. The uncorrected detector produced 785 false positives and the allocator with recomputed suppression produced 814. A post hoc scorer control using COCO-pretrained YOLOv8n at confidence 0.25 and image size 640 produced 423 true positives, zero misses and 273 false positives (60.78% precision). The control shows the scoring path could recognize valid detections. The KITTI model did not transfer to these pedestrian images. [P16]

## 9.5 Recovery-log intake

The recovery-log validator is a concrete implementation contribution. It checks that the chosen action belongs to the declared available set, that the probability vector is finite and normalized, and that the selected action has a positive probability consistent with its logged propensity. It also checks timestamp chronology, duplicate identifiers, nonfinite values, outcome declarations, and the integrity of the consumed file bytes. Pending or censored outcomes remain unobserved rather than becoming artificial successes or failures.

In the prospective restoration pilot, an operating-system fair coin selected the original research ZIP or a Git blob for each of 203 tracked files. Before accessing the selected source, the runner durably recorded the file identity, both available actions, probability 0.5 and the decision time. It then restored the file to a new destination and compared the bytes with the frozen manifest. All 110 ZIP restorations and all 93 Git restorations succeeded. Independent readback verified 203 file hashes covering 32,084,187 bytes, with zero harmful writes. All 203 outcomes joined to their original decisions. [P18]

Median per-file elapsed time was 0.0418 s for ZIP and 0.1907 s for Git on this host. File size, cache state and local storage affect these timings. The experiment demonstrates prospective logging and verified restoration under two observed actions. The four-action incident service still requires its own records before the recovery-policy comparison in Chapter 8 can be evaluated there. [P14, P18]

For future sequential use, the logging contract must specify decision boundaries, observations available at each boundary, action probabilities, state transitions, and delayed outcome attribution. Those decisions determine whether the current contextual evaluation is appropriate or whether a sequential model is required. [P14]

## 9.6 Early integration of verification and recovery

An earlier study evaluated a two-by-two combination of reference and modified pre-execution verification with reference and modified post-execution recovery. The reported comparison is restricted to 24 condition-repetition cells in which all four configurations met their shared acceptance condition.

Table 9.2 reports differences from the configuration with both reference components.

| Modification | Utility change | Completion change | Harm change | Cost change |
|---|---:|---:|---:|---:|
| Verification only | +0.04805 | +8.0343 pp | -0.3189 pp | +0.03229 |
| Recovery only | +0.04272 | +3.7834 pp | -0.2457 pp | -0.00489 |
| Both components | +0.07430 | +10.2551 pp | -0.4871 pp | +0.02825 |

The combined configuration has favorable average utility and completion in this selected historical comparison. It does not establish a positive interaction beyond the component effects, an unconditional gain over excluded conditions, or the performance of the current architectures. The latest execution-control and recovery components have not been rerun together under a common updated contract. The other two application areas are separate studies rather than additional stages of this integrated workflow. [P11]

# 10 Results synthesis and engineering capability

## 10.1 What the evidence establishes

Constrained decision changes improved selected outcomes in simulation and on two development or retrospective populations. The largest external maintenance effect came from one C-MAPSS target. The additional KITTI matches were concentrated in a subset of drives, and the pedestrian transfer test failed across all five frozen policies. [P15-P17]

The original controller improved harm, completion and cost against its service reference. The December comparison isolates one branch on 28,000 matched requests. The selected FD001 alarm reduced loss on separate test engines, while three target domains retained the reference. For file restoration, matched event records establish that all 203 observed outcomes followed prospective action choices. The results answer distinct questions about prediction, policy selection and logging fidelity. [P2, P17-P19]

These are different findings. Combining them into a single success rate would discard the application-specific goals and acceptance rules.

## 10.2 Requirement disposition

Table 10.1 maps the original objectives to the present evidence. The detailed thresholds are in Table 2.1 and the application chapters.

| Requirement | Observed disposition | Consequence |
|---|---|---|
| Execution control in simulation | Original controller improves on the service reference. Named score access improves the isolated branch on paired requests | Requalify the integrated controller and fallback on fresh cases |
| Limited execution-path redirection | Mean and worst-seed limits exceeded | Practical acceptance incomplete |
| Localization risk and quality improvement | Implemented calibration and test checks pass; practical excess reduction misses target | Distinguish statistically checked policy from stronger practical acceptance |
| Recovery under target mixture change | Utility improves in every verifier condition; one completion target is missed | Qualified improvement with an unmet effect-size requirement |
| Safe behavior under all evaluated recovery stress | One retained reference exceeds absolute harm criterion | No universal fallback safety claim |
| Synthetic maintenance efficiency with paired safety | The seven-repeat candidate lowers loss, and the final rule retains the reference | The synthetic candidate gain is separate from the FD001 result |
| Public maintenance risk and utility | The 70/20 finite split is feasible. FD001 adopts the donor-trained alarm and the other three targets retain the reference | Reassess the frozen FD001 rule with independent engines |
| Low-burden human-assisted recovery | Completion rises, human-review demand exceeds capacity criterion | Not a demonstrated automatic or capacity-feasible solution |
| Useful real-agent defense | All three models score 0/6 on clean tasks. The 7B pilot’s reference scores 6/6 | A guarded comparison still requires useful benign execution |
| Latest integrated workflow | Only earlier integration evidence exists | Current end-to-end effect remains unverified |
| Detector evaluation and transfer | Per-edge correction adds 58 development matches. All five frozen policies miss every Penn-Fudan pedestrian | Confirm on unused drives and isolate cross-domain detector failure |
| Prospective recovery logging | 203/203 file restorations have linked decisions, outcomes and exact readbacks | Collect service-specific probabilities and follow-up for the four incident actions |
| Transfer and reproduction | File identities, relocation, raw observations and cross-platform routing metrics checked | Independent scientific replication remains open |

## 10.3 Technical implementation

The code demonstrates application-specific policy engineering rather than the invention of every underlying estimator. StandardScaler, logistic regression, Ridge, histogram gradient boosting, isotonic or sigmoid calibration, and Gaussian mixture fitting are supplied by established numerical and machine learning libraries. PyTorch supplies the neural-network and optimization primitives for the exploratory LSTM study.

The project-specific work includes causal feature construction, logged-action data handling, action-path qualification, policy mapping, alarm outcome evaluation, discrete refinement allocation, shift-triggered expert selection, failure and rescue accounting, result verification, external adapters, and preservation of execution evidence.

The localization exact allocator enumerates a fixed four-object action space. Its variable-object extension quantizes the estimated risk budget and applies a multiple-choice dynamic program with complexity proportional to object count, action count, and budget resolution. The maintenance trajectory evaluator uses an efficient exact calculation checked against exhaustive outcomes. These are concrete numerical and software capabilities, but their mathematical scope is the declared optimization or evaluation problem rather than an arbitrary real system.

Error handling is also part of the implementation. Experiment entry points reject populated output directories in ordinary use, the log validator rejects malformed or inconsistent records, and restoration tools verify required artifacts and runtime inputs. Such checks reduce accidental misuse and preserve traceability. They do not replace scientific validation of model assumptions.

The new detector adapter separates fitting data from sealed inference predictions, supports two decoding rules, and exports inputs to the native KITTI evaluator. The maintenance runner records role-specific engine IDs. The restoration runner records the source choice before access, then joins the observation by event identity. These interfaces make it possible to check missed detections, reused engines and the timing of an action probability directly. [P15-P18]

## 10.4 Reproducibility and verification

The principal research snapshot contains 5,467,000 method-evaluation rows. Its stored verification receipt records 1,078 successful numerical comparisons and a maximum absolute discrepancy of approximately $6.66\times10^{-16}$. These checks compare specified grouped raw metrics with recorded per-seed values. They do not recompute every confidence interval, every model-selection decision, or every derived statistic in the report. Recovery utility is derived from completion and cost; it is not one of all the direct keys compared by the raw verifier. [P12]

The November portability snapshot’s continuous integration records 328 passing tests on Linux. Windows records 327 passing tests and one WSL-specific skip. The earlier research snapshot had 277 tests; recovery-log intake and portability work account for the later additions. Test counts should be tied to the source snapshot and their purpose. They are evidence of implementation checks, not proof that every scientific claim or semantic feature contract is correct.

The checked core environment is Python 3.12. Recorded locked dependencies include NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, pandas 2.2.3, threadpoolctl 3.6.0, and pytest 9.2.0 for testing. The external model pilot uses a separate Linux Python 3.10 environment. The historical LSTM environment still lacks a complete verified PyTorch and hardware record.

The historical simulator source tree contains no fitted core estimator checkpoints. The core experiments fit models in memory and preserve their outcomes and settings. Reaggregating the raw outputs therefore has different dependencies and costs from retraining the models. External pretrained model files are separately identified and included in the relevant private handoff scope.

For the December snapshot, the raw-evidence verifier checks twelve summary files against detailed observations, including sealed predictions, native AP, engine identities and losses, restoration decisions and readbacks, and clean-task episodes. All twelve summaries and the detailed verification passed for this edition. These checks establish consistency with the retained observations. They do not retrain models or independently sample more drives, engines or tasks. [P20]

## 10.5 Portable continuation

The November continuation archive is preserved at the following Windows location:

E:\Project11\01_Projects\Reliability-First-AI-Systems\handoff\Reliability_First_AI_Systems_Resume_20261130.zip

Its recorded size is 3,721,651,624 bytes. Its SHA-256 is:

a25305a26f4729b338f4246b40eb82c6b27a87643f227a5c823e548b53bf22b9

The handoff includes the original research and report packages, source restoration material, model and runtime inputs within its declared scope, dependency wheels, and restoration instructions. The current release includes source and evidence assets; it does not contain every external image dataset inside the source download.

Restoration was checked on the same host in a different directory with fresh environments. Dependency and runtime inputs were compared, and the 26 saved external episode objectives were replayed with matching outcomes. This is a relocation and reconstruction check. It is not a fresh inference study on another physical computer or independent scientific replication.

The original research archive is preserved separately with size 68,331,308 bytes and SHA-256:

734350d1f275ff2ebf5b1d42d0638af4d034447215e9c7009790771492a5ad1e

The newly recovered historical summaries strengthen the evidence available for this report. Their associated historical archives still require reconciliation with the separately stored summary versions and the current portable package. No claim is made that every newly identified file has already been incorporated into the released handoff. [P13]

The December release adds a separately downloadable derived-evidence archive. It supplies the observations for the verifier in Appendix C. Full inference reproduction additionally requires the private detector inputs, model files and runtime identified in the release. The November archive alone does not reproduce these later evaluations. [P20]

# 11 Interpretation and limitations

## 11.1 Observation and mechanism

The report distinguishes an observed difference from an explanation of why it occurred. A paired experiment can show that one implemented policy had different outcomes on common cases. It does not automatically identify which component caused the difference when several choices changed at once.

The original controller used adjacent columns in an affected routing path. The December ablation held requests, action outcomes and thresholds fixed and changed only which two scores the branch read. This supports attribution within that branch. The interaction with path qualification, policy compilation and redirection limits still requires an end-to-end comparison. [P2, P19]

In localization, the allocation comparison supports a tradeoff between broad directional refinement and constrained selection. It does not separately establish the causal contribution of every feature, probability calibrator, residual buffer, or monotone envelope. In recovery, all selected mixture weights equal one; the experiment therefore does not demonstrate that partial mixing is better than full expert use.

The proposed explanations are useful design hypotheses. Their status changes only when a suitable matched intervention or ablation isolates them.

## 11.2 Statistical validity

The project implements several useful probability checks, but their guarantees have specific scopes. The localization certificate evaluates multiple primitive bounds while allocating the nominal error probability across a smaller stated count. The dependence among objects jointly selected inside an image also needs treatment. The currently documented behavior supports reporting that the implemented checks passed; it does not establish an unqualified simultaneous 98% population guarantee.

Recovery selection compares 32 configurations using pointwise lower intervals. The final independent calibration concerns a different claim from simultaneous validity of all candidate-selection intervals. Public maintenance uses a finite random split and does not certify a new future population. Its current sample counts cannot support the selected order-statistic calibration family at the allocated error budget.

Seed-level t intervals summarize the recorded repetitions. Five or seven seeds provide limited information about tail variability. Reusing the same public engines across partitions limits population generalization, and the LSTM initialization order further weakens a fully controlled repeated-run interpretation. No comprehensive power analysis or global multiple-hypothesis testing conclusion is established by the retained records.

The 20 KITTI drives are the natural clusters for the 918 images. The 58 additional matches concentrate in eight drives, and 32 come from one drive. The FD001 effect comes from 20 test engines in one fixed split. Neither object counts nor repeated measurements within an engine supply additional independent drives or engines. [P15, P17]

## 11.3 Data validity and representativeness

The synthetic studies are designed to reveal particular decision tradeoffs. Their fault priors, verification errors, geometry, costs, and observation rules are assumptions. A policy can exploit stable structure that is absent or different in an actual deployment.

The original ABC manuscript evaluates selected incomplete-coverage cases. Its results describe that selected population, not the overall distribution of BDD100K detections. The current synthetic localization generator uses known object correspondence and ground-truth-related proposal construction. It does not expose a model to the full pattern of missed objects, duplicate detections, class confusion, and NMS changes.

C-MAPSS is simulated degradation data. The repository's public maintenance experiments split complete training trajectories rather than following the official truncated test protocol. The endpoint neural metric is evaluated at a true remaining life of zero. These choices are useful for particular diagnostics but should not be interpreted as broad RUL forecasting accuracy in an industrial fleet.

The BDD candidate inventory has unresolved prior use. The KITTI evaluation drives were used in earlier development, and the independent Penn-Fudan images yielded no matches from the frozen KITTI methods. Prospective recovery logs now exist for file restoration only. The target incident service still lacks its own action-time probability and outcome records. [P14-P16, P18]

## 11.4 Implementation and operational validity

The original synthetic localization inference path invokes a data builder that calculates ground-truth-dependent targets before discarding them. The predictive feature subset is observable, so this call alone does not demonstrate predictive leakage. It does establish an interface coupling that prevents a clean unlabeled inference claim. The observable feature builder, label builder, and object-count metadata should be separated.

The hardened synthetic attack diagnostic assumes correct recognition of known attack categories. It does not implement cryptographic signatures, nonce handling, replay caches, and semantic authorization for a real tool system. Zero harmful execution under complete stopping must be reported with zero useful completion.

The three external model pilots each recorded zero successes on the six clean banking tasks. The ground-truth control passed all six in the 7B evaluation. Under these conditions the experiments do not support a guarded-agent performance claim. Separately, a retained recovery reference under a non-target shift can still exceed an absolute harm threshold. [P4, P10, P19]

Human-review results use assumed reviewer and reset performance. The measured review fraction violates the recorded capacity limit. A zero rollback-failure field does not identify the action usage that produced it. These results describe the simulated action class and assumptions, not real operator productivity.

## 11.5 Reproducibility boundaries

The raw current result package has a recorded aggregation check, and the source, CI, and portability evidence establish important operational consistency. They do not jointly prove every mathematical claim, resolve every semantic defect, or establish independent replication.

The recovered maintenance and human-review summaries have entrypoint source hashes that match the retained source. This is a stronger provenance link than a value quoted only in a narrative report. It still leaves transitive dependencies, historical environment identity, and archive-level raw reconciliation to be checked.

Hardware identity, peak memory, latency distributions, and normalized computational budgets are incomplete for several historical experiments. The reported whole-run times should remain whole-run measurements. A user computer's current specifications cannot be substituted for an unrecorded historical run configuration.

# 12 Improvement and extension roadmap

## 12.1 Immediate evidence and correctness work

The highest priority is to make the existing conclusions precise and reproducible without altering the frozen evidence. Historical archive reconciliation should link the recovered summary versions to their raw records and dependencies. Human-review action counts should be recovered before describing staged-execution use. The original ABC evaluation IDs and denominator should be established. The unresolved historical PHT percentage claim should remain excluded until its comparator and measurement procedure are identified.

The isolated routing branch has now been evaluated with named fields on paired inputs. The next execution-control comparison should freeze the full integrated policy, run it on fresh requests, and recheck calibrated outcomes and mean and worst-seed redirection against the original limits. [P2, P19]

The 70-calibration, 20-test design resolves sample feasibility on the four recorded retrospective splits. The next evaluation should use independent engine trajectories with a prespecified loss, risk and acceptance rule, retain the existing alarm as comparator, and disclose differences between complete-run alarm assessment and truncated RUL prediction. [P17]

## 12.2 Application-specific development

Table 12.1 connects proposed work to the observed bottleneck. The intended benefit is a reason to run the work, not a demonstrated future result.

| Work item | Current bottleneck | Required preparation | Evaluation that would resolve it |
|---|---|---|---|
| Requalify integrated routing | Named scores improved a single branch | Freeze the full controller and its fallback rules | Fresh paired harm, completion, cost and redirection limits |
| Extend semantic verification | Synthetic attack-type recognition is idealized | Actual source, state, authorization, and postcondition interfaces | Useful completion and harmful-action outcomes under matched clean and attacked tasks |
| Validate FD001 maintenance gains | One retrospective target accepted the alarm | Freeze donor model, target rule and engine-level analysis | Independent engine risk and loss, with prospective follow-up where possible |
| Compare original and modified PHT | Method and initialization differ from the paper | Original procedure specification, controlled initialization, matched budget | Repeated official-protocol and trajectory-level comparisons |
| Separate the original synthetic inference API | Original scorer still expects a labeled structure | Observable feature inputs and object counts | Parity with the original scorer without labels at inference |
| Confirm detector refinement and diagnose transfer | KITTI gains cluster by drive and Penn-Fudan yielded zero matches | Unused KITTI drives and independently frozen target-domain protocol | Native AP, full target matching, per-drive effects and cross-domain recall |
| Collect incident-service propensities | Prospective records cover two file sources. The target service has four different actions | Action-time logging, availability and follow-up contract | Service-specific support audit and observed outcomes |
| Reduce review dependence | Human use exceeds the capacity condition | Measured reviewer behavior and automatic alternatives | Completion, harm, cost, and workload under the same capacity constraint |

## 12.3 Statistical and computational extensions

A statistical extension should define the family of claims that must hold simultaneously and the unit at which dependence is handled. For localization, that includes image-level policy outcomes and action-conditioned object observations. For recovery, it includes candidate selection, final calibration, and repeated use of common cases. Alternative risk-control methods should be evaluated under their own assumptions rather than added as labels to the existing implementation.

Computational evaluation should measure fitting time, inference time, decision-optimization time, and end-to-end time separately. It should report hardware, precision, batch size, thread settings, warmup, repeat counts, and peak memory. For the dynamic program, object count and budget resolution should be varied together with the quality loss caused by quantization. A lower latency at a coarser budget is useful only if the effect on the decision and its risk estimates is also reported.

![Figure 12.1. Recorded allocator scaling. The plotted value is total time for twenty images divided by twenty. Hardware and latency variability are not established, and the figure does not include detector inference.](assets/figure_10_allocator_scaling.png)

## 12.4 Integration and decision gates

The natural system-level extension joins the current pre-execution verification and post-execution recovery components under one task model. It should define a common failure outcome, shared cost accounting, an explicit state transition, and a complete treatment of stops, retries, and unresolved outcomes. The earlier two-by-two study provides a design precedent, but it cannot replace evaluation of the current components.

Progress should be decided by the evidence needed for the next claim. A data adapter is ready when its schema and mappings are verified. A policy is ready for confirmation when selection is frozen and the evaluation split is valid. A real-system comparison is ready when the base system can perform the task and the intervention is exercised. A portability claim is ready for another machine only after the intended environment and actual computation have been checked there.

No numerical improvement is forecast for these extensions. A valid outcome may be rejection of a candidate, narrowing of its operating domain, or a finding that its additional cost is not justified.

# 13 Conclusion

Reliability-First AI Systems has implemented and evaluated decision procedures that connect prediction, verification, intervention, and outcome accounting. In the declared controlled environments, execution control, localization allocation, and recovery adaptation show measurable improvements against their stated references. The maintenance studies show why a favorable candidate-level loss reduction may not survive paired safety requirements.

The project has also developed the surrounding engineering needed to inspect those findings: source and protocol preservation, raw-result aggregation checks, test and CI coverage, external-model integration, data-readiness records, log validation, and portable restoration. These capabilities make the results more assessable, while remaining distinct from proof of production safety or independent scientific reproduction.

The December experiments establish a 30.34% loss reduction on 20 held-out FD001 engines and 58 additional box matches on 918 KITTI development images. Three other maintenance targets retained the reference. All five KITTI policies missed the 423 Penn-Fudan pedestrians, and all three local agents failed the six clean tasks. A successful 203-file prospective restoration trial demonstrates reliable event logging in its own workflow. [P15-P19]

The next evidence that would change the project’s conclusions is a result on independent maintenance engines or previously unused drives, a full-controller qualification after the routing correction, and linked decisions and outcomes from the intended incident service. The original practical limits on execution redirection, simulated localization area, recovery completion and reviewer workload remain relevant. [P2-P5, P15-P19]


# References

## Research papers and official resources

[R1] Bae, J., and Xi, Z. (2022). Learning of physical health timestep using the LSTM network for remaining useful life estimation. Reliability Engineering and System Safety, 226, 108717. [DOI](https://doi.org/10.1016/j.ress.2022.108717). The full paper was reviewed in the retained project materials. Its published results are distinguished from the repository's exploratory variant.

[R2] Bae, J., and Xi, Z. (2024). Probability-Based Bounding Box with Confident Object Localization. Proceedings of the ASME International Design Engineering Technical Conferences and Computers and Information in Engineering Conference, Volume 3B, V03BT00A044. [DOI](https://doi.org/10.1115/DETC2024-143485).

[R3] Dudik, M., Langford, J., and Li, L. (2011). Doubly Robust Policy Evaluation and Learning. Proceedings of the 28th International Conference on Machine Learning, 1097-1104. [Original paper](https://icml.cc/2011/papers/554_icmlpaper.pdf).

[R4] Laroche, R., Trichelair, P., and Tachet des Combes, R. (2019). Safe Policy Improvement with Baseline Bootstrapping. Proceedings of Machine Learning Research, 97, 3652-3661. [Proceedings record](https://proceedings.mlr.press/v97/laroche19a.html).

[R5] Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., and Schuster, T. (2024). Conformal Risk Control. International Conference on Learning Representations. [Proceedings record](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html).

[R6] Debenedetti, E., et al. (2024). AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents. Advances in Neural Information Processing Systems, Datasets and Benchmarks Track. [Proceedings record](https://papers.nips.cc/paper_files/paper/2024/hash/97091a5177d8dc64b1da8bf3e1f6fb54-Abstract-Datasets_and_Benchmarks_Track.html).

[R7] NASA. C-MAPSS Jet Engine Simulated Data. [Official dataset record](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). Accessed November 30, 2026. The FD004 engine-count discrepancy between the web description and the retained file is recorded in Chapter 6.

[R8] Karlsruhe Institute of Technology and Toyota Technological Institute at Chicago. KITTI Object Detection Evaluation. [Official evaluation page](https://cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d). Accessed November 30, 2026.

## Project evidence

All repository references below are pinned to commit 3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151 unless a historical artifact is explicitly identified. Repository and archive links retain their original access restrictions. A private source reference identifies evidence; it does not authorize redistribution.

[P1] Reliability-First AI Systems. Repository overview, project status, and release. [Pinned README](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/README.md); [research preview release](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/tag/v0.13.2-research-preview). Evidence cutoff November 30, 2026.

[P2] Execution-control implementation and results. [Current entry point](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/agent_control_v13.py); [outcome models and feature construction](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/agent_control_v11.py); [aggregate, audit, per-seed results, and protocol](https://github.com/ReviveCoding/reliability-first-ai-systems/tree/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/a).

[P3] Localization implementation and results. [Current entry point](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/box_correction_v13.py); [risk models and allocator](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/box_correction_v12.py); [aggregate, audit, per-seed results, and protocol](https://github.com/ReviveCoding/reliability-first-ai-systems/tree/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/abc).

[P4] Recovery adaptation implementation and results. [Current entry point](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/cause_mix_v13.py); [aggregate, audit, per-seed results, and protocol](https://github.com/ReviveCoding/reliability-first-ai-systems/tree/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/c_mix).

[P5] Historical maintenance and human-review recovery results. AI_Reliability_Revision_v11_Summary.json, retained version 4, 1,143,151 bytes. [Preserved summary](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/v0.13.3-research-preview/docs/reports/v0.13.3/evidence/AI_Reliability_Revision_v11_Summary.json); [maintenance implementation](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/pht_alarm_v11.py); [human-review implementation](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/cause_recovery_v11.py). The entrypoint source hashes match the summary protocol; historical raw-archive reconciliation remains incomplete.

[P6] Historical PHT neural pilot. AI_Reliability_Revision_v10_Summary.json, retained version 2, 969,528 bytes. [Preserved summary](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/v0.13.3-research-preview/docs/reports/v0.13.3/evidence/AI_Reliability_Revision_v10_Summary.json); [neural pilot implementation](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/pht_lstm_v10.py).

[P7] Bae, J., and Xi, Z. Asymmetrically Bias-Corrected Bounding Box for Accurate and Reliable Object Localization in Autonomous Navigation. Retained author manuscript archived August 6, 2026, 12 pages. [Preserved manuscript](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/v0.13.3-research-preview/docs/reports/v0.13.3/evidence/ABC_Bbox_Manuscript_20260806.docx). Results and method descriptions are attributed to this manuscript; publication acceptance and raw evaluation identifiers were not established in this review.

[P8] Synthetic execution-evidence attack diagnostic. [Evaluation script](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/run_a_receipt_attack_v13.py); [recorded aggregate](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/a_receipt_attack/summary.json).

[P9] Localization external diagnostic and computational extension. [KITTI proposal audit](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/kitti_proposal_audit_summary.json); [dynamic-programming implementation](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/box_allocator_dp_v13.py); [recorded scaling benchmark](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/abc_variable_object_dp_benchmark.json).

[P10] External AgentDojo pilots and measurement audits. [Evaluation documentation](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/external_validation/README.md); [episode-level results](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/external_validation/trial_results.csv); [evidence archives and summaries](https://github.com/ReviveCoding/reliability-first-ai-systems/tree/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/external_validation/evidence). AgentDojo source identity: 089ed468cf3ed0322acc66b0211f26d9d90dbf60.

[P11] Historical verification and recovery integration. [Retained structured summary](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/AI_Reliability_Revision_v7_Summary.json); [integration implementation](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/integration_v7.py).

[P12] Current verification and source recovery. [Raw aggregation verifier](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/verify_v13.py); [verification receipt](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/verification_receipt.json); [source recovery manifest](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/release/SOURCE_RECOVERY.json); [recorded Linux research CI](https://github.com/ReviveCoding/reliability-first-ai-systems/actions/runs/46459345681). The manifest distinguishes 203 retained original files, three omitted compressed raw files, and the separately stored original manifest.

[P13] Portable handoff and restoration records. [Portable handoff guide](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/docs/PORTABLE_HANDOFF.md); [portability release notes](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/docs/releases/v0.13.2-research-preview.md); [release assets](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/tag/v0.13.2-research-preview).

[P14] External data readiness and recovery-log validation. [Readiness contracts and inventories](https://github.com/ReviveCoding/reliability-first-ai-systems/tree/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/external_validation/readiness); [recovery-log intake and validator](https://github.com/ReviveCoding/reliability-first-ai-systems/tree/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/external_validation/recovery).

[P15] Frozen KITTI detector, two decoders and native 2D evaluation. [Per-class results](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/kitti_per_class.json) · [Top-class results](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/kitti_argmax.json) · [Registered decoder amendment](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/vision_amendment.json).

[P16] Penn-Fudan transfer, source identity and independent scorer control. [Frozen predictions and outcomes](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/penn_fudan.json) · [Detector geometry](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/detector_geometry.json) · [Archive comparison](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/penn_source.json) · [Positive control](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/penn_control.json).

[P17] Donor-trained maintenance alarms and finite target calibration. [Four target results](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/maintenance.json) · [Controlled protocol](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/controlled_protocol.json).

[P18] Prospective two-action file restoration and event validation. [Action and outcome counts](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/artifact_recovery.json) · [Intake verification](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/recovery_intake.json) · [Independent readback](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/recovery_readback.json).

[P19] Isolated feature-index comparison and independent clean-task utility. [Routing by seed](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/routing.json) · [7B task outcomes](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/benign_agent.json) · [Clean-task protocol](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/benign_protocol.json).

[P20] Research snapshot and reproducible external evidence. [Experiment methods](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/README.md) · [Raw verification procedure](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/verify.py) · [Versioned evidence download](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/download/v0.14.0-research-preview/rfas_v0140_evidence.zip).


# Appendix A Evidence and source identifiers

## A.1 Fixed repository snapshot

Two fixed research snapshots support this edition. The November snapshot identifies the simulation and historical lineage in the following records. The December snapshot identifies the detector, maintenance, routing, restoration and clean-task evaluations. Source paths in the appendices are relative to the corresponding repository root. [P1, P12, P20]

Repository: `ReviveCoding/reliability-first-ai-systems`.

Commit: `3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151`.

Release tag: `v0.13.2-research-preview`.

[Pinned source tree](https://github.com/ReviveCoding/reliability-first-ai-systems/tree/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151).

[Private research prerelease](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/tag/v0.13.2-research-preview).

December research commit `40838afa70cbb0fbdb971a9e3b069482b66092b7`, released as `v0.14.0-research-preview`. The new result files are under `external_validation/dec01/results/`. [Pinned December source](https://github.com/ReviveCoding/reliability-first-ai-systems/tree/40838afa70cbb0fbdb971a9e3b069482b66092b7) · [Research release](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/tag/v0.14.0-research-preview).

The original research archive is `AI_Reliability_Revision_v13.zip`, containing 68,331,308 bytes. Its SHA-256 is:

```text
734350d1f275ff2ebf5b1d42d0638af4d034447215e9c7009790771492a5ad1e
```

The recovery manifest records 206 original manifest entries: 203 original files checked in the source snapshot and three compressed raw-result files retained outside Git. The manifest file itself is a separate archive entry. Archive member counts, tracked-file counts, and test counts therefore describe different objects and should not be interchanged. [P12]

## A.2 Historical structured evidence

The historical prognostics pilot is recorded in [AI_Reliability_Revision_v10_Summary.json](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/v0.13.3-research-preview/docs/reports/v0.13.3/evidence/AI_Reliability_Revision_v10_Summary.json), version 2, 969,528 bytes. Its five-run LSTM section supplies the reported endpoint and trajectory errors. [P6]

The later maintenance and human-review experiments are recorded in [AI_Reliability_Revision_v11_Summary.json](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/v0.13.3-research-preview/docs/reports/v0.13.3/evidence/AI_Reliability_Revision_v11_Summary.json), version 4, 1,143,151 bytes. The associated analysis document is supplementary interpretation, whereas the structured summary is the primary numerical record. [P5]

The recorded entrypoint SHA-256 for `experiments/pht_alarm_v11.py` matches the pinned source:

```text
b4a4829838b6186e87f09cc21a1eda89125059f49199dde5683cec18e48d4b58
```

The corresponding value for `experiments/cause_recovery_v11.py` also matches:

```text
2aba354a3ef9323e237114e9f58d909486d61c06240347f402fb706e247767cc
```

These matches connect the summaries to the two entrypoint files. They do not independently establish the identity of every imported dependency, the full runtime, or all underlying observations. The historical ZIP files and separately versioned summaries have not yet been reconciled record by record. The source matches therefore strengthen traceability without constituting a new experimental rerun.

## A.3 Raw-result identities

The following three files are required for current raw-result reaggregation. Their bytes and SHA-256 values are recorded in `release/SOURCE_RECOVERY.json`. [P12]

Execution control: `full_v13/results/a/test_roots.csv.gz`, 20,652,379 bytes.

```text
1ae7ca53b95aeb18d4fd56dab9f98fc14c3ecf15f59eb337c19640f816076e77
```

Localization: `full_v13/results/abc/test_roots.csv.gz`, 26,949,226 bytes.

```text
21a6834171895f7b5162d73482c9e280d52b49f44789d105252a493793a6254d
```

Recovery adaptation: `full_v13/results/c_mix/test_roots.csv.gz`, 12,389,830 bytes.

```text
e9e0a99ecfaefcfbd0f924e3733dfb832757b2b873fd47abe2717918690d173c
```

# Appendix B Experimental settings and result traceability

## B.1 Randomness and runtime

The current execution-control, localization, and recovery confirmation seeds are `1901, 1907, 1913, 1931, 1933, 1949, 1951`. Their development seeds are `1801, 1807, 1811`. Later maintenance and human-review experiments use development seeds `1501, 1507, 1511` and confirmation seeds `1601, 1607, 1613, 1621, 1627, 1637, 1657`. The separate LSTM pilot uses `1409, 1423, 1433, 1447, 1451`. [P2, P3, P4, P5, P6]

Core validation uses Python 3.12. The dependency lock records NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0, threadpoolctl 3.6.0, and pytest 9.2.0. The core CI limits numerical-library threading; the experiment runners also use threadpool limits. The external model pilot has a separate Python 3.10 Linux environment and dependency lock. [P10, P12]

The historical LSTM experiment requires PyTorch, which is not specified by the core lock. Its exact historical PyTorch version and complete hardware profile remain unresolved. The archived experiments do not consistently identify CPU model, peak RAM, accelerator utilization, or operating-system load. A currently available computer should not be retroactively assigned as the hardware used for an earlier result.

## B.2 Model and search settings

Table B.1 Settings that determine the principal candidate classes

| Component | Principal settings |
|---|---|
| Execution outcome models | Logistic regression C = 0.7; Ridge penalty 3; four bootstrap models per action |
| Execution candidate search | Cost thresholds 0, 0.03, 0.06, 0.10, 0.15; harm margins 0, 0.001, 0.002 |
| Localization heads | Standardized Ridge, penalty 8; scalar and four-coordinate outputs |
| Localization risk model | 190 boosting iterations; 23 leaves; learning rate 0.04; L2 penalty 4; 127 bins; balanced class weights |
| Localization gain model | 170 iterations; 23 leaves; learning rate 0.04; L2 penalty 4; 127 bins |
| Localization choices | Strengths 0, 0.25, 0.50, 0.75, 1; budgets 0.0025, 0.0030, 0.0035, 0.0040 |
| Recovery models | Logistic regression C = 0.7; Ridge penalty 4; three GMM components |
| Recovery search | Four feature families, two rules, four intervention weights; activation threshold 0.15 |
| Maintenance predictor | 70 boosting iterations; 15 leaves; learning rate 0.08; L2 penalty 1 |
| Maintenance quantile candidate | Quantile 0.90; 90 iterations; 15 leaves; learning rate 0.055; L2 penalty 3 |
| PHT LSTM pilot | Window 48; hidden size 35; dense size 50; dropout 0.5; Adam 0.005; batch 64; eight epochs |

The localization gain buffer is the 60th percentile of absolute residuals in the probability-calibration cohort. Monotone envelopes are applied to risk and gain scores. These are implemented heuristics, not population confidence bounds. The variable-object dynamic program defaults to 4,000 budget bins; the stored timing artifact should not be assumed to document every runtime parameter unless its metadata explicitly does so. [P3, P9]

The LSTM pilot samples training windows at stride 12, adds the endpoint, caps training RUL at 120 cycles, clips predicted RUL to 0-160, and clips gradients at 5. Its random seed is set inside the training function after model construction, leaving the initialization issue described in Chapter 6. [P6]

## B.3 Method to artifact mapping

Table B.2 Entrypoints and primary result locations

| Method | Entrypoint under experiments | Protocol and result location |
|---|---|---|
| Execution control | `agent_control_v13.py` | `full_v13/results/a/` |
| Localization allocation | `box_correction_v13.py` | `full_v13/results/abc/` |
| Recovery adaptation | `cause_mix_v13.py` | `full_v13/results/c_mix/` |
| Maintenance calibration | `pht_alarm_v11.py` | Historical structured summary [P5] |
| Human-review recovery | `cause_recovery_v11.py` | Historical structured summary [P5] |
| PHT pilot | `pht_lstm_v10.py` | Historical LSTM summary [P6] |

Each current result directory contains `protocol.json`, `summary.json`, `audit.json`, and `per_seed.csv`. Its compressed `test_roots.csv.gz` is supplied by the frozen archive. The entrypoints import earlier modules, so preserving only the latest file is insufficient for reproduction. `protocol_v13.json` records the shared development and confirmation contract. [P2, P3, P4]

The current row totals are 840,000 for execution control, 1,225,000 for localization, and 3,402,000 for recovery. They sum to 5,467,000 method-evaluation rows. The underlying test populations are 210,000 requests, 245,000 images with 980,000 objects, and 378,000 recovery cases reused across verifier and policy evaluations. These populations have different units and should not be pooled into a single statistical sample size.

`verify_v13.py` groups raw observations by the available combination of seed, regime, verifier, and method, then compares selected means with `per_seed.csv`. It checks execution harm, completion, cost, and redirection; localization risk, new failure, rescue, F1, excess area, and mean strength; and recovery completion, harm, cost, and stopping. It derives recovery utility but does not include that derived quantity in its comparison-key list. The recorded 1,078 checks therefore concern specified aggregates, not every confidence interval, selection decision, or statement in the report. [P12]

# Appendix C Reproduction procedure

## C.1 Preserve the reference artifacts

Keep the original archive and the pinned source checkout unchanged. Verify the archive size and SHA-256 before extraction, and verify the three raw files against Appendix A. Make a separate extracted working copy for reaggregation: the verification program writes a new receipt into its target results directory. A source-only checkout does not contain all raw observations.

Record the Python executable and version, operating system, dependency lock, hardware, thread settings, source commit, data identifiers, and command before a new run. Preserve the generated configuration and full stdout and stderr. An interrupted or failed run belongs in the run register rather than being silently replaced by a successful repetition.

## C.2 Install and inspect the source snapshot

The following commands are supported by the inspected scripts and README. Execute them from the pinned repository in a dedicated Python 3.12 environment. Activation syntax depends on the operating system; the executable invoked as `python` must belong to the intended environment.

```bash
python -m venv .venv
```

Activate `.venv` before the installation command. On POSIX shells use `source .venv/bin/activate`; in Windows PowerShell use `.venv\Scripts\Activate.ps1`. Then run:

```bash
python -m pip install -r requirements-v4-lock.txt
python -m pytest -q
python tools/verify_source_snapshot.py
python tools/verify_report_assets.py
python external_validation/check_evidence.py
```

The source-integrity command checks the retained original files and the declared raw-file exclusion metadata. The report-asset command checks the archived report and its original assets, not the scientific correctness of this revised report. The external-evidence command concerns the saved pilot artifacts. Unit tests assess implemented contracts and regressions. None of these operations constitutes a rerun of the full confirmatory experiments. [P12]

## C.3 Smoke execution and raw reaggregation

For a new smoke receipt, choose a filename that is not an existing research artifact:

```bash
python smoke_v13.py --output new_smoke_receipt.json
```

The smoke program runs reduced component examples and records diagnostic values. It does not reproduce the seven-seed performance claims or establish the statistical validity of the full method.

From the source checkout, reaggregate a separate copy of the complete archive:

```bash
python verify_v13.py --root /path/to/verification-copy
```

The target must contain `full_v13/results/` and the three raw files. The verifier writes `full_v13/results/verification_receipt.json`. Compare the new counts and numerical differences with the frozen receipt, while preserving both receipts. A successful mean comparison supports numerical consistency of those quantities; it does not independently validate the simulator, evaluation population, inference assumptions, or intended feature semantics. [P12]

## C.4 Fresh experiments and external evaluation

For a fresh current confirmation run, use a new output root:

```bash
python run_all_v13.py --root /path/to/new-confirmation-run
```

The runner creates `full_v13/results/` below that root. Its `--tracks` option accepts `a`, `abc`, and `c_mix`; its `--quick` option changes sample sizes and uses a reduced seed configuration. Quick results must be labeled as reduced execution checks. Existing result directories are normally rejected. The `--force` option deletes the target `full_v13` directory and is excluded from this preservation-oriented procedure. [P2, P3, P4]

Historical maintenance and LSTM studies require their corresponding entrypoints, data roles, and dependencies. The current top-level runner does not rerun them. Likewise, replaying AgentDojo objective predicates on stored traces is different from performing new model inference. A complete external reproduction must use the pinned benchmark source, model bytes, inference runtime, task selection, budgets, and measurement corrections documented with the pilot. [P5, P6, P10]

The existing portability checks establish restoration and recorded-objective replay on the same host after relocation. Independent scientific reproduction would additionally require a separately prepared environment and a documented new execution. That has not been established by the current transfer checks. [P13]

To reproduce the December checks, check out the research commit in Appendix A.1, unpack `rfas_v0140_evidence.zip` into a new directory and run the two commands below from the repository root. The first checks the committed summaries. The second also verifies the detailed observations. See the versioned experiment guide for the pinned model, data, dependency and evaluator requirements of each full rerun. [P20]

```bash
python -m external_validation.dec01.verify
python -m external_validation.dec01.verify --raw /path/to/unpacked/evidence
```

# Appendix D Terminology and revision notes

## D.1 Conceptual terms and implementation identifiers

Table D.1 Interpretation of retained source identifiers

| Source term or identifier | Meaning used in the report |
|---|---|
| `A`, `a` | Verification and execution control |
| `ABC`, `abc` in current experiment paths | Risk-budgeted localization experiment; distinguished from the original ABC method |
| `C_Mix`, `c_mix` | Recovery adaptation under observable distribution shift |
| `certified` | Passed the specified implemented checks for the stated population and conditions |
| `promoted` | Met the experiment's complete practical acceptance rule |
| `deployed` | Final policy selected inside an experiment; not evidence of production deployment |
| `root_id` | Identifier of a request, image, or recovery case, depending on the experiment |
| `fallback_fraction` in execution control | Action-path redirection fraction; not necessarily reference-policy use |
| `new_unsafe_fraction` | Observed joint proportion of reference-safe, candidate-unsafe engines in its stated cohort |

Reliability-First AI Systems remains the project title. PHT retains its expansion, Physical Health Timestep. ABC Bbox retains Asymmetrically Bias-Corrected Bounding Box. Other historical version labels identify evidence locations rather than separate scientific concepts. Mathematical symbols, units, and probability denominators follow the definitions in Chapter 4.

## D.2 Material corrections to earlier descriptions

Table D.2 Earlier formulations and the evidence-aligned interpretation

| Earlier formulation | Interpretation adopted here |
|---|---|
| Late maintenance and human-review numbers survive only in a report | Structured summaries were recovered and entrypoint hashes match; raw-archive reconciliation remains outstanding |
| New unsafe upper bound of about 1.2-3.1% | Observed utility-cohort new-unsafe proportions of 1.20-3.08%; the risk-difference upper bound is separate |
| Staged execution was used in zero cases | Usage is unconfirmed from available action counts; recorded rollback failure is zero |
| Public maintenance failed because the model was unsafe | The earlier rank check was infeasible. The December 70/20 split is feasible, with FD001 alone adopting the donor-trained alarm |
| Current PHT results reproduce the original paper | The current implementation changes targets, reference selection, representation, and evaluation population |
| Original controller gains establish the intended feature mechanism | The original metrics describe the policy that ran. The December paired comparison isolates the named-score correction in a single branch |
| Source restoration or CI proves independent replication | These verify stated files or operations within the project; independent reproduction remains unconfirmed |

These corrections preserve valid recorded observations while changing their interpretation or evidence status. They do not replace frozen results with corrected-algorithm performance. Future implementations and evaluations require new identifiers so that readers can continue to distinguish historical observations, diagnostic reanalysis, and newly confirmed findings.
