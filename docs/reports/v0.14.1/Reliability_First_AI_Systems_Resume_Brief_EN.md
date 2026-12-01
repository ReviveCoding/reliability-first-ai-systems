# Reliability-First AI Systems

Resume Brief Report

Jinwoo Bae | December 1, 2026

## A Project Overview

Developed algorithms and research software that connect predictive models to reliable execution, maintenance, object localization, and recovery decisions. The project combines calibrated outcome prediction, constrained action selection, temporal modeling, and reproducible evaluation to improve decision quality and make results traceable to their implementation and experimental records.

Contributions span methodology, model and algorithm development, Python implementation, experimental design, statistical analysis, external benchmark integration, and portable software delivery. The original research includes Physical Health Timestep (PHT), a learned temporal representation for remaining useful life estimation; Probability-Based Bounding Box, a method for recovering object extent from detector candidates; and Asymmetrically Bias-Corrected Bounding Box (ABC Bbox), a learned correction method for object-region coverage.

The December studies extend this work to drive-separated KITTI evaluation, donor-trained C-MAPSS alarms, and prospective file restoration with recorded action probabilities.

## B Suggested Representative Resume Bullets

### R1 Execution control

- Built a risk-aware execution controller to reduce harmful tool actions using propensity-weighted outcome models and action-path qualification, reducing harm by 42.2% (2.162% to 1.250%) and normalized cost by 18.0% while increasing safe completion by 1.25 percentage points versus a service reference across 210,000 simulated requests and seven seeds.

Keywords: Risk-aware decision making; off-policy evaluation; propensity weighting; probabilistic outcome models; policy compilation; independent calibration.

### R2 Localization refinement

- Designed an image-level refinement allocator to prevent localization regressions using calibrated gradient-boosted risk models and discrete budget optimization, reducing newly introduced image failures by 76.25% (2,421 to 575) versus full directional correction while preserving 90.32% of its excess-area reduction over scalar correction across 245,000 synthetic images and seven seeds.

Keywords: Bounding-box refinement; gradient boosting; probability calibration; incremental failure prediction; constrained optimization; geometric evaluation.

### R3 Maintenance alarm calibration on C-MAPSS

- Developed a donor-trained maintenance alarm with engine-level calibration that reduced normalized early-maintenance loss by 30.34% versus a constant reference alarm (0.12549 to 0.08742) on 20 held-out NASA C-MAPSS FD001 engines from a retrospective split, with the same one unsafe engine under both policies.

Keywords: Predictive maintenance, C-MAPSS, donor-to-target calibration, finite-population inference, paired engine outcomes.

Choose representative bullets and alternatives according to the target role and available space.

## C Resume Bullet Options

### C01 Recovery adaptation

- Developed recovery policies to improve completion under simulated mixture shift using partial-feedback outcome models, doubly robust selection, and Gaussian-mixture shift detection, increasing safe completion by 2.79 to 3.44 percentage points and normalized utility by 3.85 to 4.79% versus an equally refitted context-only policy across three verifier conditions, each with 126,000 simulated cases and seven seeds.

Keywords: Recovery policies; partial-feedback learning; doubly robust estimation; Gaussian mixture models; distribution-shift detection; cost-aware policy selection.

### C02 Maintenance decision calibration

- Developed a postprediction maintenance policy to reduce premature loss of usable asset life using histogram gradient boosting, learned alarm corrections, and independent paired-t policy selection, lowering normalized early-maintenance loss by 12.03% (0.09058 to 0.07968) versus a constant-shift reference across 5,000 synthetic engines and five runs.

Keywords: Predictive maintenance; remaining useful life; histogram gradient boosting; alarm calibration; policy selection; paired experiments.

### C03 Exact maintenance evaluation

- Engineered an exact maintenance-trajectory evaluator to quantify alarm reliability under a fixed-duration outage and repair delay, using vectorized event indexing and binary searches to evaluate every outage start in O(T log T) time per T-step trajectory while matching exhaustive simulation across 135 randomized configurations.

Keywords: Algorithm design; vectorization; binary search; trajectory evaluation; reliability analysis; reference-based testing.

### C04 Causal sensor feature engineering

- Built a causal sensor-processing pipeline for remaining-life prediction using current readings, cumulative means, five-step differences, and elapsed time, generating 73 features from 24 C-MAPSS channels and passing automated prefix-invariance and label-independence checks against truncated-input and altered-label reference cases.

Keywords: Time series feature engineering; multivariate sensors; NumPy; data quality; leakage testing; automated validation.

### C05 Variable-object budget optimization

- Implemented a multiple-choice dynamic programming allocator to support variable object counts through conservative risk quantization and backtracking, extending the four-object formulation to 40 objects per image while keeping selected estimated risk below 0.004 across 80 synthetic benchmark images.

Keywords: Dynamic programming; multiple-choice knapsack; risk budgets; conservative quantization; backtracking; computational scaling.

### C06 Localization training and evaluation data

- Built a reproducible localization data pipeline to train and compare refinement policies using seeded geometry generation, eight separate data partitions, and 133-feature object-action records, producing 800,000 risk-training rows per seed and evaluating five policies across 245,000 held-out synthetic images and seven seeds.

Keywords: Synthetic data generation; geometric feature engineering; data partitioning; reproducibility; supervised learning; paired evaluation.

### C07 Statistical evaluation design

- Designed paired execution and recovery evaluations to quantify policy effects using separate selection, calibration, utility, and test populations, exact binomial bounds, and effective-sample-size checks, producing paired 95% confidence intervals for harm, completion, and cost across seven confirmation seeds, including three simulated recovery-verifier conditions.

Keywords: Experimental design; matched comparisons; confidence intervals; exact binomial inference; effective sample size; statistical evaluation.

### C08 Numerical verification and provenance

- Implemented raw-to-summary verification and SHA-256 provenance receipts to validate reported metrics, reconciling 1,078 aggregate comparisons across 5,467,000 stored method-evaluation rows from execution, recovery, and localization with a maximum absolute discrepancy of 6.66e-16 against recorded per-seed results.

Keywords: Numerical verification; pandas; data aggregation; data lineage; SHA-256; reproducible research.

### C09 External agent evaluation and replay

- Integrated AgentDojo with local quantized Qwen models through llama.cpp to audit tool-agent execution using bounded tool loops, preserved environment traces, and deterministic objective replay, reproducing all 26 saved objective outcomes without new inference across two banking pilots using 1.5B- and 3B-parameter models.

Keywords: AgentDojo; Qwen; llama.cpp; GGUF; model-serving integration; tool calling; execution tracing; objective replay.

### C10 Recovery-log data contracts

- Implemented a streaming JSONL validator to preserve recovery-log integrity through action-time propensity checks, temporal ordering, unique event identities, finite costs, and explicit censored outcomes, producing byte-level SHA-256 receipts and passing 24 fixture-based contract tests for input consistency and concurrent file changes.

Keywords: Data contracts; JSONL validation; propensity logging; temporal consistency; censored outcomes; integrity checks; pytest.

### C11 Portable software and continuous integration

- Built portable restoration and validation workflows to reproduce research environments using Git bundles, hash-pinned offline wheelhouses, relocatable runtime paths, and cross-platform CI, achieving 328 passing Linux tests and 327 passing Windows tests across research, recovery-log, runtime, and archive-restoration contracts.

Keywords: Python; pytest; Git; GitHub Actions; dependency locking; offline installation; Windows and Linux portability; release engineering.

### Original modeling and localization research

### C12 Original PHT engine prognostics

- Developed Physical Health Timestep (PHT) to align degradation histories using three LSTM networks in MATLAB/Simulink, achieving 12.90-cycle RUL RMSE, 24.47% below the original paper's best listed literature comparator, a double-attention model at 17.08 cycles, on C-MAPSS FD002 with 260 training engines, including 130 reference units, and 259 test engines.

Keywords: Physical Health Timestep; LSTM; temporal representation learning; MATLAB; Simulink; prognostics; C-MAPSS; benchmark comparison.

### C13 Original PHT battery prognostics

- Applied Physical Health Timestep alignment to estimate remaining useful life from battery histories missing their initial 30%, reducing whole-trajectory RMSE by up to 87% versus models without timestep information across four leave-one-battery-out cases, each averaged over 100 neural training repetitions, in the original four-cell study.

Keywords: Battery prognostics; temporal alignment; remaining useful life; leave-one-out evaluation; repeated experiments; time series modeling.

### C14 Original Probability-Based Bounding Box research

- Developed Probability-Based Bounding Box to recover incomplete object regions using suppressed detection candidates, asymmetric expansion, and extent regression, increasing mean IoU from 0.7981 to 0.8430, a 5.63% improvement over conventional COCO-pretrained YOLOv3 boxes, on 110 selected BDD object instances from 110 images in the published study.

Keywords: Object localization; non-maximum suppression; candidate-box aggregation; asymmetric expansion; extent regression; YOLOv3; IoU.

### C15 Original ABC Bbox neural correction research

- Developed ABC Bbox to improve object-region coverage using asymmetric inflation and a 64/32/1-unit feedforward correction network, achieving mean IoU of 0.8601 and area recall of 0.9276, improvements of 6.47% and 12.18% over conventional COCO-pretrained YOLOv4 boxes, in the manuscript's BDD100K study of 110 selected instances with a 70/30 training/test split.

Keywords: ABC Bbox; feedforward neural networks; supervised regression; asymmetric bias correction; region coverage; YOLOv4; BDD100K; ablation analysis.

### External validation and reproducible systems

### C16 Detector refinement on KITTI

- Trained per-edge ridge corrections for a frozen vision transformer, increasing one-to-one same-class matches at IoU ≥ 0.50 from 1,796 to 1,854 versus uncorrected detections among 4,920 annotated objects across 918 KITTI development images from 20 drives.

Keywords: Bounding-box regression, vision transformers, KITTI, one-to-one matching, drive-level evaluation.

### C17 Prospective recovery logging

- Built a randomized file-restoration workflow that logged action probabilities before source access and verified output hashes, restoring all 203 tracked files from a research ZIP or Git blobs with all 203 outcomes linked to their decisions and zero harmful writes.

Keywords: Propensity logging, randomized action selection, Git, SHA-256, event joins, recovery validation.

### C18 Paired evaluation of a routing correction

- Corrected feature indexing in a simulated routing branch and tested it against the original branch on 28,000 paired requests across seven seeds, reducing harm by 0.439 percentage points and increasing safe completion by 0.468 percentage points.

Keywords: Feature validation, routing policies, paired evaluation, reproducible simulation, regression analysis.

### C19 Pedestrian benchmark and scorer validation

- Validated a pedestrian-detection evaluation pipeline by matching all 512 source files to the Penn-Fudan archive, reconciling masks for 423 annotated pedestrians across 170 images, and verifying that a separate COCO-pretrained YOLOv8n scorer control matched all 423 targets.

Keywords: Dataset provenance, annotation reconciliation, mask-derived boxes, positive controls, object detection.

## D Technical Skills and Applied Capabilities

| Category | Skill or Technology | Application in the Project |
|---|---|---|
| Programming and libraries | Python | Built experiment runners, policy implementations, data validators, numerical verification tools, and restoration CLIs. |
| Programming and libraries | NumPy | Vectorized geometric calculations, cumulative sensor features, action arrays, trajectory indexing, and seeded simulation. |
| Programming and libraries | pandas | Loaded compressed case records, grouped results by experimental identifiers, and reconciled raw means with saved summaries. |
| Programming and libraries | SciPy | Computed beta, binomial, hypergeometric, and Student t probabilities; implemented constrained optimization and policy-feasibility calculations. |
| Programming and libraries | scikit-learn | Built standardized regression/classification pipelines, histogram gradient boosting, probability calibration, and Gaussian mixture models. |
| Programming and libraries | PyTorch | Implemented and trained the neural PHT variant using LSTM and dense layers, TensorDataset, DataLoader, and batched inference. |
| Programming and libraries | MATLAB and Simulink | Implemented and evaluated the original published three-network PHT framework for battery and engine prognostics. |
| Models and algorithms | Logistic regression and Ridge regression | Estimated execution and recovery outcomes and costs; learned scalar, directional, and residual-shape corrections with regularization. |
| Models and algorithms | Histogram gradient boosting | Predicted RUL, learned alarm corrections, and estimated action-specific localization failure probabilities and geometric gains. |
| Models and algorithms | Bootstrap ensembles | Fitted four outcome-model resamples per execution action path to support policy selection and qualification. |
| Models and algorithms | LSTM and feedforward networks | Learned PHT and remaining life in sequence models; implemented learned bias correction for expanded object regions. |
| Models and algorithms | Adam, dropout, and gradient clipping | Trained the PyTorch sequence model with mini-batches, mean squared error, dropout, and clipped gradients. |
| Models and algorithms | Gaussian mixture models and shift detection | Used a three-component diagnostic mixture and changes in average responsibilities to activate recovery adaptation from observed data. |
| Models and algorithms | Partial-feedback learning | Fitted recovery outcome models using logged-action outcomes and compared richer diagnostic features with an equally refitted context reference. |
| Data processing and quality | Causal time series features and windows | Constructed current values, cumulative means, lagged differences, elapsed time, and causal 48-step sequence windows with prefix padding. |
| Data processing and quality | Unit-level partitioning and training-only preprocessing | Separated engine cohorts and fitted neural scaling parameters on training engines; preserved unit boundaries in evaluation. |
| Data processing and quality | Synthetic data generation | Generated reproducible degradation trajectories, object geometry, execution outcomes, and recovery scenarios with controlled condition changes. |
| Data processing and quality | Object-action feature engineering | Expanded localization features into 133-feature action records, including geometry, correction disagreement, confidence, and action context. |
| Data processing and quality | JSONL data contracts and strict parsing | Validated exact fields, finite values, action-support vectors, propensity consistency, timestamps, and unique event identifiers. |
| Data processing and quality | Censored outcomes and input consistency | Preserved pending and censored observations with explicit null outcomes and detected input changes during streaming validation. |
| Data processing and quality | CSV, gzip, JSON, and SHA-256 provenance | Saved case-level outcomes, configurations, summaries, and byte-identity receipts linking data and results to source artifacts. |
| Data processing and quality | Mask-to-box annotation auditing | Reconciled per-image text and masks for 423 people in 170 Penn-Fudan images and verified all 512 source files. |
| Evaluation and benchmarking | Paired experiments and matched references | Compared policies on common simulated cases and matched seeds; refitted recovery candidates and references on the same feedback population. |
| Evaluation and benchmarking | Independent evaluation partitions | Separated fitting, probability calibration, budget selection, policy calibration, utility evaluation, and final testing. |
| Evaluation and benchmarking | Ablation and condition comparisons | Compared refinement components, policy families, feature sets, and perfect, uniform-error, and difficulty-correlated recovery verifiers. |
| Evaluation and benchmarking | Metric design and evaluation-unit accounting | Defined harm, safe completion, normalized cost and utility, early-maintenance loss, RMSE, IoU, area F1, excess area, and image failure. |
| Evaluation and benchmarking | Raw-result reconciliation | Checked 1,078 grouped metric comparisons across 5,467,000 method-evaluation rows against recorded per-seed aggregates. |
| Evaluation and benchmarking | Reference-based algorithm verification | Compared optimized outage evaluation with exhaustive simulation and checked dynamic programming against exact allocation on four-object cases. |
| Evaluation and benchmarking | External benchmark integration and objective replay | Preserved AgentDojo tasks, tools, attacks, and predicates; replayed all 26 stored objective outcomes using saved states and messages. |
| Evaluation and benchmarking | Native KITTI 2D AP_R40 | Scored two decoders and five policies by class and difficulty, alongside same-class one-to-one matching on 4,920 targets. |
| Evaluation and benchmarking | Cross-dataset scorer controls | Sealed target predictions before mask access and checked scorer sensitivity with an independently pretrained YOLOv8n model. |
| Statistics and optimization | Inverse propensity weighting and effective sample size | Weighted logged execution outcomes and checked weighted action-path support before admitting policy branches. |
| Statistics and optimization | Doubly robust off-policy evaluation | Combined predicted outcomes with propensity-corrected observed-action residuals to compare policies under partial feedback. |
| Statistics and optimization | Isotonic and sigmoid probability calibration | Calibrated localization risk scores on separate data, selected calibrators using Brier loss, and recorded ROC AUC and average precision. |
| Statistics and optimization | Exact binomial bounds | Applied one-sided Clopper-Pearson bounds for empirical harm and completion checks in calibration and policy qualification. |
| Statistics and optimization | Paired t intervals and bootstrap estimation | Computed paired seed-level 95% intervals; implemented paired bootstrap procedures for maintenance-policy analysis. |
| Statistics and optimization | Order statistics and finite-population calibration | Used binomial rank-tail and hypergeometric calculations to calibrate alarm interventions and assess sample-count feasibility. |
| Statistics and optimization | L-BFGS-B and constrained linear programming | Fitted bounded, centered alarm-correction coefficients and solved execution-policy feasibility diagnostics with linear constraints. |
| Statistics and optimization | Exact discrete allocation | Enumerated 625 joint choices for four objects and maximized estimated geometric gain under a shared image risk budget. |
| Statistics and optimization | Multiple-choice dynamic programming | Quantized estimated risk upward, solved budget-state transitions, and backtracked selected actions for images containing up to 40 objects. |
| Statistics and optimization | Residual quantiles and bounded corrections | Used action-specific gain-residual buffers, bounded alarm corrections, and operating-point grids to control decision adjustments. |
| Inference and systems | Policy compilation and action-path qualification | Mapped unsupported execution branches to qualified actions using eligibility checks, calibrated bounds, and explicit policy references. |
| Inference and systems | llama.cpp, Qwen, and GGUF | Served local 1.5B- and 3B-parameter Qwen models with Q4_K_M quantization through a CPU inference endpoint. |
| Inference and systems | Tool-call transport and execution observability | Adapted message and tool-schema transport, bounded tool loops, and captured requests, responses, tool calls, and pre/post environment states. |
| Inference and systems | Resource and process controls | Set CPU thread limits, inference context and output bounds, episode time limits, server lifecycle controls, and batched numerical evaluation. |
| Inference and systems | Attack-exposure auditing | Matched delivered payloads after whitespace normalization and linked exposure records to completed model responses in external pilots. |
| Software engineering | pytest and unittest | Maintained deterministic, parameterized, randomized, fixture-based, and boundary tests for research and restoration contracts. |
| Software engineering | Leakage and feature-contract testing | Checked prefix invariance, label independence, disjoint identifiers, and cycle-sequence properties in sensor processing. |
| Software engineering | Numerical robustness | Used upward floating-point rounding, threshold-boundary guards, nonfinite-input checks, and constant predictors for single-class samples. |
| Software engineering | Archive and integrity validation | Validated ZIP members, paths, hashes, and archive integrity; rejected unsafe members and protected existing restoration targets. |
| Software engineering | Reproducible command-line workflows | Captured seeds, settings, source identities, and structured receipts; protected completed experiment directories from accidental overwrite. |
| Software engineering | Prospective action logging and readback | Recorded both action probabilities before reading the source, joined 203 observations to decisions, and verified every restored file hash. |
| Tools and environments | Git and GitHub Actions | Preserved source history with Git bundles and automated Linux/Windows tests and inference-free evidence validation. |
| Tools and environments | Linux, Windows, and WSL | Resolved platform-specific runtime paths, WSL drive mappings, explicit overrides, and portable external asset locations. |
| Tools and environments | Dependency locking and offline environments | Created separate core and external-pilot Python environments with hash-pinned dependencies and packaged wheelhouses. |
| Tools and environments | Portable restoration and release packaging | Packaged sources, runtime assets, integrity manifests, and restoration instructions; checked relocation in fresh directories and environments. |
| Domain methods | Physical Health Timestep and RUL estimation | Aligned degradation histories with long-lifetime reference units and preserved within-unit temporal spacing for engine and battery prognostics. |
| Domain methods | Maintenance alarms and outage modeling | Modeled repair delay, a fixed-duration observation outage, unsafe alarm outcomes, and normalized early-maintenance loss. |
| Domain methods | Probability-Based Bounding Box and ABC Bbox | Reused suppressed detector candidates, expanded object extents asymmetrically, and learned corrections to improve geometric coverage. |
| Domain methods | YOLOv3/YOLOv4 detector integration | Applied original localization methods to COCO-pretrained detector outputs and evaluated selected BDD/BDD100K object instances. |
| Domain methods | Proposal coverage and annotation auditing | Analyzed class-aware matches and area-coverage feasibility for 1,239 annotated objects across 299 KITTI images and 14 groups. |
| Domain methods | Recovery action modeling | Compared retry, reread, and checkpoint actions using safe completion, harm, action cost, and normalized utility defined as completion minus cost. |
| Domain methods | Cross-domain maintenance calibration | Fitted alarms on donor engine subsets and separated target calibration, utility and testing across four C-MAPSS targets. |

## E Resume Skills Summary

- Programming and modeling: Python, NumPy, pandas, SciPy, scikit-learn, PyTorch, MATLAB/Simulink; LSTM, feedforward networks, histogram gradient boosting, logistic regression, Ridge regression, Gaussian mixture models.

- Decision methods: Risk-constrained action selection, off-policy evaluation, doubly robust estimation, inverse propensity weighting, distribution-shift detection, partial-feedback learning, policy compilation.

- Statistics and optimization: Probability calibration, exact binomial bounds, paired confidence intervals, bootstrap estimation, effective sample size, order-statistic calibration, L-BFGS-B, linear programming, exact discrete allocation, dynamic programming.

- Data and evaluation: Causal time series features, synthetic data, unit-level splits, leakage testing, data contracts, JSONL, paired experiments, ablation analysis, numerical reconciliation, objective replay, SHA-256 provenance, native KITTI AP_R40, drive-level evaluation, independent scorer controls.

- Systems and tools: llama.cpp, Qwen, GGUF, AgentDojo, tool calling, CPU inference controls, pytest, unittest, Git, GitHub Actions, Linux, Windows/WSL, offline Python environments, portable restoration.

- Application methods: Remaining useful life estimation, predictive maintenance, temporal alignment, bounding-box refinement, non-maximum suppression, YOLOv3/YOLOv4 integration, geometric coverage evaluation, recovery-policy adaptation, per-edge box regression, donor-to-target alarm calibration.

## F Source References

### S1 Comprehensive technical report

Reliability-First AI Systems Comprehensive Technical Report, December 1, 2026. Section references use this edition. Appendices A to C identify the research snapshots, experimental settings and reproduction procedures.

[Technical report](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/download/v0.14.1-research-preview/Reliability_First_AI_Systems_Comprehensive_Technical_Report_EN.pdf)

### S2 Execution control and recovery adaptation

R1 and C01 trace to the original controller and recovery summaries. C07 covers the paired evaluation design. See Technical Report Sections 4.5, 5.4 and 8.4.

[Execution results](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/a/summary.json) | [Recovery results](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/c_mix/summary.json)

### S3 Localization allocation and data pipeline

R2, C05 and C06 draw on Technical Report Sections 7.4 to 7.10, the original localization summary and the variable-object optimization benchmark.

[Localization results](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/abc/summary.json) | [Dynamic programming benchmark](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/abc_variable_object_dp_benchmark.json)

### S4 Selected maintenance policy

C02: AI_Reliability_Revision_v5_Summary.json, PHT.deployment_summary and PHT.paired, synthetic dataset and selected policy; experiments/pht_alarm_v5.py. The result aggregates five seeds with 1,000 test engines per seed.

[Original summary](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/v0.13.3-research-preview/docs/reports/v0.13.3/evidence/AI_Reliability_Revision_v5_Summary.json) | [Policy implementation](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/pht_alarm_v5.py)

### S5 Maintenance algorithms and causal features

C03, C04 and numerical/data-quality skills: report Sections 6.2 to 6.5; exact_outcome in pht_alarm_v3.py, test_fast_outcome_matches_exhaustive in test_pht_v3.py, and causal_features in pht_alarm.py. The tests also check prefix invariance and label independence.

[Exact evaluator](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/pht_alarm_v3.py) | [Verification tests](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/tests/test_pht_v3.py) | [Feature implementation](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/experiments/pht_alarm.py)

### S6 Aggregate verification

C08 draws on Technical Report Section 10.4 and the numerical verification receipt. The original check reconciled 1,078 aggregates across 5,467,000 method-evaluation rows with a maximum discrepancy of 6.661338147750939e-16.

[Verification receipt](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/full_v13/results/verification_receipt.json)

### S7 External execution and recovery-log validation

C09 and C10 draw on Technical Report Sections 9.2, 9.3 and 9.5, the original replay records, the recovery-log validator and 24 fixture-based contract tests.

[External evaluation records](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/external_validation/README.md) | [Recovery-log validator](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/external_validation/recovery/validate_recovery_logs.py) | [Contract tests](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/tests/test_recovery_log_contract.py)

### S8 Portable delivery and CI

C11 draws on Technical Report Sections 10.4 and 10.5 and the v0.13.2 portability release. The linked run identifies the evaluated source and CI jobs.

[Release notes](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151/docs/releases/v0.13.2-research-preview.md) | [CI run](https://github.com/ReviveCoding/reliability-first-ai-systems/actions/runs/46459345681)

### S9 Original PHT publication

C12, C13 and MATLAB/Simulink skills: J. Bae and Z. Xi, Learning of physical health timestep using the LSTM network for remaining useful life estimation, Reliability Engineering and System Safety 226, 108717 (2022). Section 4, p. 6 documents the software; Section 4.2, p. 7 reports battery results; Table 5, p. 11 gives the FD002 literature comparison.

[Publication DOI](https://doi.org/10.1016/j.ress.2022.108717) | [Original paper](https://doi.org/10.1016/j.ress.2022.108717)

### S10 Probability-Based Bounding Box publication

C14 and original detector-integration skills: Probability-based bounding box with confident object localization for autonomous navigation, ASME IDETC-CIE 2024, paper DETC2024-143485. The experimental setup and IoU comparison are on p. 5.

[Publication DOI](https://doi.org/10.1115/DETC2024-143485) | [Original paper](https://doi.org/10.1115/DETC2024-143485)

### S11 Original ABC Bbox manuscript

C15 and neural localization skills: Asymmetrically Bias-Corrected Bounding Box for Accurate and Reliable Object Localization in Autonomous Navigation, retained author manuscript archived August 6, 2026; Sections 4.1 to 4.3 and Table 2, pp. 7 to 9.

[Original manuscript](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/v0.13.3-research-preview/docs/reports/v0.13.3/evidence/ABC_Bbox_Manuscript_20260806.docx)

### S12 Donor-trained C-MAPSS alarms

R3 and the maintenance-calibration skill use the FD001 reference and retained-alarm test means, distinct target role counts and paired safety outcomes. Technical Report Sections 6.5 and 6.7 describe all four targets.

[Per-target maintenance results](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/maintenance.json) | [Donor and target protocol](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/controlled_protocol.json)

### S13 Drive-separated KITTI evaluation

C16 uses the per-class decoder’s detector and per-edge rows at same-class IoU 0.50. Technical Report Section 7.9 and the native evaluator records distinguish these counts from AP_R40.

[Per-class decoder](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/kitti_per_class.json) | [Top-class decoder](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/kitti_argmax.json) | [Registered amendment](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/vision_amendment.json)

### S14 Prospective restoration

C17 uses actual file operations, action counts and readback hashes. Technical Report Section 9.5 describes the two available sources and the decision-to-outcome join.

[Restoration results](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/artifact_recovery.json) | [Event validation](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/recovery_intake.json) | [Readback verification](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/recovery_readback.json)

### S15 Isolated routing comparison

C18 uses the paired named-score and historical-index branches on seven seeds. Technical Report Section 5.6 identifies the fixed inputs, outcomes and comparator.

[Per-seed routing results](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/routing.json) | [Paired comparison protocol](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/controlled_protocol.json)

### S16 Penn-Fudan annotations and scorer control

C19 uses Technical Report Section 9.4, the university archive comparison, and the separate YOLOv8n sensitivity check on 170 images.

[University archive comparison](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/penn_source.json) | [Independent scorer control](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/penn_control.json) | [Frozen detector evaluation](https://github.com/ReviveCoding/reliability-first-ai-systems/blob/40838afa70cbb0fbdb971a9e3b069482b66092b7/external_validation/dec01/results/penn_fudan.json)
