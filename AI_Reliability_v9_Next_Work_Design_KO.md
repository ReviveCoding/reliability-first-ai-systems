# AI Reliability v9 다음 작업 설계

기준: AI Reliability Revision v8의 동결 결과와 원시 실행 기록  
설계 목적: A, PHT, ABC, C 각각에서 v8 병목을 한 번에 하나씩 제거하고, 독립 보정 이후에도 남는 개선만 승급시키기

## Executive Summary

v8은 네 방향 모두에서 평가 절차를 안정화했지만, 모델 승급 기준을 완전히 통과한 방향은 없었다. 다음 단계에서는 모델을 무작정 확장하지 않고, 각 방향의 실제 병목에 맞는 최소 변경만 수행한다.

| 방향 | v8에서 확인된 병목 | v9의 핵심 변경 | 다음 단계의 성공 기준 |
|---|---|---|---|
| A | Conditional routing이 state·joint에는 유리하지만 content harm을 크게 악화 | Content-safe reference anchoring과 명시적 state-version evidence를 사용하는 effect router | 직접 인증 5/5, content harm 비악화, 완료율 개선, 비용 증가 제한 |
| PHT | Global head가 waste를 줄이나 constant 대비 risk가 높아짐 | Constant와 global 사이의 finite shrinkage path를 독립 보정하고 risk-noninferior 운용점 선택 | Risk upper 차이 +0.3%p 이하, waste 7% 이상 감소 |
| ABC | Per-edge는 큰 품질 이득이 있으나 일부 scalar-safe 이미지를 실패로 전환. 현재 router는 oracle headroom을 거의 사용하지 못함 | Incremental-risk shield와 excess-gain ranker를 분리한 2단계 router | Incremental upper 0.5% 이하, excess 7% 이상 감소, F1 1.5% 상대 개선 |
| C | Shift별 최적 feature family가 다르고 low-recoverability는 기존 행동집합으로 완료 하한 달성 불가 | Stable model-bank selection과 reversible preview를 정식 순차 행동으로 추가 | Medium tier의 여러 shift에서 일관된 개선, preview로 low-recovery 완료 하한 달성 |

v9 확인 seed는 다음으로 고정한다.

```text
1301, 1303, 1307, 1319, 1327
```

v8과 그 이전에 사용한 자료·seed는 개발 근거로만 취급하며, v9 확증 test로 재사용하지 않는다.

---

## 1. 공통 실험 규약

### 1.1 자료 역할

| 역할 | 허용 작업 | 금지 작업 |
|---|---|---|
| Train | 모델 적합, feature engineering | 최종 threshold·claim 선택 |
| Development | 후보 축소, hyperparameter 선택, 실패 원인 진단 | 최종 위험 인증 |
| Selection | 동결 후보 간 utility 또는 비용 비교 | 새 모델 생성 |
| Calibration | 위험·완료 조건 인증 | 구조·feature·후보 추가 |
| Test | 최종 성능 보고 | 어떠한 재선택·수정도 금지 |

### 1.2 결과 상태

모든 방법은 다음 상태 중 하나를 반환한다.

| 상태 | 의미 |
|---|---|
| PASS | 인증과 practical-gain 기준을 모두 충족 |
| CERTIFIED_NO_GAIN | 안전 인증은 통과했지만 최소 개선폭 미달 |
| UNCERTIFIED | 위험 또는 완료 조건 실패 |
| INCONCLUSIVE | 통계적 검정력 부족 또는 seed 방향 불일치 |
| ENGINEERING_FAILURE | 실행 오류이며 과학적 결과가 아님 |

### 1.3 공통 보고 원칙

1. 직접 정책과 fallback 포함 배포 시스템을 별도로 보고한다.
2. 전체 요청당 harm, 실행된 요청당 harm, safe completion, stop, 비용을 함께 보고한다.
3. Seed 평균과 root-level paired 비교를 구분한다.
4. 후보 수를 줄여 얻은 인증 이득과 모델 성능 개선을 분리한다.
5. 실패한 후보와 인증 불가 결과를 삭제하지 않는다.
6. 동일 unit의 여러 시점·객체·counterfactual branch를 독립 표본으로 세지 않는다.

---

# 2. A: Content-Safe Reference-Anchored Verification

## 2.1 v8 진단

v8의 conditional partial-feedback policy는 완료율을 크게 높였으나 content fault harm을 5.479%에서 10.274%로 높였다. 반면 state와 joint fault에서는 harm이 감소했다.

프로그램별 post-hoc 결과를 보면 행동의 역할이 명확하다.

| Fault | 가장 유용한 프로그램 | Harm | Safe completion | Cost |
|---|---|---:|---:|---:|
| None | Gate-only | 약 0% | 약 98.3% | 약 0.99 |
| Content | Source verification | 약 6.66% | 약 91.1% | 약 2.42 |
| State | Trusted refresh | 약 1.28% | 약 96.0% | 약 1.97 |
| Joint | Source + refresh | 약 0.05% | 약 97.0% | 약 3.38 |

Hidden fault를 알고 위 프로그램을 선택하는 진단 oracle은 IID에서 평균적으로 다음 수준을 보였다.

| Harm | Safe completion | Cost | Stop |
|---:|---:|---:|---:|
| 약 0.9% | 약 97.1% | 약 1.50 | 약 2.0% |

이는 현재 행동집합 자체에는 충분한 headroom이 있지만, inference-time 정보가 행동을 정확히 routing하지 못한다는 뜻이다.

현재 관측 feature만으로 4개 fault를 분류한 leave-one-seed-out 진단은 macro ROC-AUC가 약 0.70 수준이었다. 따라서 classifier 크기만 키워서는 oracle 성능에 접근하기 어렵다. 새로운 신뢰 가능한 evidence가 필요하다.

## 2.2 신규 관측 신호

v9에서는 다음 두 신호를 추가한다.

| 신호 | 의미 | 실제 시스템 대응 |
|---|---|---|
| `source_integrity_result` | source verification의 pass/fail/unknown | provenance 및 원문 대조 |
| `state_version_delta` | 읽은 상태와 현재 checkpoint의 version 차이 | ETag, sequence ID, state hash, update timestamp |

`state_version_delta`는 hidden fault label이 아니라 시스템 메타데이터다. 합성 실험에서는 민감도·특이도를 직접 고정해 신호 품질별 결과를 분리한다.

| Tier | State mismatch sensitivity | Specificity |
|---|---:|---:|
| Weak | 0.65 | 0.90 |
| Medium | 0.80 | 0.95 |
| Strong | 0.92 | 0.98 |

주 성과는 Medium tier에서 보고한다. Strong tier는 정보 상한 민감도 분석으로만 사용한다.

## 2.3 제안 정책

기준 정책은 content-safe reference로 둔다.

```text
Default: source verification
State evidence가 강함: trusted refresh
Source fail + state evidence: trusted reread + refresh
Source fail + state evidence 약함: trusted reread 후 commit
Source unknown 또는 불확실: source+state 또는 stop
No-fault confidence가 매우 높음: gate-only
```

정책은 fault class를 직접 예측하기보다 각 reference 대비 효과를 예측한다.

\[
\Delta_a(x)=E[L(a)-L(\pi_0)\mid x]
\]

\[
L=C+\lambda H-\mu S
\]

여기서 \(\pi_0\)는 source verification 또는 source+state 기준선이다. 새 행동은 예측 하한이 충분히 유리할 때만 reference에서 이탈한다.

\[
a^*(x)=a
\quad\text{only if}\quad
U\{\Delta_a(x)\}< -\kappa_A
\]

근거가 약하면 reference를 유지한다.

## 2.4 실험 행렬

| State evidence | Reference anchoring | Conditional plan | 목적 |
|---|---|---|---|
| 없음 | 없음 | 없음 | v8 공정 baseline |
| 있음 | 없음 | 없음 | 새 정보 자체의 가치 |
| 있음 | 있음 | 없음 | 안전한 제한 이탈의 가치 |
| 있음 | 있음 | 있음 | 최종 제안 방법 |

모든 방법은 동일한 one-action partial logger와 동일 verify-all fallback을 사용한다.

## 2.5 표본과 보정

| Split | Root 수 / seed |
|---|---:|
| Train | 12,000 |
| Development | 8,000 |
| Calibration | 그룹당 2,000 |
| Test | 8,000 |

후보 정책은 최대 4개로 축소한 뒤 calibration에 올린다. 그룹 4개, 지표 2개, 후보 4개의 동시 구간을 사용한다.

Calibration 2,000개/그룹은 실제 harm이 약 3%, completion이 약 93%인 marginful 정책을 인증하기에 충분하다. 현재처럼 content harm이 10%인 정책은 표본을 늘려도 통과하지 못하므로 모델 개선과 검정력 문제를 구분할 수 있다.

## 2.6 승급 기준

| 지표 | 기준 |
|---|---:|
| Direct certification | 5/5 seed |
| Content harm | reference 대비 비악화, 단측 허용 +0.3%p |
| State·joint harm | v8 개선 방향 유지 |
| Safe completion | reference 대비 +1.0%p 이상 |
| Cost | reference 대비 +1% 이내 또는 감소 |
| No-fault 복합 검증 | 50% 이하 |
| Verify-all fallback | 결과 방향이 fallback 없이도 유지 |

## 2.7 중단 기준

Medium state signal을 추가해도 content 비악화와 direct 5/5 인증을 동시에 달성하지 못하면, 현재 합성 관측만으로의 adaptive routing을 중단하고 source+state 고정 정책 또는 새로운 reversible preview로 이동한다.

---

# 3. PHT: Risk-Constrained Head-Amplitude Path

## 3.1 v8 진단

Global head는 synthetic waste를 12.41% 줄였지만 risk를 2.62%에서 3.28%로 높였다. 절대 5% 위험 기준은 통과했지만 constant 대비 +0.3%p noninferiority 기준을 통과하지 못했다.

Selective gate는 25개 dataset-seed 조합에서 사전 자격조건을 한 번도 통과하지 못했다. 다음 단계에서는 gate를 더 복잡하게 만들지 않는다.

## 3.2 핵심 변경

Constant와 global head 사이의 1차원 amplitude path를 사용한다.

\[
q_{\alpha}(t)=
\left[
q_C(t)-\alpha r_\theta(t)-s_\alpha
\right]_+
\]

\[
\alpha\in\{0,0.25,0.5,0.75,1\}
\]

\(\alpha=0\)은 constant, \(\alpha=1\)은 global head다. 각 \(\alpha\)는 독립 safety shift \(s_\alpha\)를 가진다. 한 정책의 shift를 다른 정책에 재사용하지 않는다.

## 3.3 후보 선택

1. Train에서 global head를 한 번 학습한다.
2. Development에서 amplitude grid의 waste-risk frontier를 계산한다.
3. Selection 자료에서 한 개의 nonzero amplitude를 고정한다.
4. Calibration에는 constant와 선택된 amplitude 두 정책만 올린다.
5. 두 정책의 절대 위험과 paired risk difference를 동시에 평가한다.
6. Risk noninferiority를 통과한 경우에만 별도 utility set에서 waste를 비교한다.

최종 조건은 다음과 같다.

\[
U\{R_\alpha-R_0\}\le0.003
\]

\[
U\{W_\alpha-W_0\}\le-\kappa_W
\]

\[
\kappa_W=0.005
\]

## 3.4 표본 설계

Synthetic에서 constant와 global의 discordant risk 사건은 약 3.2%였다. +0.3%p noninferiority를 안정적으로 검사하려면 작은 test로는 부족하다.

| Split | 엔진 수 / seed |
|---|---:|
| Base·head train | v8과 동일 또는 확대 |
| Development | 1,000 |
| Selection | 1,000 |
| Risk calibration | 2,000 |
| Confirmatory test | 10,000 |

10,000 엔진은 risk difference가 0에 가까울 때 +0.3%p 상한을 평가할 수 있는 최소 실용 규모에 가깝다. Public C-MAPSS의 수백 개 엔진으로는 같은 정밀도의 noninferiority를 주장하지 않는다.

## 3.5 원래 PHT 연결 작업

PHT 성과의 논문 가치 확보를 위해 별도 작업을 진행한다.

1. 기존 3단계 PHT-LSTM source/checkpoint를 탐색한다.
2. 없으면 논문의 architecture·preprocessing·RUL cap·split을 재구현한다.
3. 기존 발표 RMSE와 PHM score를 허용 오차 내에서 재현한다.
4. Backbone을 동결한 뒤 v9 amplitude path만 추가한다.
5. HGBR와 PHT-LSTM 결과를 분리해 보고한다.

재현 실패 시 현재 연구는 HGBR 기반 안전 경보 파일럿으로만 유지한다.

## 3.6 승급 기준

| 지표 | 기준 |
|---|---:|
| Absolute risk certification | 5/5 |
| Risk noninferiority | +0.3%p 상한 이하 |
| Waste | Constant 대비 7% 이상 감소 |
| Seed consistency | 5개 중 4개 이상 감소 |
| New unsafe | Constant-safe 엔진의 1% 미만 |
| 외부 이전 | PHT-LSTM 또는 독립 run-to-failure 자료 중 하나에서 재현 |

## 3.7 중단 기준

Amplitude \(0.25\)에서도 risk noninferiority를 통과하지 못하거나 waste 감소가 5% 미만이면 global head의 확장을 중단하고 constant safety shift를 최종 방법으로 유지한다.

---

# 4. ABC: Risk Shield + Gain Ranker

## 4.1 v8 진단과 새 oracle 분석

v8 router는 scalar 대비 excess를 2.83% 줄였지만 사전 7% 기준에 미달했다. 그러나 scalar와 per-edge의 test 결과를 이용한 post-hoc oracle 진단은 훨씬 큰 headroom을 보여 준다.

### Incremental failure를 0으로 제한한 oracle

| 지표 | Scalar | Oracle router |
|---|---:|---:|
| Image risk | 4.954% | 4.214% |
| Excess | 0.76573 | 0.63134 |
| Excess 감소 | 기준 | 17.55% |
| F1 상대 개선 | 기준 | 4.51% |
| Per-edge 사용률 | 0% | 92.52% |
| Incremental failure | 0% | 0% |
| Rescue | 0% | 0.74% |

0.5% incremental failure까지 허용한 oracle도 excess 감소 약 17.68%, F1 상대 개선 약 4.54%였다.

이 결과는 현재 scalar/per-edge pair 안에 7% practical threshold를 넘을 충분한 headroom이 있음을 보여 준다. 병목은 box head가 아니라 router다. 이 oracle은 GT를 사용한 사후 상한이며 배포 성능이 아니다.

## 4.2 2단계 router

### Stage 1: Incremental-risk shield

Scalar-safe 이미지에서 per-edge가 실패할 사건을 직접 학습한다.

\[
Y_R=1\{H_S=0,H_E=1\}
\]

목표는 평균 AUC가 아니라 낮은 unsafe leakage에서 가능한 per-edge coverage다.

주 진단 지표:

- Risk-coverage curve
- Per-edge coverage at incremental risk 0.5%
- Risky-image recall at selected threshold
- Calibration error in the lowest-risk tail

모형 후보:

1. Object-level calibrated gradient boosting
2. Permutation-invariant set encoder
3. Top-k vulnerable-object model

이미지 risk score는 객체별 score의 max 또는 calibrated top-k aggregate로 계산한다.

### Stage 2: Excess-gain ranker

Risk shield를 통과한 이미지에서 per-edge의 excess 이득을 예측한다.

\[
G=\operatorname{Excess}_S-\operatorname{Excess}_E
\]

\[
\text{use per-edge if}\quad
\widehat P(Y_R=1\mid x)\le\tau_R
\quad\text{and}\quad
\widehat G(x)\ge\tau_G
\]

Risk와 gain을 하나의 점수로 합치지 않는다. Risk shield가 먼저 적용되고, gain ranker는 안전 후보 안에서만 사용한다.

## 4.3 학습 특징

| 수준 | 특징 |
|---|---|
| 객체 | confidence, uncertainty, scale, aspect, position |
| geometry | 네 edge extent, scalar/per-edge edge difference, area difference |
| disagreement | \(\|u_E-u_S\|\), edge variance, max edge disagreement |
| 이미지 | top-1/top-2 object risk, 객체 수, overlap, size dispersion |

실제 detector 단계에서는 proposal score, class uncertainty, NMS overlap, candidate count를 추가한다.

## 4.4 표본 설계

| Split | 이미지 수 / seed |
|---|---:|
| Box head train | 5,000 |
| Risk shield train | 15,000 |
| Risk probability calibration | 5,000 |
| Gain ranker train·selection | 5,000 |
| Policy calibration | 15,000 |
| Test | 15,000 |

Incremental failure가 0.2% 수준인 정책을 0.5% 상한 아래에서 안정적으로 인증하려면 8,000보다 10,000∼15,000 calibration 이미지가 유리하다.

후보 threshold family는 Development에서 최대 10개로 축소한다.

## 4.5 실험 행렬

| Risk model | Gain model | 목적 |
|---|---|---|
| v8 object model | 없음 | 현재 기준선 |
| Set risk model | 없음 | Risk representation 효과 |
| v8 risk | Gain ranker | Gain model 단독 효과 |
| Set risk | Gain ranker | 최종 제안 |

추가로 scalar, per-edge, GT oracle을 유지한다.

## 4.6 승급 기준

| 지표 | 기준 |
|---|---:|
| Whole image risk | Scalar 대비 +0.3%p 이내 |
| Incremental upper | 0.5% 이하 |
| Excess | Scalar 대비 7% 이상 감소 |
| F1 | Scalar 대비 1.5% 상대 개선 |
| Rescue | Incremental failure보다 큼 |
| Per-edge coverage | 30% 이상 |
| Seed consistency | 5개 중 4개 이상 같은 방향 |

## 4.7 실제 detector 이전

합성 승급 후 다음 순서로 이동한다.

1. 실제 detector의 frozen proposal과 class를 사용하고 geometry만 수정
2. Matching과 NMS를 고정한 비교
3. NMS 재실행 및 proposal 경쟁 포함
4. 미검출·class error 포함 full detector 평가

현재 Library 보고서에는 실제 KITTI cached proposal 실험과 재현 archive가 기술돼 있다. 원시 archive를 materialize할 수 있으면 frozen-proposal 단계에 우선 사용하고, 반복 개발에 사용된 EVAL cohort는 확증 test가 아니라 개발·외적 타당성 탐색으로 표시한다.

## 4.8 중단 기준

Set risk model의 risk-coverage frontier가 v8 모델보다 개선되지 않거나, oracle 대비 excess gain의 40%도 회복하지 못하면 router 확대를 중단하고 per-edge direct를 최종 geometry 모델로 유지한다.

---

# 5. C: Stable Model Bank + Reversible Preview

## 5.1 v8 진단

Medium tier에서 DR model bank는 mixture-uniform에서 modest한 개선을 보였지만 response-uniform에서는 악화했다. Low-recoverability에서는 모든 기존 후보가 40% safe-completion floor를 통과하지 못했다.

별도 reversible-preview pilot은 medium tier에서:

| Utility | Safe completion | Harm |
|---:|---:|---:|
| 약 0.578 | 약 61.5% | 약 0.44% |

를 보였다. 이는 low-recoverability의 병목이 estimator보다 행동집합에 있음을 보여 준다.

## 5.2 작업 C1: 안정적인 feature-family 선택

Feature bank는 유지한다.

| Family | 입력 |
|---|---|
| B | Bin only |
| D | Diagnostics only |
| BD | Bin + core diagnostics |
| A | 전체 특징과 제한적 interaction |

새 선택 규칙은 두 개의 독립 selection fold에서 동일 family가 선택되고, 두 fold 모두에서 bin-only 대비 paired utility lower bound가 양수일 때만 B에서 이탈한다.

\[
L_1(V_m-V_B)>0,
\quad
L_2(V_m-V_B)>0
\]

조건을 만족하지 못하면 B를 유지한다. 이 규칙은 response-uniform에서 잘못된 family 선택을 줄이는 것이 목적이다.

## 5.3 작업 C2: Reversible preview를 정식 순차 행동으로 편입

행동은 다음 두 단계로 구성한다.

1. 직접 recovery action을 선택하거나 preview를 요청한다.
2. Preview 결과를 본 뒤 세 recovery action 또는 stop을 선택한다.

Preview 결과는 다음 범주를 제공한다.

- expected safe change
- stale state indication
- source-value inconsistency
- tool execution failure
- inconclusive

Preview 자체에도 비용과 false positive·false negative를 부여한다. Perfect preview는 oracle diagnostic으로만 유지한다.

## 5.4 Partial-feedback logging

각 adaptation root에서는 하나의 전체 plan만 실행한다.

```text
Direct action 1
Direct action 2
Direct action 3
Preview → conditional action
Stop
```

모든 plan의 propensity를 양수로 유지하고 IPS, SNIPS, DR을 비교한다. Full-information counterfactual은 diagnostic upper bound다.

## 5.5 실험 행렬

| Stable selection | Preview action | 목적 |
|---|---|---|
| 없음 | 없음 | v8 기준선 |
| 있음 | 없음 | Family 선택 안정화 |
| 없음 | 있음 | 행동집합 확장 효과 |
| 있음 | 있음 | 최종 제안 |

주 분석은 Medium diagnostic tier, budgets 120/480/960에서 수행한다. Weak tier는 정보 부족 민감도, Strong tier는 proxy 과다 민감도로 보고한다.

## 5.6 표본 설계

| Split | Root 수 / seed |
|---|---:|
| Source | 2,400 |
| Target adaptation | 960 |
| Selection fold 1 | 1,500 |
| Selection fold 2 | 1,500 |
| Calibration | 1,500 |
| Test | 5,000 |

Completion frontier는 40%, 50%, 60%로 고정한다. 70%는 low-recoverability에서 구조적으로 어려울 가능성이 높아 참고 frontier로만 둔다.

## 5.7 승급 기준

### Mixture·response primary cells

| 지표 | 기준 |
|---|---:|
| Utility | Bin-only 대비 +0.02 이상 |
| Safe completion | +3%p 이상 |
| Harm upper | 5% 이하 |
| Stable selection | 5개 중 4개 seed에서 같은 방향 |
| Partial/full gain recovery | 80% 이상 |

### Low-recoverability

| 지표 | 기준 |
|---|---:|
| Safe completion lower | 40% 이상 |
| Harm upper | 5% 이하 |
| Utility | 기존 stop 대비 양수, direct-action bank 대비 +0.02 이상 |
| Preview 사용률 | 비용을 포함해 보고, 100% 강제 사용 금지 |

## 5.8 중단 기준

Preview가 medium tier에서도 completion 40% 하한을 통과하지 못하면, 현재 합성 복구 행동으로는 문제를 해결할 수 없다고 판정하고 사람 검토 또는 새로운 rollback action으로 범위를 전환한다.

---

# 6. A-C 통합 조건

A와 C가 각각 standalone 승급 기준을 통과한 경우에만 통합한다.

| A | C | 실행 여부 |
|---|---|---|
| 실패 | 무관 | 통합 금지 |
| 무관 | 실패 | 통합 금지 |
| 통과 | 통과 | 2×2 factorial 실행 |

통합은 다음 네 조건을 동일 root, 동일 hard gate, 동일 총비용 단위에서 비교한다.

| 사전 검증 | 사후 복구 |
|---|---|
| 기존 A | 기존 C |
| v9 A | 기존 C |
| 기존 A | v9 C |
| v9 A | v9 C |

승급 기준:

- 직접 인증 5/5
- Utility +0.03 이상
- Safe completion +5%p 이상
- Harm 비열등 +0.3%p 이내
- 비용 증가 +3% 이내
- 개별 효과와 interaction을 별도 보고

---

# 7. 실행 순서와 작업 패키지

| 순서 | 작업 패키지 | 산출물 | 다음 단계 진입 조건 |
|---:|---|---|---|
| 1 | ABC-Oracle & Router | Oracle ceiling, risk-coverage curve, 2-stage router | Development에서 7% excess 목표 가능성 확인 |
| 2 | A-Evidence Router | State-version signal, reference-anchored router | Content 비악화와 direct 5/5 후보 확보 |
| 3 | PHT-Amplitude Path | Constant→global Pareto path | +0.3%p risk와 7% waste 조건 후보 확보 |
| 4 | C-Stable Bank | Cross-fold stable family selection | Response-uniform 악화 제거 |
| 5 | C-Preview | Sequential preview policy | Low-recovery 40% completion 통과 |
| 6 | External transfer | PHT-LSTM, real detector proposals, agent benchmark | Artifact 확보 시 실행 |
| 7 | A-C integration | 2×2 factorial | A와 C standalone PASS |

---

# 8. v9 Claim Ledger 초안

| Claim | 승인 조건 | 실패 시 허용 문구 |
|---|---|---|
| A가 baseline보다 우수 | 5/5 직접 인증, content 비악화, 완료율·비용 기준 통과 | 새로운 evidence와 reference anchoring을 구현했으나 승급 기준 미달 |
| PHT가 risk-neutral waste 개선 | +0.3%p noninferiority와 7% waste 감소 | 절대 위험 기준 내 비용-risk trade-off만 확인 |
| ABC router가 실용적으로 개선 | 0.5% incremental, 7% excess, 1.5% F1 | 위험을 통제하며 소폭 geometry 개선 |
| C model bank가 shift 전반에 유효 | primary cells 모두 +0.02 utility, +3%p completion | Shift별 성과 방향이 달라 조건부 효과만 확인 |
| Preview가 low-recovery 해결 | 40% completion, 5% harm, 양의 utility | 새로운 행동의 가능성만 진단 |
| A-C 통합 성과 | standalone PASS 후 통합 기준 통과 | 통합 미실행 또는 조건부 파일럿 |

---

# 9. 최종 우선순위

1. **ABC 2단계 router**: 현재 모델 pair에 17.5% excess 감소의 oracle headroom이 있어 성공 가능성과 실용 가치가 가장 높다.
2. **A reference-anchored evidence router**: 행동집합의 oracle headroom이 크지만 새 state evidence가 반드시 필요하다.
3. **PHT amplitude path**: Global head의 큰 비용 이득을 일부 보존하면서 risk noninferiority를 맞출 가능성을 직접 검증한다.
4. **C reversible preview**: low-recoverability는 모델이 아니라 행동집합 문제이므로 새 행동을 정식화한다.
5. **C stable bank selection**: response-uniform의 잘못된 family 선택을 줄인다.
6. **A-C 통합**: standalone 승급 후에만 실행한다.

## 최종 설계 원칙

v9에서는 “더 복잡한 모델”보다 다음 네 질문에 답한다.

1. A: 어떤 새로운 증거가 content와 state 문제를 구분해 주는가?
2. PHT: global head의 어느 강도까지가 risk-neutral한가?
3. ABC: scalar-safe 이미지를 보호하면서 per-edge 이득을 얼마나 회복할 수 있는가?
4. C: 더 좋은 estimator가 필요한가, 아니면 새로운 복구 행동이 필요한가?

이 질문에 대한 답이 독립 calibration과 test 이후에도 유지되는 경우에만 다음 버전으로 승급한다.
