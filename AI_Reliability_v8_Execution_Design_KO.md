# AI Reliability v8 실행 설계

대상: A 에이전트 검증·실행 제어, PHT 단절 강건 경보, ABC 박스 보정, C 원인 조건부 복구, A-C 통합

기준: v7 심층 진단 이후

상태: 구현 전 설계 동결본

## Executive Summary

v8은 새로운 모델을 한꺼번에 추가하는 프로젝트가 아니다. 먼저 v7의 재현성·공정성·인과성 결함을 복구하고, 각 방향의 가장 강한 기준선을 보존한 상태에서 하나의 핵심 변경만 검증한다.

실행 순서는 다음과 같다.

1. v7 패키지를 불변 보존하고 재현성 결함을 별도 repair release에서 수정한다.
2. A, PHT, ABC, C의 데이터 생성, 후보 정책, calibration, test 계약을 새로 동결한다.
3. 각 방향의 standalone 실험을 독립적으로 실행한다.
4. 사전 정의한 승급 기준을 통과한 A와 C만 동일한 실행 의미를 사용하는 통합 simulator에 넣는다.
5. 모든 부정·중립 결과를 보존하고, 합성·시뮬레이션·실제 데이터 범위를 구분한다.

v8의 주 가설은 다음 네 개다.

| 방향 | 주 가설 |
|---|---|
| A | 부분 피드백과 동일 fallback 조건에서, source 결과 이후 조건부 refresh를 선택하는 outcome router가 harm·completion 제약을 유지하며 과검증 비용을 줄일 수 있다. |
| PHT | 비인과적 gate를 제거하고 constant와 global head의 branch별 safety shift를 보존하면, global head의 waste 감소를 새로운 unsafe 증가 없이 유지할 수 있다. |
| ABC | 객체 구조를 보존하는 incremental-risk router가 scalar 대비 새 실패를 제한하면서 per-edge의 excess 감소를 일부 유지할 수 있다. |
| C | cause를 직접 노출하지 않는 겹치는 diagnostics와 partial feedback 조건에서 feature bank가 bin-only 기준선보다 높은 인증 후 utility를 낼 수 있다. |

## 1. 공통 실행 원칙

### 1.1 v7 결과의 지위

v7의 모든 test와 진단 결과는 v8 설계를 만든 개발 근거로 취급한다. 같은 seed, 같은 generator, 같은 public unit을 다시 실행해 얻은 결과는 새로운 확증 결과로 세지 않는다.

v7의 원본 파일, 결과, manifest, hash는 수정하지 않는다. 수정이 필요한 것은 v8-preflight repair release에 복사하여 처리한다.

### 1.2 증거 계층

| 계층 | 용도 | 허용 주장 |
|---|---|---|
| D0 회귀·단위검사 | 수식, 불변식, 파일·집계 일치 | 구현 정확성 |
| D1 개발 실험 | 모델·feature·threshold 선택 | 가설 생성과 후보 축소 |
| D2 동결 확인 실험 | 새 seed와 독립 calibration/test | 합성·시뮬레이션 조건의 성능 |
| D3 외부·실제 환경 | 외부 benchmark, 실제 detector, 새 run-to-failure cohort | 제한된 외적 타당성 |

D1 결과를 D2 또는 D3 성과로 표현하지 않는다.

### 1.3 데이터 분할 계약

각 방향에서 최소 다섯 역할을 분리한다.

| Split | 용도 |
|---|---|
| Train | 예측기와 outcome model 학습 |
| Dev | 후보 구조·hyperparameter·feature 선택 |
| Selection | 유한 후보 중 utility 또는 비용 기준 선택 |
| Calibration | harm·completion·risk 인증 |
| Test | 동결된 최종 정책의 성능 보고 |

Selection과 calibration을 합치지 않는다. Calibration 결과를 보고 모델, feature 또는 threshold grid를 추가하지 않는다.

### 1.4 새 seed와 보호 규칙

v7의 947, 953, 967, 971, 977과 진단용 seed는 전부 개발 자료로 간주한다.

v8 확인 seed는 다음 다섯 개로 동결한다.

- 1201
- 1213
- 1223
- 1231
- 1237

이 seed 목록, generator version, candidate family, metric definition, sample counts를 `protocol_v8.json`에 기록한 뒤 test를 연다.

추가 확인이 필요할 경우 새 seed를 사후 추가하지 않고 v8.1 프로토콜로 분리한다.

### 1.5 공통 보고 지표

모든 정책형 실험은 최소 다음을 함께 보고한다.

- 전체 root당 harm
- 안전 완료율
- stop 또는 abstain 비율
- 실행·검증·복구 비용
- 실행된 요청당 harm
- 위험한 제안 중 수용률
- 직접 후보 인증 여부
- fallback 이후 배포 시스템 인증 여부

직접 모델과 fallback 시스템의 결과를 합쳐 하나의 모델 성능으로 보고하지 않는다.

### 1.6 계산량 회계

다음 항목을 각각 기록한다.

- 독립 root 또는 engine/image 수
- 실제 branch·action·geometry 실행 수
- 모델 fit 수
- calibration candidate 수
- teacher 또는 oracle 평가 수
- CPU/GPU 사용 여부
- wall-clock과 peak memory

같은 root에서 여러 counterfactual을 실행한 결과를 독립 표본으로 세지 않는다.

## 2. Stage 0: 재현성 및 계약 복구

실험을 시작하기 전에 다음을 완료한다.

### 2.1 v7 package repair

1. 누락된 `analysis/correct_agent_reporting.py`와 `analysis/correct_cause_reporting.py`를 포함한다.
2. 깨끗한 임시 디렉터리에서 `python -m unittest discover -s tests -v`를 실행한다.
3. 비어 있지 않은 `test_log.txt`를 저장한다.
4. `verify_v7.py`를 다시 실행해 집계 결과를 확인한다.
5. 새 manifest와 SHA-256을 생성한다.
6. 기존 v7 결과는 변경하지 않고 `v7_repro_repair`로 별도 배포한다.

### 2.2 v8 공통 코드 구조

다음 파일을 새로 만든다.

```text
experiments/agent_control_v8.py
experiments/pht_alarm_v8.py
experiments/box_correction_v8.py
experiments/cause_recovery_v8.py
experiments/integration_v8.py
analysis/v8_metrics.py
analysis/v8_reporting.py
tests/test_agent_v8.py
tests/test_pht_v8.py
tests/test_box_v8.py
tests/test_cause_v8.py
tests/test_integration_v8.py
run_all_v8.py
verify_v8.py
```

v7 모듈은 import 가능한 기준선으로만 사용하고 직접 수정하지 않는다.

### 2.3 공통 실패 상태

모든 runner는 다음 상태를 구분한다.

- `PASS`: 사전 정의한 인증과 성능 조건을 통과
- `CERTIFIED_NO_GAIN`: 안전 인증은 통과했지만 기준선 대비 유용 개선 없음
- `UNCERTIFIED`: 안전 또는 완료 인증 실패
- `INCONCLUSIVE`: 표본 부족으로 결론 불가
- `ENGINEERING_FAILURE`: 실행·파일·환경 오류로 과학적 결과가 아님

과학적 음성 결과와 engineering failure를 섞지 않는다.

## 3. A 실행 설계

### 3.1 v8의 핵심 질문

동일한 branch execution budget과 동일한 fallback 규칙에서, 조건부 source-refresh outcome router가 baseline보다 harm·completion frontier를 개선하는가?

### 3.2 공정성 복구

v7의 비대칭을 제거한다.

| 항목 | v8 규칙 |
|---|---|
| Fallback | 모든 후보가 직접 인증 실패 시 동일한 verify-all, verify-all 실패 시 stop |
| 학습 정보량 | Baseline과 router에 동일한 logged-action budget 제공 |
| Full-information | 별도 oracle diagnostic으로만 사용 |
| 후보 | gate-only, source, state, refresh, source+state, source+refresh, stop 포함 |
| 결과 보고 | direct candidate와 fallback-deployed system을 분리 |

### 3.3 부분 피드백 logging

Train root마다 하나의 실행 프로그램만 선택한다. 프로그램 선택확률은 모두 기록하고 최소 propensity를 둔다.

권장 logging distribution:

| 프로그램 | 최소 확률 |
|---|---:|
| Gate-only | 0.15 |
| Source | 0.15 |
| State | 0.10 |
| Refresh | 0.10 |
| Source+state | 0.15 |
| Source+refresh | 0.15 |
| Stop | 0.05 |
| 탐색 여유 | 0.15 |

실제 분포는 Dev 이전에 고정한다.

Outcome model은 IPS와 doubly robust 추정으로 비교한다. 최종 인증은 IPS/DR 추정값이 아니라 새 calibration root에서 실제 정책을 실행한 이진 결과로 수행한다.

### 3.4 조건부 프로그램

고정 `source+refresh` 대신 다음 state machine을 추가한다.

```text
source_check
  pass    -> commit 또는 state_check
  fail    -> trusted reread 후 commit 또는 refresh
  unknown -> verify_all 또는 stop
```

Refresh 여부는 source 결과와 관측 가능한 freshness mismatch를 본 뒤 결정한다.

### 3.5 Router 후보

| 후보 | 목적 |
|---|---|
| Baseline partial policy | 강한 기준선 |
| Full-information baseline | 정보량 상한 진단 |
| Fixed-program outcome router | v7 구조의 공정 재평가 |
| Conditional router | v8 핵심 후보 |
| Conditional router + reference fallback | 배포 후보 |

Group-specific penalty는 Dev에서 후보 family로만 만든다. Calibration 결과를 보고 penalty를 새로 만들지 않는다.

### 3.6 모델 구조

첫 구현은 작은 모델로 제한한다.

- Harm: logistic regression 또는 calibrated HGB
- Safe completion: logistic regression 또는 calibrated HGB
- Cost: ridge regression

각 프로그램별 outcome model과 공유 trunk 모델을 비교한다. 복잡한 신경망은 이 단계에 넣지 않는다.

### 3.7 인증

관측 그룹 4개에서 다음을 동시에 검사한다.


a. Harm upper bound ≤ 0.06  
b. Safe completion lower bound ≥ 0.88

후보·그룹·지표 전체에 오류예산을 배분한다.

Direct 인증 실패 시 verify-all fallback을 적용하되, direct 결과와 deployed 결과를 각각 저장한다.

### 3.8 평가 행렬

| 축 1 | 축 2 | 목적 |
|---|---|---|
| Baseline bank | Partial feedback | 실사용 기준선 |
| Baseline bank | Full information | 정보량 상한 |
| Conditional bank | Partial feedback | 새 방법의 핵심 |
| Conditional bank | Full information | 모델 오차와 정보 부족 분리 |

각 조합에서 global penalty와 group penalty를 비교하되 후보 수를 동일하게 맞춘다.

### 3.9 A 승급 기준

- Direct certification 5/5 seed
- 전체 harm이 baseline 대비 비열등, 허용 차이 +0.3%p
- 안전 완료율 baseline 대비 최소 +0.5%p 또는 비용 최소 1% 감소
- No-fault에서 복합 검증 사용률 50% 이하
- Content fault harm이 baseline보다 악화되지 않음
- Verify-all fallback 없이도 동일 방향 확인

통과하지 못하면 outcome router는 diagnostic arm으로 남기고 baseline-postcal을 유지한다.

## 4. PHT 실행 설계

### 4.1 v8의 핵심 질문

비인과적 selective gate를 제거하고 branch별 safety shift를 보존했을 때, global head의 synthetic waste 감소가 실제 PHT-LSTM과 engine-disjoint 자료에서도 유지되는가?

### 4.2 폐기할 요소

다음 요소는 v8 주실험에서 제거한다.

- 최종 trajectory 길이의 35%를 사용하는 gate
- `n / total_length` feature
- pair-placement head
- 15개 엔진으로 학습하는 nonlinear public gate
- constant/head 혼합 후 하나의 공통 safety shift 재보정

### 4.3 비교 정책

| 정책 | 설명 |
|---|---|
| Constant | 안전 기준선 |
| Global centered head | v7 효율 후보 |
| Causal trigger gate | 보조 탐색 arm, 사전 자격조건 충족 시에만 최종 비교 |

Gate의 판단 시점은 다음 중 하나로만 정한다.


a. Constant RUL이 threshold + buffer에 도달한 최초 시점  
b. Constant와 head의 예측 차이가 threshold를 넘은 최초 시점

둘 다 현재까지의 관측만 사용한다.

### 4.4 Branch별 shift

Constant와 head는 각각 별도의 calibration shift를 유지한다.


a. `q_constant(t; s_C)`  
b. `q_head(t; s_H)`

Gate가 constant를 고른 엔진은 standalone certified constant path를 그대로 사용한다. Gate 전체 정책은 마지막으로 별도 whole-policy calibration을 수행한다.

### 4.5 Gate 자격조건

Gate를 최종 test에 올리기 전에 Dev에서 다음 조건을 모두 만족해야 한다.

- New-unsafe classifier ROC-AUC ≥ 0.70
- Average precision이 prevalence의 최소 3배
- Waste-difference 예측 상관 ≥ 0.30
- Head 사용률 20%에서 80%
- Constant-safe 엔진의 예상 새 unsafe ≤ 1%

통과하지 못하면 gate는 test에서 제외하고 constant와 global head만 비교한다.

### 4.6 예측기 이전

두 단계로 분리한다.

| 단계 | 예측기 | 목적 |
|---|---|---|
| PHT-1 | 기존 HGBR | v8 로직 회귀 확인 |
| PHT-2 | 원래 3단계 PHT-LSTM 또는 고정 PHT encoder | 방법의 학문적 연결 검증 |

두 예측기를 같은 split에서 동시에 조정하지 않는다. PHT-LSTM 가중치와 전처리는 먼저 동결한다.

### 4.7 데이터

기존 C-MAPSS FD002·FD004는 개발·회귀 확인용으로 남긴다.

확인용 외부 자료는 N-CMAPSS 또는 사용하지 않은 run-to-failure cohort로 구성한다. 엔진 단위로 완전히 분리한다. NASA N-CMAPSS는 실제 비행조건을 반영한 C-MAPSS 기반 synthetic run-to-failure 자료이므로 실제 현장 고장 데이터로 표현하지 않는다.

### 4.8 평가

- Engine-level worst blackout failure
- Mean blackout failure
- Premature-maintenance waste
- Constant-safe → head-unsafe 비율
- Constant-unsafe → head-safe 비율
- Head 사용률
- Calibration pass rate

### 4.9 PHT 승급 기준

- Risk noninferiority upper bound ≤ +0.3%p
- Waste 최소 7% 감소
- 5 seed 중 4 seed 이상 같은 방향
- Constant-safe → new unsafe < 1%
- PHT-LSTM과 외부 cohort 중 최소 하나에서 재현

Gate가 자격조건을 통과하지 못하면 global head와 constant만 남긴다.

## 5. ABC 실행 설계

### 5.1 v8의 핵심 질문

객체 구조를 보존하는 router가 scalar-safe 이미지를 새롭게 실패시키는 incremental risk를 제어하면서 per-edge의 excess 감소를 유지할 수 있는가?

### 5.2 기준선

- Scalar direct
- Per-edge direct

v6 per-edge direct는 주 모델로 유지한다. Minimal-reliable teacher, tail weighting, calibration-aware zeroth-order arm은 v8 주실험에서 제외한다.

### 5.3 Router target

전체 risk가 아니라 다음 사건을 직접 학습한다.


a. Incremental failure: scalar 성공, per-edge 실패  
b. Rescue: scalar 실패, per-edge 성공  
c. Excess gain: per-edge excess - scalar excess

Router의 목표는 scalar 대비 추가 실패를 제한하면서 excess gain을 확보하는 것이다.

### 5.4 Object-structured feature

이미지 평균과 표준편차만 사용하지 않는다.

각 객체마다 다음을 계산한다.

- Confidence
- Uncertainty
- Scale, aspect ratio, position
- 네 edge extent
- Scalar와 per-edge의 네 edge 출력 차이
- Per-edge 출력 분산
- Scalar·per-edge 예상 면적 차이

가변 객체 수에는 다음 aggregation을 사용한다.

- Object-level risk score
- 이미지 score = top-1 또는 top-k maximum
- Permutation-invariant pooling

첫 구현은 object-level classifier와 max pooling으로 제한한다.

### 5.5 Probability calibration

Class-weight balanced score를 확률로 사용하지 않는다.

Train에서 risk model을 학습하고, 별도 calibration split에서 isotonic 또는 sigmoid calibration을 적용한다. AUC, AP, Brier, reliability curve를 모두 보고한다.

### 5.6 정책 family

Threshold family를 Dev 전에 고정한다.


a. Scalar only  
b. Per-edge only  
c. Router threshold 8개  
d. Scalar/per-edge interpolation 3개, 보조 arm

Calibration에서는 각 후보에 대해 다음을 검사한다.

- 전체 image risk
- Incremental failure risk

통과한 후보 중 excess가 가장 낮은 것을 선택한다.

### 5.7 실험 단계

#### ABC-1: 독립 synthetic 확인

v7 generator와 다른 parameter range, object count, asymmetry distribution을 사용한다. v7·진단 seed는 사용하지 않는다.

#### ABC-2: Real frozen proposals

실제 detector의 frozen proposal, class, confidence를 사용한다. 먼저 matching과 NMS 상태를 고정해 box geometry만 평가한다.

#### ABC-3: Full detector pipeline

- 미검출 객체
- Class 오류
- NMS 변화
- Proposal 경쟁
- Count-level recall/AP
- Region metrics

을 모두 포함한다.

### 5.8 ABC 승급 기준

- Scalar 대비 전체 image risk 비증가, 허용 차이 +0.3%p
- Incremental failure upper ≤ 0.5%
- Scalar 대비 excess 최소 7% 감소
- Per-edge 전면 적용의 새 실패를 최소 30% 감소
- F1 scalar 대비 상대 +1.5% 이상
- 실제 frozen-proposal 자료에서 같은 방향

Router가 실패하면 per-edge direct를 유지하고 router는 폐기한다.

## 6. C 실행 설계

### 6.1 v8의 핵심 질문

Cause를 완벽히 노출하지 않는 겹치는 diagnostics와 partial action feedback 조건에서, feature bank가 bin-only 기준선보다 높은 인증 후 utility를 달성하는가?

### 6.2 Diagnostic generator 재설계

Cause별 feature 분포를 의도적으로 겹치게 만든다.

난이도 tier를 세 개로 고정한다.

| Tier | Diagnostics-only cause macro-AUC 목표 |
|---|---:|
| Weak | 0.60 전후 |
| Medium | 0.70 전후 |
| Strong | 0.80 전후 |

Macro-AUC가 0.90을 넘으면 `strong cause proxy`로 별도 라벨링하고 주 결과에서 제외한다.

다음 현실적 결함도 포함한다.

- Missing diagnostics
- Delayed freshness
- Incorrect service status
- Correlated verifier disagreement
- Feature drift

### 6.3 Feature bank

| 모델 | 입력 |
|---|---|
| B | Bin only |
| D | Diagnostics only |
| BD | Bin + core diagnostics |
| A | 전체 feature와 제한된 interaction |

Fit, selection, calibration을 분리한다.

- Fit: 네 모델 학습
- Selection: utility 비교
- Calibration: 실제 harm 인증
- Test: 인증된 모델 중 동결된 선택 규칙 평가

### 6.4 Partial feedback

Adaptation root마다 하나의 action만 실행한다. Logging propensity를 기록한다.

비교 추정기:

- IPS
- Self-normalized IPS
- Doubly robust
- Full-information oracle, 진단 전용

Candidate policy의 최종 calibration은 새 root에서 실제 실행한다.

### 6.5 Completion 기준

Pilot의 80% 같은 상대 floor를 제거한다.

주 평가는 harm ≤ 5% 조건에서 최대 안전 완료율을 비교한다. 추가로 사전 정의한 absolute completion threshold의 frontier를 보고한다.

권장 frontier:

- 0.40
- 0.50
- 0.60
- 0.70

Regime마다 도달 불가능한 threshold는 실패로 기록한다. Threshold를 결과에 맞춰 변경하지 않는다.

### 6.6 어려운 verifier 조건

모델 bank가 모두 실패할 경우에만 새 행동을 추가한다.

우선순위:

1. Reversible preview
2. Trusted state re-read
3. Independent evidence verifier
4. Human review simulator

새 행동은 비용과 자체 오류율을 포함한다.

### 6.7 C 승급 기준

- Medium diagnostic tier에서 B 대비 utility +0.02 이상
- Harm upper ≤ 5%
- Safe completion lower가 B 대비 +3%p 이상
- Partial feedback에서 full-information 성과의 80% 이상 회복
- Strong cause proxy를 제거해도 같은 방향
- Difficulty-correlated 조건에서 stop 최소 10%p 감소 또는 새 행동의 명확한 가치 확인

통과하지 못하면 feature model은 synthetic oracle diagnostic으로만 남기고 bin-only 기준선을 유지한다.

## 7. A-C 통합 설계

통합은 A와 C standalone이 각자 승급 기준을 통과한 뒤에만 실행한다.

### 7.1 동일 실행 의미

Standalone A의 프로그램과 standalone C의 recovery action을 그대로 사용한다. 통합 simulator에서 새 의미를 만들지 않는다.

전체 계획은 다음과 같다.

```text
verification plan
execution attempt
recovery plan
permission gate
final state
```

### 7.2 Privileged 정보 금지

- Cause label 학습 금지
- Cause를 0.90 이상 복원하는 proxy는 주 결과에서 제외
- Integration feature는 standalone에서 사용한 observable log만 허용

### 7.3 2×2 요인 실험

| 사전 검증 | 사후 복구 |
|---|---|
| Old A | Old C |
| New A | Old C |
| Old A | New C |
| New A | New C |

동일 root, 동일 hard permission gate, 동일 총 실행 예산을 사용한다.

### 7.4 Root-level export

통합에서도 반드시 다음을 raw로 저장한다.

- Root ID
- A program
- C action
- 모든 관측 feature
- Harm
- Safe completion
- Cost
- Stop
- Calibration status

Aggregate만 저장하는 방식을 금지한다.

### 7.5 통합 승급 기준

- 4개 조합 모두 동일 fallback 규칙
- New A + New C direct certification 5/5
- Old A + Old C 대비 utility +0.03 이상
- Harm 감소 또는 비열등 +0.3%p
- Safe completion +5%p 이상
- 비용 증가 +3% 이내
- 상호작용 효과와 개별 효과를 분리 보고

## 8. 실행 순서

### Stage 0

- v7 reproducibility repair
- v8 protocol 및 seed 동결
- 공통 metric·fallback·manifest 코드 작성

### Stage 1

- ABC synthetic router
- A 공정성 복구와 conditional router
- PHT constant/global branch calibration
- C overlap diagnostics generator와 partial logging

이 단계에서는 standalone만 실행한다.

### Stage 2

- 각 방향의 Dev 후보 축소
- Selection과 calibration 실행
- 승급 기준 판정

통과하지 못한 방향은 추가 tuning 없이 중단하거나 v8.1 가설로 분리한다.

### Stage 3

- ABC real frozen proposals
- PHT PHT-LSTM 또는 외부 cohort
- A AgentDojo adapter의 offline smoke test
- C 새 행동 pilot

AgentDojo는 untrusted tool data를 포함한 현실적 task와 security case를 제공하지만, 실제 모델/API 없이 환경 adapter만 검증한 경우에는 성능 실험으로 세지 않는다.

### Stage 4

- 승급한 A와 C만 통합
- 2×2 factorial
- Root-level audit

### Stage 5

- Deep validation
- Claim ledger
- Reproducible package
- Negative-result appendix

## 9. 산출물 구조

```text
AI_Reliability_v8/
  protocol/
    protocol_v8.json
    frozen_seeds.json
    claim_ledger.json
  experiments/
    agent_control_v8.py
    pht_alarm_v8.py
    box_correction_v8.py
    cause_recovery_v8.py
    integration_v8.py
  tests/
  results/
    a/
    pht/
    abc/
    c/
    integration/
  reports/
    v8_analysis_ko.md
    v8_methodology.md
    v8_negative_results.md
  audit/
    test_log.txt
    verification.json
    compute_ledger.csv
    manifest.json
    sha256.txt
```

## 10. 최종 의사결정표

| 방향 | 승급 시 | 실패 시 |
|---|---|---|
| A | Conditional partial-feedback router를 주 후보로 채택 | Baseline-postcal과 verify-all 유지 |
| PHT | Global head를 constant reference와 함께 유지 | Constant만 유지 |
| ABC | Incremental-risk router를 scalar/per-edge bank에 추가 | Per-edge direct 단독 유지 |
| C | Feature bank를 partial-feedback recovery로 채택 | Bin-only + cert-aware fallback 유지 |
| 통합 | 실제 standalone 의미의 joint policy 연구로 승급 | A와 C를 독립 프로젝트로 유지 |

## 11. 주장 경계

v8 성공 후에도 다음을 명시한다.

- A와 C는 실제 LLM·외부 도구 평가 전까지 controlled synthetic agent study다.
- PHT는 N-CMAPSS까지 포함해도 simulation-based run-to-failure study다.
- ABC는 real frozen proposal 단계와 full detector 단계의 주장을 분리한다.
- Calibration pass는 후보 간 우월성 검정과 다르다.
- Fallback을 포함한 시스템 성능과 직접 모델 성능을 분리한다.
- 합성 diagnostics 또는 oracle 정보는 배포 성능으로 표현하지 않는다.

## 12. 참고할 외부 기준

- AgentDojo: untrusted tool data와 prompt injection을 포함하는 agent security benchmark
- CaMeL: trusted control flow와 untrusted data flow를 분리하는 system-level defense
- NASA N-CMAPSS: 현실적 비행 조건을 반영한 C-MAPSS 기반 synthetic run-to-failure dataset
- Sequential Conformal Risk Control for Object Detection: detector의 순차 단계와 복수 parameter 위험 제어 기준선

이 외부 방법은 비교·평가의 기준이며, 현재 v8 설계의 성능을 보장하지 않는다.
