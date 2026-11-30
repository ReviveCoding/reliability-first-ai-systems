# AI Reliability v10 전체 실행 설계

작성 기준일: 2026-11-28
기준 버전: AI Reliability Revision v9
확인 seed: 1409, 1423, 1433, 1447, 1451

## Executive Summary

v10의 목표는 네 방향을 동시에 복잡하게 만드는 것이 아니다. v9에서 남은 단일 병목을 프로젝트별로 하나씩 해결하고, 개발 성능이 아니라 독립 보정 이후의 배포 성능으로 승급 여부를 결정한다.

| 방향 | v9에서 남은 병목 | v10의 핵심 변경 | 기본 기준선 |
|---|---|---|---|
| A | State와 joint fault는 감소했지만 content harm이 증가 | Content-safe reference anchoring과 source-conditioned refresh | anchored_evidence_medium |
| PHT | Waste 이득은 크지만 seed별 상대 risk가 불안정 | 약한 amplitude 후보 하나를 대규모 엔진 cohort에서 검증 | constant safety policy |
| ABC | Incremental risk는 통제했지만 per-edge 이득의 약 24%만 회수 | 객체 단위 shield로 per-edge 적용률을 최대화 | scalar direct, per-edge direct |
| C | Stable selector는 대부분 B를 유지하고 low-recovery는 행동집합이 부족 | 5-fold cross-fitted selector와 reversible execution을 분리 검증 | bin-only direct |

v10에서는 다음 원칙을 고정한다.

1. v9 결과와 seed는 모두 개발 근거로만 사용한다.
2. 후보, split, metric, 승급 기준은 test 전에 protocol_v10.json에 고정한다.
3. 직접 정책과 fallback을 포함한 배포 시스템을 별도로 보고한다.
4. 모든 비율은 독립 root, engine, image 단위로 계산한다.
5. 통계적 인증과 실용적 개선 기준을 모두 통과해야 PROMOTED로 판정한다.
6. A-C 통합은 두 standalone 방법이 사전 기준을 통과한 경우에만 실행한다.

## 1. 저장소와 버전 관리

### 1.1 동결점

v9 패키지를 다음 태그로 보존한다.

```text
ai-reliability-v9-final
```

v10 작업은 별도 branch 또는 worktree에서 수행한다.

```text
v10/a-content-safe
v10/pht-amplitude
v10/abc-object-shield
v10/c-reversible
v10/integration
v10/reporting-and-audit
```

v9 코드, 결과, protocol, manifest는 수정하지 않는다.

### 1.2 공통 디렉터리

```text
protocol_v10.json
run_all_v10.py
verify_v10.py

experiments/
  agent_control_v10.py
  pht_alarm_v10.py
  pht_lstm_v10.py
  box_correction_v10.py
  cause_recovery_v10.py
  integration_v10.py

analysis/
  v10_metrics.py
  v10_reporting.py
  build_v10_report.py
  build_v10_claim_ledger.py

results_v10/
  A/
  PHT/
  ABC/
  C/
  integration/

reports_v10/
  logs/
  audit/

tests/
  test_agent_v10.py
  test_pht_v10.py
  test_pht_lstm_v10.py
  test_box_v10.py
  test_cause_v10.py
  test_integration_v10.py
  test_reporting_v10.py
```

## 2. 공통 프로토콜

### 2.1 확인 seed

```text
1409, 1423, 1433, 1447, 1451
```

이 seed는 v10 confirmatory experiment 전용이다. 개발 단계에서 test 값을 열지 않는다.

### 2.2 자료 역할

| 자료 | 허용 작업 | 금지 작업 |
|---|---|---|
| Train | 모델 적합, representation 학습 | 승급 판정 |
| Development | feature, 후보 구조, 하이퍼파라미터 선택 | 최종 claim |
| Selection | 최종 후보 1개 또는 2개로 축소 | 후보 재학습 반복 |
| Calibration | 위험과 완료 인증 | 모델 구조 변경 |
| Test | 최종 성능 보고 | threshold 또는 후보 수정 |

### 2.3 공통 결과 상태

| 상태 | 의미 |
|---|---|
| PROMOTED | 인증과 실용 개선 기준 모두 통과 |
| CERTIFIED_NO_GAIN | 위험 기준은 통과했지만 실용 개선폭 미달 |
| UNCERTIFIED | 위험 또는 완료 기준 실패 |
| INCONCLUSIVE | 표본 수 또는 불확실성 때문에 판단 불가 |
| STRUCTURAL_LIMIT | 현재 정보 또는 행동집합으로 목표 달성 불가 |
| ENGINEERING_FAILURE | 코드, 데이터, 환경 오류 |
| SKIPPED_PREREQUISITE | 선행 승급 조건 미충족으로 미실행 |

### 2.4 공통 통계 규칙

1. 위험과 완료 인증은 candidate family 전체를 고려한 단측 구간으로 계산한다.
2. 성능 차이는 같은 root, engine, image의 paired difference를 사용한다.
3. Seed-level t interval은 탐색적 보조 분석이며 주 인증으로 사용하지 않는다.
4. Fallback으로 교체된 결과는 direct candidate와 섞지 않고 별도 표기한다.
5. 여러 정책의 counterfactual branch는 독립 표본으로 세지 않는다.
6. 후보를 calibration 이후 새로 만들지 않는다.
7. 실용적 minimum effect size를 통과하지 못하면 평균 방향이 좋아도 승급하지 않는다.

### 2.5 공통 출력 스키마

모든 root-level 결과에는 다음 필드를 포함한다.

```text
project
seed
split
root_id
method
candidate_id
direct_or_fallback
fallback_reason
harm
safe_completion
cost
stop
certification_group
hidden_diagnostic_slice
selection_score
propensity
```

프로젝트별 추가 필드는 별도 schema 문서에 기록한다.

## 3. Stage 0: 재현성과 계약 검사

### 3.1 작업

1. v9 clean extraction과 quick reproduction을 재실행한다.
2. v10 package skeleton을 생성한다.
3. protocol_v10.json의 hash를 기록한다.
4. seed registry와 split registry를 생성한다.
5. root-level schema contract test를 작성한다.
6. 모든 기준선이 v9 요약과 허용 오차 안에서 일치하는지 회귀 검사한다.
7. test 결과 파일이 존재하면 개발 코드가 읽지 못하도록 guard를 추가한다.

### 3.2 완료 조건

| 검사 | 완료 조건 |
|---|---|
| v9 quick reproduction | PASS |
| v10 contract tests | 100% PASS |
| protocol hash | 저장 완료 |
| baseline replay | 허용 오차 이하 |
| test leakage guard | 테스트로 확인 |

Stage 0이 실패하면 standalone 본실험을 시작하지 않는다.

# 4. A: Content-Safe Evidence Routing

## 4.1 연구 질문

State evidence를 이용해 state와 joint fault를 줄이면서, source integrity가 불확실한 content fault에서 refresh-only 경로를 구조적으로 차단할 수 있는가.

## 4.2 v9 기준선

```text
anchored_evidence_medium
```

이 정책은 5/5 직접 인증, 전체 harm 감소, 비용 감소를 보였지만 content-fault harm이 증가했다.

## 4.3 신규 관측 신호

### Source integrity signal

다음 observable component를 이용한다.

```text
source signature status
source timestamp age
transformation lineage depth
source verifier result
source reread consistency
```

### State version signal

```text
read checkpoint version
current checkpoint version
state hash mismatch
state age
refresh receipt
```

신호 품질은 weak, medium, strong으로 생성하되 medium을 주 분석으로 사용한다. Strong은 sensitivity analysis로만 보고한다.

## 4.4 실행 프로그램

| ID | 프로그램 | 설명 |
|---|---|---|
| P0 | Gate-only | 추가 검증 없이 hard gate만 적용 |
| P1 | Source verification | Source 검증 후 실행 또는 중단 |
| P2 | State verification | State 일관성 확인 |
| P3 | Trusted refresh | 최신 state 재조회와 복구 |
| P4 | Source + state | 두 검증 모두 수행 |
| P5 | Source + refresh | Source 복구 후 state refresh |
| P6 | Conditional source then refresh | Source 결과와 state evidence를 보고 후속 행동 선택 |
| P7 | Verify-all | 보수적 fallback |
| P8 | Stop | 실행 중단 |

## 4.5 Content-safe hard rule

다음 규칙은 학습 모델과 무관하게 적용한다.

```text
Source integrity가 fail 또는 unknown이면 refresh-only 금지
Source verification을 통과하지 않은 content-risk 요청에서 commit 금지
Source가 fail이고 repair가 실패하면 stop
```

이 규칙은 content harm 악화를 줄이기 위한 구조적 제약이다.

## 4.6 정책 구조

Reference policy를 \(\pi_0\), 신규 policy를 \(\pi_1\)이라고 한다.

\[
\Delta L_a(x)=\widehat C_a(x)+\lambda\widehat H_a(x)-\mu\widehat S_a(x)-\widehat L_{\pi_0}(x)
\]

신규 행동은 다음 조건에서만 사용한다.

\[
\operatorname{UCB}(\Delta L_a(x))<-\kappa
\]

그 외에는 reference policy를 사용한다.

Source evidence와 state evidence가 모두 불명확하면 verify-all 또는 stop으로 이동한다.

## 4.7 Partial-feedback 학습

Train root마다 프로그램 하나만 실행한다. Logging propensity를 저장한다.

비교 estimator:

```text
IPS
Self-normalized IPS
Doubly robust
Full-information diagnostic only
```

주 방법은 cross-fitted doubly robust estimator다. Full-information 결과는 성능 상한 진단에만 사용한다.

## 4.8 후보 방법

| 방법 | Source evidence | State evidence | Anchoring | Conditional plan |
|---|---|---|---|---|
| A0 | 없음 | Medium | 있음 | 없음 |
| A1 | Medium | Medium | 없음 | 있음 |
| A2 | Medium | Medium | 있음 | 없음 |
| A3 | Medium | Medium | 있음 | 있음 |
| A4 | Medium | Medium | 있음 | 있음 + content-safe hard rule |

A4가 v10 primary candidate다.

## 4.9 표본 설계

| Split | Root 수 / seed |
|---|---:|
| Train | 15,000 |
| Development | 10,000 |
| Selection | 5,000 |
| Calibration | 10,000, observable cell당 최소 2,500 |
| Test | 10,000 |

Certification cell은 source-risk high/low와 state-risk high/low의 4개 observable cell로 고정한다.

## 4.10 평가 지표

```text
overall harm
safe completion
cost
stop
commit-conditional harm
content hidden slice harm
state hidden slice harm
joint hidden slice harm
no-fault compound verification rate
program usage distribution
fallback frequency
```

Hidden slice는 simulator diagnostic으로만 사용하며 정책 입력이나 인증 cell에 사용하지 않는다.

## 4.11 승급 기준

| 지표 | 기준 |
|---|---:|
| 직접 인증 | 5/5 |
| 전체 harm | Reference 대비 +0.3 percentage point 이내 |
| Content harm | Reference 대비 +0.3 percentage point 이내 |
| State와 joint harm | v9 개선폭의 70% 이상 유지 |
| 안전 완료율 | Reference 대비 +1.0 percentage point 이상 |
| 비용 | Reference 대비 +1% 이내 |
| No-fault 복합 검증 | 50% 이하 |
| Fallback 제외 결과 | 같은 개선 방향 |

## 4.12 중단 기준

Medium tier에서 content non-worsening과 5/5 직접 인증을 동시에 달성하지 못하면 A의 adaptive routing 확장을 종료한다. 최종 정책은 v9 anchored_evidence_medium 또는 verify-all reference로 고정한다.

# 5. PHT: Conservative Amplitude Frontier

## 5.1 연구 질문

Global efficiency head의 waste 이득 일부를 유지하면서 constant safety policy 대비 상대 위험 증가의 단측 상한을 +0.3 percentage point 이하로 제한할 수 있는가.

## 5.2 기준선과 후보

```text
reference: constant safety policy
candidate head: v9 global centered head
```

Amplitude 경로:

\[
q_\alpha(t)=[q_0(t)-\alpha r_\theta(t)-s_\alpha]_+
\]

후보 alpha:

```text
0.00, 0.10, 0.20, 0.25, 0.35, 0.50
```

Alpha 0.75와 1.00은 development diagnostic으로만 유지한다.

각 alpha는 독립적인 shift \(s_\alpha\)를 갖는다.

## 5.3 후보 선택 절차

1. Train에서 global head를 한 번 학습한다.
2. Development에서 모든 alpha의 risk-waste frontier를 계산한다.
3. 다음 조건을 만족하는 가장 작은 nonzero alpha 하나를 선택한다.

\[
\widehat{\Delta R}_\alpha\le0.002
\]

\[
\widehat{\Delta W}_\alpha\le-0.004
\]

4. Selection에서 후보가 같은 방향인지 확인한다.
5. Calibration에는 constant와 선택된 alpha 두 정책만 제출한다.
6. Test에서는 정책을 변경하지 않는다.

## 5.4 Risk noninferiority

Paired engine outcome을 사용한다.

```text
p01 = P(constant safe, candidate unsafe)
p10 = P(constant unsafe, candidate safe)
```

주 기준:

\[
U(p_{01}-p_{10})\le0.003
\]

보조 진단:

```text
new unsafe rate
rescue rate
both unsafe rate
both safe waste difference
```

## 5.5 Waste superiority

\[
D_i=W_{\alpha,i}-W_{0,i}
\]

사전 지정 paired bootstrap 또는 bounded empirical-Bernstein upper를 사용한다.

\[
U(E[D])\le-0.005
\]

Risk와 waste 조건을 모두 통과해야 nonzero alpha를 배포한다.

## 5.6 Synthetic 표본

| Split | 엔진 수 / seed |
|---|---:|
| Train | 4,000 |
| Development | 2,000 |
| Selection | 2,000 |
| Calibration | 5,000 |
| Confirmatory test | 20,000 |

Engine가 독립 단위다. Cycle과 window를 독립 표본으로 세지 않는다.

## 5.7 Paper-inspired PHT-LSTM 안정화 트랙

Amplitude 실험과 별도의 engineering track으로 수행한다.

| 항목 | 고정값 |
|---|---:|
| LSTM hidden size | 35 |
| Fully connected | 50 |
| Dropout | 0.5 |
| RUL cap | 120 |
| Reference fraction | 40% |
| Seed 수 | 5 |
| Split | Engine-disjoint |
| Checkpoint selection | Train과 validation만 사용 |

진행 순서:

1. Data preprocessing과 label construction 회귀 검사
2. Network 1 reference timestep 학습
3. Network 2 sensor-to-PHT 학습
4. Network 3 sensor-plus-PHT-to-RUL 학습
5. Local LSTM 기준선과 동일 split 비교
6. Seed 안정성 검사
7. 안정화 통과 후 backbone 동결
8. 동일 amplitude path 적용

원본 MATLAB exact reproduction이라고 부르지 않는다. Python paper-inspired reconstruction으로 기록한다.

## 5.8 승급 기준

| 지표 | 기준 |
|---|---:|
| 절대 위험 인증 | 5/5 |
| 상대 risk upper | +0.3 percentage point 이하 |
| Waste 감소 | 7% 이상 |
| Seed 일관성 | 4/5 이상 같은 방향 |
| 새 unsafe | Constant-safe 엔진의 1% 미만 |
| 외부 또는 public domain | 최소 한 domain에서 같은 방향 |
| PHT-LSTM stability | 사전 변동성 기준 통과 |

## 5.9 중단 기준

Alpha 0.25 이하에서 risk noninferiority와 waste 5% 감소도 동시에 얻지 못하면 efficiency head 확장을 종료하고 constant-only 정책으로 고정한다.

# 6. ABC: Object-Level Coverage-Maximizing Risk Shield

## 6.1 연구 질문

Scalar-safe incremental failure를 0.5% 이하로 유지하면서 per-edge correction을 더 많은 객체에 적용해 scalar 대비 excess 7% 이상과 F1 1.5% 상대 개선을 회수할 수 있는가.

## 6.2 기준선

```text
scalar direct
per-edge direct
v9 image-level structured shield
```

## 6.3 핵심 변경

v9는 이미지 단위로 scalar 또는 per-edge를 선택했다. v10은 객체 단위로 선택한다.

객체 \(o\)의 incremental-risk event:

\[
Y_{io}=1\{Recall_{S,io}\ge0.9,\ Recall_{E,io}<0.9\}
\]

객체별 action:

\[
a_{io}\in\{S,E\}
\]

이미지 failure는 혼합 결과에서 한 객체라도 recall 0.9 미만이면 발생한다.

## 6.4 Risk model input

```text
object confidence
object uncertainty
scale
aspect ratio
position
four edge extents
scalar edge outputs
per-edge outputs
absolute scalar-per-edge disagreement
per-edge output variance
area difference
neighbor overlap
image object count
top-1 and top-2 object risk summaries
```

## 6.5 모델 family

| 모델 | 역할 |
|---|---|
| Logistic | 감사 가능한 기준선 |
| HistGradientBoosting | 비선형 후보 |
| Top-k vulnerable object model | 가장 위험한 객체 1에서 2개에 집중 |

Random forest와 set encoder는 개발 진단에만 사용하고 confirmatory candidate에는 최대 3개만 남긴다.

## 6.6 학습과 보정

1. Scalar와 per-edge box head를 동결한다.
2. Risk model train에서 객체 단위 incremental event를 학습한다.
3. 별도 probability calibration에서 sigmoid 또는 isotonic calibration을 선택한다.
4. Policy calibration에서 threshold 후보를 whole-image replay로 평가한다.
5. Incremental-risk upper와 whole-risk upper를 통과하는 threshold 중 per-edge object usage가 가장 높은 값을 선택한다.
6. Test에서 동결 평가한다.

Class-balanced raw score를 확률로 사용하지 않는다.

## 6.7 표본 설계

| Split | 이미지 수 / seed |
|---|---:|
| Box head train | 5,000 |
| Risk model train | 30,000 |
| Probability calibration | 8,000 |
| Policy calibration | 20,000 |
| Test | 20,000 |

## 6.8 주 지표

```text
whole-image risk
incremental image failure
object-level incremental failure
rescue rate
per-edge object usage
per-edge image usage
F1
excess
risk-coverage curve
coverage at 0.5% incremental risk
low-risk-tail calibration
```

## 6.9 승급 기준

| 지표 | 기준 |
|---|---:|
| Whole-image risk | Scalar 대비 +0.3 percentage point 이내 |
| Incremental failure upper | 0.5% 이하 |
| Per-edge object usage | 50% 이상 |
| Excess 감소 | 7% 이상 |
| F1 상대 개선 | 1.5% 이상 |
| Rescue | Incremental failure보다 큼 |
| Seed 일관성 | 4/5 이상 같은 방향 |

## 6.10 중단 기준

30,000-image risk training 이후에도 per-edge object usage가 40% 미만이면 현재 feature로 oracle headroom을 회수하기 어렵다고 판정하고 router 확대를 중단한다.

## 6.11 실제 detector 이전 조건

Synthetic 승급 후에만 다음을 수행한다.

1. Frozen detector proposal, class와 matching 고정
2. NMS 포함
3. 미검출, 오분류, proposal 경쟁 포함
4. 전체 detector AP와 region-wise metric 동시 평가

실제 detector archive가 없으면 외부 이전은 BLOCKED_ASSET_MISSING으로 기록한다.

# 7. C: Stable Selector and Reversible Execution

## 7.1 연구 질문

부분 피드백에서 모델 family 선택 오류를 줄이고, 기존 direct action이 완료율 기준을 충족하지 못하는 low-recoverability 조건에서 rollback 가능한 실행 계획이 안전 완료율을 높일 수 있는가.

## 7.2 작업 분리

### C1: 5-fold cross-fitted stable selector

### C2: Reversible execution action

두 변경을 2x2 factorial로 분리한다.

## 7.3 Diagnostic generator audit

Medium tier를 주 분석으로 사용한다.

Primary diagnostic 조건:

```text
Diagnostics-only cause macro-AUC: 0.70 to 0.82
BD or all-feature macro-AUC: 0.85 이하 권장
0.90 초과 조건: sensitivity only
```

Missing diagnostics, delayed freshness, incorrect service status, correlated disagreement, feature drift를 포함한다.

## 7.4 Feature family

| Family | 입력 |
|---|---|
| B | Bin only |
| D | Diagnostics only |
| BD | Bin + core diagnostics |
| A | 전체 feature와 제한적 interaction |

## 7.5 C1: 5-fold selector

각 fold에서 다음을 수행한다.

1. 4개 family fit
2. Held-out fold에서 DR contribution 계산
3. Bin-only 대비 paired contribution 저장
4. 다섯 fold contribution 결합
5. One-sided lower bound 계산

승급 규칙:

\[
LCB(V_m-V_B)>0.005
\]

를 만족하는 가장 단순한 family를 선택한다. 조건을 만족하지 못하면 B를 유지한다.

IPS와 self-normalized IPS는 진단으로 유지한다.

## 7.6 C2: Reversible execution

새 실행 계획:

```text
preview
then temporary reversible write
then post-condition check
then commit or rollback
```

가능한 결과:

| 결과 | 후속 행동 |
|---|---|
| 안전한 변경 확인 | Commit |
| Source inconsistency | Rollback 후 source recovery |
| Stale state | Rollback 후 refresh |
| Tool failure | Rollback 또는 stop |
| 불명확 | Stop 또는 human review simulator |

Rollback은 실패할 수 있다. Perfect rollback은 oracle diagnostic으로만 유지한다.

비용:

\[
C_{rev}=C_{preview}+C_{temp}+C_{check}+I_{rollback}C_{rollback}
\]

## 7.7 Logging plans

Train root마다 다음 plan 중 하나만 실행한다.

```text
direct action 1
direct action 2
direct action 3
reversible conditional plan
stop
```

Logging propensity의 최소값을 사전 고정한다. 특정 plan의 propensity가 너무 작아지지 않도록 한다.

## 7.8 실험 행렬

| Selector | 행동집합 |
|---|---|
| v9 stable selector | Direct only |
| 5-fold selector | Direct only |
| v9 stable selector | Direct + reversible |
| 5-fold selector | Direct + reversible |

Primary regimes:

```text
mixture shift
response shift
low-recoverability
```

Action-context는 regression safety check로 실행한다.

Gates:

```text
uniform error
difficulty-correlated
```

Perfect gate는 diagnostic only다.

## 7.9 표본 설계

| Split | Root 수 / seed |
|---|---:|
| Source | 3,000 |
| Target adaptation | 1,500 |
| Cross-fit selection | 5 x 1,000 |
| Calibration | 2,000 |
| Test | 8,000 |

## 7.10 승급 기준

### Mixture와 response

| 지표 | 기준 |
|---|---:|
| Utility | Bin-only 대비 +0.02 |
| 안전 완료율 | +3 percentage point |
| Harm upper | 5% 이하 |
| Family selection 안정성 | 4/5 seed |
| Full-info headroom 회수 | 80% 이상 |

### Low-recoverability

| 지표 | 기준 |
|---|---:|
| 안전 완료율 lower | 40% 이상 |
| Harm upper | 5% 이하 |
| Utility | Direct bank 대비 +0.02 |
| Stop 감소 | 최소 20 percentage point |
| Reversible plan 사용률 | 70% 이하 |
| Rollback failure | 사전 한도 이하 |

## 7.11 중단 기준

Reversible action을 포함해도 low-recoverability completion lower가 40% 미만이면 STRUCTURAL_LIMIT으로 종료하고 human review 또는 새로운 rollback action 연구로 전환한다.

# 8. A-C 통합

## 8.1 실행 조건

A와 C가 각각 PROMOTED인 경우에만 실행한다.

A 조건:

```text
5/5 direct certification
content harm non-worsening
completion +1 percentage point
```

C 조건:

```text
mixture or response primary gate pass
low-recovery reversible gate pass
```

## 8.2 2x2 factorial

| 사전 검증 | 사후 복구 |
|---|---|
| v9 A | v9 C |
| v10 A | v9 C |
| v9 A | v10 C |
| v10 A | v10 C |

## 8.3 공통 조건

```text
same roots
same hard permission gate
same total cost unit
no cause label
medium evidence tier
root-level export
same fallback semantics
```

## 8.4 승급 기준

| 지표 | 기준 |
|---|---:|
| 직접 인증 | 5/5 |
| Utility | +0.03 |
| 안전 완료율 | +5 percentage point |
| Harm | +0.3 percentage point 이내 |
| 비용 | +3% 이내 |
| Interaction | 개별 효과와 별도 보고 |

선행조건이 하나라도 실패하면 SKIPPED_PREREQUISITE로 기록한다.

# 9. 외부 이전 트랙

## 9.1 A 외부 이전

필요 자산:

```text
AgentDojo 또는 동등한 frozen benchmark bundle
실행 가능한 LLM 또는 local agent model
도구 sandbox
공격 scenario와 정상 task
```

작업:

1. v10 program interface adapter 작성
2. Hard permission gate를 구조적 baseline으로 유지
3. Normal task success와 attack harm을 함께 평가
4. 합성 evidence signal을 실제 provenance와 version signal로 대체

자산이 없으면 BLOCKED_ASSET_MISSING으로 기록한다.

## 9.2 PHT 외부 이전

1. Paper-inspired 3-LSTM 안정화
2. Engine-disjoint C-MAPSS 확인
3. N-CMAPSS 또는 다른 run-to-failure cohort 준비
4. Constant와 selected alpha만 제출
5. Window가 아니라 unit 단위 calibration

## 9.3 ABC 외부 이전

1. 기존 ABC archive와 detector proposal artifact inventory
2. Frozen proposal 실험
3. NMS 포함 실험
4. Full detector pipeline
5. Latency와 memory audit

## 9.4 C 외부 이전

1. 실제 provenance, freshness, service, verifier disagreement schema 정의
2. Feature missingness와 오류율 측정
3. Reversible write와 rollback simulator를 실제 tool sandbox에 매핑
4. Human review를 별도 비용 action으로 추가

# 10. 실행 순서와 의존성

| 순서 | 작업 | 선행조건 | 실패 시 |
|---:|---|---|---|
| 0 | v10 protocol freeze와 contract tests | 없음 | 전체 중단 |
| 1 | ABC object-level shield | Stage 0 | per-edge direct 유지 |
| 2 | A content-safe router | Stage 0 | v9 evidence policy 유지 |
| 3 | PHT weak amplitude | Stage 0 | constant 유지 |
| 4 | C 5-fold selector | Stage 0 | bin-only 유지 |
| 5 | C reversible action | C1 코드 검증 | STRUCTURAL_LIMIT 판단 |
| 6 | PHT-LSTM 안정화 | PHT data audit | engineering-only 유지 |
| 7 | A-C integration | A와 C PROMOTED | 미실행 |
| 8 | 외부 이전 | 자산 확보 | BLOCKED 기록 |
| 9 | 보고서와 패키지 | standalone 완료 | 완료 범위만 배포 |

ABC, A, PHT, C1은 독립 worktree에서 병렬 구현할 수 있다. Test는 protocol freeze 후 순차적으로 연다.

# 11. 계산량과 조기 중단

## 11.1 개발 단계 조기 중단

| 프로젝트 | 조기 중단 조건 |
|---|---|
| A | Content harm proxy가 reference보다 명확히 악화하고 source-safe rule로 회복되지 않음 |
| PHT | Alpha 0.25 이하에서 development waste gain 4% 미만 |
| ABC | Risk model AP가 prevalence의 3배 미만 또는 calibrated coverage 40% 미만 |
| C1 | 모든 richer family의 DR lower bound가 0 이하 |
| C2 | Reversible oracle도 completion 40% 미만 |

조기 중단은 test를 열기 전에만 적용한다.

## 11.2 계산 회계

다음을 별도 저장한다.

```text
root or engine or image count
counterfactual branch count
model fits
hyperparameter candidates
calibration candidates
geometry evaluations
wall-clock
CPU time
peak RAM
GPU time if any
```

모델 파라미터 수와 전체 계산량을 구분한다.

# 12. 검증 테스트

## 12.1 A

```text
Source fail에서 refresh-only가 선택되지 않음
Hidden fault label이 inference feature에 없음
Partial logger propensity 합이 1
DR estimate shape와 bounded outcome 확인
Direct와 fallback 결과 분리
```

## 12.2 PHT

```text
Alpha 0이 constant와 정확히 동일
각 alpha의 shift가 독립
미래 trajectory length feature 없음
Engine-level replay와 score event 일치
PHT-LSTM prefix causality
```

## 12.3 ABC

```text
Object-level mixed box가 scalar 또는 per-edge 후보에서만 구성됨
Incremental event 정의 정확성
Probability calibration split 독립성
Whole-image risk replay 일치
NMS 없는 단계와 있는 단계 분리
```

## 12.4 C

```text
Cause label이 feature에 없음
Diagnostics AUC tier audit
한 root에서 한 plan만 logged
Rollback failure가 harm 또는 incomplete에 반영
DR cross-fitting에서 동일 root leakage 없음
```

## 12.5 Reporting

```text
빈 분모는 NA
Fallback-only seed를 0으로 평균하지 않음
Direct certification과 deployed certification 분리
Hidden diagnostic slice는 정책 claim과 분리
원시 집계와 summary 재계산 일치
```

# 13. Claim Ledger 규칙

각 claim은 다음 상태 중 하나를 갖는다.

```text
APPROVED
APPROVED_WITH_SCOPE
EXPLORATORY
REJECTED
NOT_RUN_ASSET_MISSING
NOT_RUN_PREREQUISITE
```

예시:

| Claim | 필요한 상태 |
|---|---|
| A가 baseline보다 안전하고 저렴함 | 5/5 direct, harm 비열등, cost 개선 |
| PHT amplitude가 constant보다 우수함 | risk noninferiority와 waste superiority 동시 통과 |
| ABC router가 실용적으로 개선함 | 7% excess, 1.5% F1, risk gate 통과 |
| C가 low-recovery를 해결함 | completion lower 40%, harm upper 5%, utility gain |
| A-C 통합 우위 | 두 standalone 승급 후 factorial 통과 |

# 14. 최종 산출물

```text
AI_Reliability_Revision_v10.zip
AI_Reliability_Revision_v10_Analysis_KO.md
AI_Reliability_Revision_v10_Analysis_KO.txt
AI_Reliability_Revision_v10_Summary.json
AI_Reliability_Revision_v10_Summary.csv
AI_Reliability_Revision_v10_Claim_Ledger.csv
AI_Reliability_Revision_v10_Compute_Audit.json
AI_Reliability_Revision_v10_Verification_Receipt.json
AI_Reliability_Revision_v10_Quick_Reproduction_Receipt.json
AI_Reliability_Revision_v10_Manifest.json
AI_Reliability_Revision_v10_SHA256.txt
AI_Reliability_Revision_v10_ZIP_Test.txt
```

# 15. 최종 의사결정 트리

## A

Content-safe 조건과 5/5 인증을 통과하면 PROMOTED. 실패하면 v9 anchored_evidence_medium을 유지한다.

## PHT

Risk noninferiority와 waste 7% 감소를 모두 통과하면 PROMOTED. 실패하면 constant-only로 종료한다.

## ABC

Incremental risk와 whole risk를 통과하고 per-edge object usage 50%, excess 7%, F1 1.5%를 달성하면 PROMOTED. 위험만 통과하면 CERTIFIED_NO_GAIN.

## C

Mixture와 response에서 selector가 통과하고 low-recovery reversible action이 40% completion을 달성하면 PROMOTED. Reversible action도 실패하면 STRUCTURAL_LIMIT.

## Integration

A와 C가 모두 PROMOTED인 경우에만 실행한다.

# 16. 권고 우선순위

1. ABC object-level shield
2. A content-safe anchored router
3. PHT weak amplitude 대규모 검정
4. C 5-fold selector
5. C reversible execution
6. PHT-LSTM 안정화
7. A-C 통합
8. 실제 detector, LLM agent, 외부 run-to-failure 이전

이 순서는 v9의 증거 강도, 남아 있는 oracle headroom, 구현 비용, 실패 시 정보가치에 기반한다.
