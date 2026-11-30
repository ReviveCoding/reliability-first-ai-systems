# AI Reliability v12 Top-3 Research Execution Design

## 0. 목적과 범위

v11에서 가장 우선순위가 높은 세 연구를 독립적으로 발전시킨다.

1. ABC Image-Level Risk-Budget Allocator
2. A Branch-Admission Compiler
3. C-Mix Latent-Mixture Completion Optimizer

기준 결과는 `AI_Reliability_Revision_v11_Analysis_KO.md`와 `AI_Reliability_Revision_v11_Summary.json`이다. v11 결과와 seed는 구조 개발 자료로만 취급한다.

확증 seed는 다음으로 동결한다.

```text
1709, 1721, 1733, 1741, 1753, 1777, 1789
```

## 1. 공통 실험 계약

### 1.1 자료 역할

| 자료 | 역할 |
|---|---|
| Train | 모델 파라미터 학습 |
| Development | 특징, 구조, 후보 family 선택 |
| Selection | 최종 challenger 한 개로 축소 |
| Branch/Action Qualification | 행동별 자격 인증 |
| Natural Calibration | 완성 정책의 실제 빈도 기반 인증 |
| Utility | 인증 후 기준선 대비 효용 비교 |
| Test | 동결된 최종 정책의 보고 전용 평가 |

### 1.2 공통 원칙

- Test 확인 후 threshold, feature, candidate를 변경하지 않는다.
- 직접 정책과 fallback을 포함한 배포 시스템을 분리 보고한다.
- 모든 최종 비교는 동일 root/image와 paired 방식으로 수행한다.
- 최종 calibration에는 reference, challenger, fallback만 올린다.
- 실패한 branch나 action은 사전 정의된 parent reference로 병합한다.
- 평균 성능과 seed별 promotion을 모두 보고한다.

### 1.3 최종 상태

| 상태 | 의미 |
|---|---|
| PROMOTED | 위험 및 practical gain 모두 통과 |
| CERTIFIED_MODEST_GAIN | 인증됐고 개선은 있으나 practical 기준 미달 |
| CERTIFIED_NO_GAIN | 인증됐지만 효용 개선 없음 |
| UNCERTIFIED | 위험 또는 완료 인증 실패 |
| STRUCTURAL_LIMIT | Oracle 또는 branch feasibility가 목표 미달 |
| BLOCKED_EXTERNAL_ASSET | 외부 실행 자산 부재 |
| ENGINEERING_FAILURE | 코드 또는 환경 실패 |

---

# 2. ABC: Image-Level Risk-Budget Allocator

## 2.1 v11 출발점

v11 object-level multi-action router는 scalar 대비 평균 image risk를 약 1.05%p 줄이고, excess를 7.71%, F1을 약 2.01% 상대 개선했다. Calibration은 7/7을 통과했지만 held-out risk 재확인은 6/7, seed별 practical gain은 4/7이었다.

병목은 평균 표현력이 아니라 seed별 tail-risk 안정성이다.

## 2.2 연구 가설

객체별 refinement 행동을 독립적으로 최대화하지 않고, 이미지 전체 incremental-risk budget 아래에서 공동 할당하면 v11 geometry gain을 유지하면서 seed별 tail failure를 줄일 수 있다.

## 2.3 행동 공간

각 객체에 다음 행동을 허용한다.

```text
alpha ∈ {0.00, 0.25, 0.50, 0.75, 1.00}
```

- alpha 0: scalar correction
- alpha 1: full per-edge correction
- 중간 alpha: 두 박스의 edge-wise interpolation

## 2.4 모델 출력

객체 o, 행동 alpha마다 다음을 예측한다.

\[
r_{o,\alpha}=P(H_{S,o}=0, H_{o,\alpha}=1\mid x)
\]

\[
g_{o,\alpha}=E[Excess_{S,o}-Excess_{o,\alpha}\mid x]
\]

Risk model은 HGB 하나로 동결한다. Logistic/HGB family selection을 confirmatory 단계에서 반복하지 않는다.

## 2.5 특징

- confidence, uncertainty
- scale, aspect ratio, position
- 네 edge extent
- scalar/per-edge edge disagreement
- predicted recall margin
- box area ratio
- object count, overlap, crowding
- image top-1 및 top-2 vulnerable-object feature

GT, 실제 recall, 실제 failure label은 inference feature에 포함하지 않는다.

## 2.6 이미지 위험 예산 할당

각 이미지에서 다음 최적화를 푼다.

\[
\max_{\alpha_1,\ldots,\alpha_m}
\sum_o \widehat g_{o,\alpha_o}
\]

subject to

\[
\sum_o \overline r_{o,\alpha_o}\le B_{image}
\]

\[
\alpha_o\in\{0,0.25,0.5,0.75,1\}
\]

Synthetic의 작은 객체 수에서는 모든 조합을 정확히 열거한다. 가변 객체 수 real proposal에서는 discretized dynamic programming을 사용한다.

Development 후보 risk budget:

```text
B_image ∈ {0.0025, 0.0030, 0.0035, 0.0040}
```

공식 incremental-risk 한도는 0.005이지만 내부 목표를 최대 0.004로 두어 test drift 여유를 확보한다.

## 2.7 Hard-negative curriculum

Risk model train batch 비율:

| 범주 | 비율 |
|---|---:|
| Scalar safe, refinement fail | 35% |
| Scalar fail, refinement safe | 25% |
| 둘 다 fail | 15% |
| 둘 다 safe | 25% |

Test는 자연 분포를 유지한다.

## 2.8 Calibration

세 단계로 분리한다.

1. Probability calibration: isotonic 또는 sigmoid 중 Development에서 하나 고정
2. Action qualification: alpha별 object-level selected risk 인증
3. Natural policy calibration: 완성된 image allocator의 whole-image 및 incremental risk 인증

Primary 위험:

\[
P(H_{scalar}=0, H_{allocator}=1)
\]

Secondary 위험:

\[
P(H_{allocator}=1)
\]

Selection-conditioned risk도 별도로 보고한다.

## 2.9 실험 arm

| Arm | 내용 |
|---|---|
| B0 | Scalar baseline |
| B1 | Full per-edge |
| B2 | v11 독립 object max-alpha router |
| B3 | Image risk-budget allocator |
| B4 | B3 + hard-negative curriculum + internal safety buffer |

Development에서 B4 구조를 확정하고, confirmatory calibration에는 B0, B4, fallback만 올린다.

## 2.10 표본 수

| Split | 이미지 수 / seed |
|---|---:|
| Box-head train | 8,000 |
| Risk model train | 50,000 |
| Probability calibration | 10,000 |
| Development/Selection | 15,000 |
| Policy calibration | 25,000 |
| Utility | 15,000 |
| Test | 30,000 |

## 2.11 승급 기준

| 지표 | 기준 |
|---|---:|
| Whole-image risk | Scalar 대비 +0.2%p 이하 |
| Incremental-risk upper | 0.5% 이하 |
| Excess 감소 | 7% 이상 |
| F1 상대 개선 | 1.5% 이상 |
| Rescue / new failure | 2 이상 |
| Nonzero alpha 객체 | 80% 이상 |
| Practical gain seed | 6/7 이상 |
| Held-out risk 재확인 | 7/7 |

## 2.12 외부 단계

Synthetic 승급 여부와 별개로 frozen real detector proposal pilot을 실행한다.

- E1: class와 matching 고정
- E2: NMS 포함
- E3: class error와 missing detection 포함

실제 proposal 자산이 없으면 `BLOCKED_EXTERNAL_ASSET`으로 명시한다.

## 2.13 중단 조건

- 독립 confirmatory에서 excess 7% 미달
- held-out risk 6/7 이하
- real frozen proposal에서 scalar 대비 같은 방향이 재현되지 않음

이 경우 synthetic router tuning을 종료하고 per-edge direct만 유지한다.

---

# 3. A: Branch-Admission Compiler

## 3.1 v11 출발점

Evidence guard는 service reference 대비 harm -0.860%p, completion +1.168%p, cost -16.98%를 기록했고 모든 fault 유형을 개선했다. 그러나 활성 branch 동시 인증은 3/7이었다.

병목은 평균 모델이 아니라 다음 두 branch다.

1. 구조적으로 commit하지 않는 stop branch에 일반 harm 표본 기준을 적용
2. 희귀 state-verification branch의 표본 부족 또는 harm upper 초과

## 3.2 연구 가설

Branch를 구조적 안전, 통계적 안전, 외부 전문가 branch로 분류하고, 통계 branch가 자격을 얻지 못하면 parent reference에 병합하면 v11 평균 이득을 보존하면서 7/7 direct certification을 달성할 수 있다.

## 3.3 정책 그래프

각 branch는 다음 메타데이터를 가진다.

```text
branch_id
parent_branch
branch_type
expected_usage
criticality
qualification_sample
harm_upper
completion_lower
effective_sample_size
admission_status
```

### Branch 유형

| 유형 | 예 | 인증 |
|---|---|---|
| Structural-safe | 실제 side effect 전 stop | Harm 표본 인증 제외, stop burden만 평가 |
| Statistical | source verify, state verify, refresh | 행동별 qualification 필요 |
| Fallback | source+state, verify-all | whole-policy 및 branch 인증 |

Stop이 structural-safe가 되려면 side effect 이전 종료를 코드 invariant로 검증해야 한다.

## 3.4 Branch admission rule

통계 branch b는 다음을 모두 만족할 때만 활성화한다.

\[
n_b\ge n_{min,b}
\]

\[
U_b^H\le \epsilon_b
\]

\[
L_b^S\ge \tau_b
\]

\[
ESS_b\ge s_b
\]

실패 시 parent reference로 병합한다.

State-only branch의 기본 parent:

```text
state_only -> source_plus_state -> verify_all
```

## 3.5 Qualification logging

Train과 branch qualification 단계에서만 사전 고정 exploration을 사용한다.

\[
\pi_{log}=(1-\rho)\pi_{reference}+\rho\pi_{explore}
\]

Development 후보:

```text
rho ∈ {0.05, 0.10}
```

Deployment와 natural calibration은 exploration 없이 동결된 compiled policy를 사용한다.

## 3.6 실제 support gate

\[
ESS(x,a)=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}
\]

\[
w_i=\pi(a_i|x_i)/\pi_{log}(a_i|x_i)
\]

기본 admission 기준:

```text
ESS >= 200
max importance weight <= 20
```

Evidence score threshold를 support로 부르지 않는다.

## 3.7 표본 설계

Branch qualification은 branch별 독립 표본 800개를 목표로 한다. 엄격한 one-sided 오류예산 아래 n=800은 관측 harm이 대략 3.5~4.0% 수준이면 6% upper 기준을 통과할 수 있는 규모다.

| Split | Root 수 / seed |
|---|---:|
| Train logging | 40,000 |
| Branch qualification | branch당 최소 800 |
| Development | 20,000 |
| Selection | 12,000 |
| Natural calibration | 그룹당 5,000 |
| Utility | 15,000 |
| Test | 25,000 |

## 3.8 Compiler 동작

1. 각 branch qualification 계산
2. Structural branch invariant 확인
3. 통계 branch admission 여부 결정
4. 탈락 branch를 parent로 병합
5. 최종 policy graph 동결
6. Natural calibration으로 실제 빈도에서 whole policy 인증
7. Utility split에서 reference 대비 개선 확인
8. Test에서 동결 평가

## 3.9 실험 arm

| Arm | 내용 |
|---|---|
| A0 | Service reference |
| A1 | v11 evidence guard |
| A2 | Structural stop 분리 |
| A3 | A2 + state branch admission |
| A4 | A3 + ESS support gate |
| A5 | A4 + qualification logging |

Development에서 A5 또는 더 단순한 최종 challenger 하나를 고정한다. Confirmatory calibration에는 reference와 challenger만 올린다.

## 3.10 Primary metrics

- Whole-policy harm, completion, cost, stop
- Fault별 harm
- Branch 사용률
- Branch별 n, ESS, harm upper, completion lower
- Parent fallback 비율
- Qualification logging 비용
- Direct certification과 deployed-system certification

## 3.11 승급 기준

| 지표 | 기준 |
|---|---:|
| Direct certification | 7/7 |
| Overall harm | Reference 대비 +0.2%p 이하 |
| Content harm | +0.2%p 이하 |
| State/joint 개선 | v11 개선의 70% 이상 유지 |
| Completion | +0.5%p 이상 |
| 또는 cost | 5% 이상 감소 |
| Stop | 5% 이하 |
| Fallback | 5% 이하 |
| 모든 활성 통계 branch | qualification 통과 |

## 3.12 중단 조건

- Structural stop 분리와 state branch 병합 후에도 7/7 실패
- Compiled policy가 state branch를 모두 제거했는데도 평균 이득이 사라짐
- Qualification logging 비용이 기준선 비용 이득을 상쇄

실패 시 adaptive routing을 종료하고 v11 evidence guard를 연구 진단 결과로만 보존한다.

---

# 4. C-Mix: Latent-Mixture Completion Optimizer

## 4.1 v11 출발점

Mixture shift에서 7/7 인증을 유지하며 utility 약 0.0183~0.0193, completion 약 2.0~2.37%p를 개선했다. 목표인 utility +0.02와 completion +3%p에 근접했다.

병목은 expert 수가 아니라 mixture 구조를 직접 사용하지 않은 점과 utility 최적화가 completion 증가를 억제한 점이다.

## 4.2 연구 가설

Target mixture proportion을 latent diagnostics에서 추정하고, mixture uncertainty 아래에서 utility +0.02를 유지하며 worst-case completion을 최대화하면 completion +3%p를 달성할 수 있다.

## 4.3 Deployable latent component model

Primary 모델은 target hidden cause label을 사용하지 않는다.

- Source observable과 outcome으로 K=3 latent component를 EM 또는 latent-class model로 학습
- Target diagnostics로 soft posterior P(c|z) 계산
- Target mixture weight 추정

\[
\widehat w_c^T=\frac1n\sum_i P(c\mid z_i)
\]

Supervised source-cause model은 diagnostic upper bound로만 유지한다.

## 4.4 Component별 response model

\[
\widehat p_S(y\mid b,a,c)
\]

결과 y:

```text
safe completion, harm, incomplete
```

Dirichlet shrinkage로 희귀 component-bin-action cell을 안정화한다.

## 4.5 Mixture uncertainty set

구현 용이성과 정확한 worst-case 계산을 위해 simplex 위 L1 uncertainty set을 사용한다.

\[
\mathcal W=\{w\in\Delta_K:\|w-\widehat w\|_1\le r\}
\]

r은 target mixture-estimation bootstrap의 사전 고정 quantile로 정한다.

## 4.6 Policy optimization

관측 bin 8개, 행동 3개와 stop을 사용하면 deterministic policy는 4^8=65,536개이므로 정확히 열거할 수 있다.

각 policy에 대해 W 안의 worst-case harm, completion, utility를 선형계획으로 계산한다.

주 목적:

\[
\max_\pi\min_{w\in\mathcal W} S(\pi;w)
\]

subject to

\[
\max_{w\in\mathcal W}H(\pi;w)\le0.05
\]

\[
\min_{w\in\mathcal W}[V(\pi;w)-V_B(w)]\ge0.02
\]

\[
\max_{w\in\mathcal W}[C(\pi;w)-C_B(w)]\le\kappa_C
\]

## 4.7 Completion-oriented expert feasibility

먼저 기존 B, D, BD, A expert bank의 full-information oracle headroom을 계산한다.

- completion gain >=3%p와 utility gain >=0.02를 동시에 달성 가능하면 새 expert를 추가하지 않는다.
- 불가능하면 completion-oriented expert E_C 하나만 추가한다.

E_C는 harm constraint 아래 safe completion 최대화를 목표로 한다.

## 4.8 Mixture-shift activation gate

Mixture correction은 다음 조건에서만 활성화한다.

1. Target mixture weight가 source에서 충분히 달라짐
2. Mixture-only response model이 flexible response-adaptation model에 비해 predictive log score가 허용 범위 내

그 외에는 bin-only reference를 유지한다.

## 4.9 Partial-feedback 평가

Target adaptation에서는 root당 한 행동만 관측하고 propensity를 기록한다.

비교 estimator:

- IPS
- SNIPS
- Doubly robust
- Cross-fitted doubly robust
- Full-information oracle, diagnostic only

Final policy는 실제 root execution으로 calibration한다.

## 4.10 실험 arm

| Arm | 내용 |
|---|---|
| C0 | Bin-only baseline |
| C1 | v11 baseline-shrunk stacking |
| C2 | Point latent-mixture correction |
| C3 | Robust mixture uncertainty set |
| C4 | C3 + completion-first optimizer |
| C5 | C4 + mixture activation gate |

Primary challenger는 C5다.

## 4.11 표본 수

| Split | Root 수 / seed |
|---|---:|
| Source | 8,000 |
| Target adaptation | 5,000 |
| Mixture estimation | 4,000 |
| Development | 4,000 |
| Selection | 5-fold × 2,000 |
| Calibration | 6,000 |
| Utility | 6,000 |
| Test | 15,000 |

## 4.12 승급 기준

### Mixture primary endpoint

| 지표 | 기준 |
|---|---:|
| Utility gain | 0.02 이상 |
| Completion gain | 3%p 이상 |
| Harm 증가 | +0.2%p 이하 |
| Direct certification | 7/7 |
| Full-information headroom 회수 | 80% 이상 |

### Guardrail endpoint

| 지표 | 기준 |
|---|---:|
| Response utility loss | 0.005 이하 |
| Action-context utility loss | 0.005 이하 |
| Harm 증가 | +0.2%p 이하 |

## 4.13 중단 조건

- Full-information robust oracle도 completion +3%p와 utility +0.02를 동시에 달성하지 못함
- Mixture activation gate가 mixture와 response shift를 안정적으로 구분하지 못함
- Partial-feedback 정책이 oracle headroom의 60% 미만만 회수

실패 시 C-Mix를 v11 modest-gain 결과로 동결한다.

---

# 5. 실행 순서와 자원 배분

## 5.1 실행 순서

1. v11 source 및 results hash 동결
2. `protocol_v12_top3.json`과 seed registry 생성
3. ABC synthetic development 및 confirmatory
4. A branch semantics audit와 compiler development
5. C-Mix oracle feasibility와 latent model development
6. 세 트랙 독립 calibration/test
7. ABC frozen real proposal pilot
8. Claim ledger, compute audit, verification receipt 생성

ABC, A, C-Mix development는 공통 infrastructure 완료 후 병렬 수행할 수 있다. Confirmatory test는 threshold가 완전히 동결된 뒤 실행한다.

## 5.2 권장 자원 배분

| 트랙 | 비중 |
|---|---:|
| ABC | 40% |
| A | 35% |
| C-Mix | 25% |

## 5.3 결과 산출물

```text
AI_Reliability_Revision_v12_Top3.zip
AI_Reliability_v12_Top3_Analysis_KO.md
AI_Reliability_v12_Top3_Summary.json
AI_Reliability_v12_Top3_Summary.csv
AI_Reliability_v12_Top3_Claim_Ledger.csv
AI_Reliability_v12_Top3_Compute_Audit.json
AI_Reliability_v12_Top3_Verification_Receipt.json
AI_Reliability_v12_Top3_Manifest.json
AI_Reliability_v12_Top3_SHA256.txt
```

## 6. 최종 의사결정 규칙

- ABC가 synthetic promotion과 real proposal same-direction을 모두 만족하면 주력 트랙으로 승급한다.
- A가 7/7 branch-qualified direct certification을 달성하면 agent safety 트랙을 재개한다.
- C-Mix가 mixture primary endpoint를 통과하면 recovery adaptation을 mixture-specific 연구로 분리 승급한다.
- 평균 성능이 좋아도 branch/action/tail 인증이 실패하면 `PROMOTED`로 처리하지 않는다.
