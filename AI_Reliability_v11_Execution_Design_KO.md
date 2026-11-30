# AI Reliability Revision v11 실행 설계

## 연구 프레임

v11은 Reference-Constrained Selective Intervention을 공통 원칙으로 사용한다.

1. 강한 reference policy를 기본값으로 유지한다.
2. 관측 근거와 support가 충분한 decision point에서만 이탈한다.
3. 선택된 행동별 위험과 완성된 복합 정책의 위험을 각각 보정한다.
4. calibration, utility selection, test를 분리한다.
5. 신규 정책과 fallback을 포함한 배포 시스템을 별도로 보고한다.

## 동결 Seed

- 개발: 1501, 1507, 1511
- 확증: 1601, 1607, 1613, 1621, 1627, 1637, 1657

## A: Reference-First Evidence Guard

- trusted source receipt와 state receipt를 hard contract로 사용한다.
- source receipt가 없으면 refresh-only와 gate-only를 허용하지 않는다.
- 기존 service reference 대비 harm, completion, cost 차이의 ensemble upper/lower bound를 이용한다.
- support가 부족한 상태에서는 reference를 유지한다.
- 관측 그룹과 활성 action branch를 독립적으로 인증한다.

## PHT: Decision-Calibrated Uncertainty Frontier

- constant alarm을 reference로 유지한다.
- amplitude 0.00, 0.10, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00을 비교한다.
- risk-feasible 후보 중 selection waste가 가장 작은 후보를 고정한다.
- constant와 challenger에 독립 safety shift를 사용한다.
- residual quantile 기반 lower-bound shape를 보조 후보로 평가한다.

## ABC: Action-Conditional Selective Refinement

- 객체별 action alpha를 0, 0.25, 0.50, 0.75, 1.00으로 둔다.
- scalar-safe 객체를 unsafe로 바꾸는 incremental failure를 object-action 단위로 학습한다.
- 각 객체에서 위험 threshold를 통과하는 가장 큰 alpha를 선택한다.
- image-level incremental risk, paired whole risk, selected-image risk, action-conditional object risk를 함께 인증한다.

## C-Mix: Baseline-Shrunk Stacking

- B, D, BD, A feature expert를 partial feedback으로 학습한다.
- bin-only reference weight를 최소 0.5로 유지하는 stack만 허용한다.
- cross-fitted DR lower bound가 양수인 challenger만 선택한다.
- mixture shift는 개선 목표, response/action-context는 noninferiority guardrail로 둔다.

## C-Recovery: Oracle-Gated Reversible Recovery

- staged write, post-condition check, rollback, trusted reread, human review를 새 action으로 둔다.
- 학습 전에 observable-bin mixed-policy oracle의 feasibility를 확인한다.
- oracle이 harm 4% 이하와 completion 45% 이상을 동시에 달성하지 못하면 STRUCTURAL_LIMIT으로 종료한다.
- oracle이 통과한 경우 partial-feedback challenger를 독립 인증한다.

## 통합 Gate

A와 C-Recovery가 모두 PROMOTED일 때만 A-C factorial integration을 수행한다.
