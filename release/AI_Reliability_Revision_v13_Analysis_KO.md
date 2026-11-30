# AI Reliability v13 Bottleneck-Fix 결과 분석

## 종합 판정

| 트랙 | 상태 | 핵심 결과 | 남은 병목 |
|---|---|---|---|
| A receipt-stratified compiler | `CERTIFIED_MODEST_GAIN` | 7/7 직접 인증, harm -0.913%p, 완료율 +1.247%p, 비용 -18.04% | 평균 fallback 3.591%, 최악 seed 6.747% |
| ABC risk-matched allocator | `CERTIFIED_MODEST_GAIN` | 위험 인증 7/7, test 재확인 7/7 | scientific practical gain 0/7 |
| C-Mix label-free adaptation | `CERTIFIED_MODEST_GAIN` | mixture shift 7/7 활성화·인증, 비대상 shift 오활성 0건 | uniform-error 완료율 +2.790%p로 3%p 미달 |
| KITTI proposal audit | Diagnostic only | 같은-class IoU≥0.1 coverage 92.333% | region-recall 0.9 feasible 29.379% |

## 1. A: receipt-stratified branch compiler

### 직접 결과

| 지표 | Service reference | Challenger | 변화 |
|---|---:|---:|---:|
| Harm | 2.162% | 1.250% | -0.913%p |
| 안전 완료율 | 94.944% | 96.191% | +1.247%p |
| 비용 | 2.4279 | 1.9900 | -18.04% |
| Stop | 2.893% | 2.559% | -0.334%p |
| 직접 인증 | 4/7 | 7/7 | 개선 |

Fault별 harm도 감소했습니다. Content 7.285%→4.917%, state 7.247%→4.700%, joint 4.947%→1.456%입니다.

Program 3 receipt stratum은 7/7 qualification을 통과했습니다. 그러나 전체 compiler redirect/fallback 비율은 평균 3.591%, 최악 seed 6.747%로 사전 평균 3%, 최악 seed 5% 한도를 넘었습니다. 따라서 평균 성능과 직접 인증은 강하지만 운영 tail 기준으로는 승급하지 않았습니다. 이 지표는 qualification 후 고정된 program 2→3 같은 계획된 compiler redirect도 fallback으로 계산하므로, 긴급 runtime fallback만의 비율은 아닙니다. 이 의미 차이를 별도 audit에 보존했습니다.

### Receipt 공격 진단

Integrity hardening은 missing, stale, replay, hash mismatch, conflict, partial-tool-failure, unsigned forgery에서 attack-induced harmful commit을 0으로 만들었습니다. 그러나 이는 해당 공격을 독립 cryptographic checker가 완벽히 탐지하고 요청을 100% stop한다는 가정에 의존합니다. Semantic prompt injection은 receipt integrity만으로 탐지되지 않았으며 attack-induced harm은 65.683%였습니다.

## 2. ABC: risk-matched image allocator

| 지표 | Scalar | Allocator candidate | Safety-deployed |
|---|---:|---:|---:|
| Image risk | 4.582% | 3.874% | 3.874% |
| F1 | 0.72696 | 0.73960 | 0.73960 |
| Excess | 0.77864 | 0.72747 | 0.72747 |
| Mean alpha | 0 | 0.884 | 0.884 |

Candidate의 scalar 대비 평균 risk 변화는 -0.709%p, F1 상대 개선은 1.74%, excess 상대 감소는 6.57%입니다. 위험 인증과 양의 효용을 만족한 modest-gain seed에서도 allocator 이득을 보존합니다. 
### 실제 KITTI proposal 진단

COCO-pretrained YOLOv8n을 KITTI CAL 299장에 적용한 diagnostic에서 GT 1,239개 중 같은-class IoU≥0.1 proposal coverage는 92.333%였지만, region recall≥0.9 후보가 존재한 비율은 29.379%뿐이었습니다. Car 40.046%, Pedestrian 28.209%, Cyclist 0.000%입니다. 따라서 실제 데이터의 현재 병목은 allocator보다 candidate envelope입니다. 이 audit은 공식 AP나 v13 allocator 외부 성능이 아닙니다. 또한 CAL label을 사용했으므로 이 split은 해당 pipeline의 untouched confirmatory split으로 재사용할 수 없습니다.

가변 객체 수용 conservative dynamic-programming allocator도 구현했습니다. 20개 이미지 기준 객체 4, 10, 20, 40개에서 각각 0.011, 0.320, 0.930, 2.281초였고 모두 risk budget을 지켰습니다. 이는 engineering scalability 결과이며 성능 claim은 아닙니다.

## 3. C-Mix: label-free shift-gated expert adaptation

| Gate | Utility gain | 완료율 gain | Harm 변화 | 활성·인증 |
|---|---:|---:|---:|---:|
| Perfect | +0.02493 | +3.208%p | +0.000%p | 7/7 |
| Uniform error | +0.02514 | +2.790%p | -0.112%p | 7/7 |
| Difficulty-correlated | +0.03019 | +3.437%p | -0.520%p | 7/7 |

Regime 정답 label은 activation 코드에서 제거했습니다. Observable shift score만으로 mixture shift는 21/21 cell에서 활성화됐고 response/action-context 42개 cell에서는 0회 활성화됐습니다. 다만 partial mixture weight는 모든 활성 cell에서 1.0이 선택돼 부분 활성화의 추가 가치는 확인되지 않았습니다. Uniform-error 완료율 gain은 3%p 기준보다 약 0.210%p 부족했습니다.

## 4. 검증

- 전체 테스트: 277개 통과
- 원시 집계 검증: 1,078개
- 원시 행: 5,467,000개
- 최대 절대 집계 오차: 6.661e-16
- 외부 KITTI audit는 diagnostic only
- 실제 live tool-agent, KITTI-trained correction pipeline, real recovery log 평가는 미완료

## 최종 결론

1. A는 branch 안전성은 7/7로 확보했지만 fallback tail 한도를 해결하지 못했습니다.
2. ABC는 risk-matched 평가와 safety deployment 분리로 modest gain 보존 여부를 명확히 했습니다. 실제 KITTI에서는 candidate feasibility가 첫 병목입니다.
3. C-Mix는 regime-label leakage를 제거하면서 성능을 유지했지만 uniform-error completion 3%p 목표에는 미달했습니다.
4. 세 트랙 모두 내부 합성 성능보다 외부 evidence와 proposal/log 품질이 다음 병목입니다.
