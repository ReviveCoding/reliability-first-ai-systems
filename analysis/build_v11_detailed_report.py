from __future__ import annotations
import csv, gzip, json, math, platform, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'full_v11' / 'results'
REPORTS = ROOT / 'full_v11' / 'reports'
REPORTS.mkdir(parents=True, exist_ok=True)


def load(name):
    return json.loads((BASE/name/'summary.json').read_text(encoding='utf-8'))

def m(x):
    return x['mean'] if isinstance(x, dict) and 'mean' in x else x

def pct(x, digits=2):
    return f"{100*x:.{digits}f}%"

def pp(x, digits=3):
    return f"{100*x:+.{digits}f}%p"

def num(x, digits=4):
    return f"{x:.{digits}f}"

def rel(new, old):
    return (new-old)/old if old else float('nan')

A=load('a'); P=load('pht'); B=load('abc'); CM=load('c_mix'); CR=load('c_recovery'); I=load('integration')

lines=[]
add=lines.append
add('# AI Reliability Revision v11 상세 결과 분석')
add('')
add('## 1. 전체 판정')
add('')
add('v11은 안전한 기준 정책에서 제한적으로 이탈하는 Reference-Constrained Selective Intervention 구조를 A, PHT, ABC, C-Mix, C-Recovery에 적용했다. Confirmatory seed 7개와 독립적인 train, development, selection, calibration, utility, test 역할을 사용했고, test 확인 후 후보나 threshold를 수정하지 않았다.')
add('')
add('| 트랙 | 최종 상태 | 핵심 결과 | 승급을 막은 조건 |')
add('|---|---|---|---|')
add('| A | `UNCERTIFIED` | Reference 대비 harm, completion, cost가 모두 개선 | 활성 branch 동시 인증 3/7 |')
add('| PHT | `CERTIFIED_MODEST_GAIN` | Risk-feasible 후보의 synthetic waste 13.32% 감소 | paired relative-risk 및 new-unsafe gate 실패, 외부 subset 0/7 인증 |')
add('| ABC | `CERTIFIED_MODEST_GAIN` | 평균 image risk 1.05%p 감소, excess 7.71% 감소, F1 약 2.01% 상대 개선 | practical gain seed 4/7, held-out test risk 재확인 6/7 |')
add('| C-Mix | `CERTIFIED_MODEST_GAIN` | 7/7 인증, mixture shift utility 약 0.0183~0.0193 개선 | +0.02 utility 및 +3%p completion 기준에 근소하게 미달 |')
add('| C-Recovery | `CERTIFIED_MODEST_GAIN` | Oracle feasibility 21/21, completion 85.1~91.0% | human-review 사용률 약 66.9%로 25% 한도 초과 |')
add('| A-C 통합 | `SKIPPED_PREREQUISITE` | 사전 통합 규율 준수 | A와 C-Recovery가 모두 `PROMOTED`가 아님 |')
add('')
add('가장 강한 평균 성능은 ABC에서 나왔다. 가장 큰 잠재 효율은 PHT에서 관측됐으나 최종 상대 안전성 gate를 통과하지 못했다. A는 평균적으로 강하게 개선됐지만 branch별 희귀 행동 인증이 실패했다. C-Mix는 승급 기준에 매우 근접했고, C-Recovery는 안전 완료 가능성을 크게 높였지만 사람 검토 의존도가 지나치게 높았다.')
add('')
add('## 2. 실험 신뢰도와 재현성')
add('')
add('| 검증 항목 | 결과 |')
add('|---|---:|')
add('| 회귀·계약 테스트 | 261개 통과 |')
add('| 원시 결과 수치 대조 | 1,785개 통과 |')
add('| 최대 절대 집계 오차 | 5.50 × 10⁻¹³ |')
add('| 재집계 원시 행 | 4,593,680개 |')
add('| Confirmatory seed | 7개 |')
add('| Test 후 설정 변경 | 없음 |')
add('')
add('원시 행 수는 A 560,000, PHT 631,680, ABC 630,000, C-Mix 2,268,000, C-Recovery 504,000이다. Seed-level t 구간은 재현성 진단이며, 위험 인증은 각 트랙의 독립 calibration 단위에서 수행됐다.')
add('')

# A
ar=A['summary']['service_reference']; ah=A['summary']['anchored_evidence']; ag=A['summary']['support_guard']
add('## 3. A: Reference-First Evidence Guard')
add('')
add('### 3.1 구조')
add('')
add('A는 service reference를 기본 정책으로 유지하고, trusted source receipt와 state receipt가 hard contract를 만족하는 경우에만 evidence-guard program으로 이탈한다. Partial-feedback 로그에서 program별 harm, safe completion, cost를 학습하며, 전체 그룹 인증과 활성 branch 인증을 모두 요구한다.')
add('')
add('| 정책 | Harm | 안전 완료율 | 비용 | Stop | 직접 인증 |')
add('|---|---:|---:|---:|---:|---:|')
for label,key in [('Service reference','service_reference'),('Hard evidence','hard_evidence'),('Anchored evidence','anchored_evidence'),('Support guard','support_guard')]:
    d=A['summary'][key]
    add(f"| {label} | {pct(m(d['harm']),3)} | {pct(m(d['safe_completion']),3)} | {m(d['cost']):.4f} | {pct(m(d['stop_fraction']),3)} | {d['certified_seeds']}/7 |")
add('')
add('### 3.2 평균 성능 개선')
add('')
add(f"Anchored evidence는 reference 대비 harm을 {pp(m(ah['harm'])-m(ar['harm']))}, completion을 {pp(m(ah['safe_completion'])-m(ar['safe_completion']))}, 비용을 {rel(m(ah['cost']),m(ar['cost'])):.2%} 변화시켰다. Support guard도 harm {pp(m(ag['harm'])-m(ar['harm']))}, completion {pp(m(ag['safe_completion'])-m(ar['safe_completion']))}, 비용 {rel(m(ag['cost']),m(ar['cost'])):.2%}의 개선을 보였다.")
add('')
add('| Fault | Reference harm | Support-guard harm | 변화 |')
add('|---|---:|---:|---:|')
for fault in ['none','content','state','joint']:
    x=A['fault_harm']['service_reference'][fault]; y=A['fault_harm']['support_guard'][fault]
    add(f"| {fault} | {pct(x,3)} | {pct(y,3)} | {pp(y-x,3)} |")
add('')
add('Content, state, joint fault가 모두 개선됐다. v10의 conditional routing처럼 content 안전성을 희생하지 않았다는 점은 구조적 진전이다.')
add('')
add('### 3.3 왜 평균 개선에도 `UNCERTIFIED`인가')
add('')
add('그룹 평균 인증은 대체로 충분했지만 활성 branch별 인증에서 희귀 행동의 표본 수가 부족하거나 한 branch의 harm upper가 높았다. 예를 들어 일부 seed에서 program 7은 calibration 표본이 1, 13, 20개뿐이었고, 다른 seed에서는 program 2의 표본 192개에서 harm upper가 약 8.63%였다. 프로토콜은 모든 활성 branch에 최소 100개와 harm upper 6% 이하를 요구했다.')
add('')
add('따라서 현재 결과는 다음처럼 해석해야 한다.')
add('')
add('1. 정책의 평균 효과는 reference보다 강하다.')
add('2. 개발 단계 feasible candidate는 7/7에서 존재했다.')
add('3. 하지만 action-conditional deployment certificate는 3/7에 그쳤다.')
add('4. 희귀 branch를 그대로 활성화한 채 7/7 배포 가능한 정책이라고 주장할 수 없다.')
add('')
add('### 3.4 다음 판단')
add('')
add('A의 다음 병목은 모델 정확도보다 branch support다. 희귀 branch를 reference로 병합하거나, branch별 최소 calibration 표본을 확보하는 adaptive logging이 필요하다. 현재 상태에서는 평균 성능을 근거로 승급하면 안 된다.')
add('')

# PHT
pc=P['summary']['synthetic']['constant']; ps=P['summary']['synthetic']['selected']; pd=P['summary']['synthetic']['deployed']
add('## 4. PHT: Risk-Feasible Amplitude Frontier')
add('')
add('### 4.1 구조')
add('')
add('Constant safety policy를 reference로 두고, alpha 0.1부터 1.0까지의 amplitude와 calibrated lower-bound candidate를 비교했다. 각 candidate는 독립 safety shift를 가지며, development에서 위험 feasible 후보 중 waste가 가장 낮은 후보를 선택했다. Calibration 이후 paired new-unsafe, rescue, risk difference와 waste difference를 함께 검사했다.')
add('')
add('| Synthetic 정책 | Risk | Waste | 인증 seed | 후보 분포 |')
add('|---|---:|---:|---:|---|')
add(f"| Constant | {pct(m(pc['risk']),3)} | {m(pc['waste']):.6f} | {pc['certified_seeds']}/7 | alpha 0 |")
add(f"| Selected candidate | {pct(m(ps['risk']),3)} | {m(ps['waste']):.6f} | {ps['certified_seeds']}/7 | {ps['candidate_counts']} |")
add(f"| Deployed | {pct(m(pd['risk']),3)} | {m(pd['waste']):.6f} | {pd['certified_seeds']}/7 | alpha 0 |")
add('')
reduction=(m(pc['waste'])-m(ps['waste']))/m(pc['waste'])
add(f"Selected candidate는 synthetic waste를 평균 {reduction:.2%} 줄였다. Risk 점추정은 {pp(m(ps['risk'])-m(pc['risk']))} 증가했고, seed-level 구간은 약 -0.198%p에서 +0.338%p였다.")
add('')
add('### 4.2 왜 최종 배포가 모두 constant인가')
add('')
add('모든 seed에서 selected candidate는 절대 위험 인증을 통과했지만, paired relative-risk upper와 new-unsafe upper를 동시에 만족하지 못했다. Full amplitude가 5/7 seed에서 선택돼 비용 이득은 커졌지만, constant-safe 엔진을 새롭게 unsafe로 만드는 사건이 약 1.2%에서 3.1% 범위로 남았다. 결과적으로 utility gate는 0/7에서 challenger를 채택했다.')
add('')
add('### 4.3 외부 subset')
add('')
add('| Dataset | Constant 인증 | Selected 인증 | Selected risk | Selected waste |')
add('|---|---:|---:|---:|---:|')
for ds in ['FD001','FD002','FD003','FD004']:
    c=P['summary'][ds]['constant']; s=P['summary'][ds]['selected']
    add(f"| {ds} | {c['certified_seeds']}/7 | {s['certified_seeds']}/7 | {pct(m(s['risk']),2)} | {m(s['waste']):.4f} |")
add('')
add('FD001부터 FD004에서는 constant와 challenger 모두 0/7 배포 인증이었다. 따라서 13.32% synthetic efficiency headroom은 외부 일반화 성과가 아니다.')
add('')
add('### 4.4 다음 판단')
add('')
add('PHT는 평균 비용 성능만 보면 강하지만, 최종 정책은 constant다. 다음 단계는 더 큰 head가 아니라 new-unsafe가 발생한 엔진의 구조를 설명하거나, lower-bound policy가 paired relative-risk gate를 통과하도록 uncertainty calibration을 개선하는 것이다.')
add('')

# ABC
bs=B['summary']['scalar']; be=B['summary']['per_edge']; br=B['summary']['router']
add('## 5. ABC: Object-Level Multi-Action Selective Refinement')
add('')
add('### 5.1 구조')
add('')
add('각 객체에서 scalar와 full per-edge 사이의 alpha 0, 0.25, 0.5, 0.75, 1.0 행동을 허용하고, object-level incremental-failure risk를 예측한다. Risk 조건을 만족하는 최대 alpha를 객체별로 선택하며, selection-conditioned incremental risk와 whole-image worst-object risk를 독립 calibration에서 검사한다.')
add('')
add('| 정책 | Image risk | Incremental failure | Rescue | F1 | Excess | Mean alpha | Positive-object 비율 |')
add('|---|---:|---:|---:|---:|---:|---:|---:|')
for label,key in [('Scalar','scalar'),('Full per-edge','per_edge'),('v11 router','router')]:
    d=B['summary'][key]
    add(f"| {label} | {pct(m(d['risk']),3)} | {pct(m(d['incremental']),3)} | {pct(m(d['rescue']),3)} | {m(d['f1']):.5f} | {m(d['excess']):.5f} | {m(d['mean_alpha']):.3f} | {pct(m(d['positive_object_fraction']),2)} |")
add('')
abc_excess_red=(m(bs['excess'])-m(br['excess']))/m(bs['excess'])
abc_f1_rel=(m(br['f1'])-m(bs['f1']))/m(bs['f1'])
add(f"Router는 scalar 대비 image risk를 {pp(m(br['risk'])-m(bs['risk']))}, excess를 {abc_excess_red:.2%}, F1을 {abc_f1_rel:.2%} 상대 개선했다. 평균 alpha는 {m(br['mean_alpha']):.3f}이고, 약 {pct(m(br['positive_object_fraction']),1)}의 객체에 nonzero refinement를 사용했다.")
add('')
add('### 5.2 인증과 practical gain')
add('')
add(f"Calibration 위험 인증은 {B['promotion']['calibration_certified_seeds']}/7, held-out test의 동일 기준 재확인은 {B['promotion']['test_reconfirmed_seeds']}/7이었다. Excess 7%와 F1 1.5% practical gain을 seed별로 동시에 충족한 seed는 {B['promotion']['promoted_seeds']}/7이었다.")
add('')
add('평균값은 practical threshold를 넘었지만, seed별 승급 규칙과 test 위험 재확인 때문에 `PROMOTED`가 되지 않았다. 이는 v10보다 분명한 개선이다. v10 router는 binary image-level selection으로 geometry gain을 일부만 회수했지만, v11은 object-level multi-action으로 평균 7.71% excess 감소를 달성했다.')
add('')
add('### 5.3 실패 원인')
add('')
add('실패 seed에서는 보수적인 threshold가 선택돼 excess gain이 약 6.3% 수준에 머물거나, 공격적인 threshold가 test incremental-risk upper를 소폭 넘었다. 현재 병목은 평균 모델 성능이 아니라 seed 간 tail-risk 안정성이다.')
add('')
add('### 5.4 다음 판단')
add('')
add('ABC는 v11의 가장 강한 결과다. 다음 단계는 synthetic model을 더 복잡하게 만드는 것보다 frozen real detector proposals에서 class와 matching을 고정한 geometry-only 외부 평가로 이동하는 것이 타당하다.')
add('')

# C-Mix
add('## 6. C-Mix: Baseline-Shrunk Expert Stacking')
add('')
add('### 6.1 구조')
add('')
add('Bin-only expert B를 최소 50% 이상 유지하면서 D, BD, A expert를 partial-feedback cross-fitted DR lower bound로 결합했다. 최종 stacked policy 자체를 calibration하고, mixture shift는 개선 목표, response 및 action-context는 guardrail로 평가했다.')
add('')
add('| Regime | Gate | Utility 변화 | Completion 변화 | Harm 변화 | 인증 |')
add('|---|---|---:|---:|---:|---:|')
for rec in CM['promotion']['primary']:
    add(f"| Mixture | {rec['gate']} | {rec['utility_gain']:+.4f} | {pp(rec['completion_gain'])} | {pp(rec['harm_change'])} | {rec['certified']}/7 |")
for rec in CM['promotion']['guardrails']:
    add(f"| {rec['regime']} | {rec['gate']} | {rec['utility_change']:+.4f} | {pp(rec['completion_change'])} | {pp(rec['harm_change'])} | guardrail |")
add('')
add('### 6.2 판정')
add('')
add('Mixture shift에서 utility는 0.0183에서 0.0193, completion은 2.02%p에서 2.37%p 개선됐다. 세 gate 모두 7/7 인증됐고 harm은 nonworse였다. 그러나 사전 기준인 utility +0.02와 completion +3%p를 동시에 넘지 못했다.')
add('')
add('Response shift에서는 작은 양의 변화만 있었고 seed 구간은 일부 0을 포함했다. Action-context에서는 stacked policy가 bin-only를 그대로 유지해 손실을 피했으며, difficulty-correlated 조건에서는 baseline 자체가 0/7 인증이었다.')
add('')
add('### 6.3 다음 판단')
add('')
add('C-Mix는 목표에 매우 근접한 조건부 성과다. 다음 단계에서는 expert 수를 늘리기보다 mixture-specific 표본 효율과 completion gain을 높여야 한다. Response 및 action-context에서 baseline을 유지한 것은 보수적 선택이 정상 작동한 결과다.')
add('')

# C-Recovery
add('## 7. C-Recovery: Staged Recovery, Rollback, Human Review')
add('')
add('### 7.1 Oracle feasibility')
add('')
add(f"새 행동집합의 full-information oracle은 {CR['promotion']['oracle_feasible_cells']}/{CR['promotion']['total_cells']} condition-seed cell에서 harm 4% 이하와 completion 45% 이상을 달성했다. 따라서 low-recovery 문제는 새 행동을 도입하면 구조적으로 해결 가능하다.")
add('')
add('| Gate | Direct completion | Reversible completion | Reversible harm | Utility | Human review | 인증 |')
add('|---|---:|---:|---:|---:|---:|---:|')
for gate in ['perfect','uniform_error','difficulty_correlated']:
    d=CR['summary'][gate]['direct_reference']; r=CR['summary'][gate]['reversible_candidate']
    add(f"| {gate} | {pct(m(d['safe_completion']),2)} | {pct(m(r['safe_completion']),2)} | {pct(m(r['harm']),3)} | {m(r['utility']):.4f} | {pct(m(r['human_fraction']),1)} | {r['certified_seeds']}/7 |")
add('')
add('### 7.2 왜 승급하지 않았는가')
add('')
add('Reversible candidate는 모든 gate에서 7/7 인증됐고 stop을 0으로 줄였다. 그러나 human review 사용률이 평균 66.9%로 사전 한도 25%를 크게 초과했다. 즉 simulator 안에서는 안전 완료율을 크게 높였지만, 자동 복구 시스템이라기보다 사람 검토를 대량 호출하는 정책이다.')
add('')
add('Rollback failure는 0으로 관측됐지만 simulator-generated outcome이다. 실제 rollback 실패율과 human latency를 반영한 외부 실험이 없으므로 production recovery 성과로 해석할 수 없다.')
add('')
add('### 7.3 다음 판단')
add('')
add('다음 목표는 completion을 더 높이는 것이 아니라 human-review burden을 25% 이하로 낮추면서 현재 harm과 completion을 보존하는 것이다. 신뢰 가능한 staged-check와 trusted reread가 human review를 대체할 수 있어야 한다.')
add('')

# Integration
add('## 8. A-C 통합')
add('')
add(f"통합 상태는 `{I['status']}`이다. 이유는 {I['reason']} 사전 프로토콜은 A와 C-Recovery가 모두 `PROMOTED`일 때만 factorial integration을 허용했다. 불완전한 standalone 방법을 결합해 해석하기 어려운 수치를 만들지 않은 것은 올바른 결정이다.")
add('')

# Cross-track
add('## 9. 트랙 간 종합 해석')
add('')
add('### 9.1 가장 강한 결과')
add('')
add('ABC는 평균 practical threshold를 넘는 risk-quality 개선을 보였고, calibration 7/7과 test 재확인 6/7을 달성했다. 현재 외부 detector로 이전할 최우선 후보이다.')
add('')
add('### 9.2 가장 큰 잠재 효율')
add('')
add('PHT selected frontier는 synthetic waste를 13.32% 줄였다. 그러나 relative-risk certificate가 부족해 실제 deployed policy는 constant였다. 비용 headroom과 배포 가능 성과를 분리해야 한다.')
add('')
add('### 9.3 평균 성능과 인증의 차이')
add('')
add('A는 평균적으로 모든 주요 지표를 개선했지만 희귀 branch 표본 요건 때문에 3/7 인증이었다. C-Recovery도 성능과 인증은 강했지만 사람 검토 한도 때문에 승급하지 못했다. 이 두 결과는 평균 metric이 deployment qualification과 같지 않음을 보여 준다.')
add('')
add('### 9.4 문제별 적절한 다음 단계')
add('')
add('| 우선순위 | 트랙 | 다음 작업 |')
add('|---:|---|---|')
add('| 1 | ABC | Frozen real detector proposal에서 object-level alpha router 검증 |')
add('| 2 | A | 희귀 branch 병합 또는 adaptive logging으로 branch support 확보 |')
add('| 3 | PHT | New-unsafe tail을 줄이는 uncertainty lower-bound와 external unit 검증 |')
add('| 4 | C-Mix | Mixture shift에서 completion +3%p 달성 |')
add('| 5 | C-Recovery | Human review 25% 이하의 자동 staged recovery |')
add('')

add('## 10. 주장 가능한 결과')
add('')
add('### A')
add('')
add('Controlled synthetic agent sandbox에서 reference-first evidence guard는 service reference 대비 평균 harm을 줄이고 completion과 cost를 개선했지만, 활성 행동별 동시 인증은 3/7 seed에 그쳤다.')
add('')
add('### PHT')
add('')
add('Synthetic blackout-aware engine experiment에서 risk-feasible candidate는 constant 대비 waste를 평균 13.32% 줄였고 절대 위험 인증을 7/7 통과했지만, paired relative-risk gate를 통과하지 못해 최종 배포는 constant를 유지했다.')
add('')
add('### ABC')
add('')
add('Synthetic fixed-correspondence geometry에서 object-level multi-action router는 scalar 대비 image risk를 약 1.05%p 줄이고 excess를 7.71%, F1을 약 2.01% 상대 개선했다. Calibration은 7/7, held-out risk 재확인은 6/7, seed별 practical promotion은 4/7이었다.')
add('')
add('### C-Mix')
add('')
add('Controlled mixture shift에서 baseline-shrunk stacking은 7/7 인증을 유지하며 utility를 약 0.0183~0.0193, completion을 약 2.0~2.4%p 개선했으나 사전 practical threshold에는 근소하게 미달했다.')
add('')
add('### C-Recovery')
add('')
add('Synthetic low-recoverability sandbox에서 staged recovery와 human review는 21/21 oracle-feasible cell을 확인하고 7/7 인증된 높은 completion을 달성했지만, human-review 사용률이 약 66.9%로 운영 한도를 초과했다.')
add('')

add('## 11. 주장하면 안 되는 범위')
add('')
add('1. 실제 LLM agent security 또는 AgentDojo 우위')
add('2. Production safety guarantee')
add('3. 원 MATLAB PHT-LSTM exact reproduction')
add('4. N-CMAPSS, PRONOSTIA 또는 실제 fleet 일반화')
add('5. 실제 pretrained detector, class error, NMS를 포함한 ABC 성능')
add('6. 실제 human-review latency와 rollback failure를 반영한 recovery 성능')
add('7. A와 C의 통합 시스템 성능')
add('')

add('## 12. 최종 결론')
add('')
add('v11은 v10보다 평균 성능과 방법론 모두 발전했다. ABC는 평균 practical target을 넘는 가장 강한 성과를 냈고, A는 content·state·joint fault를 동시에 개선하는 정책을 만들었다. PHT는 큰 synthetic efficiency headroom을 확인했고, C-Mix는 승급 기준에 근접했다. C-Recovery는 행동집합 확장의 가치를 입증했다.')
add('')
add('그러나 사전 승급 규칙을 완전히 통과한 트랙은 없다. v11의 핵심 과학적 결론은 “강한 평균 성능”과 “배포 가능한 인증”을 분리해 보여 준 것이다. 다음 버전은 새로운 모델 family 추가보다, ABC의 외부 detector 이전, A의 branch support, PHT의 new-unsafe tail, C-Recovery의 human burden을 직접 해결해야 한다.')
add('')

text='\n'.join(lines)+'\n'
for suffix in ['md','txt']:
    (REPORTS/f'AI_Reliability_Revision_v11_Analysis_KO.{suffix}').write_text(text,encoding='utf-8')
print(REPORTS/'AI_Reliability_Revision_v11_Analysis_KO.md')

# Durable claim ledger and task register. These are emitted here so a future compact-report rebuild cannot overwrite the reviewed versions.
claim_rows = [
    ["A","A-01","Reference-first evidence policies reduced average harm and cost while increasing safe completion relative to the service reference in the controlled sandbox.","RESTRICTED","UNCERTIFIED","Anchored: harm -0.86%p, completion +1.17%p, cost -16.98%; support guard: harm -0.61%p, completion +0.75%p, cost -7.50%.","Active-branch simultaneous certification passed only 3/7 seeds; do not call deployable or generally safe."],
    ["A","A-02","The v11 evidence guard improved content, state, and joint fault harm relative to the service reference.","RESTRICTED","UNCERTIFIED","Content 7.24% to 5.31%; state 7.45% to 6.62%; joint 4.64% to 1.70%.","Synthetic fault labels used for evaluation only; hard receipts are simulator-generated."],
    ["PHT","P-01","A risk-feasible selected policy reduced synthetic maintenance waste by 13.32% relative to the constant policy.","RESTRICTED","CERTIFIED_MODEST_GAIN","Constant waste 0.081091; selected 0.070289; selected absolute-risk certification 7/7.","Paired relative-risk/new-unsafe gate failed; final deployed policy remained constant."],
    ["PHT","P-02","The v11 PHT method improves public C-MAPSS domains.","REJECTED","CERTIFIED_MODEST_GAIN","FD001-FD004 constant and challenger deployment certification were 0/7.","No external generalization claim is supported."],
    ["ABC","B-01","The object-level multi-action router improved the average synthetic risk-quality frontier relative to scalar correction.","RESTRICTED","CERTIFIED_MODEST_GAIN","Image risk -1.05%p; excess -7.71%; F1 +2.01% relative; calibration 7/7.","Synthetic fixed correspondence; held-out risk reconfirmation 6/7 and practical promotion 4/7."],
    ["ABC","B-02","The v11 ABC router is validated on a real pretrained detector with NMS and missing detections.","REJECTED","CERTIFIED_MODEST_GAIN","No real detector proposal/checkpoint asset was available.","Do not imply AP, NMS, class-error, or real-driving deployment validation."],
    ["C-Mix","CM-01","Baseline-shrunk stacking modestly improved mixture-shift recovery while preserving 7/7 certification.","RESTRICTED","CERTIFIED_MODEST_GAIN","Utility +0.0183 to +0.0193; completion +2.02%p to +2.37%p; harm nonworse.","Below preregistered +0.02 utility and +3%p completion thresholds."],
    ["C-Mix","CM-02","The C-Mix policy improves every distribution-shift regime.","REJECTED","CERTIFIED_MODEST_GAIN","Response gains were small and action-context used the baseline; difficult action-context remained uncertified.","Claim only mixture-shift-specific results."],
    ["C-Recovery","CR-01","Staged recovery with rollback and human review made all 21 low-recovery oracle cells feasible and achieved high certified completion.","RESTRICTED","CERTIFIED_MODEST_GAIN","Reversible candidate certified 7/7; completion 85.08% to 91.05%; harm 0.008% to 0.567% by gate.","Human review averaged 66.90%, above the 25% operational cap; outcomes are simulator-generated."],
    ["Integration","I-01","The v11 A-C integrated system improves end-to-end performance.","REJECTED","SKIPPED_PREREQUISITE","Integration was not run because A and C-Recovery were not both PROMOTED.","No integrated performance claim is permitted."],
    ["Repro","R-01","The v11 aggregate results were recomputed from raw outputs within the package.","APPROVED","PASS","261 tests; 1,785 numeric checks; 4,593,680 raw rows; max error 5.50e-13.","Internal reproducibility audit, not external independent replication."],
]
with (REPORTS/'AI_Reliability_Revision_v11_Claim_Ledger.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['track','claim_id','claim','approval','status','supported_evidence','mandatory_boundary']); w.writerows(claim_rows)

task_rows = [
    ['V11-00','Common','Freeze v10 and register v11 protocol','COMPLETED','protocol_v11.json with fixed development and confirmatory seeds'],
    ['V11-01','Common','Implement role-separated train through test workflow','COMPLETED','Implemented in all v11 modules'],
    ['V11-02','A','Hard receipts, reference anchoring, and support gating','COMPLETED','agent_control_v11.py'],
    ['V11-03','A','Seven-seed confirmatory execution','COMPLETED','560,000 raw rows'],
    ['V11-04','A','Action-conditional deployment certificate','FAILED_SCIENTIFIC','3/7 seeds; rare branch support and one elevated branch-harm bound'],
    ['V11-05','PHT','Risk-feasible amplitude and lower-bound family','COMPLETED','pht_alarm_v11.py'],
    ['V11-06','PHT','Synthetic and FD001-FD004 confirmatory evaluation','COMPLETED','631,680 raw rows'],
    ['V11-07','PHT','Paired relative-risk and utility deployment gate','FAILED_SCIENTIFIC','0/7 promoted; deployed constant'],
    ['V11-08','ABC','Object-level multi-action router and risk calibration','COMPLETED','box_correction_v11.py'],
    ['V11-09','ABC','Seven-seed confirmatory execution','COMPLETED','630,000 raw rows'],
    ['V11-10','ABC','Full promotion criteria','FAILED_SCIENTIFIC','4/7 practical promotion; held-out risk reconfirmation 6/7'],
    ['V11-11','C-Mix','Baseline-shrunk stacking and partial-feedback evaluation','COMPLETED','2,268,000 raw rows'],
    ['V11-12','C-Mix','Mixture-shift practical thresholds','FAILED_SCIENTIFIC','Utility and completion slightly below thresholds'],
    ['V11-13','C-Recovery','Oracle feasibility and staged recovery implementation','COMPLETED','21/21 feasible cells'],
    ['V11-14','C-Recovery','Seven-seed confirmatory execution','COMPLETED','504,000 raw rows'],
    ['V11-15','C-Recovery','Operational human-review cap','FAILED_SCIENTIFIC','66.90% versus 25% cap'],
    ['V11-16','Integration','A-C factorial integration','SKIPPED_PREREQUISITE','A and C-Recovery were not both PROMOTED'],
    ['V11-17','External','Live tool-agent benchmark','BLOCKED_EXTERNAL_ASSET','No live LLM or writable tool bundle'],
    ['V11-18','External','Real detector proposal/NMS evaluation','BLOCKED_EXTERNAL_ASSET','No pretrained detector proposal/checkpoint archive'],
    ['V11-19','External','Independent RUL cohort','BLOCKED_EXTERNAL_ASSET','No N-CMAPSS, PRONOSTIA, or fleet cohort'],
    ['V11-20','Common','Regression and contract tests','COMPLETED','261 passed'],
    ['V11-21','Common','Raw-output aggregate verification','COMPLETED','1,785 checks; max error 5.50e-13'],
    ['V11-22','Common','Clean quick reproduction','COMPLETED','PASS in 57.28 seconds'],
    ['V11-23','Common','Detailed report, claim ledger, and compute audit','COMPLETED','full_v11/reports'],
    ['V11-24','Common','Manifest, ZIP, and SHA256 release package','PENDING','Built after report finalization'],
]
with (REPORTS/'AI_Reliability_v11_Task_Register.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['task_id','track','task','status','evidence_or_reason']); w.writerows(task_rows)
