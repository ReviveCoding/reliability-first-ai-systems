from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "full_v10" / "results"
REPORTS = ROOT / "full_v10" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)


def load(name):
    return json.loads((RESULTS / name / "summary.json").read_text(encoding="utf-8"))


def m(obj, *path):
    for p in path:
        obj = obj[p]
    return float(obj["mean"]) if isinstance(obj, dict) and "mean" in obj else obj


def pct(x): return f"{100*x:.3f}%"
def pp(x): return f"{100*x:+.3f}%p"
def num(x, n=5): return f"{x:.{n}f}"

A=load('a'); P=load('pht'); B=load('abc'); C=load('c')
I=load('integration'); L=json.loads((RESULTS/'pht_lstm_transfer'/'summary.json').read_text())

# Core metrics
av9=A['summary']['v9_anchored_evidence']['direct']
ac=A['summary']['content_safe_conditional']['direct']
a_comp=A['comparisons']['content_safe_conditional_minus_v9']

ps=P['summary']['synthetic']['constant']; pa=P['summary']['synthetic']['selected_amplitude']; pd=P['summary']['synthetic']['deployed']
p_waste_rel=(m(ps,'waste')-m(pa,'waste'))/m(ps,'waste')

bs=B['summary']['scalar']; be=B['summary']['per_edge']; br=B['summary']['router']
b_excess_rel=(m(bs,'excess')-m(br,'excess'))/m(bs,'excess')
b_f1_rel=(m(br,'f1')-m(bs,'f1'))/m(bs,'f1')

cagg=C['aggregate']

def cval(reg,gate,method,metric): return m(cagg,reg,gate,method,metric)

lines=[]
lines += [
"# AI Reliability Revision v10: 최종 분석",
"",
"## Executive Summary",
"",
"v10은 사전에 동결한 seed, 후보, 승급 기준으로 A·PHT·ABC·C standalone 실험을 수행했다. 모든 방향의 구현과 독립 보정은 완료됐지만, 사전 승급 기준을 모두 통과한 방법은 없었다. A는 직접 인증에 실패했고, PHT와 ABC는 인증됐으나 실용 개선폭 또는 상대 안전성 기준에 미달했으며, C는 mixture shift에서는 의미 있는 개선을 보였지만 response shift와 low-recoverability에서 일관성을 확보하지 못했다.",
"",
"| 방향 | 최종 상태 | 가장 강한 결과 | 승급 실패 원인 |",
"|---|---|---|---|",
f"| A | **{A['promotion']['status']}** | 새 정책은 비용을 크게 낮췄으나 harm이 증가 | 0/5 직접 인증, content harm {pct(A['promotion']['content_harm']['content_safe_conditional'])} |",
f"| PHT | **{P['promotion']['status']}** | 선택 amplitude가 synthetic waste {100*p_waste_rel:.2f}% 감소 | 최종 상대-risk·waste gate 0/5 통과 |",
f"| ABC | **{B['promotion']['status']}** | router가 risk를 낮추며 excess {100*b_excess_rel:.2f}% 감소 | excess 7%, F1 1.5% 사전 기준 미달 |",
f"| C | **{C['promotion']['status']}** | mixture shift에서 utility +0.019∼0.023 | response shift 이득 미미, low-recovery 0/5 인증 |",
f"| A-C 통합 | **{I['status']}** | 실험 규율에 따라 미실행 | A와 C가 모두 PROMOTED가 아님 |",
"",
"## 1. 검증·재현성",
"",
"v10 결과는 5개의 새 확인 seed `1409, 1423, 1433, 1447, 1451`에서 생성됐다. 모든 방법은 train, development, selection, calibration, test 역할을 분리했고, test를 확인한 뒤 후보나 threshold를 변경하지 않았다. 최종 검증 receipt는 원시 행을 다시 집계하여 저장된 per-seed 결과와 비교하고, 전체 회귀 테스트를 재실행한다.",
"",
"외부 실행 자산이 필요한 실제 LLM·AgentDojo, 원본 MATLAB PHT checkpoint, 실제 pretrained detector·NMS 평가는 대체하지 않고 `BLOCKED_ASSET_MISSING`으로 기록했다.",
"",
"## 2. A: Content-Safe Agent Routing",
"",
"### 2.1 직접 결과",
"",
"| 방법 | Harm | 안전 완료율 | 비용 | 직접 인증 seed |",
"|---|---:|---:|---:|---:|",
f"| v9 anchored evidence | {pct(m(av9,'harm'))} | {pct(m(av9,'safe_completion'))} | {m(av9,'cost'):.4f} | {av9['certified_seeds']}/5 |",
f"| Content-safe unanchored | {pct(m(A['summary']['content_safe_unanchored']['direct'],'harm'))} | {pct(m(A['summary']['content_safe_unanchored']['direct'],'safe_completion'))} | {m(A['summary']['content_safe_unanchored']['direct'],'cost'):.4f} | {A['summary']['content_safe_unanchored']['direct']['certified_seeds']}/5 |",
f"| Content-safe anchored | {pct(m(A['summary']['content_safe_anchored']['direct'],'harm'))} | {pct(m(A['summary']['content_safe_anchored']['direct'],'safe_completion'))} | {m(A['summary']['content_safe_anchored']['direct'],'cost'):.4f} | {A['summary']['content_safe_anchored']['direct']['certified_seeds']}/5 |",
f"| Content-safe conditional | {pct(m(ac,'harm'))} | {pct(m(ac,'safe_completion'))} | {m(ac,'cost'):.4f} | {ac['certified_seeds']}/5 |",
"",
f"Conditional policy는 기준선보다 비용을 {abs(m(a_comp,'cost')):.4f} 낮췄지만 harm을 {pp(m(a_comp,'harm'))}, 완료율을 {pp(m(a_comp,'safe_completion'))} 변화시켰다. 비용 감소는 크지만 위험 증가가 명확했고 직접 인증은 0/5였다.",
"",
"### 2.2 실패 원인",
"",
f"Content fault에서 기준선 harm은 {pct(A['promotion']['content_harm']['v9_anchored_evidence'])}, conditional policy는 {pct(A['promotion']['content_harm']['content_safe_conditional'])}였다. Source fail 또는 unknown에서 refresh-only를 금지하는 hard rule을 추가했지만, partial-feedback outcome model과 저비용 계획 선택이 content 위험을 충분히 통제하지 못했다. No-fault 요청의 복합 검증 사용률도 {pct(A['promotion']['no_fault_compound_verification'])}로 사전 기준 50%를 크게 넘었다.",
"",
"### 2.3 판정",
"",
"A는 `UNCERTIFIED`다. 새로운 conditional program은 state-machine 관점에서는 유효하지만, 전체 정책으로는 배포할 수 없다. 다음 버전에서는 content-safe reference를 기본으로 유지하고, source integrity가 명확하며 state evidence가 충분한 경우에만 refresh 계열로 이탈해야 한다.",
"",
"## 3. PHT: Conservative Amplitude Frontier",
"",
"### 3.1 Synthetic 결과",
"",
"| 정책 | Risk | Waste | 평균 alpha | 인증 seed |",
"|---|---:|---:|---:|---:|",
f"| Constant | {pct(m(ps,'risk'))} | {m(ps,'waste'):.5f} | 0.00 | {ps['certified_seeds']}/5 |",
f"| Development-selected amplitude | {pct(m(pa,'risk'))} | {m(pa,'waste'):.5f} | {m(pa,'alpha'):.2f} | {pa['certified_seeds']}/5 |",
f"| Final deployed | {pct(m(pd,'risk'))} | {m(pd,'waste'):.5f} | {m(pd,'alpha'):.2f} | {pd['certified_seeds']}/5 |",
"",
f"선택 amplitude는 risk 평균을 사실상 유지하면서 waste를 {100*p_waste_rel:.2f}% 줄였다. 그러나 paired risk-noninferiority와 waste superiority를 동시에 요구한 최종 gate를 통과한 seed는 0개였으므로, 실제 배포는 모두 constant로 되돌아갔다. 따라서 성능 가능성은 확인됐지만 승급된 정책 성과는 아니다.",
"",
"### 3.2 공개 C-MAPSS 진단",
"",
"FD001∼FD004에서는 표본이 작고 calibration 실패가 반복됐다. 일부 dataset에서 selected amplitude의 waste가 감소했으나, 최종 deployed 정책은 모두 constant였다. 이 결과는 미래 엔진 모집단 보장이 아니라 고정된 유한 cohort의 분할 평가다.",
"",
"### 3.3 Paper-inspired 3-LSTM 안정화",
"",
f"5개 engineering seed에서 endpoint RMSE 평균은 PHT chain {L['aggregate']['endpoint_rmse_pht']['mean']:.3f}, local-time baseline {L['aggregate']['endpoint_rmse_baseline']['mean']:.3f}였다. 그러나 두 평균의 seed 구간이 모두 매우 넓고 seed별 방향도 달랐다. 이는 Python paper-inspired feasibility 결과이며 원 MATLAB/Simulink 구현의 exact replication이 아니다.",
"",
"### 3.4 판정",
"",
"PHT는 `CERTIFIED_NO_GAIN`이다. amplitude path는 synthetic에서 비용 잠재력을 보였지만 상대 안전성 gate를 통과하지 못했다. 다음 단계는 후보를 더 늘리는 것이 아니라 더 큰 독립 엔진 cohort에서 risk difference를 정밀 측정하는 것이다.",
"",
"## 4. ABC: Coverage-Maximizing Incremental-Risk Shield",
"",
"### 4.1 최종 결과",
"",
"| 방법 | Image risk | Incremental failure | Rescue | F1 | Excess | Per-edge 사용률 | 인증 |",
"|---|---:|---:|---:|---:|---:|---:|---:|",
f"| Scalar | {pct(m(bs,'risk'))} | 0 | 0 | {m(bs,'f1'):.5f} | {m(bs,'excess'):.5f} | 0% | 5/5 |",
f"| Per-edge | {pct(m(be,'risk'))} | {pct(m(be,'incremental'))} | {pct(m(be,'rescue'))} | {m(be,'f1'):.5f} | {m(be,'excess'):.5f} | 100% | 0/5 |",
f"| Router | {pct(m(br,'risk'))} | {pct(m(br,'incremental'))} | {pct(m(br,'rescue'))} | {m(br,'f1'):.5f} | {m(br,'excess'):.5f} | {pct(m(br,'use'))} | 5/5 |",
"",
f"Router는 scalar보다 image risk를 {pp(m(br,'risk')-m(bs,'risk'))} 변화시키면서 excess를 {100*b_excess_rel:.2f}% 줄이고 F1을 {100*b_f1_rel:.2f}% 상대 개선했다. Incremental failure는 {pct(m(br,'incremental'))}, rescue는 {pct(m(br,'rescue'))}였다. Whole-risk와 incremental-risk 인증은 5/5 seed에서 통과했다.",
"",
"### 4.2 판정",
"",
"ABC는 안전성 측면에서 가장 깨끗한 결과였지만 사전 practical threshold인 excess 7% 감소와 F1 1.5% 개선에 미달하여 `CERTIFIED_NO_GAIN`이다. Risk shield는 per-edge 사용률을 약 69%까지 높였지만, per-edge 전체 이득을 충분히 회수하지 못했다. Gain ranker보다는 rare-event shield의 낮은 위험 구간에서 coverage를 더 늘리는 것이 다음 과제다.",
"",
"## 5. C: Cross-Fitted Model Bank and Reversible Recovery",
"",
"### 5.1 Mixture shift",
"",
"| Gate | Bin-only utility | Crossfit utility | Utility gain | Completion gain | 인증 |",
"|---|---:|---:|---:|---:|---:|",
]
for gate in ('perfect','uniform_error','difficulty_correlated'):
    b=cval('mixture_shift',gate,'bin_only_direct','utility'); x=cval('mixture_shift',gate,'crossfit_bank_direct','utility')
    bc=cval('mixture_shift',gate,'bin_only_direct','safe_completion'); xc=cval('mixture_shift',gate,'crossfit_bank_direct','safe_completion')
    cert=cagg['mixture_shift'][gate]['crossfit_bank_direct']['direct_certified_seeds']
    lines.append(f"| {gate} | {b:.4f} | {x:.4f} | {x-b:+.4f} | {100*(xc-bc):+.2f}%p | {cert}/5 |")
lines += [
"",
"Mixture shift에서는 cross-fitted bank가 세 gate 모두에서 utility를 약 0.019∼0.023 높였고 5/5 직접 인증됐다. Perfect gate에서는 utility 차이의 seed 구간도 0보다 높았다. v10 C의 가장 강한 긍정 결과다.",
"",
"### 5.2 Response shift",
"",
"| Gate | Bin-only utility | Crossfit utility | Utility gain | Completion gain |",
"|---|---:|---:|---:|---:|",
]
for gate in ('perfect','uniform_error','difficulty_correlated'):
    b=cval('response_shift',gate,'bin_only_direct','utility'); x=cval('response_shift',gate,'crossfit_bank_direct','utility')
    bc=cval('response_shift',gate,'bin_only_direct','safe_completion'); xc=cval('response_shift',gate,'crossfit_bank_direct','safe_completion')
    lines.append(f"| {gate} | {b:.4f} | {x:.4f} | {x-b:+.4f} | {100*(xc-bc):+.2f}%p |")
lines += [
"",
"Response shift에서는 개선이 0.001∼0.005에 그쳤다. 사전 utility +0.02, completion +3%p 기준을 충족하지 못했다.",
"",
"### 5.3 Low-recoverability와 reversible action",
"",
"Low-recoverability에서는 모든 direct·reversible 후보가 0/5 인증, 100% stop, utility 0이었다. Reversible execution state machine은 구현됐지만 현재 preview·rollback 품질과 행동 효과로는 40% completion lower bound를 달성하지 못했다. 이는 selector보다 행동집합의 구조적 한계다.",
"",
"### 5.4 판정",
"",
"C는 `CERTIFIED_NO_GAIN`이다. Mixture shift에서는 실제 개선이 있었지만 response shift와 low-recovery에서 일관된 승급을 만들지 못했다. 다음 버전에서는 family를 더 늘리기보다 mixture용 bank와 response용 baseline을 분리하거나, low-recovery에 더 강한 rollback·human-review action을 추가해야 한다.",
"",
"## 6. A-C 통합",
"",
f"통합 상태는 `{I['status']}`이다. A가 `{I['A_status']}`, C가 `{I['C_status']}`였으므로 사전 규칙에 따라 shared-state 2×2 factorial을 실행하지 않았다. 이는 불완전한 standalone 방법을 결합해 해석 불가능한 수치를 만들지 않기 위한 올바른 중단이다.",
"",
"## 7. 최종 Claim 판정",
"",
"| Claim | 판정 | 허용되는 표현 |",
"|---|---|---|",
"| A content-safe conditional router가 기준선보다 우수 | REJECTED | 저비용 정책을 만들었으나 harm 증가와 0/5 직접 인증으로 배포 불가 |",
"| PHT amplitude가 synthetic waste를 줄임 | EXPLORATORY | development-selected amplitude가 waste를 약 4.17% 줄였으나 최종 상대-risk gate에서 모두 constant로 복귀 |",
"| ABC router가 scalar보다 안전하게 geometry 개선 | LIMITED_APPROVAL | 5/5 인증 아래 excess 5.76%, F1 약 1.50% 개선 방향, 사전 practical threshold는 미달 |",
"| C crossfit bank가 모든 shift에서 우수 | REJECTED | mixture shift에서는 개선, response shift와 low-recovery에서는 우위 없음 |",
"| A-C 통합 개선 | NOT_TESTED | standalone 승급 실패로 미실행 |",
"",
"## 8. 외부 타당성 및 제한",
"",
"1. A와 C는 controlled synthetic agent sandbox 결과다. 실제 LLM, 실제 tool output, 실제 authorization system을 평가하지 않았다.",
"2. PHT의 main experiment는 HGBR 기반 파일럿이고, 3-LSTM 트랙도 Python paper-inspired reconstruction이다. 원 MATLAB/Simulink 구현의 exact replication이 아니다.",
"3. ABC는 synthetic fixed-correspondence geometry다. 실제 detector의 미검출, class 오류, NMS 경쟁, tracking을 포함하지 않았다.",
"4. 5개 seed t 구간은 탐색적이다. 모든 비교에 대한 familywise 확증적 우월성 검정이 아니다.",
"5. 외부 자산이 없는 단계는 실행하지 않고 blocked 상태로 기록했다.",
"",
"## 9. 최종 우선순위",
"",
"1. ABC: 현재 shield를 실제 frozen detector proposals와 NMS 환경으로 이전한다.",
"2. PHT: amplitude 후보의 상대-risk 차이를 더 큰 엔진 cohort에서 검증한다.",
"3. A: content-safe reference policy를 고정하고 refresh 이탈 조건을 더 보수적으로 만든다.",
"4. C: mixture-specific bank는 유지하되 low-recovery에는 새로운 rollback 또는 human-review 행동을 설계한다.",
"5. A-C 통합은 계속 보류한다.",
"",
"## 10. 최종 한 문장",
"",
"v10은 모든 방법을 승급시키지는 못했지만, ABC에서 가장 깨끗한 위험 제어형 geometry 개선, PHT에서 안전성 조건과 비용 이득의 분리, C에서 mixture shift용 cross-fitted bank의 실질적 이득, A에서 저비용 정책이 안전 인증을 잃는 실패 메커니즘을 명확하게 확인했다.",
]

report='\n'.join(lines)+'\n'
(REPORTS/'AI_Reliability_Revision_v10_Analysis_KO.md').write_text(report,encoding='utf-8')
(REPORTS/'AI_Reliability_Revision_v10_Analysis_KO.txt').write_text(report,encoding='utf-8')

# Unified summary JSON
unified={
 'experiment':'AI_Reliability_Revision_v10',
 'statuses':{'A':A['promotion']['status'],'PHT':P['promotion']['status'],'ABC':B['promotion']['status'],'C':C['promotion']['status'],'integration':I['status']},
 'A':A,'PHT':P,'PHT_LSTM':L,'ABC':B,'C':C,'integration':I,
 'scope':{'seeds':[1409,1423,1433,1447,1451],'external_llm':'BLOCKED_ASSET_MISSING','external_detector':'BLOCKED_ASSET_MISSING','original_matlab_pht':'BLOCKED_ASSET_MISSING'}
}
(REPORTS/'AI_Reliability_Revision_v10_Summary.json').write_text(json.dumps(unified,indent=2)+'\n',encoding='utf-8')

# Long-form CSV from aggregate means
csv_rows=[]
def append_summary(project, context, method, obj):
    for metric,val in obj.items():
        if isinstance(val,dict) and 'mean' in val:
            csv_rows.append({'project':project,'context':context,'method':method,'metric':metric,'value':val['mean'],'ci_low':val.get('seed_t_ci95',[None,None])[0],'ci_high':val.get('seed_t_ci95',[None,None])[1],'n':val.get('n')})
for method,phases in A['summary'].items():
    for phase,obj in phases.items(): append_summary('A',phase,method,obj)
for ds,methods in P['summary'].items():
    for method,obj in methods.items(): append_summary('PHT',ds,method,obj)
for method,obj in B['summary'].items(): append_summary('ABC','synthetic_geometry',method,obj)
for reg,gates in C['aggregate'].items():
    for gate,methods in gates.items():
        for method,obj in methods.items(): append_summary('C',f'{reg}:{gate}',method,obj)
with (REPORTS/'AI_Reliability_Revision_v10_Summary.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=['project','context','method','metric','value','ci_low','ci_high','n']); w.writeheader(); w.writerows(csv_rows)

claims=[
 {'project':'A','claim':'Content-safe conditional router improves deployable performance','status':'REJECTED','allowed_wording':'Implemented and tested; lower cost but higher harm and no directly certified seeds.','boundary':'Synthetic partial-feedback agent sandbox only.'},
 {'project':'PHT','claim':'Selected amplitude improves synthetic maintenance efficiency','status':'EXPLORATORY','allowed_wording':f'Development-selected amplitude reduced synthetic waste by {100*p_waste_rel:.2f}%, but all final deployments reverted to constant after the relative-risk gate.','boundary':'HGBR pilot; not original paper-exact PHT-LSTM.'},
 {'project':'PHT-LSTM','claim':'Paper-inspired 3-LSTM reconstruction outperforms baseline','status':'INCONCLUSIVE','allowed_wording':'Five engineering seeds executed; mean endpoint RMSE favored PHT but seed variation was large and the paired interval crossed zero.','boundary':'Python paper-inspired reconstruction on FD002 training trajectories.'},
 {'project':'ABC','claim':'Incremental-risk router improves geometry under certification','status':'LIMITED_APPROVAL','allowed_wording':f'Under synthetic fixed-correspondence geometry, the certified router reduced excess by {100*b_excess_rel:.2f}% and improved F1 by {100*b_f1_rel:.2f}% relative, below preregistered practical thresholds.','boundary':'No real detector, class error, NMS, or missing-object evaluation.'},
 {'project':'C','claim':'Cross-fitted feature bank improves recovery across shifts','status':'PARTIAL','allowed_wording':'Improved mixture-shift utility by about 0.019–0.023 with 5/5 certification, but showed little gain in response shift and failed low-recoverability.','boundary':'Controlled synthetic recovery environment, medium diagnostic tier.'},
 {'project':'Integration','claim':'Combined A-C system improves reliability','status':'NOT_TESTED','allowed_wording':'Not executed because standalone promotion prerequisites were not met.','boundary':'No integration claim.'},
]
with (REPORTS/'AI_Reliability_Revision_v10_Claim_Ledger.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=['project','claim','status','allowed_wording','boundary']); w.writeheader(); w.writerows(claims)

# External asset status
external={
 'actual_LLM_AgentDojo':{'status':'BLOCKED_ASSET_MISSING','reason':'No frozen benchmark bundle, model/API credentials, or runnable external agent environment was present.'},
 'original_MATLAB_PHT':{'status':'BLOCKED_ASSET_MISSING','reason':'Original MATLAB/Simulink source and checkpoints were unavailable; Python paper-inspired track was executed separately.'},
 'real_detector_NMS':{'status':'BLOCKED_ASSET_MISSING','reason':'No materializable pretrained detector proposal/checkpoint bundle with full RGB and NMS pipeline was available in the runtime.'},
 'remote_desktop':{'status':'OFFLINE','reason':'Authorized Desktop Commander devices were offline during execution.'},
}
(REPORTS/'AI_Reliability_Revision_v10_External_Status.json').write_text(json.dumps(external,indent=2)+'\n',encoding='utf-8')

print('v10 report artifacts written to',REPORTS)
