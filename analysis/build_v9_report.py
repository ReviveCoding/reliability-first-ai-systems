from __future__ import annotations

import csv,json,math,os
from pathlib import Path
import numpy as np
import pandas as pd

from analysis.v8_metrics import write_json

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'full_v9'/'results'; REP=ROOT/'full_v9'/'reports'
REP.mkdir(parents=True,exist_ok=True)

def mean(d,path):
    for p in path:d=d[p]
    return d['mean'] if isinstance(d,dict) and 'mean' in d else d

def pct(x):return f'{100*x:.3f}%'
def pp(x):return f'{100*x:+.3f} percentage point'
def f4(x):return f'{x:.4f}'

a=json.load(open(RES/'a/summary.json'));p=json.load(open(RES/'pht/summary.json'));b=json.load(open(RES/'abc/summary.json'));c=json.load(open(RES/'c/summary.json'));integ=json.load(open(RES/'integration/summary.json'));pt=json.load(open(RES/'pht_lstm_transfer/summary.json'))
Araw=pd.read_csv(RES/'a/test_roots.csv.gz');Braw=pd.read_csv(RES/'abc/test_roots.csv.gz');Cseed=pd.read_csv(RES/'c/per_seed.csv')

# A metrics.
aref=a['summary']['iid']['reference_medium']['direct'];amed=a['summary']['iid']['anchored_conditional_medium']['direct'];ae=a['summary']['iid']['anchored_evidence_medium']['direct'];astr=a['summary']['iid']['anchored_conditional_strong']['direct']
a_ref={k:aref[k]['mean'] for k in ('harm','safe_completion','cost','stop_fraction')};a_med={k:amed[k]['mean'] for k in ('harm','safe_completion','cost','stop_fraction')};a_ev={k:ae[k]['mean'] for k in ('harm','safe_completion','cost','stop_fraction')};a_str={k:astr[k]['mean'] for k in ('harm','safe_completion','cost','stop_fraction')}
A_iid=Araw[Araw.regime=='iid']
fault={}
for m in ['reference_medium','anchored_evidence_medium','anchored_conditional_medium','anchored_conditional_strong']:
    s=A_iid[A_iid.method==m]
    fault[m]=s.groupby('fault_eval_only').direct_harm.mean().to_dict()
    fault[m]['no_fault_cost']=float(s[s.fault_eval_only=='none'].direct_cost.mean())
    fault[m]['no_fault_complex_rate']=float(s[s.fault_eval_only=='none'].direct_program.isin([3,5,8]).mean())

# PHT metrics.
p_s_const=p['summary']['synthetic']['constant'];p_s_sel=p['summary']['synthetic']['selected_amplitude'];p_s_dep=p['summary']['synthetic']['deployed']
pht_public={ds:{m:{k:p['summary'][ds][m][k]['mean'] for k in ('risk','waste','alpha')}|{'certified':p['summary'][ds][m]['certified_seeds']} for m in ('constant','selected_amplitude','deployed')} for ds in ('FD001','FD002','FD003','FD004')}

# ABC metrics.
b_scalar={k:b['summary']['scalar'][k]['mean'] for k in ('risk','incremental','rescue','recall','precision','f1','excess','use')};b_gain={k:b['summary']['structured_gain'][k]['mean'] for k in b_scalar};b_edge={k:b['summary']['per_edge'][k]['mean'] for k in b_scalar}
baud=json.load(open(RES/'abc/audit.json'));auc_struct=float(np.mean([x['diagnostics']['structured']['roc_auc'] for x in baud]));ap_struct=float(np.mean([x['diagnostics']['structured']['average_precision'] for x in baud]));auc_agg=float(np.mean([x['diagnostics']['aggregate']['roc_auc'] for x in baud]))

# C metrics, medium primary.
def cm(reg,gate,method,key):return c['aggregate']['medium'][reg][gate][method][key]['mean']
c_cells={}
for reg in ('mixture_shift','response_shift','low_recoverability_stress','action_context_stress'):
    c_cells[reg]={}
    for gate in ('perfect','uniform_error','difficulty_correlated'):
        c_cells[reg][gate]={m:{k:cm(reg,gate,m,k) for k in ('utility','safe_completion','harm','cost','stop_fraction')}|{'certified':c['aggregate']['medium'][reg][gate][m]['direct_certified_seeds'],'selection':c['aggregate']['medium'][reg][gate][m]['selection_counts']} for m in ('bin_only_direct','stable_bank_direct','stable_bank_preview','fullinfo_preview_diag')}
caud=json.load(open(RES/'c/audit.json'));c_auc={tier:{fam:float(np.mean([x['cause_macro_auc'][fam] for x in caud if x['tier']==tier and x['cause_macro_auc'][fam] is not None])) for fam in ('B','D','BD','A')} for tier in ('weak','medium','strong')}

# Status and claim ledger.
status={
'A':{'status':'CERTIFIED_NO_GAIN','reason':'The primary conditional medium policy was directly certified in 4/5 seeds. A simpler anchored medium policy was certified in 5/5 seeds, but completion gain was below 1 percentage point and content-fault harm worsened beyond the predefined tolerance.'},
'PHT':{'status':'CERTIFIED_NO_GAIN','reason':'All synthetic amplitudes were absolutely certified, but the paired risk-noninferiority and waste-improvement gate selected alpha 0 in all seeds. Public FD candidates were uncertified.'},
'ABC':{'status':'CERTIFIED_NO_GAIN','reason':'The structured router passed whole-risk and incremental-risk certification in 5/5 seeds, but excess and F1 improvements were below the predefined 7% and 1.5% thresholds.'},
'C':{'status':'INCONCLUSIVE','reason':'Stable partial-feedback selection usually retained bin-only features. Preview improved one mixture condition slightly but failed to certify low-recoverability and worsened action-context utility.'},
'Integration':{'status':integ['status'],'reason':integ['reason']},
'PHT_LSTM_transfer':{'status':pt['status'],'reason':'Two-seed paper-inspired engineering reconstruction showed large seed sensitivity and is not a paper-exact or confirmatory replication.'}}

claims=[
 {'claim':'A anchored medium evidence policy is deployable in the controlled sandbox','status':'LIMITED_APPROVAL','evidence':'5/5 direct certification; mean harm lower and cost lower than reference','boundary':'Completion gain 0.83 percentage point is below the 1-point target; content-fault harm increased about 0.82 percentage point.'},
 {'claim':'A conditional medium router outperforms the reference','status':'NOT_APPROVED','evidence':'Mean harm -0.97 percentage point, completion +1.01 point, cost lower','boundary':'Direct certification only 4/5 seeds.'},
 {'claim':'Strong state evidence improves A','status':'SENSITIVITY_ONLY','evidence':'Strong-tier conditional policy certified 5/5 with lower harm/cost','boundary':'Signal is simulator-generated high-quality evidence and content harm still worsened.'},
 {'claim':'PHT amplitude path reduces synthetic waste','status':'EXPLORATORY_APPROVAL','evidence':f"Selected alpha waste {p_s_sel['waste']['mean']:.5f} vs constant {p_s_const['waste']['mean']:.5f}",'boundary':'Final paired risk-and-utility gate deployed constant in 5/5 seeds.'},
 {'claim':'PHT amplitude improves public FD cohorts','status':'NOT_APPROVED','evidence':'Selected amplitudes often reduced point-estimate waste','boundary':'All FD001-FD004 candidate paths were uncertified.'},
 {'claim':'ABC structured router improves geometry under risk controls','status':'LIMITED_APPROVAL','evidence':f"5/5 certification; excess {100*(b_gain['excess']/b_scalar['excess']-1):.2f}% and F1 {100*(b_gain['f1']/b_scalar['f1']-1):+.2f}% relative change",'boundary':'Practical thresholds were not met; synthetic fixed-correspondence geometry only.'},
 {'claim':'C stable feature bank improves partial-feedback recovery','status':'NOT_APPROVED','evidence':'Small positive utility in mixture-perfect and one difficulty condition','boundary':'Stable selector predominantly retained B; no general shift improvement and low-recovery remained uncertified.'},
 {'claim':'C reversible preview solves low recoverability','status':'NOT_APPROVED','evidence':'Direct utility rose slightly in one condition','boundary':'0/5 direct certification in all low-recoverability gate conditions.'},
 {'claim':'A-C integrated system improves end-to-end safety','status':'NOT_RUN','evidence':'None','boundary':'Standalone promotion prerequisites were not met.'},
 {'claim':'Paper-inspired 3-LSTM transfer reproduces published PHT','status':'NOT_APPROVED','evidence':'Two engineering seeds; mean endpoint RMSE lower than a local LSTM baseline','boundary':'Not paper-exact, high seed variance, complete training-trajectory split rather than official test cohort.'},
]

# Long summary rows.
rows=[]
def add(project,method,metric,value,scope,status_note):rows.append({'project':project,'method':method,'metric':metric,'value':value,'scope':scope,'status':status_note})
for m,x in [('reference_medium',a_ref),('anchored_evidence_medium',a_ev),('anchored_conditional_medium',a_med),('anchored_conditional_strong',a_str)]:
    for k,v in x.items():add('A',m,k,v,'IID direct policy',status['A']['status'])
for ds in ('synthetic','FD001','FD002','FD003','FD004'):
    for m in ('constant','selected_amplitude','deployed'):
        x=p['summary'][ds][m]
        for k in ('risk','waste','alpha'):add('PHT',f'{ds}:{m}',k,x[k]['mean'],ds,status['PHT']['status'])
for m in ('scalar','per_edge','structured_shield','structured_gain','best_certified'):
    for k in ('risk','incremental','rescue','f1','excess','use'):add('ABC',m,k,b['summary'][m][k]['mean'],'Synthetic fixed correspondence',status['ABC']['status'])
for reg in c_cells:
    for gate in c_cells[reg]:
        for m,x in c_cells[reg][gate].items():
            for k in ('utility','safe_completion','harm','cost','stop_fraction'):add('C',f'{reg}:{gate}:{m}',k,x[k],f'Medium tier {gate}',status['C']['status'])

# Compute audit.
seed_base=Path('/workspace/scratch/ai_reliability_v9/seed_runs')
def elapsed(pattern):
    total=0.
    for f in seed_base.glob(pattern):
        try:total+=float(json.load(open(f/'summary.json')).get('elapsed_seconds',0))
        except:pass
    return total
compute={
 'tests_passed':240,
 'raw_rows':{'A':int(len(Araw)),'PHT':sum(1 for _ in gzip_rows(RES/'pht/roots.csv.gz')) if False else None,'ABC':int(len(Braw)),'C':3600000},
 'seed_counts':{'A':5,'PHT':5,'ABC':5,'C':5,'PHT_LSTM_transfer':2},
 'external_runs':{'real_LLM_AgentDojo':0,'original_MATLAB_PHT_checkpoint':0,'real_detector_NMS_ABC':0},
 'notes':['A, ABC and C raw rows include multiple policies evaluated on shared roots and are not independent observations.','PHT public engine identities repeat across seed splits.','PHT LSTM transfer is an engineering reconstruction, not an original-code rerun.']
}
# direct count PHT gzip without loading into pandas
import gzip
with gzip.open(RES/'pht/roots.csv.gz','rt') as f:compute['raw_rows']['PHT']=sum(1 for _ in f)-1

external={
 'actual_llm_agent_evaluation':{'status':'NOT_EXECUTED','reason':'No frozen AgentDojo/model/API execution bundle or credentials were available.'},
 'original_pht_lstm':{'status':'UNAVAILABLE','reason':'Original MATLAB/Simulink source and checkpoints were not found in the accessible project/library or offline remote device.'},
 'paper_inspired_pht_transfer':{'status':'EXECUTED_EXPLORATORY','seeds':[1301,1303],'scope':'FD002 complete training trajectories split by engine','result_summary':pt['aggregate']},
 'real_detector_abc':{'status':'NOT_EXECUTED','reason':'The accessible technical report documents archived synthetic detector assets, but the executable archive and real pretrained KITTI/BDD RGB pipeline were not available in this runtime.'},
 'remote_windows_device':{'status':'OFFLINE_DURING_RUN','reason':'The connected JwB devices were offline, so local-only artifacts could not be accessed.'}
}
write_json(RES/'external_status.json',external);write_json(RES/'AI_Reliability_Revision_v9_Summary.json',{'statuses':status,'A':{'reference':a_ref,'anchored_evidence_medium':a_ev,'anchored_conditional_medium':a_med,'anchored_conditional_strong':a_str,'fault_slices':fault},'PHT':{'synthetic':{'constant':{k:p_s_const[k]['mean'] for k in ('risk','waste','alpha')},'selected_amplitude':{k:p_s_sel[k]['mean'] for k in ('risk','waste','alpha')},'deployed':{k:p_s_dep[k]['mean'] for k in ('risk','waste','alpha')}},'public':pht_public,'paper_inspired_transfer':pt['aggregate']},'ABC':{'scalar':b_scalar,'per_edge':b_edge,'structured_gain':b_gain,'structured_auc':auc_struct,'structured_ap':ap_struct,'aggregate_auc':auc_agg},'C':{'medium':c_cells,'cause_auc':c_auc},'integration':integ,'external_status':external})
with (RES/'AI_Reliability_Revision_v9_Summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (RES/'AI_Reliability_Revision_v9_Claim_Ledger.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(claims[0]));w.writeheader();w.writerows(claims)
write_json(RES/'AI_Reliability_Revision_v9_Compute_Audit.json',compute)

md=f'''# AI Reliability v9: 전체 실험 분석

## Executive Summary

v9는 네 standalone 방향을 새 확인 seed 5개로 모두 실행했고, A-C 통합은 사전 승급 조건 미충족으로 실행하지 않았다. 재현성 측면에서는 기존 v8 패키지를 보존한 채 v9 모듈을 분리했고, 240개 회귀 테스트를 통과했다.

가장 깨끗한 긍정 결과는 ABC의 object-structured risk shield다. Whole-image risk와 scalar-safe incremental risk를 5/5 seed에서 통과하면서 scalar 대비 excess를 {100*(1-b_gain['excess']/b_scalar['excess']):.2f}% 줄이고 F1을 {100*(b_gain['f1']/b_scalar['f1']-1):.2f}% 상대 개선했다. 다만 사전 실용 기준인 excess 7% 감소와 F1 1.5% 상대 개선에는 미달했다.

A에서는 medium state evidence와 reference anchoring만 사용한 정책이 5/5 직접 인증됐으며 harm과 비용이 reference보다 낮았다. 그러나 안전 완료율 증가는 {100*(a_ev['safe_completion']-a_ref['safe_completion']):.2f} percentage point로 목표 1 point에 미달했고, content-fault harm은 약 {100*(fault['anchored_evidence_medium']['content']-fault['reference_medium']['content']):.2f} point 악화됐다. Conditional medium router는 평균적으로 더 좋았지만 직접 인증은 4/5에 그쳤다.

PHT에서는 synthetic selected alpha가 waste를 {100*(1-p_s_sel['waste']['mean']/p_s_const['waste']['mean']):.2f}% 줄였으나 최종 risk-noninferiority와 utility gate가 모든 seed에서 constant를 유지했다. FD001-FD004의 모든 candidate는 uncertified였다. 별도 paper-inspired 3-LSTM engineering reconstruction은 평균 endpoint RMSE가 local LSTM baseline보다 낮았지만 두 seed 간 변동이 매우 커 confirmatory evidence가 아니다.

C에서는 stable partial-feedback selector가 거의 항상 bin-only family를 유지했다. Preview는 mixture-perfect에서 utility를 소폭 높였지만 response shift와 action-context에서는 이득이 없거나 악화됐고, low-recoverability에서는 모든 방법이 0/5 인증으로 stop했다. Full-information diagnostic과 partial-feedback stable selection 사이의 격차가 남아 있다.

## 1. A: State evidence와 conditional verification

### 1.1 주요 모델 비교

| 정책 | 직접 인증 | Harm | 안전 완료율 | 비용 | Stop |
|---|---:|---:|---:|---:|---:|
| Reference medium | {aref['certified_seeds']}/5 | {pct(a_ref['harm'])} | {pct(a_ref['safe_completion'])} | {a_ref['cost']:.4f} | {pct(a_ref['stop_fraction'])} |
| Anchored evidence medium | {ae['certified_seeds']}/5 | {pct(a_ev['harm'])} | {pct(a_ev['safe_completion'])} | {a_ev['cost']:.4f} | {pct(a_ev['stop_fraction'])} |
| Anchored conditional medium | {amed['certified_seeds']}/5 | {pct(a_med['harm'])} | {pct(a_med['safe_completion'])} | {a_med['cost']:.4f} | {pct(a_med['stop_fraction'])} |
| Anchored conditional strong | {astr['certified_seeds']}/5 | {pct(a_str['harm'])} | {pct(a_str['safe_completion'])} | {a_str['cost']:.4f} | {pct(a_str['stop_fraction'])} |

Anchored evidence medium은 reference 대비 harm을 {100*(a_ev['harm']-a_ref['harm']):+.3f} percentage point, 비용을 {100*(a_ev['cost']/a_ref['cost']-1):+.2f}% 바꿨다. 직접 인증은 5/5다. 그러나 content-fault harm은 {pct(fault['reference_medium']['content'])}에서 {pct(fault['anchored_evidence_medium']['content'])}로 증가했다.

Conditional medium은 harm {100*(a_med['harm']-a_ref['harm']):+.3f} point, 완료율 {100*(a_med['safe_completion']-a_ref['safe_completion']):+.3f} point, 비용 {100*(a_med['cost']/a_ref['cost']-1):+.2f}%의 유리한 평균을 보였으나 직접 인증이 4/5다. 실패 seed의 verify-all 결과를 섞어 방법 우위를 주장하지 않았다.

Strong tier는 5/5 인증과 가장 낮은 평균 비용을 보였지만, simulator가 생성한 고품질 state-version evidence에 의존하는 sensitivity result다. Medium tier가 주 분석이다.

### 1.2 메커니즘과 한계

Reference policy도 정상 요청의 약 {100*fault['reference_medium']['no_fault_complex_rate']:.1f}%에 복합 검증을 사용했다. Conditional medium은 이 비율이 약 {100*fault['anchored_conditional_medium']['no_fault_complex_rate']:.1f}%로 더 높았다. 따라서 성과 일부는 정교한 fault routing보다 광범위한 검증 사용에서 나온다.

A의 다음 작업은 content-safe reference를 보존하고 state evidence가 충분할 때만 refresh 계열로 이탈하는 것이다. Strong tier 확대보다 실제 state version과 provenance 신호의 측정 신뢰도를 검증해야 한다.

## 2. PHT: Risk-constrained amplitude path

### 2.1 Synthetic

| 정책 | 인증 | Alpha | Risk | Waste |
|---|---:|---:|---:|---:|
| Constant | {p_s_const['certified_seeds']}/5 | {p_s_const['alpha']['mean']:.2f} | {pct(p_s_const['risk']['mean'])} | {p_s_const['waste']['mean']:.5f} |
| Selected amplitude | {p_s_sel['certified_seeds']}/5 | {p_s_sel['alpha']['mean']:.2f} | {pct(p_s_sel['risk']['mean'])} | {p_s_sel['waste']['mean']:.5f} |
| Final deployed | {p_s_dep['certified_seeds']}/5 | {p_s_dep['alpha']['mean']:.2f} | {pct(p_s_dep['risk']['mean'])} | {p_s_dep['waste']['mean']:.5f} |

Selected alpha는 waste를 {100*(1-p_s_sel['waste']['mean']/p_s_const['waste']['mean']):.2f}% 줄이고 risk를 {100*(p_s_sel['risk']['mean']-p_s_const['risk']['mean']):+.3f} percentage point 바꿨다. 두 candidate의 절대 위험은 통과했지만 paired relative-risk와 waste gate를 동시에 통과하지 못해 최종 정책은 5/5에서 alpha 0이었다.

### 2.2 Public simulated domains

FD001-FD004에서 constant와 selected amplitude 모두 0/5 인증이었다. Selected amplitude의 waste point estimate가 낮은 경우도 있었지만 배포 성과로 계산하지 않았다. FD002와 FD004에서는 risk가 크게 증가한 seed도 있었다.

### 2.3 Paper-inspired 3-LSTM transfer

원본 MATLAB/Simulink 코드와 checkpoint가 없어 별도 PyTorch reconstruction을 FD002 complete trajectories에 적용했다. 두 seed 평균 endpoint RMSE는 PHT chain {pt['aggregate']['endpoint_rmse_pht']['mean']:.2f}, local single-LSTM baseline {pt['aggregate']['endpoint_rmse_baseline']['mean']:.2f}였지만 seed별 PHT endpoint RMSE는 {pt['runs'][0]['endpoint_rmse_pht']:.2f}와 {pt['runs'][1]['endpoint_rmse_pht']:.2f}로 크게 달랐다. 이는 feasibility evidence이며 원 논문 재현이나 일반적 개선 claim이 아니다.

## 3. ABC: Incremental-risk shield와 gain ranker

| 정책 | Risk | Incremental failure | Rescue | F1 | Excess | Per-edge 사용률 |
|---|---:|---:|---:|---:|---:|---:|
| Scalar | {pct(b_scalar['risk'])} | 0 | 0 | {b_scalar['f1']:.5f} | {b_scalar['excess']:.5f} | 0% |
| Per-edge | {pct(b_edge['risk'])} | {pct(b_edge['incremental'])} | {pct(b_edge['rescue'])} | {b_edge['f1']:.5f} | {b_edge['excess']:.5f} | 100% |
| Structured gain router | {pct(b_gain['risk'])} | {pct(b_gain['incremental'])} | {pct(b_gain['rescue'])} | {b_gain['f1']:.5f} | {b_gain['excess']:.5f} | {pct(b_gain['use'])} |

Structured router의 risk classifier는 평균 ROC-AUC {auc_struct:.3f}, AP {ap_struct:.3f}였다. Aggregate feature model의 ROC-AUC {auc_agg:.3f}보다 높았다.

Structured gain router는 scalar 대비 whole risk를 {100*(b_gain['risk']-b_scalar['risk']):+.3f} point 바꾸고, incremental failure {pct(b_gain['incremental'])}, rescue {pct(b_gain['rescue'])}를 기록했다. Excess는 {100*(1-b_gain['excess']/b_scalar['excess']):.2f}% 감소, F1은 {100*(b_gain['f1']/b_scalar['f1']-1):.2f}% 상대 증가했다. 5/5 seed에서 인증됐지만 실용 승급 기준에는 미달했다.

Per-edge 전면 적용은 excess를 더 많이 줄였지만 incremental failure가 {pct(b_edge['incremental'])}로 커졌다. Router는 이 위험의 일부를 통제하는 데 성공했지만 gain ranker가 특별히 큰 이득 사례를 집중 선택하지 못했다.

## 4. C: Stable feature bank와 reversible preview

### 4.1 Medium tier 대표 결과

| Regime, gate | Bin utility | Stable direct | Stable preview | Full-info preview diagnostic |
|---|---:|---:|---:|---:|
| Mixture, perfect | {c_cells['mixture_shift']['perfect']['bin_only_direct']['utility']:.4f} | {c_cells['mixture_shift']['perfect']['stable_bank_direct']['utility']:.4f} | {c_cells['mixture_shift']['perfect']['stable_bank_preview']['utility']:.4f} | {c_cells['mixture_shift']['perfect']['fullinfo_preview_diag']['utility']:.4f} |
| Mixture, uniform | {c_cells['mixture_shift']['uniform_error']['bin_only_direct']['utility']:.4f} | {c_cells['mixture_shift']['uniform_error']['stable_bank_direct']['utility']:.4f} | {c_cells['mixture_shift']['uniform_error']['stable_bank_preview']['utility']:.4f} | {c_cells['mixture_shift']['uniform_error']['fullinfo_preview_diag']['utility']:.4f} |
| Response, uniform | {c_cells['response_shift']['uniform_error']['bin_only_direct']['utility']:.4f} | {c_cells['response_shift']['uniform_error']['stable_bank_direct']['utility']:.4f} | {c_cells['response_shift']['uniform_error']['stable_bank_preview']['utility']:.4f} | {c_cells['response_shift']['uniform_error']['fullinfo_preview_diag']['utility']:.4f} |
| Action-context, uniform | {c_cells['action_context_stress']['uniform_error']['bin_only_direct']['utility']:.4f} | {c_cells['action_context_stress']['uniform_error']['stable_bank_direct']['utility']:.4f} | {c_cells['action_context_stress']['uniform_error']['stable_bank_preview']['utility']:.4f} | {c_cells['action_context_stress']['uniform_error']['fullinfo_preview_diag']['utility']:.4f} |

Stable selection은 거의 모든 조건에서 B를 유지했다. Medium diagnostics의 macro-AUC는 D {c_auc['medium']['D']:.3f}, BD {c_auc['medium']['BD']:.3f}였지만, partial-feedback utility evidence가 두 selection fold에서 동시에 양수인 경우는 드물었다.

Mixture-perfect에서 preview utility는 약 {c_cells['mixture_shift']['perfect']['stable_bank_preview']['utility']-c_cells['mixture_shift']['perfect']['bin_only_direct']['utility']:+.4f} 개선됐다. Mixture-uniform에서는 거의 동일했고, action-context에서는 악화됐다. Full-information diagnostic은 mixture에서 더 큰 potential gain을 보였으므로 정보 제한과 selection variance가 남아 있다.

Low-recoverability는 직접 정책 utility가 약 0.30이어도 safe-completion lower bound 40%를 통과하지 못해 모든 방법이 0/5 인증, 최종 stop이었다. 현재 preview의 정확도와 행동 효과로는 행동집합 병목을 해결하지 못했다.

## 5. 통합, 외부 이전, 재현성

A-C 통합 상태는 `{integ['status']}`다. A primary direct certification 4/5, C low-recoverability certification 0/5로 사전 조건을 충족하지 못해 의도적으로 실행하지 않았다.

실제 LLM/AgentDojo, 원본 MATLAB PHT checkpoint, 실제 pretrained KITTI/BDD detector+NMS 평가는 현재 실행 자산이 없어 미실행으로 기록했다. 외부 자산 부재를 모델 실패와 혼동하지 않았다.

v9 패키지는 v8 원본을 보존하며, 새 seed는 1301, 1303, 1307, 1319, 1327이다. A와 C의 여러 정책 결과는 같은 root의 counterfactual branch이므로 독립 표본으로 세지 않는다. PHT 공개 엔진은 seed split 사이에 재사용된다.

## 6. 최종 채택 판단

| 방향 | 채택 | 조건부 유지 | 보류 |
|---|---|---|---|
| A | Anchored medium evidence policy를 인증 가능한 기준 후보로 유지 | Conditional medium과 strong tier를 sensitivity candidate로 유지 | Content-safe 개선 전 전면 routing 채택 |
| PHT | Constant policy | Synthetic amplitude path를 연구 후보로 유지 | Public FD 배포와 일반 우위 claim |
| ABC | Structured risk shield/gain router를 인증 가능한 소폭 개선으로 유지 | Per-edge를 geometry 상한 후보로 유지 | 실용 우위 claim과 실제 detector claim |
| C | Bin-only direct와 독립 인증 | Full-information gain을 diagnostic headroom으로 유지 | Stable preview의 일반적 우위 claim |

## 7. 다음 작업

1. A: medium state evidence의 실제 측정 오류를 모델링하고 content-safe reference anchoring을 강화한다.
2. PHT: 더 큰 독립 엔진 cohort에서 alpha 0.25 path의 relative-risk noninferiority를 재검증하고, paper-inspired reconstruction은 모델 안정화부터 수행한다.
3. ABC: 현재 structured shield를 실제 frozen detector proposals로 이전하고 gain ranker의 conditional excess 예측력을 별도 평가한다.
4. C: reversible preview의 정확도·비용을 개선하거나 새로운 rollback action을 추가하고, partial-feedback selection 표본 효율을 높인다.
5. Integration: A와 C가 각각 standalone gate를 통과하기 전에는 실행하지 않는다.
'''
(REP/'AI_Reliability_Revision_v9_Analysis_KO.md').write_text(md,encoding='utf-8');(REP/'AI_Reliability_Revision_v9_Analysis_KO.txt').write_text(md,encoding='utf-8')
print('built v9 report')
