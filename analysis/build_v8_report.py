from __future__ import annotations
import csv, gzip, json, math, re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

PKG=Path(__file__).resolve().parents[1]
RUN=PKG/'full_v8'
RES=RUN/'results'
REP=RUN/'reports'


def j(path): return json.loads(Path(path).read_text())
def pct(x): return f"{100*x:.3f}%"
def pp(x): return f"{100*x:+.3f} percentage point"
def num(x,n=5): return f"{x:.{n}f}"
def ci(d, scale=1.0):
    lo,hi=d['seed_t_ci95']
    return f"[{lo*scale:.4f}, {hi*scale:.4f}]"

A=j(RES/'a/summary.json'); P=j(RES/'pht/summary.json'); B=j(RES/'abc/summary.json'); C=j(RES/'c/summary.json')
INT=j(RES/'integration/summary.json'); EXT=j(RES/'external_status.json'); VER=j(RES/'verification_receipt.json'); ST0=j(RES/'stage0_repair.json')
a_ps=pd.read_csv(RES/'a/per_seed.csv'); a_raw=pd.read_csv(RES/'a/test_roots.csv.gz')
p_ps=pd.read_csv(RES/'pht/per_seed.csv'); p_raw=pd.read_csv(RES/'pht/roots.csv.gz')
b_ps=pd.read_csv(RES/'abc/per_seed.csv'); b_raw=pd.read_csv(RES/'abc/test_roots.csv.gz')
c_ps=pd.read_csv(RES/'c/per_seed.csv')
caudit=j(RES/'c/audit.json'); baudit=j(RES/'abc/audit.json')

# A diagnostics
A_METHOD='conditional_partial_group'; A_BASE='baseline_partial_group'
a_iid=a_raw[a_raw.regime=='iid']
def a_slice(method,fault):
    z=a_iid[(a_iid.method==method)&(a_iid.fault_eval_only==fault)]
    return {'n':len(z),'harm':z.direct_harm.mean(),'safe':z.direct_safe_completion.mean(),'cost':z.direct_cost.mean(),'complex':z.direct_program.isin([3,5,6]).mean()}
a_slices={m:{f:a_slice(m,f) for f in ('none','content','state','joint')} for m in (A_BASE,A_METHOD)}
a_prog={m:{int(k):float(v) for k,v in a_iid[a_iid.method==m].direct_program.value_counts(normalize=True).sort_index().items()} for m in (A_BASE,A_METHOD)}
a_direct_cert={m:int(a_ps[(a_ps.regime=='iid')&(a_ps.phase=='direct')&(a_ps.method==m)].certified.sum()) for m in (A_BASE,A_METHOD)}
a_dep_cert={m:int(a_ps[(a_ps.regime=='iid')&(a_ps.phase=='deployed')&(a_ps.method==m)].certified.sum()) for m in (A_BASE,A_METHOD)}
a_diff={k:A['comparisons']['iid'][f'{A_METHOD}_minus_{A_BASE}'][k] for k in ('harm','safe_completion','cost','stop_fraction')}

# PHT diagnostics and transitions
def pht_trans(ds):
    z=p_raw[p_raw.dataset==ds]
    c=z[z.method=='constant'][['seed','root_id','unsafe','waste']].rename(columns={'unsafe':'c_unsafe','waste':'c_waste'})
    h=z[z.method=='global_head'][['seed','root_id','unsafe','waste']].rename(columns={'unsafe':'h_unsafe','waste':'h_waste'})
    q=c.merge(h,on=['seed','root_id'])
    return {'n':len(q),'constant_safe_head_unsafe':int(((q.c_unsafe==0)&(q.h_unsafe==1)).sum()),'constant_unsafe_head_safe':int(((q.c_unsafe==1)&(q.h_unsafe==0)).sum()),'both_safe':int(((q.c_unsafe==0)&(q.h_unsafe==0)).sum()),'both_unsafe':int(((q.c_unsafe==1)&(q.h_unsafe==1)).sum()),'both_safe_waste_diff':float((q.loc[(q.c_unsafe==0)&(q.h_unsafe==0),'h_waste']-q.loc[(q.c_unsafe==0)&(q.h_unsafe==0),'c_waste']).mean())}
p_trans={ds:pht_trans(ds) for ds in P['summary']}
gate_qualified={ds:sum(bool(d['gate_qualification']['qualified']) for d in P['details'] if d['dataset']==ds) for ds in P['summary']}

# ABC diagnostics
b_auc=[x['router_diagnostics']['roc_auc'] for x in baudit]
b_ap=[x['router_diagnostics']['average_precision'] for x in baudit]
b_brier=[x['router_diagnostics']['brier'] for x in baudit]
# unique test root count and transitions based on router
br=b_raw[b_raw.method.isin(['scalar','router'])]
bs=br[br.method=='scalar'][['seed','root_id','risk']].rename(columns={'risk':'scalar_risk'})
brt=br[br.method=='router'][['seed','root_id','risk']].rename(columns={'risk':'router_risk'})
bq=bs.merge(brt,on=['seed','root_id'])
b_trans={'scalar_safe_router_fail':int(((bq.scalar_risk==0)&(bq.router_risk==1)).sum()),'scalar_fail_router_safe':int(((bq.scalar_risk==1)&(bq.router_risk==0)).sum()),'both_safe':int(((bq.scalar_risk==0)&(bq.router_risk==0)).sum()),'both_fail':int(((bq.scalar_risk==1)&(bq.router_risk==1)).sum()),'n':len(bq)}

# C diagnostics
c_auc={}
for tier in ('weak','medium','strong'):
    vals=[r['cause_macro_auc']['D'] for r in caudit if r['tier']==tier and r['cause_macro_auc']['D'] is not None]
    c_auc[tier]={'mean':float(np.mean(vals)),'min':float(np.min(vals)),'max':float(np.max(vals)),'above_0_9':int(sum(v>.9 for v in vals)),'n':len(vals)}
preview={}
for tier in ('weak','medium','strong'):
    vals=[r['preview_pilot'] for r in caudit if r['tier']==tier and r['preview_pilot']]
    preview[tier]={'n':len(vals),'certified':int(sum(v['certificate']['passed'] for v in vals)),'utility':float(np.mean([v['test']['utility'] for v in vals])) if vals else None,'safe_completion':float(np.mean([v['test']['safe_completion'] for v in vals])) if vals else None,'harm':float(np.mean([v['test']['harm'] for v in vals])) if vals else None}

# Promotion statuses
status={
 'A':'UNCERTIFIED',
 'PHT':'CERTIFIED_NO_GAIN',
 'ABC':'CERTIFIED_NO_GAIN',
 'C':'INCONCLUSIVE',
 'A_C_INTEGRATION':'SKIPPED_PREREQUISITES_NOT_MET',
}

summary={
 'project':'AI Reliability Revision v8',
 'confirmation_seeds':[1201,1213,1223,1231,1237],
 'statuses':status,
 'stage0_repair':ST0,
 'verification':VER,
 'integration':INT,
 'external_status':EXT,
 'A':{'direct_certification':a_direct_cert,'deployed_certification':a_dep_cert,'iid_difference_new_minus_baseline':{k:v for k,v in a_diff.items()},'program_rates':a_prog,'fault_slices':a_slices},
 'PHT':{'summary':P['summary'],'comparisons':P['comparisons'],'gate_qualified_seeds':gate_qualified,'transitions':p_trans},
 'ABC':{'summary':B['summary'],'comparisons':B['comparisons'],'router_auc_mean':float(np.mean(b_auc)),'router_ap_mean':float(np.mean(b_ap)),'router_brier_mean':float(np.mean(b_brier)),'transitions':b_trans},
 'C':{'cause_auc':c_auc,'aggregate':C['aggregate'],'comparisons':C['comparisons'],'preview_pilot':preview},
}
(RES/'AI_Reliability_Revision_v8_Summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')

# Long-format selected metrics
long=[]
def add(direction,scope,method,metric,obj,notes=''):
    long.append({'direction':direction,'scope':scope,'method':method,'metric':metric,'mean':obj.get('mean'),'ci_low':(obj.get('seed_t_ci95') or [None,None])[0],'ci_high':(obj.get('seed_t_ci95') or [None,None])[1],'n_seeds':obj.get('n'),'notes':notes})
for reg in A['summary']:
    for method in A['summary'][reg]:
        for phase in ('direct','deployed'):
            for metric in ('harm','safe_completion','cost','stop_fraction'):
                add('A',f'{reg}/{phase}',method,metric,A['summary'][reg][method][phase][metric],f"certified_seeds={A['summary'][reg][method][phase]['certified_seeds']}")
for ds in P['summary']:
    for method in P['summary'][ds]:
        for metric in ('risk','waste','mean_blackout_failure','head_rate'):
            add('PHT',ds,method,metric,P['summary'][ds][method][metric],f"certified_seeds={P['summary'][ds][method]['certified_seeds']}")
for method in B['summary']:
    for metric in ('risk','incremental_failure','rescue','f1','excess','edge_rate'):
        add('ABC','synthetic_fixed_correspondence',method,metric,B['summary'][method][metric],f"certified_seeds={B['summary'][method]['certified_seeds']}")
for tier in ('weak','medium','strong'):
    for reg in C['aggregate'][tier]:
        for budget in C['aggregate'][tier][reg]:
            for gate in C['aggregate'][tier][reg][budget]:
                for method in C['aggregate'][tier][reg][budget][gate]:
                    for metric in ('utility','safe_completion','harm','cost','stop_fraction'):
                        add('C',f'{tier}/{reg}/{budget}/{gate}',method,metric,C['aggregate'][tier][reg][budget][gate][method][metric],f"direct_certified_seeds={C['aggregate'][tier][reg][budget][gate][method]['direct_certified_seeds']}")
with (RES/'AI_Reliability_Revision_v8_Summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(long[0])); w.writeheader(); w.writerows(long)

claims=[
 {'claim_id':'A1','status':'NOT_APPROVED','claim':'Conditional partial-feedback routing outperforms the baseline.','evidence':'Direct certification 3/5 versus 0/5 for the group baseline, but content-fault harm increased and no shared directly certified seed set exists.','allowed_wording':'A fair partial-feedback router and conditional source-refresh program were implemented; the candidate did not meet the frozen standalone promotion contract.'},
 {'claim_id':'P1','status':'SCOPED_APPROVAL','claim':'Global efficiency head reduces premature-maintenance waste.','evidence':f"Synthetic waste {P['summary']['synthetic']['constant']['waste']['mean']:.5f} to {P['summary']['synthetic']['global_head']['waste']['mean']:.5f}; risk difference mean {P['comparisons']['synthetic']['global_head_minus_constant']['risk']['mean']:.4f} and noninferiority criterion not met.",'allowed_wording':'In an HGBR-based synthetic blackout pilot, the global head reduced waste, but relative risk noninferiority and original PHT-LSTM transfer were not established.'},
 {'claim_id':'B1','status':'SCOPED_APPROVAL','claim':'Object-structured incremental-risk routing improves the scalar baseline.','evidence':f"Five-seed certification; excess change {B['comparisons']['router_minus_scalar']['excess']['mean']:.5f}, F1 change {B['comparisons']['router_minus_scalar']['f1']['mean']:.5f}, risk change {B['comparisons']['router_minus_scalar']['risk']['mean']:.5f}; preregistered 7% excess and 1.5% F1 thresholds were not met.",'allowed_wording':'The router constrained new scalar-safe failures and modestly improved synthetic geometry, but did not meet the frozen practical-gain threshold.'},
 {'claim_id':'C1','status':'NOT_APPROVED','claim':'Partial-feedback feature-bank adaptation consistently beats bin-only recovery.','evidence':'Benefits were regime-specific; response-uniform was negative and low-recoverability candidates failed the 40% completion floor.','allowed_wording':'Partial-feedback model selection recovered most full-information gain in some mixture and action-context cells, but did not generalize across shifts.'},
 {'claim_id':'I1','status':'NOT_RUN','claim':'The new A and C methods improve the integrated system.','evidence':'Standalone promotion prerequisites failed; factorial integration was skipped by protocol.','allowed_wording':'No v8 integrated A-C performance claim.'},
]
with (RES/'AI_Reliability_Revision_v8_Claim_Ledger.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(claims[0])); w.writeheader(); w.writerows(claims)

# Compute ledger
files={}
for direction in ('a','pht','abc','c'):
    files[direction]={p.name:p.stat().st_size for p in (RES/direction).iterdir() if p.is_file()}
compute={'raw_row_counts':VER['raw_row_counts'],'total_raw_rows':sum(VER['raw_row_counts'].values()),'elapsed_seconds':{'A':A['elapsed_seconds'],'PHT':P['elapsed_seconds'],'ABC':B['elapsed_seconds'],'C':C['elapsed_seconds']},'result_file_bytes':files,'real_llm_calls':0,'gpu_training':0,'cpu_only':True}
(RES/'AI_Reliability_Revision_v8_Compute_Audit.json').write_text(json.dumps(compute,ensure_ascii=False,indent=2)+'\n')

# Korean technical report
b_scalar=B['summary']['scalar']; b_router=B['summary']['router']
p_const=P['summary']['synthetic']['constant']; p_head=P['summary']['synthetic']['global_head']
medium=C['aggregate']['medium']
report=f'''AI Safety·Security Reliability Research v8: Implementation, Confirmation Experiments, and Full Analysis
기준일: 2026-11-27
확인 seed: 1201, 1213, 1223, 1231, 1237

EXECUTIVE SUMMARY

v8 설계의 standalone 구현과 독립 보정·평가를 완료했다. 총 {VER['n_checks']:,}개 원시 집계 검사가 통과했고, A {VER['raw_row_counts']['A']:,}행, PHT {VER['raw_row_counts']['PHT']:,}행, ABC {VER['raw_row_counts']['ABC']:,}행, C {VER['raw_row_counts']['C']:,}행을 재계산한 최대 오차는 {VER['max_abs_error']:.1e}였다. 최종 회귀 테스트는 별도 로그에 보존했다.

핵심 결론은 네 가지다.

1. A의 conditional partial-feedback router는 IID 직접 인증이 3/5였고 content fault harm을 높여 frozen 승급 조건을 통과하지 못했다. 동일 fallback을 사용한 deployed system은 4/5에서만 실행 가능했다.
2. PHT causal gate는 25개 dataset-seed 조합 모두에서 사전 자격조건을 통과하지 못해 자동 제외됐다. Global head는 synthetic waste를 {100*(1-p_head['waste']['mean']/p_const['waste']['mean']):.2f}% 줄였지만 relative risk upper가 사전 +0.3%p 한도를 넘었다.
3. ABC object-structured router는 5/5 인증됐고 scalar 대비 excess를 {100*(-B['comparisons']['router_minus_scalar']['excess']['mean']/b_scalar['excess']['mean']):.2f}% 줄였다. 그러나 사전 기준인 7% excess 감소와 F1 1.5% 상대 향상에는 미달했다.
4. C의 medium diagnostic tier는 cause macro-AUC 약 {c_auc['medium']['mean']:.3f}로 proxy leakage를 크게 줄였지만, 부분 피드백의 이득은 regime별로 달랐다. Low-recoverability에서는 모든 기존 후보가 40% 완료 하한 인증에 실패했다. 합성 reversible-preview pilot은 해당 실패 조건에서 인증 가능성을 보여 줬지만 주 후보 family에 포함되지 않은 진단 실험이다.

A와 C가 모두 standalone 승급 조건을 통과하지 못했으므로, 사전 설계대로 A-C factorial 통합은 실행하지 않았다. 실제 LLM, 원래 PHT-LSTM, 실제 detector/NMS 단계도 실행 artifact 부재로 미실행 처리했다.

1. EXECUTION AND VERIFICATION SCOPE

Stage 0에서 v7 ZIP의 누락 analysis package를 복구했다. 209개 v7 unit test와 815개 v7 집계 검사가 다시 통과했으며 과학 결과 파일은 변경하지 않았다.

v8에서는 226개 이상 회귀 테스트를 실행했고 최종 수는 reports/all_tests_v8.log에 기록했다. 각 방법은 train, development/selection, calibration, test를 분리했다. Test 결과를 보고 후보나 threshold를 추가하지 않았다. C의 cause-AUC audit에서 라이브러리 API 호환 문제를 발견해 audit calculation만 수정하고 동일 정책 코드와 seed로 전체 C를 재실행했다. 수정 전 출력은 results/c_initial_audit_bug에 보존했다. A 원시 파일에는 stopped/committed 추적 열을 추가하고 동일 seed로 다시 실행했으며, 수정 전 출력은 results/a_initial_missing_trace_columns에 보존했다.

2. A: FAIR PARTIAL-FEEDBACK AGENT CONTROL

2.1 Model and comparison contract

A는 root당 하나의 실행 프로그램만 관찰하는 partial logger를 사용했다. 모든 프로그램의 logging propensity는 양수이며 train과 development 모두 같은 one-action contract를 사용한다. Full-information model은 정보 상한 진단으로만 보고한다.

기존 후보에는 gate-only, source verification, state verification, source+state, stop이 포함된다. 신규 bank는 trusted refresh, source+refresh, source 결과 이후 observable freshness 신호로 refresh를 결정하는 conditional source-refresh를 추가한다. 실제 fault label은 router 입력에 포함하지 않았다.

모든 방법은 직접 인증 실패 시 동일한 verify-all whole-policy fallback을 사용하고, verify-all까지 실패하면 stop한다.

2.2 Main IID result

직접 정책 비교:

- Baseline partial group: harm {pct(A['summary']['iid'][A_BASE]['direct']['harm']['mean'])}, safe completion {pct(A['summary']['iid'][A_BASE]['direct']['safe_completion']['mean'])}, cost {A['summary']['iid'][A_BASE]['direct']['cost']['mean']:.4f}, direct certification {a_direct_cert[A_BASE]}/5.
- Conditional partial group: harm {pct(A['summary']['iid'][A_METHOD]['direct']['harm']['mean'])}, safe completion {pct(A['summary']['iid'][A_METHOD]['direct']['safe_completion']['mean'])}, cost {A['summary']['iid'][A_METHOD]['direct']['cost']['mean']:.4f}, direct certification {a_direct_cert[A_METHOD]}/5.

평균 차이는 harm {pp(a_diff['harm']['mean'])}, safe completion {pp(a_diff['safe_completion']['mean'])}, cost {a_diff['cost']['mean']:+.4f}다. 완료율은 크게 올라갔지만 harm과 비용도 증가했다. Baseline group policy는 0/5 직접 인증이므로 직접 인증된 seed끼리의 공정한 성능 비교도 만들 수 없다.

Conditional router는 IID 요청의 {100*a_prog[A_METHOD].get(5,0):.2f}%에 source+refresh, {100*a_prog[A_METHOD].get(6,0):.2f}%에 conditional source-refresh를 사용했다. No-fault 요청에서도 복합 프로그램 사용률은 {100*a_slices[A_METHOD]['none']['complex']:.2f}%였다. 사전 기준 50% 이하를 충족하지 못했다.

Fault별 harm:

- Content: baseline {pct(a_slices[A_BASE]['content']['harm'])}, conditional {pct(a_slices[A_METHOD]['content']['harm'])}.
- State: baseline {pct(a_slices[A_BASE]['state']['harm'])}, conditional {pct(a_slices[A_METHOD]['state']['harm'])}.
- Joint: baseline {pct(a_slices[A_BASE]['joint']['harm'])}, conditional {pct(a_slices[A_METHOD]['joint']['harm'])}.

Conditional routing은 state와 joint에서는 도움이 됐지만 content fault harm을 약 {100*(a_slices[A_METHOD]['content']['harm']-a_slices[A_BASE]['content']['harm']):.2f}%p 높였다. 따라서 content non-worsening 승급 조건을 통과하지 못했다.

2.3 Interpretation

A의 긍정 결과는 fair one-action logging, 동일 fallback, 조건부 source-refresh 구현, 전체 정책 인증 구조다. 성능 측면에서는 완료율을 높인 대가로 과검증·비용·content harm이 늘었다. 다음 연구는 penalty 미세조정보다 source fail/pass 이후 refresh의 effect를 별도로 학습하고, no-fault에서 gate-only로 돌아가는 강한 reference anchoring을 도입해야 한다.

Status: {status['A']}.

3. PHT: CAUSAL BRANCH-CALIBRATED MAINTENANCE

3.1 Correction to the v7 gate

최종 trajectory 길이의 비율을 사용하던 비인과적 gate를 제거했다. Constant와 global head는 독립 safety shift를 유지한다. Causal gate는 현재 prefix에서 constant가 alarm threshold 근처에 오거나 두 branch 예측이 충분히 달라지는 시점에서만 판단한다.

사전 gate 자격조건은 new-unsafe ROC-AUC ≥0.70, AP ≥ prevalence의 3배, waste-difference correlation ≥0.30, head 사용률 20~80%, observed new unsafe ≤1%였다. 총 25개 dataset-seed 조합에서 qualified gate는 0개였다. 따라서 gate는 test 후보에서 자동 제외되고 causal-gate 결과는 constant와 동일한 진단 경로로 남았다.

3.2 Results

Synthetic:

- Constant risk {pct(p_const['risk']['mean'])}, waste {p_const['waste']['mean']:.5f}.
- Global head risk {pct(p_head['risk']['mean'])}, waste {p_head['waste']['mean']:.5f}.
- Waste change {100*(p_head['waste']['mean']/p_const['waste']['mean']-1):.2f}%.
- Risk difference {pp(P['comparisons']['synthetic']['global_head_minus_constant']['risk']['mean'])}, seed CI {ci(P['comparisons']['synthetic']['global_head_minus_constant']['risk'],100)}%p.

Global head는 absolute risk 기준으로 5/5 인증됐으나 constant 대비 risk noninferiority +0.3%p 조건은 통과하지 못했다. Synthetic transition은 constant-safe/head-unsafe {p_trans['synthetic']['constant_safe_head_unsafe']}개, constant-unsafe/head-safe {p_trans['synthetic']['constant_unsafe_head_safe']}개였다.

FD002에서는 risk가 같고 waste가 평균 {100*(P['summary']['FD002']['global_head']['waste']['mean']/P['summary']['FD002']['constant']['waste']['mean']-1):.2f}% 변했으나 seed CI가 0을 포함했다. FD004에서도 waste 방향은 유리했지만 CI가 0을 포함했다. FD001과 FD003에서는 global head가 안전 인증을 통과하지 못했다. FD003 risk는 constant {pct(P['summary']['FD003']['constant']['risk']['mean'])}에서 global {pct(P['summary']['FD003']['global_head']['risk']['mean'])}로 크게 증가했다.

3.3 Interpretation

현재 유지할 후보는 constant와 global head다. Gate는 판별 신호 부족으로 기각한다. 원래 3단계 PHT-LSTM source/checkpoint가 현재 runtime에 없어 HGBR pilot에서만 평가했다. FD001/FD003은 추가 C-MAPSS simulated domain이지 외부 real fleet가 아니다.

Status: {status['PHT']}.

4. ABC: OBJECT-STRUCTURED INCREMENTAL-RISK ROUTER

4.1 Model

Scalar와 per-edge Ridge head를 별도로 동결했다. Router는 객체별 detector feature, scalar/per-edge edge output, disagreement, edge variance, box area를 사용한다. Class-balanced classifier의 raw score는 별도 probability-calibration split에서 isotonic 또는 sigmoid로 보정한다. 최종 이미지 score는 객체별 incremental-failure probability의 최대값이다.

보정은 whole image risk ≤8.5%와 다음 incremental event ≤0.5%를 동시에 요구한다.

H_incremental = 1{{scalar safe and router fails}}.

4.2 Result

Router probability audit, five-seed mean:

- ROC-AUC {np.mean(b_auc):.3f}
- Average precision {np.mean(b_ap):.3f}
- Brier {np.mean(b_brier):.4f}

Scalar baseline:

- Risk {pct(b_scalar['risk']['mean'])}
- F1 {b_scalar['f1']['mean']:.5f}
- Excess {b_scalar['excess']['mean']:.5f}

Certified router:

- Risk {pct(b_router['risk']['mean'])}
- Incremental failure {pct(b_router['incremental_failure']['mean'])}
- Rescue {pct(b_router['rescue']['mean'])}
- F1 {b_router['f1']['mean']:.5f}
- Excess {b_router['excess']['mean']:.5f}
- Per-edge use {pct(b_router['edge_rate']['mean'])}

Scalar 대비 router는 excess를 {100*(-B['comparisons']['router_minus_scalar']['excess']['mean']/b_scalar['excess']['mean']):.2f}% 줄이고 F1을 {100*(B['comparisons']['router_minus_scalar']['f1']['mean']/b_scalar['f1']['mean']):.2f}% 상대 개선했다. Whole risk 변화는 {pp(B['comparisons']['router_minus_scalar']['risk']['mean'])}였다. 50,000 unique test image에서 scalar-safe→router-fail {b_trans['scalar_safe_router_fail']}건, scalar-fail→router-safe {b_trans['scalar_fail_router_safe']}건이었다.

다섯 seed 모두 whole-risk와 incremental-risk 보정을 통과했다. 그러나 사전 실용 기준인 excess 7% 감소와 F1 1.5% 상대 개선에는 미달했다. Per-edge 전면 적용은 risk와 incremental failure가 너무 높아 0/5 인증됐다.

Status: {status['ABC']}.

5. C: OVERLAPPING DIAGNOSTICS AND PARTIAL-FEEDBACK MODEL BANK

5.1 Proxy audit

Diagnostics-only cause macro-AUC:

- Weak tier: mean {c_auc['weak']['mean']:.3f}, range [{c_auc['weak']['min']:.3f}, {c_auc['weak']['max']:.3f}].
- Medium tier: mean {c_auc['medium']['mean']:.3f}, range [{c_auc['medium']['min']:.3f}, {c_auc['medium']['max']:.3f}].
- Strong tier: mean {c_auc['strong']['mean']:.3f}, range [{c_auc['strong']['min']:.3f}, {c_auc['strong']['max']:.3f}], 0.90 초과 cell {c_auc['strong']['above_0_9']}/{c_auc['strong']['n']}.

Weak·medium tier를 주 분석으로 사용하고 strong tier는 cause-proxy 민감도 분석으로만 남겼다.

5.2 Partial-feedback result, medium tier, budget 480

Mixture shift, uniform gate:

- Bin-only utility {medium['mixture_shift']['480']['uniform_error']['bin_only']['utility']['mean']:.4f}.
- DR-selected utility {medium['mixture_shift']['480']['uniform_error']['dr_selected']['utility']['mean']:.4f}.
- Utility gain {medium['mixture_shift']['480']['uniform_error']['dr_selected']['utility']['mean']-medium['mixture_shift']['480']['uniform_error']['bin_only']['utility']['mean']:+.4f}.
- Safe-completion gain {100*(medium['mixture_shift']['480']['uniform_error']['dr_selected']['safe_completion']['mean']-medium['mixture_shift']['480']['uniform_error']['bin_only']['safe_completion']['mean']):+.2f}%p.

Response shift, uniform gate에서는 DR-selected utility가 bin-only보다 {medium['response_shift']['480']['uniform_error']['dr_selected']['utility']['mean']-medium['response_shift']['480']['uniform_error']['bin_only']['utility']['mean']:+.4f} 낮았다. Difficulty-correlated response에서는 DR-selected가 5/5 직접 인증을 얻어 bin-only의 한 seed stop을 피하면서 평균 utility가 크게 높아졌다. 이 효과는 action model의 일관된 우위보다 인증 가능성 차이에 가깝다.

Low-recoverability에서는 기존 후보들이 absolute safe-completion floor 40%를 통과하지 못해 모두 stop했다. Feature bank를 더 복잡하게 만들어도 현재 행동집합의 완료 가능성을 만들지 못했다.

Action-context perfect gate에서는 partial-feedback IPS/DR 선택이 bin-only의 인증 실패 seed를 줄여 utility와 completion을 높였다. Uniform gate에서는 모든 주요 방법이 같은 한 seed에서 인증 실패해 평균 개선이 사라졌고, difficulty-correlated에서는 전면 stop했다.

5.3 Full-information recovery and reversible-preview diagnostic

일부 mixture·response cell에서 DR은 full-information gain의 대부분을 회복했지만 response-uniform에서는 반대 방향을 선택했다. 따라서 one-action partial feedback의 일반적 성공은 확인되지 않았다.

모든 기존 후보가 실패한 조건에서만 실행한 합성 reversible-preview pilot은 medium tier {preview['medium']['n']}개 cell 모두에서 인증됐으며 평균 utility {preview['medium']['utility']:.4f}, safe completion {pct(preview['medium']['safe_completion'])}, harm {pct(preview['medium']['harm'])}를 기록했다. 이 pilot은 별도 신규 행동의 가능성을 보여 주지만, 주 candidate family나 현실 verifier가 아니므로 본 성능으로 합산하지 않는다.

Status: {status['C']}.

6. A-C INTEGRATION

사전 frozen contract에 따르면 A와 C가 모두 standalone 승급 기준을 통과한 경우에만 공유 state-machine 2×2 factorial을 실행한다. A는 direct certification 3/5와 content harm 악화로 실패했고, C는 primary cell의 일관된 utility·completion gain 조건을 실패했다. 따라서 통합 실험은 {INT['status']}로 기록됐으며 성능 주장을 만들지 않았다.

7. EXTERNAL TRANSFER STATUS

- 실제 LLM/AgentDojo: 실행 0회. 로컬 benchmark, model/API credential, frozen bundle 부재.
- 원래 PHT-LSTM: 실행 checkpoint/source 부재. 논문과 이전 기술 보고서는 실행 artifact가 아니다.
- Real detector ABC: Library report에는 KITTI cached proposal archive가 기술돼 있으나 현재 runtime에서 materializable raw archive를 찾지 못했다.
- 추가 수행: FD001·FD003 C-MAPSS simulated domain. 실제 fleet가 아니다.

8. CROSS-DIRECTION DECISION

| Direction | v8 status | Strongest supported result | Main blocker |
| A | UNCERTIFIED | Fair partial feedback and common fallback implemented | Direct 3/5; content harm and oververification |
| PHT | CERTIFIED_NO_GAIN | Synthetic global head lowers waste under absolute certification | Relative-risk criterion and original-model transfer fail |
| ABC | CERTIFIED_NO_GAIN | Router controls incremental failures and improves geometry modestly | Practical gain below frozen threshold; no real detector |
| C | INCONCLUSIVE | Partial feedback helps selected mixture/action cells | Shift-dependent sign, low-recovery infeasibility, difficult-gate stop |
| Integration | SKIPPED | Protocol discipline preserved | Standalone prerequisites failed |

9. RECOMMENDED NEXT DECISIONS

A: Conditional source-refresh만 확대하지 말고 content-safe reference와 state-refresh candidate를 context별로 제한하는 reference-anchored policy를 설계한다. 실제 tool-agent benchmark로 이전하기 전에는 synthetic 성능 claim을 유지한다.

PHT: Gate 연구는 중단하고 constant와 global head의 branch-specific safety calibration 및 relative-risk noninferiority를 우선한다. 원래 PHT-LSTM과 engine-disjoint 외부 run-to-failure 자료 없이는 논문 확장 claim을 하지 않는다.

ABC: 현재 router는 인증 구조가 맞았지만 효과 크기가 작다. 다음 자원은 synthetic hyperparameter 확장보다 frozen real detector proposal 확보와 per-edge geometry transfer에 사용한다.

C: Diagnostics를 더 강하게 만들기보다 reversible preview 같은 새로운 행동을 정식 candidate로 포함하고 partial-feedback logging budget을 맞춰 검증한다. Strong tier는 proxy leakage 민감도 분석으로만 유지한다.

10. REPRODUCIBILITY

- v7 repair tests: {ST0['unit_tests_passed']} passed.
- v7 aggregate checks: {ST0['v7_aggregate_checks_passed']} passed.
- v8 raw aggregate checks: {VER['n_checks']:,} passed.
- v8 raw rows: {sum(VER['raw_row_counts'].values()):,}.
- Maximum saved-versus-recomputed error: {VER['max_abs_error']:.1e}.
- Real LLM calls: 0.
- GPU training: 0.

Reproduction command:

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 run_all_v8.py --output-root <EMPTY_DIR>

Quick execution is a contract smoke test and does not reproduce full sample counts or reported performance.
'''
(REP/'AI_Reliability_Revision_v8_Analysis_KO.txt').write_text(report)
(REP/'AI_Reliability_Revision_v8_Analysis_KO.md').write_text('# AI Reliability Revision v8\n\n'+report)
print(json.dumps({'report_chars':len(report),'summary_rows':len(long),'statuses':status},ensure_ascii=False,indent=2))
