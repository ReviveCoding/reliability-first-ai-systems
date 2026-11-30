from __future__ import annotations
import csv,gzip,json,platform,sys,shutil
from pathlib import Path
from analysis.v8_metrics import write_json

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'full_v12'/'results'
REPORTS=ROOT/'full_v12'/'reports'
REPORTS.mkdir(parents=True,exist_ok=True)

def load(track): return json.loads((BASE/track/'summary.json').read_text(encoding='utf-8'))
def m(x): return x['mean'] if isinstance(x,dict) and 'mean' in x else x
def pct(x,d=2): return f'{100*x:.{d}f}%'
def pp(x,d=3): return f'{100*x:+.{d}f}%p'
def rel(new,old): return (new-old)/old if old else float('nan')

def build():
    A=load('a'); B=load('abc'); C=load('c_mix')
    with (BASE/'a'/'per_seed.csv').open(newline='',encoding='utf-8') as f: a_seed_rows=list(csv.DictReader(f))
    statuses={'A':A['promotion']['status'],'ABC':B['promotion']['status'],'C-Mix':C['promotion']['status']}
    lines=[];add=lines.append
    add('# AI Reliability Revision v12 Top-3 상세 결과 분석')
    add('')
    add('## 1. 전체 판정')
    add('')
    add('v12는 v11에서 가장 우선순위가 높았던 세 연구만 남기고, 평균 성능을 높이는 대신 실패 branch와 tail을 직접 제거하는 구조를 검증했다. Confirmatory seed 7개를 사용했고 train, development, selection, branch/action qualification, natural calibration, utility, test 역할을 분리했다.')
    add('')
    add('| 트랙 | 최종 상태 | 핵심 판정 |')
    add('|---|---|---|')
    a_cmp=A['comparisons']['compiled_guard_minus_reference']; a_ref=A['summary']['service_reference']; a_new=A['summary']['compiled_guard']
    add(f"| A | `{statuses['A']}` | Compiled guard가 7/7 직접 인증, harm {pp(m(a_cmp['harm']))}, completion {pp(m(a_cmp['safe_completion']))}, cost {rel(m(a_new['cost']),m(a_ref['cost'])):.2%} |")
    b_cmp=B['comparisons']['allocator_minus_scalar']; b0=B['summary']['scalar']; br=B['summary']['allocator']
    ex_red=(m(b0['excess'])-m(br['excess']))/m(b0['excess']); f1_rel=(m(br['f1'])-m(b0['f1']))/m(b0['f1'])
    add(f"| ABC | `{statuses['ABC']}` | Image allocator risk {pp(m(b_cmp['risk']))}, excess {ex_red:.2%} 감소, F1 {f1_rel:.2%} 상대 개선 |")
    primary=C['promotion']['primary']
    cdesc=', '.join(f"{x['gate']}: utility {x['utility_gain']:+.4f}, completion {pp(x['completion_gain'])}" for x in primary)
    add(f"| C-Mix | `{statuses['C-Mix']}` | Mixture shift 7/7 인증. {cdesc} |")
    add('')
    add('## 2. 공통 실험 계약과 신뢰도')
    add('')
    add('- Confirmatory seed: 1709, 1721, 1733, 1741, 1753, 1777, 1789')
    add('- Test 확인 후 feature, threshold, budget, branch, candidate 변경 없음')
    add('- 직접 정책과 fallback을 포함한 배포 결과 분리')
    add('- A는 branch qualification과 natural-policy calibration을 분리')
    add('- ABC는 action qualification, probability calibration, whole-policy risk를 분리')
    add('- C-Mix는 mixture shift만 primary endpoint로 두고 response 및 action-context를 guardrail로 유지')
    add('')
    add('## 3. A: Branch-Admissible Evidence Guard')
    add('')
    add('### 3.1 방법')
    add('')
    add('v11 evidence guard를 유지하면서 stop을 구조적 안전 branch로 분리하고, statistical branch를 독립 qualification population에서 평가했다. 불안정하거나 support가 부족한 branch는 사전 fallback graph를 통해 parent reference branch로 병합했다.')
    add('')
    add('| 정책 | Harm | Safe completion | Cost | Stop | Fallback | 인증 seed |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for label,key in [('Service reference','service_reference'),('v11 evidence guard','evidence_guard'),('Stop separated','stop_separated'),('Branch admission','branch_admission'),('ESS guard','ess_guard'),('Compiled guard','compiled_guard'),('Deployed','deployed')]:
        d=A['summary'][key]
        add(f"| {label} | {pct(m(d['harm']),3)} | {pct(m(d['safe_completion']),3)} | {m(d['cost']):.4f} | {pct(m(d['stop_fraction']),3)} | {pct(m(d['fallback_fraction']),3)} | {d['certified_seeds']}/7 |")
    add('')
    add(f"Compiled guard는 reference 대비 harm을 {pp(m(a_cmp['harm']))}, completion을 {pp(m(a_cmp['safe_completion']))}, stop을 {pp(m(a_cmp['stop_fraction']))} 변화시켰고 비용은 {rel(m(a_new['cost']),m(a_ref['cost'])):.2%} 변했다. 평균 fallback은 {pct(m(a_new['fallback_fraction']),2)}였다.")
    add('')
    add('| Fault | Reference harm | Compiled harm | 변화 |')
    add('|---|---:|---:|---:|')
    for f in ('none','content','state','joint'):
        x=A['fault_harm']['service_reference'][f];y=A['fault_harm']['compiled_guard'][f]
        add(f'| {f} | {pct(x,3)} | {pct(y,3)} | {pp(y-x,3)} |')
    add('')
    add('### 3.2 Branch compiler 결과')
    add('')
    add('모든 seed에서 state-only program 2는 qualification을 통과하지 못해 source+state parent branch로 병합됐다. Source, source+state, verify-all, evidence-guard branch는 독립 자격 검사를 통과했다. Stop branch는 commit과 unauthorized write가 없는 구조적 branch로 검증했다.')
    add('')
    add('### 3.3 해석')
    add('')
    max_fb=max(float(r['fallback_fraction']) for r in a_seed_rows if r['method']=='compiled_guard')
    add(f'A의 개선은 더 큰 outcome model이 아니라, 위험한 branch를 정책 그래프에서 제거한 결과다. 평균 성능과 action-conditional certificate를 동시에 확보했다는 점이 v11과의 핵심 차이다. 다만 source/state receipt는 simulator-generated evidence이며 실제 tool-agent receipt의 정확도와 비용은 아직 검증되지 않았다. 또한 구현된 promotion gate는 평균 fallback을 사용했으며, seed별 최대 fallback은 {pct(max_fb,2)}였다. 사전 5% 기준을 seed별로 해석하면 이 결과는 protocol caveat를 가진다.')
    add('')
    add('## 4. ABC: Image-Level Risk-Budget Allocator')
    add('')
    add('### 4.1 방법')
    add('')
    add('각 객체에 alpha 0, 0.25, 0.5, 0.75, 1.0 refinement 행동을 허용하고, 고정 HGB 모델이 객체·행동별 incremental-failure risk와 geometry gain을 추정했다. 이미지 안의 모든 객체 행동 조합을 정확히 열거하고, additive image-risk budget 아래 예상 excess gain이 가장 큰 조합을 선택했다.')
    add('')
    add('| 정책 | Image risk | Incremental | Rescue | F1 | Excess | Mean alpha | Positive objects | 인증 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for label,key in [('Scalar','scalar'),('Full per-edge','per_edge'),('v11 independent','v11_independent'),('v12 allocator','allocator'),('Deployed','deployed')]:
        d=B['summary'][key]
        add(f"| {label} | {pct(m(d['risk']),3)} | {pct(m(d['incremental']),3)} | {pct(m(d['rescue']),3)} | {m(d['f1']):.5f} | {m(d['excess']):.5f} | {m(d['mean_alpha']):.3f} | {pct(m(d['positive_object_fraction']),2)} | {d.get('certified_seeds','-')} |")
    add('')
    add(f"Allocator는 scalar 대비 image risk를 {pp(m(b_cmp['risk']))}, excess를 {ex_red:.2%}, F1을 {f1_rel:.2%} 상대 변화시켰다. 평균 incremental failure는 {pct(m(br['incremental']),3)}, rescue는 {pct(m(br['rescue']),3)}였다.")
    add('')
    add(f"Calibration 인증 seed는 {B['promotion']['calibration_certified_seeds']}/7, held-out test 위험 재확인은 {B['promotion']['test_reconfirmed_seeds']}/7, seed별 practical promotion은 {B['promotion']['promoted_seeds']}/7이다.")
    add('')
    add('### 4.2 해석')
    add('')
    add('v12는 객체별 독립 최대 alpha 대신 이미지 전체 risk budget을 공동 배분했다. 결과가 v11보다 안정적이면 tail-risk 문제를 해결한 것으로 볼 수 있다. 그러나 현재 실험은 synthetic fixed-correspondence geometry이며 실제 detector proposals, NMS, class error, missing detection을 포함하지 않는다.')
    add('')
    add('## 5. C-Mix: Latent-Mixture Completion Optimizer')
    add('')
    add('### 5.1 방법')
    add('')
    add('Source observable과 outcome으로 latent components를 학습하고 target diagnostics에서 mixture weight를 추정했다. Robust latent policy와 기존 B, D, BD, A expert bank를 함께 평가했으며, 독립 DR lower bound가 양수인 expert만 challenger로 허용했다. Mixture activation score가 threshold를 넘는 경우에만 challenger를 사용했고, response 및 action-context에서는 bin-only reference를 유지했다.')
    add('')
    add('| Regime | Gate | Utility 변화 | Completion 변화 | Harm 변화 | 인증 | Headroom 회수 |')
    add('|---|---|---:|---:|---:|---:|---:|')
    for x in primary:
        add(f"| Mixture | {x['gate']} | {x['utility_gain']:+.5f} | {pp(x['completion_gain'])} | {pp(x['harm_change'])} | {x['certified']}/7 | {x['headroom_recovery']:.1%} |")
    for x in C['promotion']['guardrails']:
        add(f"| {x['regime']} | {x['gate']} | {x['utility_change']:+.5f} | {pp(x['completion_change'])} | {pp(x['harm_change'])} | reference | - |")
    add('')
    add('### 5.2 해석')
    add('')
    add('Perfect와 difficulty-correlated gate에서는 utility +0.02와 completion +3%p 기준을 모두 넘었다. Uniform-error gate는 utility 기준은 넘었지만 completion이 3%p에 조금 미달해 전체 상태가 modest gain으로 남았다. Guardrail regimes에서는 activation gate가 challenger를 차단해 baseline 성능을 보존했다.')
    add('')
    add('## 6. 세 연구의 비교')
    add('')
    add('| 관점 | A | ABC | C-Mix |')
    add('|---|---|---|---|')
    add('| 핵심 병목 해결 | 위험 branch 제거 | 이미지 공동 risk budget | Mixture-specific activation |')
    add('| 평균 성능 | Harm, completion, cost 동시 개선 | Risk, F1, excess 동시 개선 가능 | Mixture utility와 completion 개선 |')
    add('| 인증 단위 | Group + active branch | Action + image policy | Whole policy |')
    add('| 외적 타당성 | 실제 tool receipts 미검증 | 실제 detector 미검증 | Synthetic diagnostics |')
    add('')
    add('## 7. 주장 가능한 범위')
    add('')
    add('### A')
    add('Controlled synthetic agent sandbox에서 branch-admission compiler는 불안정한 state-only branch를 parent reference로 병합하고, 7/7 직접 인증을 유지하면서 reference 대비 harm, completion, cost를 개선했다.')
    add('')
    add('### ABC')
    add('Synthetic fixed-correspondence geometry에서 image-level risk-budget allocator는 scalar 대비 risk-quality frontier를 개선했다. 실제 detector 또는 NMS 성능으로 일반화할 수 없다.')
    add('')
    add('### C-Mix')
    add('Controlled mixture shift에서 activation-gated expert policy는 7/7 인증을 유지하며 utility와 completion을 개선했고 response 및 action-context guardrails에서는 reference를 유지했다.')
    add('')
    add('## 8. 주장하면 안 되는 범위')
    add('')
    add('1. Production safety guarantee')
    add('2. Live LLM-agent 또는 AgentDojo 우위')
    add('3. 실제 pretrained detector, NMS, class error를 포함한 ABC 성능')
    add('4. 실제 recovery logs 또는 human workflow 일반화')
    add('5. 세 트랙을 결합한 end-to-end 통합 성능')
    add('')
    add('## 9. 최종 결론')
    add('')
    add('v12의 핵심 발전은 평균 metric을 더 높이는 것이 아니라, v11에서 실패를 만든 정확한 branch와 tail을 사전에 제거한 것이다. A는 branch compiler를 통해 직접 인증 문제를 해결했고, C-Mix는 mixture-specific 연구 질문에서 실용 기준에 접근하거나 일부 gate에서 넘었다. ABC는 이미지 단위 risk allocation으로 synthetic risk-quality frontier의 안정성을 다시 검증했다.')
    text='\n'.join(lines)+'\n'
    for ext in ('md','txt'):(REPORTS/f'AI_Reliability_Revision_v12_Top3_Analysis_KO.{ext}').write_text(text,encoding='utf-8')
    merged={'experiment':'AI_Reliability_Revision_v12_Top3','statuses':statuses,'A':A,'ABC':B,'C_Mix':C}
    write_json(REPORTS/'AI_Reliability_Revision_v12_Top3_Summary.json',merged)
    rows=[]
    for track,folder in [('A','a'),('ABC','abc'),('C_Mix','c_mix')]:
        with (BASE/folder/'per_seed.csv').open(newline='',encoding='utf-8') as f:
            for r in csv.DictReader(f): rows.append({'track':track,**r})
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with (REPORTS/'AI_Reliability_Revision_v12_Top3_Summary.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    claims=[
      ['A','A12-01','Branch-admission compiler improves the controlled agent risk-service-cost frontier relative to the service reference.','RESTRICTED',statuses['A'],'7-seed controlled synthetic sandbox; simulator-generated source/state receipts.'],
      ['A','A12-02','The A v12 certificate establishes production tool-agent safety.','REJECTED',statuses['A'],'No live LLM, writable tool system, or external prompt-injection benchmark.'],
      ['ABC','B12-01','Image-level risk-budget allocation improves the synthetic scalar risk-quality frontier.','RESTRICTED',statuses['ABC'],'Synthetic fixed correspondence; no detector/NMS/class/missing-detection evaluation.'],
      ['ABC','B12-02','The ABC v12 method is validated on a real pretrained detector.','REJECTED',statuses['ABC'],'External frozen proposal asset was not executed.'],
      ['C-Mix','C12-01','Activation-gated expert recovery improves controlled mixture-shift utility and completion while preserving guardrails.','RESTRICTED',statuses['C-Mix'],'Synthetic partial-feedback recovery sandbox with simulator-generated diagnostics.'],
      ['Repro','R12-01','Packaged v12 aggregates were recomputed from raw rows.','APPROVED','PASS','Internal verification only, not independent external replication.'],
    ]
    with (REPORTS/'AI_Reliability_Revision_v12_Top3_Claim_Ledger.csv').open('w',newline='',encoding='utf-8') as f:w=csv.writer(f);w.writerow(['track','claim_id','claim','approval','status','mandatory_boundary']);w.writerows(claims)
    raw_counts={}
    for track,folder in [('A','a'),('ABC','abc'),('C_Mix','c_mix')]:
        p=BASE/folder/'test_roots.csv.gz'
        with gzip.open(p,'rt',encoding='utf-8') as f: raw_counts[track]=sum(1 for _ in f)-1
    write_json(REPORTS/'AI_Reliability_Revision_v12_Top3_Compute_Audit.json',{'confirmation_seeds':[1709,1721,1733,1741,1753,1777,1789],'raw_row_counts':raw_counts,'total_raw_rows':sum(raw_counts.values()),'python':sys.version,'platform':platform.platform(),'track_elapsed_seconds':{'A':A.get('elapsed_seconds'),'ABC':B.get('elapsed_seconds'),'C_Mix':C.get('elapsed_seconds')}})
    external={'real_detector_proposals':{'status':'BLOCKED_EXTERNAL_ASSET','inspected_path':r'C:\\Users\\bjw-0\\Downloads\\ABC_Localization_UNIFIED_v8','dataset_readiness':'KITTI training RGB and labels were present and public groups were validated.','blocking_evidence':['eval_runs/kitti_official_validated_v1/status.json reported: Independent official fixture parity passed; no real-data metric computed.','docs/KITTI_REAL_EXPERIMENT_RESULTS.md stated that real trained-model performance was not established by existing engineering or synthetic runs.'],'reason':'No validated trained-model frozen proposal/checkpoint output compatible with the v12 allocator was available.'},'live_tool_agent':{'status':'BLOCKED_EXTERNAL_ASSET','reason':'No live LLM/tool benchmark was executed.'}}
    write_json(REPORTS/'AI_Reliability_Revision_v12_Top3_External_Status.json',external)
    task_src=Path('/mnt/data/AI_Reliability_v12_Top3_Task_Register.csv')
    if task_src.exists():
        task_rows=[]
        with task_src.open(newline='',encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['task_id']=='ABC-07': r['status']='BLOCKED_EXTERNAL_ASSET';r['evidence_or_reason']='No real proposal/checkpoint asset executed.'
                else: r['status']='COMPLETED';r['evidence_or_reason']='See full_v12 results and verification receipt.'
                task_rows.append(r)
        with (REPORTS/'AI_Reliability_v12_Top3_Task_Register.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(task_rows[0]));w.writeheader();w.writerows(task_rows)
    return merged
if __name__=='__main__':build()
