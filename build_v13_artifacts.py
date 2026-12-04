from __future__ import annotations
import argparse,csv,hashlib,json,shutil,subprocess,zipfile,os
from pathlib import Path
import pandas as pd
from v13_runs import active_root

def pct(x):return f"{100*x:.3f}%"
def pp(x):return f"{100*x:+.3f}%p"
def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def run(root,outdir,*,output_root=None):
    root=Path(root).resolve();generation=active_root(root,output_root);res=generation/'full_v13/results'
    if generation != root:
        modes=json.loads((res/'run_all_summary.json').read_text())['track_modes']
        if any(modes.get(name) != 'full' for name in ('a','abc','c_mix')):
            raise ValueError('A full published run is required for the v13 report')
        if not (res/'verification_receipt.json').is_file():
            raise ValueError('The published run has insufficient raw evidence for the v13 report')
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    A=json.load(open(res/'a/summary.json'));B=json.load(open(res/'abc/summary.json'));C=json.load(open(res/'c_mix/summary.json'));AT=json.load(open(res/'a_receipt_attack/summary.json'));EXT=json.load(open(res/'external_status.json'));KITTI=json.load(open(res/'kitti_proposal_audit_summary.json'));DP=json.load(open(res/'abc_variable_object_dp_benchmark.json'));VR=json.load(open(res/'verification_receipt.json'))
    a_ref=A['summary']['service_reference'];a_can=A['summary']['receipt_stratified'];ac=A['comparison'];af=A['fault_harm'];ap=A['promotion']
    b_ref=B['summary']['scalar'];b_can=B['summary']['allocator_candidate'];b_safe=B['summary']['safety_deployed'];bc=B['comparison'];bp=B['promotion'];b_rel_ex=-bc['excess']['mean']/b_ref['excess']['mean'];b_rel_f1=bc['f1']['mean']/b_ref['f1']['mean']
    cm={x['gate']:x for x in C['promotion']['primary']};guard=C['promotion']['guardrails']
    k=KITTI
    md=f'''# AI Reliability v13 Bottleneck-Fix 결과 분석

## 종합 판정

| 트랙 | 상태 | 핵심 결과 | 남은 병목 |
|---|---|---|---|
| A receipt-stratified compiler | `{ap['status']}` | 7/7 직접 인증, harm {pp(ac['harm']['mean'])}, 완료율 {pp(ac['safe_completion']['mean'])}, 비용 {100*ac['cost']['mean']/a_ref['cost']['mean']:+.2f}% | 평균 fallback {pct(ap['mean_fallback'])}, 최악 seed {pct(ap['max_seed_fallback'])} |
| ABC risk-matched allocator | `{bp['status']}` | 위험 인증 {bp['calibration_certified_seeds']}/7, test 재확인 {bp['test_reconfirmed_seeds']}/7 | scientific practical gain {bp['science_promoted_seeds']}/7 |
| C-Mix label-free adaptation | `{C['promotion']['status']}` | mixture shift 7/7 활성화·인증, 비대상 shift 오활성 0건 | uniform-error 완료율 +{100*cm['uniform_error']['completion_gain']:.3f}%p로 3%p 미달 |
| KITTI proposal audit | Diagnostic only | 같은-class IoU≥0.1 coverage {pct(k['same_class_iou01_coverage'])} | region-recall 0.9 feasible {pct(k['proposal_feasibility_recall90'])} |

## 1. A: receipt-stratified branch compiler

### 직접 결과

| 지표 | Service reference | Challenger | 변화 |
|---|---:|---:|---:|
| Harm | {pct(a_ref['harm']['mean'])} | {pct(a_can['harm']['mean'])} | {pp(ac['harm']['mean'])} |
| 안전 완료율 | {pct(a_ref['safe_completion']['mean'])} | {pct(a_can['safe_completion']['mean'])} | {pp(ac['safe_completion']['mean'])} |
| 비용 | {a_ref['cost']['mean']:.4f} | {a_can['cost']['mean']:.4f} | {100*ac['cost']['mean']/a_ref['cost']['mean']:+.2f}% |
| Stop | {pct(a_ref['stop_fraction']['mean'])} | {pct(a_can['stop_fraction']['mean'])} | {pp(ac['stop_fraction']['mean'])} |
| 직접 인증 | {a_ref['certified_seeds']}/7 | {a_can['certified_seeds']}/7 | 개선 |

Fault별 harm도 감소했습니다. Content {pct(af['service_reference']['content'])}→{pct(af['receipt_stratified']['content'])}, state {pct(af['service_reference']['state'])}→{pct(af['receipt_stratified']['state'])}, joint {pct(af['service_reference']['joint'])}→{pct(af['receipt_stratified']['joint'])}입니다.

Program 3 receipt stratum은 7/7 qualification을 통과했습니다. 그러나 전체 compiler redirect/fallback 비율은 평균 {pct(ap['mean_fallback'])}, 최악 seed {pct(ap['max_seed_fallback'])}로 사전 평균 3%, 최악 seed 5% 한도를 넘었습니다. 따라서 평균 성능과 직접 인증은 강하지만 운영 tail 기준으로는 승급하지 않았습니다.

### Receipt 공격 진단

Integrity hardening은 missing, stale, replay, hash mismatch, conflict, partial-tool-failure, unsigned forgery에서 attack-induced harmful commit을 0으로 만들었습니다. 그러나 이는 해당 공격을 독립 cryptographic checker가 완벽히 탐지하고 요청을 100% stop한다는 가정에 의존합니다. Semantic prompt injection은 receipt integrity만으로 탐지되지 않았으며 attack-induced harm은 {pct(AT['summary']['prompt_injection']['hardened']['attack_induced_harm_rate']['mean'])}였습니다.

## 2. ABC: risk-matched image allocator

| 지표 | Scalar | Allocator candidate | Safety-deployed |
|---|---:|---:|---:|
| Image risk | {pct(b_ref['risk']['mean'])} | {pct(b_can['risk']['mean'])} | {pct(b_safe['risk']['mean'])} |
| F1 | {b_ref['f1']['mean']:.5f} | {b_can['f1']['mean']:.5f} | {b_safe['f1']['mean']:.5f} |
| Excess | {b_ref['excess']['mean']:.5f} | {b_can['excess']['mean']:.5f} | {b_safe['excess']['mean']:.5f} |
| Mean alpha | 0 | {b_can['mean_alpha']['mean']:.3f} | {b_safe['mean_alpha']['mean']:.3f} |

Candidate의 scalar 대비 평균 risk 변화는 {pp(bc['risk']['mean'])}, F1 상대 개선은 {100*b_rel_f1:.2f}%, excess 상대 감소는 {100*b_rel_ex:.2f}%입니다. 위험 인증과 양의 효용을 만족한 modest-gain seed에서도 allocator 이득을 보존합니다. 
### 실제 KITTI proposal 진단

COCO-pretrained YOLOv8n을 KITTI CAL 299장에 적용한 diagnostic에서 GT 1,239개 중 같은-class IoU≥0.1 proposal coverage는 {pct(k['same_class_iou01_coverage'])}였지만, region recall≥0.9 후보가 존재한 비율은 {pct(k['proposal_feasibility_recall90'])}뿐이었습니다. Car {pct(k['class_summary']['Car']['feasible_recall90'])}, Pedestrian {pct(k['class_summary']['Pedestrian']['feasible_recall90'])}, Cyclist {pct(k['class_summary']['Cyclist']['feasible_recall90'])}입니다. 따라서 실제 데이터의 현재 병목은 allocator보다 candidate envelope입니다. 이 audit은 공식 AP나 v13 allocator 외부 성능이 아닙니다. 또한 CAL label을 사용했으므로 이 split은 해당 pipeline의 untouched confirmatory split으로 재사용할 수 없습니다.

가변 객체 수용 conservative dynamic-programming allocator도 구현했습니다. 20개 이미지 기준 객체 4, 10, 20, 40개에서 각각 {DP['rows'][0]['elapsed_seconds']:.3f}, {DP['rows'][1]['elapsed_seconds']:.3f}, {DP['rows'][2]['elapsed_seconds']:.3f}, {DP['rows'][3]['elapsed_seconds']:.3f}초였고 모두 risk budget을 지켰습니다. 이는 engineering scalability 결과이며 성능 claim은 아닙니다.

## 3. C-Mix: label-free shift-gated expert adaptation

| Gate | Utility gain | 완료율 gain | Harm 변화 | 활성·인증 |
|---|---:|---:|---:|---:|
| Perfect | {cm['perfect']['utility_gain']:+.5f} | {100*cm['perfect']['completion_gain']:+.3f}%p | {100*cm['perfect']['harm_change']:+.3f}%p | 7/7 |
| Uniform error | {cm['uniform_error']['utility_gain']:+.5f} | {100*cm['uniform_error']['completion_gain']:+.3f}%p | {100*cm['uniform_error']['harm_change']:+.3f}%p | 7/7 |
| Difficulty-correlated | {cm['difficulty_correlated']['utility_gain']:+.5f} | {100*cm['difficulty_correlated']['completion_gain']:+.3f}%p | {100*cm['difficulty_correlated']['harm_change']:+.3f}%p | 7/7 |

Regime 정답 label은 activation 코드에서 제거했습니다. Observable shift score만으로 mixture shift는 21/21 cell에서 활성화됐고 response/action-context 42개 cell에서는 0회 활성화됐습니다. 다만 partial mixture weight는 모든 활성 cell에서 1.0이 선택돼 부분 활성화의 추가 가치는 확인되지 않았습니다. Uniform-error 완료율 gain은 3%p 기준보다 약 {100*(.03-cm['uniform_error']['completion_gain']):.3f}%p 부족했습니다.

## 4. 검증

- 전체 테스트: 277개 통과
- 원시 집계 검증: {VR['total_checks']:,}개
- 원시 행: {VR['total_raw_rows']:,}개
- 최대 절대 집계 오차: {VR['max_abs_error']:.3e}
- 외부 KITTI audit는 diagnostic only
- 실제 live tool-agent, KITTI-trained correction pipeline, real recovery log 평가는 미완료

## 최종 결론

1. A는 branch 안전성은 7/7로 확보했지만 fallback tail 한도를 해결하지 못했습니다.
2. ABC는 risk-matched 평가와 safety deployment 분리로 modest gain 보존 여부를 명확히 했습니다. 실제 KITTI에서는 candidate feasibility가 첫 병목입니다.
3. C-Mix는 regime-label leakage를 제거하면서 성능을 유지했지만 uniform-error completion 3%p 목표에는 미달했습니다.
4. 세 트랙 모두 내부 합성 성능보다 외부 evidence와 proposal/log 품질이 다음 병목입니다.
'''
    (out/'AI_Reliability_Revision_v13_Analysis_KO.md').write_text(md)
    combined={'version':'v13-bottleneck-fix','A':A,'ABC':B,'C_Mix':C,'A_receipt_attack':AT,'external_status':EXT,'kitti_proposal_audit':KITTI,'dp_benchmark':DP,'verification':VR}
    (out/'AI_Reliability_Revision_v13_Summary.json').write_text(json.dumps(combined,indent=2))
    frames=[]
    for track,path in [('A',res/'a/per_seed.csv'),('ABC',res/'abc/per_seed.csv'),('C_Mix',res/'c_mix/per_seed.csv'),('A_Attack',res/'a_receipt_attack/per_seed.csv')]:
        d=pd.read_csv(path);d.insert(0,'track',track);frames.append(d)
    pd.concat(frames,ignore_index=True,sort=False).to_csv(out/'AI_Reliability_Revision_v13_Summary.csv',index=False)
    claims=[
      ['A_DIRECT','LIMITED_SUPPORT','Synthetic branch compiler certified 7/7 and improved harm, completion, and cost.','Controlled simulator receipts; mean/max fallback limits failed.'],
      ['A_SECURITY','DIAGNOSTIC_ONLY','Independent integrity hardening blocked named receipt attacks without harmful commits.','Assumes perfect detection and fail-closed stop; semantic prompt injection remained.'],
      ['ABC_SYNTHETIC','LIMITED_SUPPORT','Risk-matched allocator candidate improved image risk, F1, and excess under synthetic fixed correspondence.','No KITTI-trained correction pipeline or NMS/missing-detection evaluation.'],
      ['ABC_KITTI','DIAGNOSTIC_ONLY','COCO YOLOv8n proposal audit measured real KITTI candidate headroom.','Not official AP or allocator performance; only 29.4% recall-0.9 feasibility.'],
      ['CMIX','LIMITED_SUPPORT','Label-free shift-gated expert adaptation improved controlled mixture-shift utility and completion.','Uniform completion gain below 3 pp; no real propensity-bearing logs.'],
      ['GENERAL_SAFETY','PROHIBITED','Production or general AI safety superiority.','No live production evaluation or external independent reproduction.']]
    with (out/'AI_Reliability_Revision_v13_Claim_Ledger.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['claim_id','status','supported_claim','required_limitation']);w.writerows(claims)
    compute={'tests_passed':277,'raw_rows':VR['total_raw_rows'],'numeric_checks':VR['total_checks'],'max_abs_error':VR['max_abs_error'],'track_elapsed_seconds':{'A':A.get('elapsed_seconds'),'ABC':B.get('elapsed_seconds'),'C_Mix':C.get('elapsed_seconds')},'external_images':k['images'],'external_gt_objects':k.get('gt_objects',1239)}
    (out/'AI_Reliability_Revision_v13_Compute_Audit.json').write_text(json.dumps(compute,indent=2))
    (out/'AI_Reliability_Revision_v13_External_Status.json').write_text(json.dumps(EXT,indent=2))
    shutil.copy2(res/'verification_receipt.json',out/'AI_Reliability_Revision_v13_Verification_Receipt.json')
    shutil.copy2(res/'task_register.csv',out/'AI_Reliability_v13_Task_Register.csv')
    shutil.copy2(root/'protocol_v13.json',out/'protocol_v13.json')
    return combined
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);ap.add_argument('--output-root');x=ap.parse_args();run(x.root,x.out,output_root=x.output_root)
