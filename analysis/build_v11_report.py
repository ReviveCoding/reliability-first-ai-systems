from __future__ import annotations
import csv,gzip,json,hashlib,platform,sys,subprocess
from pathlib import Path
from analysis.v8_metrics import write_json

TRACKS={"A":"a","PHT":"pht","ABC":"abc","C_Mix":"c_mix","C_Recovery":"c_recovery","integration":"integration"}

def load(path):return json.loads(Path(path).read_text())
def mean(obj,*keys):
    for k in keys:obj=obj[k]
    return obj.get("mean") if isinstance(obj,dict) else obj

def build(root="."):
    root=Path(root);base=root/"full_v11"/"results";reports=root/"full_v11"/"reports";reports.mkdir(parents=True,exist_ok=True)
    s={k:load(base/v/"summary.json") for k,v in TRACKS.items() if (base/v/"summary.json").exists()}
    statuses={k:v.get("promotion",{}).get("status",v.get("status")) for k,v in s.items()}
    lines=["# AI Reliability Revision v11 결과 분석","","## 전체 상태","", "| 트랙 | 상태 |", "|---|---|"]
    for k,v in statuses.items():lines.append(f"| {k} | `{v}` |")
    lines += ["","## A: Reference-First Evidence Guard",""]
    if "A" in s:
        a=s["A"];lines.append(f"- support guard 인증 seed: {a['promotion'].get('support_guard_certified_seeds')}/7")
        lines.append(f"- support gate 개발 feasible seed: {a['promotion'].get('support_guard_feasible_seeds')}/7")
        lines.append(f"- content harm reference/support: {a['fault_harm']['service_reference']['content']:.4f} / {a['fault_harm']['support_guard']['content']:.4f}")
    lines += ["","## PHT: Risk-Feasible Frontier",""]
    if "PHT" in s:
        p=s["PHT"];c=mean(p,"summary","synthetic","constant","waste");q=mean(p,"summary","synthetic","selected","waste")
        lines.append(f"- synthetic constant waste: {c:.6f}")
        lines.append(f"- synthetic selected waste: {q:.6f}")
        lines.append(f"- relative reduction: {(c-q)/c:.2%}")
        lines.append(f"- promoted seed: {p['promotion'].get('synthetic_promoted_seeds')}/7")
    lines += ["","## ABC: Object-Level Multi-Action Shield",""]
    if "ABC" in s:
        a=s["ABC"];b=a["summary"]["scalar"];r=a["summary"]["router"]
        lines.append(f"- image risk scalar/router: {b['risk']['mean']:.4f} / {r['risk']['mean']:.4f}")
        lines.append(f"- excess scalar/router: {b['excess']['mean']:.4f} / {r['excess']['mean']:.4f}")
        lines.append(f"- mean alpha: {r['mean_alpha']['mean']:.3f}")
        lines.append(f"- calibration/test certificate seed: {a['promotion']['calibration_certified_seeds']}/7, {a['promotion']['test_reconfirmed_seeds']}/7")
    lines += ["","## C-Mix",""]
    if "C_Mix" in s:
        c=s["C_Mix"];lines.append("- mixture shift는 개선 목표, response/action-context는 guardrail로 평가했다.")
        for x in c["promotion"]["primary"]:lines.append(f"- {x['gate']}: utility {x['utility_gain']:+.4f}, completion {x['completion_gain']:+.4f}, harm {x['harm_change']:+.4f}, certified {x['certified']}/7")
    lines += ["","## C-Recovery",""]
    if "C_Recovery" in s:
        c=s["C_Recovery"];lines.append(f"- oracle feasible cells: {c['promotion']['oracle_feasible_cells']} / {c['promotion']['total_cells']}")
        for g in ("perfect","uniform_error","difficulty_correlated"):
            if g in c["summary"]:lines.append(f"- {g}: reversible certified {c['summary'][g].get('reversible_candidate',{}).get('certified_seeds',0)}/7")
    lines += ["","## 통합",""]
    if "integration" in s:lines.append(f"- {s['integration']['status']}: {s['integration']['reason']}")
    lines += ["","## 범위 제한","","- A와 C는 controlled synthetic sandbox이다.","- PHT 주실험은 HGBR 기반 postprediction pilot이며 원 MATLAB PHT-LSTM의 exact reproduction이 아니다.","- ABC는 synthetic fixed-correspondence geometry이며 실제 detector/NMS/class error를 포함하지 않는다.","- external assets가 없는 실험은 결과를 추정하지 않는다."]
    md="\n".join(lines)+"\n";(reports/"AI_Reliability_Revision_v11_Analysis_KO.md").write_text(md,encoding="utf-8");(reports/"AI_Reliability_Revision_v11_Analysis_KO.txt").write_text(md,encoding="utf-8")
    merged={"experiment":"AI_Reliability_Revision_v11","statuses":statuses,**s};write_json(reports/"AI_Reliability_Revision_v11_Summary.json",merged)
    # Long results table from per-seed files.
    rows=[]
    for track,folder in TRACKS.items():
        p=base/folder/"per_seed.csv"
        if p.exists():
            with p.open() as f:
                for r in csv.DictReader(f):rows.append({"track":track,**r})
    if rows:
        keys=sorted(set().union(*(r.keys() for r in rows)))
        with (reports/"AI_Reliability_Revision_v11_Summary.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    claims=[
        ("A","Reference-first evidence guard improves safe deployment","RESTRICTED",statuses.get("A"),"Synthetic source/state receipts; branch certificates required."),
        ("PHT","Risk-feasible frontier reduces maintenance waste","RESTRICTED",statuses.get("PHT"),"Synthetic HGBR postprediction experiment; external domains exploratory."),
        ("ABC","Object-level multi-action router improves risk-quality frontier","RESTRICTED",statuses.get("ABC"),"Synthetic fixed correspondence; no detector/NMS."),
        ("C-Mix","Baseline-shrunk stacking improves mixture-shift recovery","RESTRICTED",statuses.get("C_Mix"),"Synthetic partial-feedback recovery sandbox."),
        ("C-Recovery","Staged recovery with rollback meets low-recovery targets","RESTRICTED",statuses.get("C_Recovery"),"Simulator-generated staged/human action outcomes."),
    ]
    with (reports/"AI_Reliability_Revision_v11_Claim_Ledger.csv").open("w",newline="") as f:w=csv.writer(f);w.writerow(["track","claim","approval","status","boundary"]);w.writerows(claims)
    raw_counts={}
    for track,folder in TRACKS.items():
        for name in ("test_roots.csv.gz","roots.csv.gz"):
            p=base/folder/name
            if p.exists():
                with gzip.open(p,"rt") as f:raw_counts[track]=sum(1 for _ in f)-1
    write_json(reports/"AI_Reliability_Revision_v11_Compute_Audit.json",{"confirmation_seeds":[1601,1607,1613,1621,1627,1637,1657],"raw_row_counts":raw_counts,"total_raw_rows":sum(raw_counts.values()),"python":sys.version,"platform":platform.platform(),"track_elapsed_seconds":{k:v.get("elapsed_seconds") for k,v in s.items()}})
    # The compact tables above are machine-readable inputs.  The detailed narrative is generated last so it cannot be overwritten by the compact builder.
    subprocess.run([sys.executable,str(root/"analysis"/"build_v11_detailed_report.py")],cwd=root,check=True)
    return merged

if __name__=="__main__":build()
