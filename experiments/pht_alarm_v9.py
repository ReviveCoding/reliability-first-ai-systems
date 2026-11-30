"""PHT v9: risk-constrained amplitude path between constant and global head.

The frozen HGBR predictor and centered three-basis head follow v8. One nonzero
amplitude is selected before final calibration. Constant and selected amplitude
receive independent safety shifts. A separate risk-comparison cohort checks
paired noninferiority; a separate utility cohort checks waste improvement.
"""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, math, time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import interval, status, write_json
from . import pht_alarm as v1
from . import pht_alarm_v2 as v2
from . import pht_alarm_v3 as v3
from . import pht_alarm_v4 as v4
from . import pht_alarm_v8 as v8

SEEDS=(1301,1303,1307,1319,1327)
ALPHAS=(0.,.25,.5,.75,1.)
DATASETS=("synthetic","FD001","FD002","FD003","FD004")
RISK_NI=.003
WASTE_GAIN=.005


def one_sided_upper(x,alpha=.05):
    x=np.asarray(x,float)
    if len(x)<3 or not np.all(np.isfinite(x)): return {"n":len(x),"mean":float(np.mean(x)) if len(x) else None,"upper":float("inf"),"sd":None}
    sd=float(x.std(ddof=1)); rad=float(student_t.ppf(1-alpha,len(x)-1)*sd/math.sqrt(len(x)))
    return {"n":len(x),"mean":float(x.mean()),"upper":float(x.mean()+rad),"sd":sd,"radius":rad,"alpha":alpha}


def public_groups(data_dir: Path, fd: str, seed: int):
    values=np.loadtxt(data_dir/f"train_{fd}.txt"); ids=np.unique(values[:,0]).astype(int)
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(fd[-1]),9907])); ids=rng.permutation(ids)
    if len(ids)>=240:
        sizes=dict(base=len(ids)-205,margin=30,endpoint=25,head=20,selection=15,utility=15,cal=50,risk=25,test=40)
    else:
        # Underpowered stress-domain split; retained as diagnostic only.
        sizes=dict(base=20,margin=10,endpoint=10,head=10,selection=5,utility=5,cal=20,risk=5,test=15)
        if sum(sizes.values())>len(ids): sizes["base"]-=sum(sizes.values())-len(ids)
    groups={}; cur=0
    for split,n in sizes.items():
        es=[]
        for unit in ids[cur:cur+n]:
            rows=values[values[:,0]==unit]; elapsed=rows[:,1].astype(int)
            es.append(v1.Engine(f"{fd}:{unit}",v1.causal_features(rows[:,2:]),(elapsed[-1]-elapsed).astype(float),int(elapsed[-1]),fd))
        groups[split]=es; cur+=n
    return groups


def evaluate(engines,pred,shapes,shift,h,delay,blackout):
    return [v3.exact_outcome(v3.alarm_prediction(f,g,float(shift)),e.failure,h,delay,blackout) for e,f,g in zip(engines,pred,shapes)]


def metrics(out):
    return {"risk":float(np.mean([o["unsafe"] for o in out])),"waste":float(np.mean([o["waste"] for o in out])),"mean_blackout_failure":float(np.mean([o["mean_blackout_failure"] for o in out]))}


def run_one(groups,seed,dataset,output):
    public=dataset!="synthetic"; h=20. if public else 9.; delay=5; blackout=4; eps=.10 if public else .05
    x=np.concatenate([e.x[::3] for e in groups["base"]]); y=np.concatenate([e.y[::3] for e in groups["base"]])
    base=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1.,random_state=seed).fit(x,y)
    pred={s:[base.predict(e.x) for e in es] for s,es in groups.items()}
    margin=max(v2.required_margin(f,h,delay,blackout) for f in pred["margin"])
    sm=v3.fit_shapes(groups,pred,margin)
    comp={s:[v3.shape_components(e,f,sm,h) for e,f in zip(es,pred[s])] for s,es in groups.items()}
    ages=[e.x[:,-1] for e in groups["endpoint"]]; am=float(v4.engine_mean(ages)); asc=max(float(np.sqrt(v4.engine_mean([(a-am)**2 for a in ages]))),1e-8)
    bases={s:[v4.basis_features(e,f,c,h,am,asc) for e,f,c in zip(es,pred[s],comp[s])] for s,es in groups.items()}
    theta,fit=v4.fit_centered_mse(bases["endpoint"],groups["endpoint"],pred["endpoint"],2*h)
    residual={}
    for s in groups:
        vals,_=v4.centered_values(bases[s],theta,2*h,bases["endpoint"]); residual[s]=vals
    shapes={a:{s:[np.full(len(f),margin)+a*r for f,r in zip(pred[s],residual[s])] for s in groups} for a in ALPHAS}
    # Development/selection: temporary max-shift on selection, evaluated on utility-like selection set.
    frontier=[]
    for a in ALPHAS:
        scores=[v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred["selection"],shapes[a]["selection"])]
        shift=float(np.nextafter(max(scores),np.inf)) if scores else 0.
        out=evaluate(groups["selection"],pred["selection"],shapes[a]["selection"],shift,h,delay,blackout)
        m=metrics(out); frontier.append({"alpha":a,"temporary_shift":shift,**m})
    const_rec=next(r for r in frontier if r["alpha"]==0.)
    eligible=[r for r in frontier if r["alpha"]>0 and r["risk"]<=const_rec["risk"]+RISK_NI and r["risk"]<=eps]
    selected=min(eligible,key=lambda r:(r["waste"],r["risk"],r["alpha"]))["alpha"] if eligible else .25
    candidates=(0.,float(selected))
    # Independent shift calibration for only constant and selected alpha.
    cert={}; shifts={}; alpha_each=.05/len(candidates)
    for a in candidates:
        scores=np.array([v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred["cal"],shapes[a]["cal"])])
        cert[a]=v3.calibrate_shift(scores,len(groups["test"]),eps,alpha_each,public); shifts[a]=float(cert[a].get("safety_margin",0.))
    # Risk noninferiority on an independent risk-comparison cohort.
    outs_r={a:evaluate(groups["risk"],pred["risk"],shapes[a]["risk"],shifts[a],h,delay,blackout) for a in candidates}
    risk_diff=np.array([b["unsafe"]-c["unsafe"] for c,b in zip(outs_r[0.],outs_r[selected])],float)
    risk_bound=one_sided_upper(risk_diff,.05)
    # Utility comparison after shifts are fixed.
    outs_u={a:evaluate(groups["utility"],pred["utility"],shapes[a]["utility"],shifts[a],h,delay,blackout) for a in candidates}
    waste_diff=np.array([b["waste"]-c["waste"] for c,b in zip(outs_u[0.],outs_u[selected])],float)
    waste_bound=one_sided_upper(waste_diff,.05)
    absolute_ok=all(bool(cert[a].get("certified",False)) for a in candidates)
    gain_ok=absolute_ok and risk_bound["upper"]<=RISK_NI and waste_bound["upper"]<=-WASTE_GAIN
    deployed=float(selected) if gain_ok else 0.
    results=[]; rows=[]
    for method,a in (("constant",0.),("selected_amplitude",float(selected)),("deployed",deployed)):
        out=evaluate(groups["test"],pred["test"],shapes[a]["test"],shifts[a],h,delay,blackout); m=metrics(out)
        results.append({"method":method,"alpha":a,"certification":cert[a],**m})
        for e,o in zip(groups["test"],out): rows.append({"seed":seed,"dataset":dataset,"method":method,"root_id":e.root,"alpha":a,"unsafe":o["unsafe"],"waste":o["waste"],"mean_blackout_failure":o["mean_blackout_failure"]})
    detail={"seed":seed,"dataset":dataset,"theta":theta.tolist(),"fit":fit,"frontier":frontier,"selected_alpha":selected,"deployed_alpha":deployed,"certifications":{str(a):cert[a] for a in candidates},"risk_difference":risk_bound,"waste_difference":waste_bound,"status":status(bool(cert[deployed].get("certified",False)),gain_ok),"results":results,"public_underpowered":bool(public and len(groups["risk"])<20)}
    write_json(output/"results"/f"run_{dataset}_{seed}.json",detail); return detail,rows


def run(project_root=".",output=None,seeds=SEEDS,datasets=DATASETS,quick=False):
    root=Path(project_root); output=Path(output or root/"full_v9"/"results"/"pht")
    if output.exists() and any(output.iterdir()): raise FileExistsError(output)
    (output/"results").mkdir(parents=True,exist_ok=True)
    synth=dict(base=80,margin=60,endpoint=40,head=40,selection=200,utility=200,cal=400,risk=400,test=1000) if quick else dict(base=150,margin=120,endpoint=70,head=75,selection=1000,utility=1000,cal=2000,risk=2000,test=10000)
    protocol={"experiment":"PHT_v9","seeds":list(seeds),"datasets":list(datasets),"alphas":list(ALPHAS),"risk_noninferiority":RISK_NI,"waste_gain":WASTE_GAIN,"synthetic_sizes":synth,"original_pht_lstm_transfer":"separate v9 work package","source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(output/"protocol.json",protocol)
    details=[]; raw=[]; per=[]; start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        for ds in datasets:
            groups=v1.synthetic_fleet(seed,synth) if ds=="synthetic" else public_groups(root/"baseline_v2"/"data",ds,seed)
            d,r=run_one(groups,seed,ds,output); details.append(d); raw.extend(r)
            for z in d["results"]: per.append({"seed":seed,"dataset":ds,"method":z["method"],"alpha":z["alpha"],"certified":bool(z["certification"].get("certified",False)),"risk":z["risk"],"waste":z["waste"],"mean_blackout_failure":z["mean_blackout_failure"],"status":d["status"]})
            print(json.dumps({"experiment":"PHT_v9","seed":seed,"dataset":ds,"selected_alpha":d["selected_alpha"],"deployed_alpha":d["deployed_alpha"],"status":d["status"]}),flush=True)
    with gzip.open(output/"roots.csv.gz","wt",newline="") as f: w=csv.DictWriter(f,fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)
    with (output/"per_seed.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
    summary={}; comparisons={}
    for ds in datasets:
        summary[ds]={}; comparisons[ds]={}
        for m in ("constant","selected_amplitude","deployed"):
            rs=[r for r in per if r["dataset"]==ds and r["method"]==m]; summary[ds][m]={k:interval([r[k] for r in rs]) for k in ("risk","waste","mean_blackout_failure","alpha")}; summary[ds][m]["certified_seeds"]=sum(r["certified"] for r in rs)
        b={r["seed"]:r for r in per if r["dataset"]==ds and r["method"]=="constant"}
        for m in ("selected_amplitude","deployed"):
            c={r["seed"]:r for r in per if r["dataset"]==ds and r["method"]==m}; comparisons[ds][f"{m}_minus_constant"]={k:interval([c[s][k]-b[s][k] for s in seeds]) for k in ("risk","waste","mean_blackout_failure")}
    result={"experiment":"PHT_v9","protocol":protocol,"summary":summary,"comparisons":comparisons,"details":details,"elapsed_seconds":time.perf_counter()-start,"limitations":["HGBR postprediction pilot; not original three-stage PHT-LSTM.","FD001/FD003 noninferiority cohorts are intentionally underpowered stress diagnostics."]}
    write_json(output/"summary.json",result); return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--project-root",default="."); ap.add_argument("--output",default=None); ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS)); ap.add_argument("--datasets",nargs="+",default=list(DATASETS)); ap.add_argument("--quick",action="store_true"); a=ap.parse_args(); run(a.project_root,a.output,tuple(a.seeds),tuple(a.datasets),a.quick)
