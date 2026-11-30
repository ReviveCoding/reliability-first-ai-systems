"""PHT v10: conservative amplitude frontier with independent safety shifts.

A single centered efficiency head is learned.  Development data choose at most
one weak nonzero amplitude.  Constant and selected amplitude receive separate
safety shifts.  A large confirmatory cohort tests absolute risk, paired risk
noninferiority, waste superiority, and new-unsafe incidence.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,math,time
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import interval,write_json
from . import pht_alarm as v1
from . import pht_alarm_v2 as v2
from . import pht_alarm_v3 as v3
from . import pht_alarm_v4 as v4
from . import pht_alarm_v9 as v9

SEEDS=(1409,1423,1433,1447,1451)
ALPHAS=(0.,.10,.20,.25,.35,.50)
DEV_ONLY=(.75,1.)
DATASETS=("synthetic","FD001","FD002","FD003","FD004")
ABS_RISK=.05
RISK_NI=.003
WASTE_GAIN=.005
REL_WASTE_GAIN=.07
MAX_NEW_UNSAFE=.01


def upper_t(x,alpha=.05):
    x=np.asarray(x,float)
    if len(x)<3:return {"n":len(x),"mean":float(x.mean()) if len(x) else None,"upper":float("inf"),"sd":None}
    sd=float(x.std(ddof=1));rad=float(student_t.ppf(1-alpha,len(x)-1)*sd/math.sqrt(len(x)))
    return {"n":len(x),"mean":float(x.mean()),"upper":float(x.mean()+rad),"sd":sd,"radius":rad,"alpha":alpha}


def evaluate(engines,pred,shapes,shift,h,delay,blackout):
    return [v3.exact_outcome(v3.alarm_prediction(f,g,float(shift)),e.failure,h,delay,blackout) for e,f,g in zip(engines,pred,shapes)]


def metrics(out):
    return {"risk":float(np.mean([o["unsafe"] for o in out])),"waste":float(np.mean([o["waste"] for o in out])),"mean_blackout_failure":float(np.mean([o["mean_blackout_failure"] for o in out]))}


def synthetic_groups(seed,quick):
    sizes=dict(base=80,margin=60,endpoint=40,head=40,development=300,selection=300,cal=500,test=2000) if quick else dict(base=300,margin=180,endpoint=100,head=120,development=2000,selection=2000,cal=5000,test=20000)
    return v1.synthetic_fleet(seed,sizes),sizes


def public_groups(data_dir:Path,fd:str,seed:int):
    # Reuse the v9 unit-disjoint public protocol.  It is exploratory and not
    # powered for the v10 relative-risk promotion claim.
    g=v9.public_groups(data_dir,fd,seed)
    g["development"]=g.pop("selection");g["selection"]=g.pop("utility")
    return g,{k:len(v) for k,v in g.items()}


def run_one(groups,seed,dataset,outdir):
    public=dataset!="synthetic";h=20. if public else 9.;delay=5;blackout=4;eps=.10 if public else ABS_RISK
    x=np.concatenate([e.x[::3] for e in groups["base"]]);y=np.concatenate([e.y[::3] for e in groups["base"]])
    base=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1.,random_state=seed).fit(x,y)
    pred={s:[base.predict(e.x) for e in es] for s,es in groups.items()}
    margin=max(v2.required_margin(f,h,delay,blackout) for f in pred["margin"])
    sm=v3.fit_shapes(groups,pred,margin)
    comp={s:[v3.shape_components(e,f,sm,h) for e,f in zip(es,pred[s])] for s,es in groups.items()}
    ages=[e.x[:,-1] for e in groups["endpoint"]];am=float(v4.engine_mean(ages));asc=max(float(np.sqrt(v4.engine_mean([(a-am)**2 for a in ages]))),1e-8)
    bases={s:[v4.basis_features(e,f,c,h,am,asc) for e,f,c in zip(es,pred[s],comp[s])] for s,es in groups.items()}
    theta,fit=v4.fit_centered_mse(bases["endpoint"],groups["endpoint"],pred["endpoint"],2*h)
    residual={}
    for s in groups:
        vals,_=v4.centered_values(bases[s],theta,2*h,bases["endpoint"]);residual[s]=vals
    all_alpha=tuple(ALPHAS)+tuple(DEV_ONLY)
    shapes={a:{s:[np.full(len(f),margin)+a*r for f,r in zip(pred[s],residual[s])] for s in groups} for a in all_alpha}
    # Development frontier with temporary independent shifts.
    frontier=[]
    for a in all_alpha:
        scores=[v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred["development"],shapes[a]["development"])]
        shift=float(np.nextafter(max(scores),np.inf)) if scores else 0.
        o=evaluate(groups["development"],pred["development"],shapes[a]["development"],shift,h,delay,blackout);m=metrics(o)
        frontier.append({"alpha":a,"temporary_shift":shift,**m})
    c0=next(r for r in frontier if r["alpha"]==0.)
    eligible=[r for r in frontier if r["alpha"] in ALPHAS[1:] and r["risk"]<=c0["risk"]+.002 and r["waste"]<=c0["waste"]-.004]
    selected=float(min(eligible,key=lambda r:r["alpha"])["alpha"]) if eligible else 0.
    candidates=(0.,selected) if selected>0 else (0.,)
    # Independent shift calibration.
    cert={};shifts={};alpha_each=.05/len(candidates)
    for a in candidates:
        scores=np.array([v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred["cal"],shapes[a]["cal"])])
        cert[a]=v3.calibrate_shift(scores,len(groups["test"]),eps,alpha_each,public);shifts[a]=float(cert[a].get("safety_margin",0.))
    # Final test; no threshold modification after this point.
    outs={a:evaluate(groups["test"],pred["test"],shapes[a]["test"],shifts[a],h,delay,blackout) for a in candidates}
    m={a:metrics(outs[a]) for a in candidates}
    if selected>0:
        rd=np.array([b["unsafe"]-c["unsafe"] for c,b in zip(outs[0.],outs[selected])],float)
        wd=np.array([b["waste"]-c["waste"] for c,b in zip(outs[0.],outs[selected])],float)
        risk_bound=upper_t(rd,.05);waste_bound=upper_t(wd,.05)
        new_unsafe=float(np.mean([(c["unsafe"]==0 and b["unsafe"]==1) for c,b in zip(outs[0.],outs[selected])]))
        relative_gain=(m[0.]["waste"]-m[selected]["waste"])/max(m[0.]["waste"],1e-12)
        promoted=bool(cert[0.].get("certified",False) and cert[selected].get("certified",False) and risk_bound["upper"]<=RISK_NI and waste_bound["upper"]<=-WASTE_GAIN and relative_gain>=REL_WASTE_GAIN and new_unsafe<MAX_NEW_UNSAFE)
    else:
        risk_bound={"n":len(groups["test"]),"mean":0.,"upper":0.,"sd":0.};waste_bound={"n":len(groups["test"]),"mean":0.,"upper":0.,"sd":0.};new_unsafe=0.;relative_gain=0.;promoted=False
    deployed=selected if promoted else 0.
    results=[];rows=[]
    for method,a in (("constant",0.),("selected_amplitude",selected),("deployed",deployed)):
        o=outs[a] if a in outs else outs[0.];mm=metrics(o);results.append({"method":method,"alpha":a,"certification":cert.get(a,cert[0.]),**mm})
        for e,z in zip(groups["test"],o):rows.append({"seed":seed,"dataset":dataset,"method":method,"root_id":e.root,"alpha":a,"unsafe":z["unsafe"],"waste":z["waste"],"mean_blackout_failure":z["mean_blackout_failure"]})
    st="PROMOTED" if promoted else ("CERTIFIED_NO_GAIN" if bool(cert[0.].get("certified",False)) else "UNCERTIFIED")
    detail={"seed":seed,"dataset":dataset,"theta":theta.tolist(),"fit":fit,"frontier":frontier,"selected_alpha":selected,"deployed_alpha":deployed,"certifications":{str(a):cert[a] for a in candidates},"risk_difference":risk_bound,"waste_difference":waste_bound,"new_unsafe_fraction":new_unsafe,"relative_waste_gain":relative_gain,"status":st,"results":results,"public_exploratory":public}
    write_json(outdir/"results"/f"run_{dataset}_{seed}.json",detail);return detail,rows


def run(project_root=".",output=None,seeds=SEEDS,datasets=DATASETS,quick=False):
    root=Path(project_root);out=Path(output or root/"full_v10"/"results"/"pht")
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    (out/"results").mkdir(parents=True,exist_ok=True)
    protocol={"experiment":"PHT_v10","seeds":list(seeds),"datasets":list(datasets),"alphas":list(ALPHAS),"development_only_alpha":list(DEV_ONLY),"absolute_risk_limit":ABS_RISK,"relative_risk_margin":RISK_NI,"waste_gain":WASTE_GAIN,"relative_waste_gain":REL_WASTE_GAIN,"max_new_unsafe":MAX_NEW_UNSAFE,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);details=[];raw=[];per=[];started=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        for ds in datasets:
            groups,sizes=synthetic_groups(seed,quick) if ds=="synthetic" else public_groups(root/"baseline_v2"/"data",ds,seed)
            d,r=run_one(groups,seed,ds,out);d["sizes"]=sizes;details.append(d);raw.extend(r)
            for z in d["results"]:per.append({"seed":seed,"dataset":ds,"method":z["method"],"alpha":z["alpha"],"certified":bool(z["certification"].get("certified",False)),"risk":z["risk"],"waste":z["waste"],"mean_blackout_failure":z["mean_blackout_failure"],"status":d["status"]})
            print(json.dumps({"experiment":"PHT_v10","seed":seed,"dataset":ds,"selected_alpha":d["selected_alpha"],"deployed_alpha":d["deployed_alpha"],"status":d["status"]}),flush=True)
    with gzip.open(out/"roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    summary={};comparisons={}
    for ds in datasets:
        summary[ds]={};comparisons[ds]={}
        for method in ("constant","selected_amplitude","deployed"):
            rs=[r for r in per if r["dataset"]==ds and r["method"]==method];summary[ds][method]={k:interval([r[k] for r in rs]) for k in ("risk","waste","mean_blackout_failure","alpha")};summary[ds][method]["certified_seeds"]=sum(r["certified"] for r in rs)
        b={r["seed"]:r for r in per if r["dataset"]==ds and r["method"]=="constant"}
        for method in ("selected_amplitude","deployed"):
            c={r["seed"]:r for r in per if r["dataset"]==ds and r["method"]==method};comparisons[ds][f"{method}_minus_constant"]={k:interval([c[s][k]-b[s][k] for s in seeds]) for k in ("risk","waste","mean_blackout_failure")}
    synth_status=[d["status"] for d in details if d["dataset"]=="synthetic"]
    result={"experiment":"PHT_v10","protocol":protocol,"summary":summary,"comparisons":comparisons,"details":details,"promotion":{"status":"PROMOTED" if synth_status.count("PROMOTED")>=4 else ("CERTIFIED_NO_GAIN" if all(s in ("PROMOTED","CERTIFIED_NO_GAIN") for s in synth_status) else "UNCERTIFIED"),"promoted_synthetic_seeds":synth_status.count("PROMOTED")},"elapsed_seconds":time.perf_counter()-started,"limitations":["HGBR postprediction pilot; not the original three-stage PHT-LSTM.","Public C-MAPSS subsets are exploratory and underpowered for v10 promotion."]}
    write_json(out/"summary.json",result);return result


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--project-root",default=".");ap.add_argument("--output",default=None);ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--datasets",nargs="+",default=list(DATASETS));ap.add_argument("--quick",action="store_true");args=ap.parse_args();run(args.project_root,args.output,tuple(args.seeds),tuple(args.datasets),args.quick)
