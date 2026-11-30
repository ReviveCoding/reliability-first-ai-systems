"""PHT v11: risk-feasible amplitude frontier and calibrated lower-bound alarm.

The constant blackout-aware alarm remains the reference.  A centered residual
head defines a finite amplitude frontier.  Development/selection choose the
lowest-waste candidate among those satisfying paired risk constraints, rather
than the first feasible amplitude.  Constant and challenger receive independent
safety shifts.  A state-dependent residual-quantile shape is retained as a
secondary candidate when it offers a risk-feasible utility advantage.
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

DEV_SEEDS=(1501,1507,1511)
SEEDS=(1601,1607,1613,1621,1627,1637,1657)
ALPHAS=(0.,.10,.20,.25,.35,.50,.75,1.)
DATASETS=("synthetic","FD001","FD002","FD003","FD004")
ABS_RISK=.05
RISK_NI=.003
MAX_NEW_UNSAFE=.01
SYNTH_GAIN=.07
EXTERNAL_GAIN=.05


def upper_t(x,alpha=.01):
    x=np.asarray(x,float)
    if len(x)<3:return {"n":len(x),"mean":float(x.mean()) if len(x) else None,"upper":float("inf"),"sd":None}
    sd=float(x.std(ddof=1));rad=float(student_t.ppf(1-alpha,len(x)-1)*sd/math.sqrt(len(x)))
    return {"n":len(x),"mean":float(x.mean()),"upper":float(x.mean()+rad),"sd":sd,"radius":rad,"alpha":alpha}


def evaluate(engines,pred,shapes,shift,h,delay,blackout):
    return [v3.exact_outcome(v3.alarm_prediction(f,g,float(shift)),e.failure,h,delay,blackout) for e,f,g in zip(engines,pred,shapes)]


def metrics(out):
    return {"risk":float(np.mean([o["unsafe"] for o in out])),"waste":float(np.mean([o["waste"] for o in out])),"mean_blackout_failure":float(np.mean([o["mean_blackout_failure"] for o in out]))}


def synthetic_groups(seed,quick):
    sizes=dict(base=100,margin=70,endpoint=50,head=50,development=500,selection_shift=400,selection_eval=500,cal=1000,utility=1000,test=4000) if quick else dict(base=600,margin=300,endpoint=200,head=200,development=4000,selection_shift=2000,selection_eval=4000,cal=10000,utility=10000,test=30000)
    return v1.synthetic_fleet(seed,sizes),sizes


def public_groups(data_dir:Path,fd:str,seed:int):
    g=v9.public_groups(data_dir,fd,seed)
    # Re-map the finite public splits; deliberately underpowered exploratory use.
    g["development"]=g.pop("selection");g["selection_shift"]=g.pop("utility");g["selection_eval"]=g.pop("risk");g["utility"]=g["selection_eval"]
    return g,{k:len(v) for k,v in g.items()}


def fit_quantile_shape(groups,pred,margin,h,seed):
    xs=[];ys=[];weights=[]
    for e,f in zip(groups["head"],pred["head"]):
        take=np.arange(0,len(f),3);xs.append(e.x[take]);ys.append((f-e.y)[take]);weights.append(np.full(len(take),1/max(1,len(take))))
    x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(weights);w*=len(w)/w.sum()
    model=HistGradientBoostingRegressor(loss="quantile",quantile=.90,max_iter=90,max_leaf_nodes=15,learning_rate=.055,l2_regularization=3.,random_state=seed+91).fit(x,y,sample_weight=w)
    center=float(np.median(model.predict(x)))
    return model,center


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
    for s in groups:residual[s]=v4.centered_values(bases[s],theta,2*h,bases["endpoint"])[0]
    qmodel,qcenter=fit_quantile_shape(groups,pred,margin,h,seed)
    candidates={f"alpha_{a:g}":{s:[np.full(len(f),margin)+a*r for f,r in zip(pred[s],residual[s])] for s in groups} for a in ALPHAS}
    candidates["lower_bound"]={s:[np.full(len(f),margin)+np.clip(qmodel.predict(e.x)-qcenter,-h,h) for e,f in zip(groups[s],pred[s])] for s in groups}
    # Development temporary shift, then paired selection on a separate split.
    development=[]
    for name,sh in candidates.items():
        scores=[v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred["development"],sh["development"])]
        shift=float(np.nextafter(max(scores),np.inf)) if scores else 0.
        od=evaluate(groups["development"],pred["development"],sh["development"],shift,h,delay,blackout)
        development.append({"candidate":name,"temporary_shift":shift,**metrics(od)})
    const=next(r for r in development if r["candidate"]=="alpha_0")
    # Independent selection shifts.
    sel={}
    for name,sh in candidates.items():
        ss=[v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred["selection_shift"],sh["selection_shift"])]
        shift=float(np.nextafter(max(ss),np.inf)) if ss else 0.
        oo=evaluate(groups["selection_eval"],pred["selection_eval"],sh["selection_eval"],shift,h,delay,blackout)
        sel[name]={"shift":shift,"out":oo,"metrics":metrics(oo)}
    ref=sel["alpha_0"]
    feasible=[]
    for name,r in sel.items():
        if name=="alpha_0":continue
        rd=np.array([b["unsafe"]-a["unsafe"] for a,b in zip(ref["out"],r["out"])],float)
        rb=upper_t(rd,.02);new=float(np.mean([(a["unsafe"]==0 and b["unsafe"]==1) for a,b in zip(ref["out"],r["out"])]))
        if rb["upper"]<=RISK_NI and new<=MAX_NEW_UNSAFE:
            feasible.append((r["metrics"]["waste"],r["metrics"]["risk"],name,rb,new))
    chosen=min(feasible,key=lambda z:(z[0],z[1],z[2]))[2] if feasible else "alpha_0"
    final_names=("alpha_0",chosen) if chosen!="alpha_0" else ("alpha_0",)
    cert={};shifts={};alpha_each=.02/len(final_names)
    for name in final_names:
        scores=np.array([v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred["cal"],candidates[name]["cal"])])
        cert[name]=v3.calibrate_shift(scores,len(groups["test"]),eps,alpha_each,public);shifts[name]=float(cert[name].get("safety_margin",0.))
    outs_u={name:evaluate(groups["utility"],pred["utility"],candidates[name]["utility"],shifts[name],h,delay,blackout) for name in final_names}
    if chosen!="alpha_0":
        rd=np.array([b["unsafe"]-a["unsafe"] for a,b in zip(outs_u["alpha_0"],outs_u[chosen])],float);wd=np.array([b["waste"]-a["waste"] for a,b in zip(outs_u["alpha_0"],outs_u[chosen])],float)
        risk_bound=upper_t(rd,.01);waste_bound=upper_t(wd,.01);new=float(np.mean([(a["unsafe"]==0 and b["unsafe"]==1) for a,b in zip(outs_u["alpha_0"],outs_u[chosen])]))
        mu0=metrics(outs_u["alpha_0"]);muc=metrics(outs_u[chosen]);gain=(mu0["waste"]-muc["waste"])/max(mu0["waste"],1e-12)
        gain_target=SYNTH_GAIN if not public else EXTERNAL_GAIN
        promoted=all(bool(cert[n].get("certified",False)) for n in final_names) and risk_bound["upper"]<=RISK_NI and new<=MAX_NEW_UNSAFE and waste_bound["upper"]<0 and gain>=gain_target
    else:
        risk_bound={"mean":0.,"upper":0.};waste_bound={"mean":0.,"upper":0.};new=0.;gain=0.;promoted=False
    deployed=chosen if promoted else "alpha_0"
    rows=[];results=[];outs_t={name:evaluate(groups["test"],pred["test"],candidates[name]["test"],shifts[name],h,delay,blackout) for name in final_names}
    for method,name in (("constant","alpha_0"),("selected",chosen),("deployed",deployed)):
        o=outs_t.get(name,outs_t["alpha_0"]);m=metrics(o);results.append({"method":method,"candidate":name,"certification":cert.get(name,cert["alpha_0"]),**m})
        for e,z in zip(groups["test"],o):rows.append({"seed":seed,"dataset":dataset,"method":method,"candidate":name,"root_id":e.root,"unsafe":z["unsafe"],"waste":z["waste"],"mean_blackout_failure":z["mean_blackout_failure"]})
    status="PROMOTED" if promoted else ("CERTIFIED_MODEST_GAIN" if chosen!="alpha_0" and all(bool(cert[n].get("certified",False)) for n in final_names) and gain>0 else "CERTIFIED_NO_GAIN" if bool(cert["alpha_0"].get("certified",False)) else "UNCERTIFIED")
    detail={"seed":seed,"dataset":dataset,"theta":theta.tolist(),"fit":fit,"quantile_center":qcenter,"development":development,"selection":{n:{"shift":r["shift"],"metrics":r["metrics"]} for n,r in sel.items()},"chosen":chosen,"deployed":deployed,"certifications":cert,"risk_difference":risk_bound,"waste_difference":waste_bound,"new_unsafe_fraction":new,"relative_waste_gain":gain,"status":status,"results":results,"public_exploratory":public}
    write_json(outdir/"results"/f"run_{dataset}_{seed}.json",detail);return detail,rows


def run(project_root=".",output=None,seeds=SEEDS,datasets=DATASETS,quick=False):
    root=Path(project_root);out=Path(output or root/"full_v11"/"results"/"pht")
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    (out/"results").mkdir(parents=True,exist_ok=True)
    protocol={"experiment":"PHT_v11","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"datasets":list(datasets),"alphas":list(ALPHAS),"absolute_risk":ABS_RISK,"relative_risk_margin":RISK_NI,"max_new_unsafe":MAX_NEW_UNSAFE,"synthetic_gain":SYNTH_GAIN,"external_gain":EXTERNAL_GAIN,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);details=[];raw=[];per=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        for ds in datasets:
            groups,sizes=synthetic_groups(seed,quick) if ds=="synthetic" else public_groups(root/"baseline_v2"/"data",ds,seed)
            d,r=run_one(groups,seed,ds,out);d["sizes"]=sizes;details.append(d);raw.extend(r)
            for z in d["results"]:per.append({"seed":seed,"dataset":ds,"method":z["method"],"candidate":z["candidate"],"certified":bool(z["certification"].get("certified",False)),"risk":z["risk"],"waste":z["waste"],"mean_blackout_failure":z["mean_blackout_failure"],"status":d["status"]})
            print(json.dumps({"experiment":"PHT_v11","seed":seed,"dataset":ds,"chosen":d["chosen"],"deployed":d["deployed"],"status":d["status"]}),flush=True)
    with gzip.open(out/"roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    summary={};comparisons={}
    for ds in datasets:
        summary[ds]={};comparisons[ds]={}
        for m in ("constant","selected","deployed"):
            rs=[r for r in per if r["dataset"]==ds and r["method"]==m];summary[ds][m]={k:interval([r[k] for r in rs]) for k in ("risk","waste","mean_blackout_failure")};summary[ds][m]["certified_seeds"]=sum(r["certified"] for r in rs);summary[ds][m]["candidate_counts"]={c:sum(r["candidate"]==c for r in rs) for c in sorted(set(r["candidate"] for r in rs))}
        b={r["seed"]:r for r in per if r["dataset"]==ds and r["method"]=="constant"}
        for m in ("selected","deployed"):
            c={r["seed"]:r for r in per if r["dataset"]==ds and r["method"]==m};comparisons[ds][f"{m}_minus_constant"]={k:interval([c[s][k]-b[s][k] for s in seeds]) for k in ("risk","waste","mean_blackout_failure")}
    synth=[d for d in details if d["dataset"]=="synthetic"];promoted=sum(d["status"]=="PROMOTED" for d in synth)>=6
    status="PROMOTED" if promoted else ("CERTIFIED_MODEST_GAIN" if sum(d["status"] in ("PROMOTED","CERTIFIED_MODEST_GAIN") for d in synth)>=6 else "CERTIFIED_NO_GAIN")
    result={"experiment":"PHT_v11","protocol":protocol,"summary":summary,"comparisons":comparisons,"details":details,"promotion":{"status":status,"synthetic_promoted_seeds":sum(d["status"]=="PROMOTED" for d in synth),"synthetic_positive_certified_seeds":sum(d["status"] in ("PROMOTED","CERTIFIED_MODEST_GAIN") for d in synth)},"elapsed_seconds":time.perf_counter()-start,"limitations":["HGBR postprediction pilot; not exact original PHT-LSTM.","FD subsets are finite, previously inspected development domains and remain exploratory."]}
    write_json(out/"summary.json",result);return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--project-root",default=".");ap.add_argument("--output",default=None);ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--datasets",nargs="+",default=list(DATASETS));ap.add_argument("--quick",action="store_true");a=ap.parse_args();run(a.project_root,a.output,tuple(a.seeds),tuple(a.datasets),a.quick)
