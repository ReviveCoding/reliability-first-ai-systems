"""ABC v9: two-stage incremental-risk shield and excess-gain ranker.

Scalar and per-edge box heads are frozen before routing. The shield models only
scalar-safe -> per-edge-fail events. A separate ranker predicts excess gain. All
candidate thresholds are fixed before policy calibration; simultaneous bounds
cover selection among the finite family.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import interval,status,write_json
from . import box_correction_v6 as v6
from . import box_correction_v8 as v8

SEEDS=(1301,1303,1307,1319,1327)
WHOLE_LIMIT=.085
INC_LIMIT=.005
RISK_THRESHOLDS=(.001,.0025,.005,.01,.02,.05,.10,.20,.40)
GAIN_THRESHOLDS=(-1.,0.,.005,.01,.02,.04)
METHODS=("scalar","per_edge","aggregate_shield","structured_shield","structured_gain","best_certified")


def cp_upper(k,n,alpha):
    if n<=0 or k>=n:return 1.
    return float(beta.ppf(1-alpha,k+1,n-k))


def image_features(data,us,ue,ls,le,sort_score=None):
    obj=v8.object_features(data,us,ue,ls,le).reshape(len(data["gt"]),data["gt"].shape[1],-1)
    if sort_score is None:
        order=np.argsort(-data["x"][...,1],axis=1) # uncertainty
    else: order=np.argsort(-sort_score,axis=1)
    sorted_obj=np.take_along_axis(obj,order[...,None],axis=1)
    flat=sorted_obj.reshape(len(obj),-1)
    return np.c_[flat,obj.mean(1),obj.max(1),obj.min(1),obj.std(1)]


class Calibrator:
    def __init__(self,mode,obj):self.mode=mode;self.obj=obj
    def predict(self,s):
        s=np.asarray(s,float)
        if self.mode=="constant":return np.full(len(s),float(self.obj))
        if self.mode=="isotonic":return np.clip(self.obj.predict(s),0,1)
        return self.obj.predict_proba(s[:,None])[:,1]


def fit_probcal(raw,y):
    y=np.asarray(y,int);raw=np.asarray(raw,float)
    if len(np.unique(y))<2:return Calibrator("constant",float(y.mean()))
    iso=IsotonicRegression(out_of_bounds="clip").fit(raw,y);sig=LogisticRegression(C=1.,max_iter=1000).fit(raw[:,None],y)
    pi=iso.predict(raw);ps=sig.predict_proba(raw[:,None])[:,1]
    return Calibrator("isotonic",iso) if brier_score_loss(y,pi)<=brier_score_loss(y,ps) else Calibrator("sigmoid",sig)


def base_eval(data,us,ue,ls,le):
    es=v6.evaluate(data,us,ls);ee=v6.evaluate(data,ue,le)
    scalar_fail=es["risk"].astype(int); edge_fail=ee["risk"].astype(int)
    inc=((scalar_fail==0)&(edge_fail==1)).astype(int); rescue=((scalar_fail==1)&(edge_fail==0)).astype(int)
    gain=es["excess"]-ee["excess"]
    return es,ee,inc,rescue,gain


def fit_models(risk_train,probcal,gain_train,us_rt,ue_rt,us_pc,ue_pc,us_gt,ue_gt,ls,le):
    es,ee,y,_,_=base_eval(risk_train,us_rt,ue_rt,ls,le)
    # Aggregate baseline features.
    obj=v8.object_features(risk_train,us_rt,ue_rt,ls,le).reshape(len(y),risk_train["gt"].shape[1],-1)
    xagg=np.c_[obj.mean(1),obj.max(1),obj.std(1)]
    agg=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,learning_rate=.05,l2_regularization=2.,class_weight="balanced",random_state=29).fit(xagg,y)
    # Object-structured feature preserving vulnerable objects.
    xstr=image_features(risk_train,us_rt,ue_rt,ls,le)
    structured=HistGradientBoostingClassifier(max_iter=190,max_leaf_nodes=23,learning_rate=.045,l2_regularization=3.,class_weight="balanced",random_state=31).fit(xstr,y)
    # Probability calibration on independent split.
    _,_,yp,_,_=base_eval(probcal,us_pc,ue_pc,ls,le)
    objp=v8.object_features(probcal,us_pc,ue_pc,ls,le).reshape(len(yp),probcal["gt"].shape[1],-1)
    xap=np.c_[objp.mean(1),objp.max(1),objp.std(1)]
    xsp=image_features(probcal,us_pc,ue_pc,ls,le)
    ra=agg.predict_proba(xap)[:,1];rs=structured.predict_proba(xsp)[:,1]
    ca=fit_probcal(ra,yp);cs=fit_probcal(rs,yp)
    # Gain model on a disjoint split.
    _,_,_,_,gain=base_eval(gain_train,us_gt,ue_gt,ls,le)
    xg=image_features(gain_train,us_gt,ue_gt,ls,le)
    gr=HistGradientBoostingRegressor(max_iter=160,max_leaf_nodes=23,learning_rate=.05,l2_regularization=3.,random_state=37).fit(xg,gain)
    def diag(raw,cal,y):
        p=cal.predict(raw)
        return {"prevalence":float(np.mean(y)),"roc_auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,"average_precision":float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,"brier":float(brier_score_loss(y,p))}
    return {"aggregate":agg,"structured":structured,"cal_aggregate":ca,"cal_structured":cs,"gain":gr,"diagnostics":{"aggregate":diag(ra,ca,yp),"structured":diag(rs,cs,yp)}}


def scores(models,data,us,ue,ls,le):
    obj=v8.object_features(data,us,ue,ls,le).reshape(len(data["gt"]),data["gt"].shape[1],-1)
    xa=np.c_[obj.mean(1),obj.max(1),obj.std(1)];xs=image_features(data,us,ue,ls,le)
    pa=models["cal_aggregate"].predict(models["aggregate"].predict_proba(xa)[:,1])
    ps=models["cal_structured"].predict(models["structured"].predict_proba(xs)[:,1])
    g=models["gain"].predict(xs)
    return pa,ps,g


def prepare_split(data,us,ue,ls,le,model):
    es,ee,inc,rescue,gain=base_eval(data,us,ue,ls,le)
    pa,ps,pg=scores(model,data,us,ue,ls,le)
    return {"es":es,"ee":ee,"pa":pa,"ps":ps,"pg":pg}


def evaluate_prepared(spec,prepared):
    es,ee,pa,ps,pg=prepared["es"],prepared["ee"],prepared["pa"],prepared["ps"],prepared["pg"]
    kind=spec["kind"]
    n=len(ps)
    if kind=="scalar":use=np.zeros(n,bool)
    elif kind=="per_edge":use=np.ones(n,bool)
    elif kind=="aggregate":use=pa<=spec["risk_threshold"]
    elif kind=="structured":use=ps<=spec["risk_threshold"]
    elif kind=="gain":use=(ps<=spec["risk_threshold"])&(pg>=spec["gain_threshold"])
    else:raise ValueError(kind)
    out={k:np.where(use,ee[k],es[k]) for k in ("risk","recall","precision","f1","excess")}
    out["incremental"]=((es["risk"]==0)&(out["risk"]==1)).astype(int)
    out["rescue"]=((es["risk"]==1)&(out["risk"]==0)).astype(int)
    out["use"]=use.astype(int)
    return out,{"mean_predicted_risk":float(np.mean(np.where(use,ps,0))),"mean_predicted_gain":float(np.mean(pg[use])) if np.any(use) else 0.}


def evaluate_candidate(spec,data,us,ue,ls,le,model):
    return evaluate_prepared(spec,prepare_split(data,us,ue,ls,le,model))


def cert(out,alpha):
    n=len(out["risk"]);kw=int(out["risk"].sum());ki=int(out["incremental"].sum())
    uw=cp_upper(kw,n,alpha);ui=cp_upper(ki,n,alpha)
    return {"passed":bool(uw<=WHOLE_LIMIT and ui<=INC_LIMIT),"whole_upper":uw,"incremental_upper":ui,"whole_count":kw,"incremental_count":ki,"n":n}


def metric(out):return {k:float(np.mean(out[k])) for k in ("risk","incremental","rescue","recall","precision","f1","excess","use")}


def run(root=".",seeds=SEEDS,quick=False):
    root=Path(root);outdir=root/"full_v9"/"results"/"abc"
    if outdir.exists() and any(outdir.iterdir()):raise FileExistsError(outdir)
    outdir.mkdir(parents=True,exist_ok=True)
    sizes={"head_train":1200,"lambda_dev":800,"risk_train":2500,"probcal":1000,"gain_train":1000,"selection":1000,"cal":2500,"test":2500} if quick else {"head_train":5000,"lambda_dev":5000,"risk_train":15000,"probcal":5000,"gain_train":5000,"selection":5000,"cal":15000,"test":15000}
    protocol={"experiment":"ABC_v9","seeds":list(seeds),"sizes":sizes,"methods":list(METHODS),"whole_limit":WHOLE_LIMIT,"incremental_limit":INC_LIMIT,"risk_thresholds":list(RISK_THRESHOLDS),"gain_thresholds":list(GAIN_THRESHOLDS),"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(outdir/"protocol.json",protocol);rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        data={s:v8.generate(n,seed,s) for s,n in sizes.items()}; heads=v8.fit_heads(data["head_train"])
        us={s:v8.predict_head(d,heads,"scalar") for s,d in data.items()};ue={s:v8.predict_head(d,heads,"per_edge") for s,d in data.items()}
        grid=np.linspace(.35,.9,23);ls=v8.choose_lambda(data["lambda_dev"],us["lambda_dev"],grid,.06);le=v8.choose_lambda(data["lambda_dev"],ue["lambda_dev"],grid,.06)
        model=fit_models(data["risk_train"],data["probcal"],data["gain_train"],us["risk_train"],ue["risk_train"],us["probcal"],ue["probcal"],us["gain_train"],ue["gain_train"],ls,le)
        specs=[{"name":"scalar","kind":"scalar"},{"name":"per_edge","kind":"per_edge"}]
        for t in RISK_THRESHOLDS: specs.append({"name":f"aggregate_{t}","kind":"aggregate","risk_threshold":t});specs.append({"name":f"structured_{t}","kind":"structured","risk_threshold":t})
        for t in RISK_THRESHOLDS:
            for g in GAIN_THRESHOLDS: specs.append({"name":f"gain_{t}_{g}","kind":"gain","risk_threshold":t,"gain_threshold":g})
        # Precompute geometry and model scores once per split. Candidate evaluation then changes only a boolean routing mask.
        prepared={s:prepare_split(data[s],us[s],ue[s],ls,le,model) for s in ("selection","cal","test")}
        sel={};calout={};bounds={};alpha=.05/len(specs)
        for sp in specs:
            so,_=evaluate_prepared(sp,prepared["selection"]);sel[sp["name"]]=metric(so)
            co,_=evaluate_prepared(sp,prepared["cal"]);calout[sp["name"]]=co;bounds[sp["name"]]=cert(co,alpha)
        def choose(kind):
            c=[sp for sp in specs if sp["kind"]==kind and bounds[sp["name"]]["passed"]]
            return min(c,key=lambda sp:(sel[sp["name"]]["excess"],-sel[sp["name"]]["f1"],sel[sp["name"]]["risk"],sp["name"])) if c else next(sp for sp in specs if sp["name"]=="scalar")
        chosen={"scalar":next(sp for sp in specs if sp["name"]=="scalar"),"per_edge":next(sp for sp in specs if sp["name"]=="per_edge"),"aggregate_shield":choose("aggregate"),"structured_shield":choose("structured"),"structured_gain":choose("gain")}
        eligible=[sp for sp in specs if bounds[sp["name"]]["passed"]];chosen["best_certified"]=min(eligible,key=lambda sp:(sel[sp["name"]]["excess"],-sel[sp["name"]]["f1"],sp["name"])) if eligible else chosen["scalar"]
        test_metrics={}
        for method,sp in chosen.items():
            to,diag=evaluate_prepared(sp,prepared["test"]);m=metric(to);test_metrics[method]={"selected_spec":sp,"certificate":bounds[sp["name"]],**m,**diag};rows.append({"seed":seed,"method":method,"selected_spec":sp["name"],"certified":bounds[sp["name"]]["passed"],**m})
            for i,rid in enumerate(data["test"]["root_id"]):raw.append({"seed":seed,"method":method,"root_id":rid,"selected_spec":sp["name"],**{k:float(to[k][i]) for k in ("risk","incremental","rescue","recall","precision","f1","excess","use")}})
        base=test_metrics["scalar"];best=test_metrics["structured_gain"]
        gain_ok=best["certificate"]["passed"] and best["excess"]<=base["excess"]*.93 and best["f1"]>=base["f1"]*1.015 and best["rescue"]>best["incremental"] and best["use"]>=.30
        audits.append({"seed":seed,"lambda_scalar":ls,"lambda_edge":le,"diagnostics":model["diagnostics"],"selected":{k:v["name"] for k,v in chosen.items()},"test":test_metrics,"status":status(best["certificate"]["passed"],gain_ok)})
        print(json.dumps({"experiment":"ABC_v9","seed":seed,"selected":chosen["structured_gain"]["name"],"status":audits[-1]["status"]}),flush=True)
    with (outdir/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(outdir/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(outdir/"audit.json",audits)
    summary={m:{k:interval([r[k] for r in rows if r["method"]==m]) for k in ("risk","incremental","rescue","recall","precision","f1","excess","use")} for m in METHODS}
    base={r["seed"]:r for r in rows if r["method"]=="scalar"};comparisons={}
    for m in METHODS[1:]:
        cur={r["seed"]:r for r in rows if r["method"]==m};comparisons[f"{m}_minus_scalar"]={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("risk","incremental","rescue","f1","excess","use")}
    result={"experiment":"ABC_v9","protocol":protocol,"summary":summary,"comparisons":comparisons,"audit":audits,"elapsed_seconds":time.perf_counter()-start,"limitations":["Synthetic fixed-correspondence geometry; no class errors, proposal misses, or NMS changes.","Practical promotion thresholds are deliberately stricter than statistical certification."]}
    write_json(outdir/"summary.json",result);return result


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true");a=ap.parse_args();run(a.root,tuple(a.seeds),a.quick)
