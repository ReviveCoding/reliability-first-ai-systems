"""ABC v11: object-level multi-action, selection-conditioned risk control.

The scalar and per-edge correction heads are frozen before routing.  Each
object may use one of five interpolation strengths between scalar and per-edge
geometry.  A calibrated object-action risk model selects the largest action
whose predicted incremental-failure risk is below a policy threshold.  Final
policy calibration controls whole-image incremental failure, paired whole-risk
noninferiority, selected-image incremental risk, and action-conditional object
risk before utility is evaluated on a disjoint split.
"""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, time
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower, cp_upper, interval, write_json
from . import box_correction_v6 as v6
from . import box_correction_v8 as v8

DEV_SEEDS=(1501,1507,1511)
SEEDS=(1601,1607,1613,1621,1627,1637,1657)
RHO=.90
ACTIONS=np.array([0.,.25,.50,.75,1.],float)
FAMILIES=("logistic","hgb")
THRESHOLDS=(.0001,.00025,.0005,.001,.002,.004,.006,.01,.02,.04,.08,.15,.30,1.)
INC_LIMIT=.005
RISK_DIFF_LIMIT=.002
SELECTED_LIMIT=.0125
ACTION_LIMIT=.0125
METHODS=("scalar","per_edge","router")

class Calibrator:
    def __init__(self,mode,obj):self.mode=mode;self.obj=obj
    def predict(self,s):
        s=np.asarray(s,float)
        if self.mode=="constant":return np.full(len(s),float(self.obj))
        if self.mode=="isotonic":return np.clip(self.obj.predict(s),0,1)
        return self.obj.predict_proba(s[:,None])[:,1]

def fit_calibrator(raw,y):
    raw=np.asarray(raw,float);y=np.asarray(y,int)
    if len(np.unique(y))<2:return Calibrator("constant",float(y.mean()))
    iso=IsotonicRegression(out_of_bounds="clip").fit(raw,y)
    sig=LogisticRegression(C=1.,max_iter=1500).fit(raw[:,None],y)
    pi=iso.predict(raw);ps=sig.predict_proba(raw[:,None])[:,1]
    return Calibrator("isotonic",iso) if brier_score_loss(y,pi)<=brier_score_loss(y,ps) else Calibrator("sigmoid",sig)

def interpolate(us,ue,alpha):
    a=np.asarray(alpha,float)
    while a.ndim<us.ndim:a=a[...,None]
    return np.clip(us+a*(ue-us),0,1)

def object_action_data(data,us,ue,ls,le,actions=ACTIONS[1:]):
    base=v8.object_features(data,us,ue,ls,le).reshape(len(data["gt"]),data["gt"].shape[1],-1)
    rec_s=v6.metrics(v6.boxes(data,ls*us),data["gt"])[0]
    rows=[];labels=[];meta=[]
    # Add image-context summaries without losing object identity.
    ctx=np.concatenate((base.mean(1),base.max(1),base.std(1)),axis=1)
    for j,a in enumerate(actions,1):
        ua=interpolate(us,ue,a);la=ls+a*(le-ls)
        rec_a=v6.metrics(v6.boxes(data,la*ua),data["gt"])[0]
        y=((rec_s>=RHO)&(rec_a<RHO)).astype(int)
        af=np.full(base.shape[:2]+(1,),a)
        x=np.concatenate((base,af,af*np.abs(ue-us),np.repeat(ctx[:,None,:],base.shape[1],axis=1)),axis=-1)
        rows.append(x.reshape(-1,x.shape[-1]));labels.append(y.reshape(-1))
        ii,oo=np.indices(y.shape);meta.append(np.c_[ii.reshape(-1),oo.reshape(-1),np.full(y.size,j)])
    return np.concatenate(rows),np.concatenate(labels),np.concatenate(meta),rec_s

class RiskModel:
    def __init__(self,name,model,calibrator,diag):self.name=name;self.model=model;self.calibrator=calibrator;self.diag=diag
    def predict_raw(self,x):
        if self.model is None:return np.full(len(x),self.diag["constant"])
        return self.model.predict_proba(x)[:,1]
    def predict(self,x):return self.calibrator.predict(self.predict_raw(x))

def fit_family(name,train,prob,us_t,ue_t,us_p,ue_p,ls,le):
    xt,yt,_,_=object_action_data(train,us_t,ue_t,ls,le)
    xp,yp,_,_=object_action_data(prob,us_p,ue_p,ls,le)
    constant=float(yt.mean()) if len(yt) else 0.
    if len(np.unique(yt))<2:model=None;raw=np.full(len(yp),constant)
    elif name=="logistic":
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.55,max_iter=1800,class_weight="balanced",random_state=211))
        model.fit(xt,yt);raw=model.predict_proba(xp)[:,1]
    else:
        model=HistGradientBoostingClassifier(max_iter=170,max_leaf_nodes=19,learning_rate=.045,l2_regularization=4.,class_weight="balanced",random_state=223)
        model.fit(xt,yt);raw=model.predict_proba(xp)[:,1]
    cal=fit_calibrator(raw,yp);p=cal.predict(raw)
    diag={"constant":constant,"prevalence":float(yp.mean()),"calibration_mode":cal.mode,"brier":float(brier_score_loss(yp,p)),"roc_auc":float(roc_auc_score(yp,p)) if len(np.unique(yp))==2 else None,"average_precision":float(average_precision_score(yp,p)) if len(np.unique(yp))==2 else None}
    return RiskModel(name,model,cal,diag)

def action_scores(model,data,us,ue,ls,le):
    x,_,meta,_=object_action_data(data,us,ue,ls,le)
    p=model.predict(x)
    n,k=data["gt"].shape[:2];out=np.ones((n,k,len(ACTIONS)),float)
    out[:,:,0]=0.
    # rows are action-major
    block=n*k
    for j in range(1,len(ACTIONS)):out[:,:,j]=p[(j-1)*block:j*block].reshape(n,k)
    return out

def base_evaluations(data,us,ue,ls,le):
    es=v6.evaluate(data,us,ls);ee=v6.evaluate(data,ue,le)
    return es,ee

def evaluate_policy(data,us,ue,ls,le,scores,threshold):
    # Largest safe action per object; alpha=0 is always available.
    safe=scores<=threshold
    idx=np.where(safe,np.arange(len(ACTIONS))[None,None,:],0).max(2)
    alpha=ACTIONS[idx]
    u=interpolate(us,ue,alpha);lam=ls+alpha*(le-ls)
    box=v6.boxes(data,lam[...,None]*u)
    rec,prec,f1,ex=v6.metrics(box,data["gt"])
    risk=(rec.min(1)<RHO).astype(int)
    es,_=base_evaluations(data,us,ue,ls,le)
    incremental=((es["risk"]==0)&(risk==1)).astype(int)
    rescue=((es["risk"]==1)&(risk==0)).astype(int)
    selected=(alpha.max(1)>0).astype(int)
    obj_scalar=v6.metrics(v6.boxes(data,ls*us),data["gt"])[0]
    obj_incremental=((obj_scalar>=RHO)&(rec<RHO)).astype(int)
    return {"risk":risk,"incremental":incremental,"rescue":rescue,"recall":rec.mean(1),"precision":prec.mean(1),"f1":f1.mean(1),"excess":ex.mean(1),"selected":selected,"alpha":alpha,"obj_incremental":obj_incremental}

def metric(o):
    return {"risk":float(np.mean(o["risk"])),"incremental":float(np.mean(o["incremental"])),"rescue":float(np.mean(o["rescue"])),"recall":float(np.mean(o["recall"])),"precision":float(np.mean(o["precision"])),"f1":float(np.mean(o["f1"])),"excess":float(np.mean(o["excess"])),"use":float(np.mean(o["selected"])),"mean_alpha":float(np.mean(o["alpha"])),"positive_object_fraction":float(np.mean(o["alpha"]>0))}

def certificate(o,alpha):
    n=len(o["risk"]);ki=int(o["incremental"].sum());kr=int(o["rescue"].sum())
    ui=cp_upper(ki,n,alpha);lr=cp_lower(kr,n,alpha);du=ui-lr
    sel=o["selected"].astype(bool);ks=int(o["incremental"][sel].sum());ns=int(sel.sum())
    sel_u=cp_upper(ks,ns,alpha) if ns else 0.
    action_bounds=[]
    for j,a in enumerate(ACTIONS[1:],1):
        mask=o["alpha"]==a;nobj=int(mask.sum());kobj=int(o["obj_incremental"][mask].sum())
        action_bounds.append({"alpha_action":float(a),"n":nobj,"count":kobj,"upper":cp_upper(kobj,nobj,alpha) if nobj else 0.})
    passed=ui<=INC_LIMIT and du<=RISK_DIFF_LIMIT and sel_u<=SELECTED_LIMIT and all(b["upper"]<=ACTION_LIMIT for b in action_bounds if b["n"]>=100)
    return {"passed":bool(passed),"incremental_upper":ui,"rescue_lower":lr,"risk_difference_upper":du,"selected_incremental_upper":sel_u,"selected_n":ns,"action_bounds":action_bounds,"n":n}

def run(root=".",seeds=SEEDS,quick=False,output=None):
    root=Path(root);out=Path(output) if output else root/"full_v11"/"results"/"abc"
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"head_train":1400,"lambda_dev":1000,"risk_train":5000,"probcal":1500,"family_dev":1800,"policy_cal":3000,"utility":2000,"test":3500} if quick else {"head_train":8000,"lambda_dev":7000,"risk_train":50000,"probcal":10000,"family_dev":12000,"policy_cal":25000,"utility":15000,"test":30000}
    protocol={"experiment":"ABC_v11","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"sizes":sizes,"actions":ACTIONS.tolist(),"families":list(FAMILIES),"thresholds":list(THRESHOLDS),"incremental_limit":INC_LIMIT,"whole_risk_noninferiority_margin":RISK_DIFF_LIMIT,"selected_incremental_limit":SELECTED_LIMIT,"action_conditional_limit":ACTION_LIMIT,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        data={s:v8.generate(n,seed,f"v11:{s}") for s,n in sizes.items()};heads=v8.fit_heads(data["head_train"])
        us={s:v8.predict_head(d,heads,"scalar") for s,d in data.items()};ue={s:v8.predict_head(d,heads,"per_edge") for s,d in data.items()}
        grid=np.linspace(.35,.9,23);ls=v8.choose_lambda(data["lambda_dev"],us["lambda_dev"],grid,.06);le=v8.choose_lambda(data["lambda_dev"],ue["lambda_dev"],grid,.06)
        fams={f:fit_family(f,data["risk_train"],data["probcal"],us["risk_train"],ue["risk_train"],us["probcal"],ue["probcal"],ls,le) for f in FAMILIES}
        # Select family using certified-like low-risk coverage on development; no test access.
        dev=[]
        for name,fam in fams.items():
            sc=action_scores(fam,data["family_dev"],us["family_dev"],ue["family_dev"],ls,le)
            for t in THRESHOLDS:
                o=evaluate_policy(data["family_dev"],us["family_dev"],ue["family_dev"],ls,le,sc,t);m=metric(o)
                if m["incremental"]<=.004 and m["incremental"]-m["rescue"]<=.0015:
                    dev.append({"family":name,"threshold":t,**m})
        family_name=max(dev,key=lambda z:(z["mean_alpha"],-z["excess"],z["f1"],-FAMILIES.index(z["family"]))) ["family"] if dev else "logistic"
        fam=fams[family_name]
        cal_scores=action_scores(fam,data["policy_cal"],us["policy_cal"],ue["policy_cal"],ls,le)
        alpha_cert=.04/(len(THRESHOLDS)*4)
        frontier=[]
        for t in THRESHOLDS:
            o=evaluate_policy(data["policy_cal"],us["policy_cal"],ue["policy_cal"],ls,le,cal_scores,t);frontier.append({"threshold":t,"metrics":metric(o),"certificate":certificate(o,alpha_cert)})
        passing=[r for r in frontier if r["certificate"]["passed"]]
        chosen=max(passing,key=lambda r:(r["metrics"]["mean_alpha"],-r["metrics"]["excess"],r["metrics"]["f1"])) if passing else {"threshold":-1.,"certificate":{"passed":True},"metrics":{"mean_alpha":0.}}
        # Utility split only confirms gain after risk policy is frozen.
        util_scores=action_scores(fam,data["utility"],us["utility"],ue["utility"],ls,le)
        util_router=evaluate_policy(data["utility"],us["utility"],ue["utility"],ls,le,util_scores,chosen["threshold"])
        util_scalar=evaluate_policy(data["utility"],us["utility"],ue["utility"],ls,le,np.zeros_like(util_scores),-1.)
        utility_gain={"excess_reduction":float((np.mean(util_scalar["excess"])-np.mean(util_router["excess"]))/max(np.mean(util_scalar["excess"]),1e-12)),"f1_relative_gain":float((np.mean(util_router["f1"])-np.mean(util_scalar["f1"]))/max(np.mean(util_scalar["f1"]),1e-12))}
        test_scores=action_scores(fam,data["test"],us["test"],ue["test"],ls,le)
        specs={"scalar":-1.,"per_edge":1.1,"router":chosen["threshold"]};testm={}
        for method,t in specs.items():
            sc=np.zeros_like(test_scores) if method=="scalar" else (np.zeros_like(test_scores) if method=="per_edge" else test_scores)
            tt=-1. if method=="scalar" else (1.1 if method=="per_edge" else t)
            o=evaluate_policy(data["test"],us["test"],ue["test"],ls,le,sc,tt);m=metric(o);c=certificate(o,alpha_cert) if method!="scalar" else {"passed":True}
            rows.append({"seed":seed,"method":method,"family":family_name,"threshold":tt,"certified":bool(c.get("passed",False)),"lambda_scalar":ls,"lambda_edge":le,**m});testm[method]={**m,"certificate":c}
            for i,rid in enumerate(data["test"]["root_id"]):raw.append({"seed":seed,"method":method,"root_id":rid,"risk":int(o["risk"][i]),"incremental_failure":int(o["incremental"][i]),"rescue":int(o["rescue"][i]),"recall":float(o["recall"][i]),"precision":float(o["precision"][i]),"f1":float(o["f1"][i]),"excess":float(o["excess"][i]),"selected":int(o["selected"][i]),"mean_alpha":float(np.mean(o["alpha"][i]))})
        b=testm["scalar"];r=testm["router"]
        excess_gain=(b["excess"]-r["excess"])/max(b["excess"],1e-12);f1_gain=(r["f1"]-b["f1"])/max(b["f1"],1e-12)
        promoted=bool(chosen["certificate"].get("passed",False) and utility_gain["excess_reduction"]>=.07 and utility_gain["f1_relative_gain"]>=.015 and r["rescue"]>r["incremental"] and r["positive_object_fraction"]>=.75)
        audits.append({"seed":seed,"families":{n:f.diag for n,f in fams.items()},"selected_family":family_name,"frontier":frontier,"selected":chosen,"utility":utility_gain,"test_certificate":testm["router"]["certificate"],"test_gains":{"excess":excess_gain,"f1":f1_gain},"promoted":promoted})
        print(json.dumps({"experiment":"ABC_v11","seed":seed,"family":family_name,"threshold":chosen["threshold"],"promoted":promoted}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={m:{k:interval([r[k] for r in rows if r["method"]==m]) for k in ("risk","incremental","rescue","recall","precision","f1","excess","use","mean_alpha","positive_object_fraction")} for m in METHODS}
    base={r["seed"]:r for r in rows if r["method"]=="scalar"};comparisons={}
    for m in METHODS[1:]:
        cur={r["seed"]:r for r in rows if r["method"]==m};comparisons[f"{m}_minus_scalar"]={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("risk","incremental","rescue","f1","excess","use","mean_alpha")}
    promoted=sum(a["promoted"] for a in audits)>=6 and all(a["test_certificate"].get("passed",False) for a in audits)
    status="PROMOTED" if promoted else ("CERTIFIED_MODEST_GAIN" if all(a["selected"]["certificate"].get("passed",False) for a in audits) else "UNCERTIFIED")
    result={"experiment":"ABC_v11","protocol":protocol,"summary":summary,"comparisons":comparisons,"audit":audits,"promotion":{"status":status,"promoted_seeds":sum(a["promoted"] for a in audits),"calibration_certified_seeds":sum(a["selected"]["certificate"].get("passed",False) for a in audits),"test_reconfirmed_seeds":sum(a["test_certificate"].get("passed",False) for a in audits)},"elapsed_seconds":time.perf_counter()-start,"limitations":["Synthetic fixed-correspondence geometry; no real detector, NMS, class error, or missing detections.","Action-conditional bounds are object-level diagnostics in addition to image-level certificates."]}
    write_json(out/"summary.json",result);return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--output",default=None);ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true");a=ap.parse_args();run(a.root,tuple(a.seeds),a.quick,a.output)
