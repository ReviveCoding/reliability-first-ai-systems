"""ABC v12: image-level incremental-risk budget allocation.

The scalar and per-edge heads are frozen before routing.  For each object and
refinement action alpha in {0,.25,.5,.75,1}, a fixed HGB classifier predicts the
incremental-failure probability and a fixed HGB regressor predicts geometric
excess reduction.  An exact per-image allocator chooses the action vector that
maximizes predicted gain under a conservative additive risk budget.  Action-
conditional and whole-image certificates are computed before utility and test
results are inspected.
"""
from __future__ import annotations

import argparse, csv, gzip, hashlib, itertools, json, time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower, cp_upper, interval, write_json
from . import box_correction_v6 as v6
from . import box_correction_v8 as v8

DEV_SEEDS=(1501,1507,1511)
SEEDS=(1709,1721,1733,1741,1753,1777,1789)
RHO=.90
ACTIONS=np.array([0.,.25,.50,.75,1.],float)
BUDGETS=(.0025,.0030,.0035,.0040)
INC_LIMIT=.005
RISK_DIFF_LIMIT=.002
ACTION_LIMIT=.0125
SELECTED_LIMIT=.010
METHODS=("scalar","per_edge","v11_independent","allocator","deployed")
COMBOS=np.asarray(list(itertools.product(range(len(ACTIONS)),repeat=4)),dtype=np.int8)

class Calibrator:
    def __init__(self,mode:str,obj:Any):self.mode,self.obj=mode,obj
    def predict(self,s):
        s=np.asarray(s,float)
        if self.mode=="constant":return np.full(len(s),float(self.obj))
        if self.mode=="isotonic":return np.clip(self.obj.predict(s),0,1)
        return self.obj.predict_proba(s[:,None])[:,1]

def fit_calibrator(raw,y):
    raw=np.asarray(raw,float);y=np.asarray(y,int)
    if len(np.unique(y))<2:return Calibrator("constant",float(y.mean()))
    iso=IsotonicRegression(out_of_bounds="clip").fit(raw,y)
    sig=LogisticRegression(C=1.,max_iter=1600).fit(raw[:,None],y)
    pi=iso.predict(raw);ps=sig.predict_proba(raw[:,None])[:,1]
    return Calibrator("isotonic",iso) if brier_score_loss(y,pi)<=brier_score_loss(y,ps) else Calibrator("sigmoid",sig)

def interpolate(us,ue,alpha):
    a=np.asarray(alpha,float)
    while a.ndim<us.ndim:a=a[...,None]
    return np.clip(us+a*(ue-us),0,1)

def object_action_dataset(data,us,ue,ls,le):
    """Action-major object rows for actions .25..1.0."""
    base=v8.object_features(data,us,ue,ls,le).reshape(len(data["gt"]),data["gt"].shape[1],-1)
    rec_s,_,_,ex_s=v6.metrics(v6.boxes(data,ls*us),data["gt"])
    ctx=np.concatenate((base.mean(1),base.max(1),base.std(1)),axis=1)
    rows=[];yr=[];yg=[];meta=[]
    n,k=rec_s.shape
    ii,oo=np.indices((n,k))
    for j,a in enumerate(ACTIONS[1:],1):
        ua=interpolate(us,ue,a);la=ls+a*(le-ls)
        rec_a,_,_,ex_a=v6.metrics(v6.boxes(data,la*ua),data["gt"])
        risk=((rec_s>=RHO)&(rec_a<RHO)).astype(np.int8)
        gain=(ex_s-ex_a).astype(float)
        af=np.full(base.shape[:2]+(1,),a)
        x=np.concatenate((base,af,af*np.abs(ue-us),np.repeat(ctx[:,None,:],k,axis=1)),axis=-1)
        rows.append(x.reshape(-1,x.shape[-1]));yr.append(risk.reshape(-1));yg.append(gain.reshape(-1))
        meta.append(np.c_[ii.reshape(-1),oo.reshape(-1),np.full(n*k,j)])
    return np.concatenate(rows),np.concatenate(yr),np.concatenate(yg),np.concatenate(meta)

class ObjectModels:
    def __init__(self,clf,gain,calibrators,diag,gain_buffer):
        self.clf=clf;self.gain=gain;self.calibrators=calibrators;self.diag=diag;self.gain_buffer=gain_buffer
    def raw_risk(self,x):return self.clf.predict_proba(x)[:,1]

def fit_models(train,prob,us_t,ue_t,us_p,ue_p,ls,le):
    xt,yt,gt,_=object_action_dataset(train,us_t,ue_t,ls,le)
    xp,yp,gp,meta=object_action_dataset(prob,us_p,ue_p,ls,le)
    clf=HistGradientBoostingClassifier(max_iter=190,max_leaf_nodes=23,learning_rate=.04,l2_regularization=4.,class_weight="balanced",max_bins=127,random_state=1201)
    clf.fit(xt,yt)
    gain=HistGradientBoostingRegressor(max_iter=170,max_leaf_nodes=23,learning_rate=.04,l2_regularization=4.,max_bins=127,random_state=1207)
    gain.fit(xt,gt)
    raw=clf.predict_proba(xp)[:,1];pred_gain=gain.predict(xp)
    calibrators={};diag={};gain_buffer={}
    for j,a in enumerate(ACTIONS[1:],1):
        mask=meta[:,2]==j;cal=fit_calibrator(raw[mask],yp[mask]);p=cal.predict(raw[mask]);calibrators[j]=cal
        resid=gp[mask]-pred_gain[mask]
        gain_buffer[j]=float(np.quantile(np.abs(resid),.60))
        diag[str(a)]={"prevalence":float(yp[mask].mean()),"calibration_mode":cal.mode,"brier":float(brier_score_loss(yp[mask],p)),"roc_auc":float(roc_auc_score(yp[mask],p)) if len(np.unique(yp[mask]))==2 else None,"average_precision":float(average_precision_score(yp[mask],p)) if len(np.unique(yp[mask]))==2 else None,"gain_mae":float(np.mean(np.abs(resid))),"gain_buffer":gain_buffer[j]}
    return ObjectModels(clf,gain,calibrators,diag,gain_buffer)

def model_scores(models,data,us,ue,ls,le):
    x,_,_,meta=object_action_dataset(data,us,ue,ls,le);raw=models.raw_risk(x);graw=models.gain.predict(x)
    n,k=data["gt"].shape[:2];risk=np.ones((n,k,len(ACTIONS)),float);gain=np.zeros_like(risk);risk[:,:,0]=0.
    block=n*k
    for j in range(1,len(ACTIONS)):
        sl=slice((j-1)*block,j*block);risk[:,:,j]=models.calibrators[j].predict(raw[sl]).reshape(n,k)
        gain[:,:,j]=np.maximum(0.,graw[sl].reshape(n,k)-models.gain_buffer[j])
    # Conservative monotone envelope over refinement strength.
    risk=np.maximum.accumulate(risk,axis=2)
    gain=np.maximum.accumulate(gain,axis=2)
    return risk,gain

def allocate(risk,gain,budget,batch=384):
    n,k,_=risk.shape
    if k!=4:raise ValueError("Exact allocator currently expects four objects")
    idx=np.zeros((n,k),np.int8)
    combo_alpha=ACTIONS[COMBOS].sum(1)
    for st in range(0,n,batch):
        en=min(n,st+batch);rb=risk[st:en];gb=gain[st:en]
        tr=np.zeros((en-st,len(COMBOS)),float);tg=np.zeros_like(tr)
        for o in range(k):
            tr+=rb[:,o][:,COMBOS[:,o]];tg+=gb[:,o][:,COMBOS[:,o]]
        feasible=tr<=budget+1e-15
        score=np.where(feasible,tg-1e-6*tr+1e-10*combo_alpha[None,:],-np.inf)
        best=np.argmax(score,axis=1);idx[st:en]=COMBOS[best]
    return idx

def independent_actions(risk,threshold=.004):
    safe=risk<=threshold
    return np.where(safe,np.arange(len(ACTIONS))[None,None,:],0).max(2).astype(np.int8)

def evaluate_actions(data,us,ue,ls,le,action_idx):
    alpha=ACTIONS[np.asarray(action_idx,int)];u=interpolate(us,ue,alpha);lam=ls+alpha*(le-ls)
    rec,prec,f1,ex=v6.metrics(v6.boxes(data,lam[...,None]*u),data["gt"])
    risk=(rec.min(1)<RHO).astype(np.int8)
    rec_s=v6.metrics(v6.boxes(data,ls*us),data["gt"])[0];risk_s=(rec_s.min(1)<RHO).astype(np.int8)
    inc=((risk_s==0)&(risk==1)).astype(np.int8);rescue=((risk_s==1)&(risk==0)).astype(np.int8)
    selected=(alpha.max(1)>0).astype(np.int8);obj_inc=((rec_s>=RHO)&(rec<RHO)).astype(np.int8)
    return {"risk":risk,"incremental":inc,"rescue":rescue,"recall":rec.mean(1),"precision":prec.mean(1),"f1":f1.mean(1),"excess":ex.mean(1),"selected":selected,"alpha":alpha,"obj_incremental":obj_inc}

def metric(o):
    return {"risk":float(np.mean(o["risk"])),"incremental":float(np.mean(o["incremental"])),"rescue":float(np.mean(o["rescue"])),"recall":float(np.mean(o["recall"])),"precision":float(np.mean(o["precision"])),"f1":float(np.mean(o["f1"])),"excess":float(np.mean(o["excess"])),"use":float(np.mean(o["selected"])),"mean_alpha":float(np.mean(o["alpha"])),"positive_object_fraction":float(np.mean(o["alpha"]>0))}

def certificate(o,alpha):
    n=len(o["risk"]);ki=int(o["incremental"].sum());kr=int(o["rescue"].sum())
    ui=cp_upper(ki,n,alpha);lr=cp_lower(kr,n,alpha);du=ui-lr
    sel=o["selected"].astype(bool);ns=int(sel.sum());ks=int(o["incremental"][sel].sum());selu=cp_upper(ks,ns,alpha) if ns else 0.
    action=[];action_ok=True
    for j,a in enumerate(ACTIONS[1:],1):
        mask=o["alpha"]==a;nobj=int(mask.sum());kobj=int(o["obj_incremental"][mask].sum())
        upper=cp_upper(kobj,nobj,alpha) if nobj else 0.;active=nobj>0;passed=(not active) or (nobj>=200 and upper<=ACTION_LIMIT)
        action_ok &= passed;action.append({"alpha_action":float(a),"n":nobj,"count":kobj,"upper":upper,"passed":bool(passed)})
    passed=ui<=INC_LIMIT and du<=RISK_DIFF_LIMIT and selu<=SELECTED_LIMIT and action_ok
    return {"passed":bool(passed),"incremental_upper":ui,"rescue_lower":lr,"risk_difference_upper":du,"selected_incremental_upper":selu,"selected_n":ns,"action_bounds":action,"n":n}

def chunk_stability(data,us,ue,ls,le,risk,gain,budget,chunks=5):
    acts=allocate(risk,gain,budget);o=evaluate_actions(data,us,ue,ls,le,acts);base=evaluate_actions(data,us,ue,ls,le,np.zeros_like(acts));vals=[]
    for c in range(chunks):
        mask=np.arange(len(acts))%chunks==c
        ex=(np.mean(base["excess"][mask])-np.mean(o["excess"][mask]))/max(np.mean(base["excess"][mask]),1e-12)
        f1=(np.mean(o["f1"][mask])-np.mean(base["f1"][mask]))/max(np.mean(base["f1"][mask]),1e-12)
        vals.append((ex,f1,float(np.mean(o["incremental"][mask])),float(np.mean(o["rescue"][mask]))))
    return metric(o),{"excess_q20":float(np.quantile([v[0] for v in vals],.2)),"f1_q20":float(np.quantile([v[1] for v in vals],.2)),"max_chunk_incremental":float(max(v[2] for v in vals)),"min_chunk_rescue":float(min(v[3] for v in vals)),"chunks":vals}

def run(root=".",seeds=SEEDS,quick=False,output=None):
    root=Path(root);out=Path(output) if output else root/"full_v12"/"results"/"abc"
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"head_train":1200,"lambda_dev":1000,"risk_train":2500,"probcal":1000,"selection":1200,"policy_cal":1800,"utility":1200,"test":1800} if quick else {"head_train":8000,"lambda_dev":7000,"risk_train":50000,"probcal":10000,"selection":15000,"policy_cal":25000,"utility":15000,"test":30000}
    protocol={"experiment":"ABC_v12","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"sizes":sizes,"actions":ACTIONS.tolist(),"budgets":list(BUDGETS),"risk_family":"fixed_hgb","incremental_limit":INC_LIMIT,"risk_difference_limit":RISK_DIFF_LIMIT,"selection_internal_incremental":.0035,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        data={s:v8.generate(n,seed,f"v12:{s}") for s,n in sizes.items()};heads=v8.fit_heads(data["head_train"])
        us={s:v8.predict_head(d,heads,"scalar") for s,d in data.items()};ue={s:v8.predict_head(d,heads,"per_edge") for s,d in data.items()}
        grid=np.linspace(.35,.9,23);ls=v8.choose_lambda(data["lambda_dev"],us["lambda_dev"],grid,.06);le=v8.choose_lambda(data["lambda_dev"],ue["lambda_dev"],grid,.06)
        models=fit_models(data["risk_train"],data["probcal"],us["risk_train"],ue["risk_train"],us["probcal"],ue["probcal"],ls,le)
        sr,sg=model_scores(models,data["selection"],us["selection"],ue["selection"],ls,le)
        dev=[]
        for b in BUDGETS:
            m,st=chunk_stability(data["selection"],us["selection"],ue["selection"],ls,le,sr,sg,b)
            feasible=m["incremental"]<=.0035 and (m["incremental"]-m["rescue"])<=.0015 and st["max_chunk_incremental"]<=.006
            dev.append({"budget":b,"feasible":bool(feasible),"metrics":m,"stability":st})
        good=[d for d in dev if d["feasible"]]
        chosen=max(good,key=lambda d:(d["stability"]["excess_q20"],d["stability"]["f1_q20"],d["metrics"]["positive_object_fraction"],-d["budget"])) if good else {"budget":0.,"feasible":False,"metrics":{},"stability":{}}
        cr,cg=model_scores(models,data["policy_cal"],us["policy_cal"],ue["policy_cal"],ls,le)
        calacts=allocate(cr,cg,chosen["budget"]) if chosen["budget"]>0 else np.zeros(data["policy_cal"]["gt"].shape[:2],np.int8)
        calo=evaluate_actions(data["policy_cal"],us["policy_cal"],ue["policy_cal"],ls,le,calacts);alpha_cert=.02/6;cert=({"passed":True,"reference_only":True} if chosen["budget"]<=0 else certificate(calo,alpha_cert))
        ur,ug=model_scores(models,data["utility"],us["utility"],ue["utility"],ls,le)
        uacts=allocate(ur,ug,chosen["budget"]) if chosen["budget"]>0 else np.zeros(data["utility"]["gt"].shape[:2],np.int8)
        uo=evaluate_actions(data["utility"],us["utility"],ue["utility"],ls,le,uacts);ub=evaluate_actions(data["utility"],us["utility"],ue["utility"],ls,le,np.zeros_like(uacts))
        utility_gain={"excess_reduction":float((np.mean(ub["excess"])-np.mean(uo["excess"]))/max(np.mean(ub["excess"]),1e-12)),"f1_relative_gain":float((np.mean(uo["f1"])-np.mean(ub["f1"]))/max(np.mean(ub["f1"]),1e-12)),"risk_change":float(np.mean(uo["risk"])-np.mean(ub["risk"]))}
        challenger_ok=cert["passed"] and utility_gain["excess_reduction"]>=.07 and utility_gain["f1_relative_gain"]>=.015
        tr,tg=model_scores(models,data["test"],us["test"],ue["test"],ls,le)
        action_map={"scalar":np.zeros(data["test"]["gt"].shape[:2],np.int8),"per_edge":np.full(data["test"]["gt"].shape[:2],len(ACTIONS)-1,np.int8),"v11_independent":independent_actions(tr,.004),"allocator":allocate(tr,tg,chosen["budget"]) if chosen["budget"]>0 else np.zeros(data["test"]["gt"].shape[:2],np.int8)}
        action_map["deployed"]=action_map["allocator"] if challenger_ok else action_map["scalar"]
        testm={}
        for method in METHODS:
            o=evaluate_actions(data["test"],us["test"],ue["test"],ls,le,action_map[method]);m=metric(o);c=certificate(o,alpha_cert) if method not in ("scalar",) else {"passed":True}
            rows.append({"seed":seed,"method":method,"budget":chosen["budget"],"calibration_certified":bool(cert["passed"] if method in ("allocator","deployed") else method=="scalar"),"test_reconfirmed":bool(c.get("passed",False)),"lambda_scalar":ls,"lambda_edge":le,**m});testm[method]={**m,"certificate":c}
            for i,rid in enumerate(data["test"]["root_id"]):
                raw.append({"seed":seed,"method":method,"root_id":rid,"risk":int(o["risk"][i]),"incremental_failure":int(o["incremental"][i]),"rescue":int(o["rescue"][i]),"recall":float(o["recall"][i]),"precision":float(o["precision"][i]),"f1":float(o["f1"][i]),"excess":float(o["excess"][i]),"selected":int(o["selected"][i]),"mean_alpha":float(np.mean(o["alpha"][i]))})
        b=testm["scalar"];r=testm["allocator"]
        test_gain={"excess_reduction":float((b["excess"]-r["excess"])/max(b["excess"],1e-12)),"f1_relative_gain":float((r["f1"]-b["f1"])/max(b["f1"],1e-12)),"risk_change":float(r["risk"]-b["risk"]),"rescue_ratio":float(r["rescue"]/max(r["incremental"],1e-12))}
        promoted_seed=bool(cert["passed"] and testm["allocator"]["certificate"].get("passed",False) and utility_gain["excess_reduction"]>=.07 and utility_gain["f1_relative_gain"]>=.015 and test_gain["excess_reduction"]>=.07 and test_gain["f1_relative_gain"]>=.015 and r["rescue"]>r["incremental"] and r["positive_object_fraction"]>=.80)
        audits.append({"seed":seed,"model_diagnostics":models.diag,"development":dev,"selected":chosen,"calibration_certificate":cert,"utility_gain":utility_gain,"test_certificate":testm["allocator"]["certificate"],"test_gain":test_gain,"promoted":promoted_seed})
        print(json.dumps({"experiment":"ABC_v12","seed":seed,"budget":chosen["budget"],"certified":cert["passed"],"promoted":promoted_seed}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={m:{k:interval([r[k] for r in rows if r["method"]==m]) for k in ("risk","incremental","rescue","recall","precision","f1","excess","use","mean_alpha","positive_object_fraction")} for m in METHODS}
    base={r["seed"]:r for r in rows if r["method"]=="scalar"};comparisons={}
    for m in METHODS[1:]:
        cur={r["seed"]:r for r in rows if r["method"]==m};comparisons[f"{m}_minus_scalar"]={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("risk","incremental","rescue","f1","excess","use","mean_alpha")}
    promoted_count=sum(a["promoted"] for a in audits);cal_count=sum(a["calibration_certificate"]["passed"] for a in audits);test_count=sum(a["test_certificate"].get("passed",False) for a in audits)
    status="PROMOTED" if promoted_count>=6 and cal_count==len(seeds) and test_count==len(seeds) else ("CERTIFIED_MODEST_GAIN" if cal_count==len(seeds) else "UNCERTIFIED")
    result={"experiment":"ABC_v12","protocol":protocol,"summary":summary,"comparisons":comparisons,"audit":audits,"promotion":{"status":status,"promoted_seeds":promoted_count,"calibration_certified_seeds":cal_count,"test_reconfirmed_seeds":test_count},"elapsed_seconds":time.perf_counter()-start,"limitations":["Synthetic fixed-correspondence geometry; no real detector, NMS, class error, or missing detections.","Image risk budget uses an additive conservative object-risk approximation before independent whole-policy calibration."]}
    write_json(out/"summary.json",result);return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--output",default=None);ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true");a=ap.parse_args();run(a.root,tuple(a.seeds),a.quick,a.output)
