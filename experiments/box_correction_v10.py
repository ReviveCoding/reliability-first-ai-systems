"""ABC v10: coverage-maximizing incremental-risk shield.

Scalar and per-edge heads are frozen.  Three risk-model families estimate the
object/image event that scalar-safe geometry becomes unsafe under per-edge
correction.  A probability-calibration split precedes family selection.  Final
policy calibration maximizes per-edge coverage subject to simultaneous bounds
on incremental failure and paired whole-risk noninferiority.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,time
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower,cp_upper,interval,write_json
from . import box_correction_v6 as v6
from . import box_correction_v8 as v8

SEEDS=(1409,1423,1433,1447,1451)
RHO=.90
INC_LIMIT=.005
RISK_DIFF_LIMIT=.003
THRESHOLDS=(.00025,.0005,.001,.0025,.005,.01,.02,.04,.08,.15,.30,.60,1.0)
FAMILIES=("logistic","hgb","topk")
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
    iso=IsotonicRegression(out_of_bounds="clip").fit(raw,y);sig=LogisticRegression(C=1.,max_iter=1000).fit(raw[:,None],y)
    pi=iso.predict(raw);ps=sig.predict_proba(raw[:,None])[:,1]
    return Calibrator("isotonic",iso) if brier_score_loss(y,pi)<=brier_score_loss(y,ps) else Calibrator("sigmoid",sig)


def object_data(data,us,ue,ls,le):
    obj=v8.object_features(data,us,ue,ls,le).reshape(len(data["gt"]),data["gt"].shape[1],-1)
    rec_s=v6.metrics(v6.boxes(data,ls*us),data["gt"])[0]
    rec_e=v6.metrics(v6.boxes(data,le*ue),data["gt"])[0]
    y_obj=((rec_s>=RHO)&(rec_e<RHO)).astype(int)
    y_img=(y_obj.max(1)>0).astype(int)
    # Top-k vulnerable-object representation: sort by uncertainty/disagreement signal.
    risk_hint=np.max(np.abs(ue-us),axis=-1)+data["x"][...,1]+np.std(ue,axis=-1)
    order=np.argsort(-risk_hint,axis=1);top=np.take_along_axis(obj,order[...,None],axis=1)[:,:2]
    topx=np.c_[top.reshape(len(obj),-1),obj.mean(1),obj.max(1),obj.std(1)]
    return obj,y_obj,y_img,topx


class RiskFamily:
    def __init__(self,name,model,calibrator,diagnostics):self.name=name;self.model=model;self.calibrator=calibrator;self.diagnostics=diagnostics
    def raw_score(self,obj,topx):
        if self.name=="topk":
            return self.model.predict_proba(topx)[:,1] if self.model is not None else np.full(len(topx),self.diagnostics["constant"])
        flat=obj.reshape(-1,obj.shape[-1])
        raw=self.model.predict_proba(flat)[:,1] if self.model is not None else np.full(len(flat),self.diagnostics["constant"])
        return raw.reshape(len(obj),obj.shape[1]).max(1)
    def predict(self,obj,topx):return self.calibrator.predict(self.raw_score(obj,topx))


def fit_family(name,train,prob,us_t,ue_t,us_p,ue_p,ls,le):
    ot,yot,yit,xt=object_data(train,us_t,ue_t,ls,le);op,yop,yip,xp=object_data(prob,us_p,ue_p,ls,le)
    if name=="topk":x,y=xt,yit;xp2,yp=xp,yip
    else:x,y=ot.reshape(-1,ot.shape[-1]),yot.reshape(-1);xp2,yp=op.reshape(-1,op.shape[-1]),yop.reshape(-1)
    constant=float(y.mean()) if len(y) else 0.
    if len(np.unique(y))<2:model=None;rawp=np.full(len(yp),constant)
    elif name=="logistic":
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.7,max_iter=1500,class_weight="balanced",random_state=17));model.fit(x,y);rawp=model.predict_proba(xp2)[:,1]
    else:
        model=HistGradientBoostingClassifier(max_iter=190,max_leaf_nodes=23,learning_rate=.045,l2_regularization=3.,class_weight="balanced",random_state=19);model.fit(x,y);rawp=model.predict_proba(xp2)[:,1]
    cal=fit_calibrator(rawp,yp)
    # Diagnostics on the probability-calibration population, at the level predicted by the model.
    p=cal.predict(rawp);diag={"prevalence":float(np.mean(yp)),"calibration_mode":cal.mode,"constant":constant,"roc_auc":float(roc_auc_score(yp,p)) if len(np.unique(yp))==2 else None,"average_precision":float(average_precision_score(yp,p)) if len(np.unique(yp))==2 else None,"brier":float(brier_score_loss(yp,p))}
    return RiskFamily(name,model,cal,diag)


def base_eval(data,us,ue,ls,le):
    es=v6.evaluate(data,us,ls);ee=v6.evaluate(data,ue,le)
    return es,ee


def prepared(data,us,ue,ls,le,family):
    es,ee=base_eval(data,us,ue,ls,le);obj,_,_,topx=object_data(data,us,ue,ls,le);score=family.predict(obj,topx)
    return {"es":es,"ee":ee,"score":score}


def evaluate_threshold(prep,threshold):
    es,ee,score=prep["es"],prep["ee"],prep["score"];use=score<=threshold
    out={k:np.where(use,ee[k],es[k]) for k in ("risk","recall","precision","f1","excess")}
    out["incremental"]=((es["risk"]==0)&(out["risk"]==1)).astype(int);out["rescue"]=((es["risk"]==1)&(out["risk"]==0)).astype(int);out["use"]=use.astype(int)
    return out


def metric(out):return {k:float(np.mean(out[k])) for k in ("risk","incremental","rescue","recall","precision","f1","excess","use")}


def paired_certificate(out,alpha):
    n=len(out["risk"]);ki=int(out["incremental"].sum());kr=int(out["rescue"].sum())
    ui=cp_upper(ki,n,alpha);lr=cp_lower(kr,n,alpha);du=ui-lr
    return {"passed":bool(ui<=INC_LIMIT and du<=RISK_DIFF_LIMIT),"incremental_upper":ui,"rescue_lower":lr,"risk_difference_upper":du,"incremental_count":ki,"rescue_count":kr,"n":n}


def run(root=".",seeds=SEEDS,quick=False,output=None):
    root=Path(root);out=Path(output) if output is not None else root/"full_v10"/"results"/"abc"
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"head_train":1200,"lambda_dev":1000,"risk_train":4000,"probcal":1200,"selection":1500,"policy_cal":3000,"test":3000} if quick else {"head_train":5000,"lambda_dev":5000,"risk_train":30000,"probcal":8000,"selection":5000,"policy_cal":20000,"test":20000}
    protocol={"experiment":"ABC_v10","seeds":list(seeds),"sizes":sizes,"families":list(FAMILIES),"thresholds":list(THRESHOLDS),"incremental_limit":INC_LIMIT,"whole_risk_noninferiority_margin":RISK_DIFF_LIMIT,"objective":"maximize per-edge coverage among certified thresholds","source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);rows=[];raw=[];audits=[];started=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        data={s:v8.generate(n,seed,f"v10:{s}") for s,n in sizes.items()};heads=v8.fit_heads(data["head_train"])
        us={s:v8.predict_head(d,heads,"scalar") for s,d in data.items()};ue={s:v8.predict_head(d,heads,"per_edge") for s,d in data.items()}
        grid=np.linspace(.35,.9,23);ls=v8.choose_lambda(data["lambda_dev"],us["lambda_dev"],grid,.06);le=v8.choose_lambda(data["lambda_dev"],ue["lambda_dev"],grid,.06)
        fams={name:fit_family(name,data["risk_train"],data["probcal"],us["risk_train"],ue["risk_train"],us["probcal"],ue["probcal"],ls,le) for name in FAMILIES}
        # Development family selection, using empirical risk/coverage only; no test access.
        dev_records=[]
        for name,fam in fams.items():
            pr=prepared(data["selection"],us["selection"],ue["selection"],ls,le,fam)
            for t in THRESHOLDS:
                o=evaluate_threshold(pr,t);m=metric(o)
                if m["incremental"]<=.004 and (m["incremental"]-m["rescue"])<=.002:
                    dev_records.append({"family":name,"threshold":t,**m})
        if dev_records:
            selected_family=max(dev_records,key=lambda z:(z["use"],-z["excess"],z["f1"],-FAMILIES.index(z["family"]))) ["family"]
        else:selected_family="logistic"
        family=fams[selected_family];calprep=prepared(data["policy_cal"],us["policy_cal"],ue["policy_cal"],ls,le,family)
        alpha=.05/(len(THRESHOLDS)*2);frontier=[]
        for t in THRESHOLDS:
            o=evaluate_threshold(calprep,t);m=metric(o);c=paired_certificate(o,alpha);frontier.append({"threshold":t,"certificate":c,**m})
        passing=[r for r in frontier if r["certificate"]["passed"]]
        selected=max(passing,key=lambda r:(r["use"],-r["excess"],r["f1"],r["threshold"])) if passing else {"threshold":-1.,"certificate":{"passed":True}}
        testprep=prepared(data["test"],us["test"],ue["test"],ls,le,family)
        specs={"scalar":-1.,"per_edge":1.1,"router":selected["threshold"]}
        test_metrics={}
        for method,t in specs.items():
            o=evaluate_threshold(testprep,t);m=metric(o);cert=paired_certificate(o,alpha) if method=="router" else ({"passed":True} if method=="scalar" else paired_certificate(o,alpha))
            rows.append({"seed":seed,"method":method,"selected_family":selected_family,"threshold":t,"certified":bool(cert.get("passed",False)),"lambda_scalar":ls,"lambda_edge":le,**m});test_metrics[method]={**m,"certificate":cert}
            for i,rid in enumerate(data["test"]["root_id"]):raw.append({"seed":seed,"method":method,"root_id":rid,"risk":int(o["risk"][i]),"incremental_failure":int(o["incremental"][i]),"rescue":int(o["rescue"][i]),"recall":float(o["recall"][i]),"precision":float(o["precision"][i]),"f1":float(o["f1"][i]),"excess":float(o["excess"][i]),"used_per_edge":int(o["use"][i])})
        b=test_metrics["scalar"];r=test_metrics["router"]
        excess_gain=(b["excess"]-r["excess"])/max(b["excess"],1e-12);f1_gain=(r["f1"]-b["f1"])/max(b["f1"],1e-12)
        promoted=bool(selected["certificate"].get("passed",False) and r["use"]>=.50 and excess_gain>=.07 and f1_gain>=.015 and r["rescue"]>r["incremental"])
        audits.append({"seed":seed,"lambda_scalar":ls,"lambda_edge":le,"family_diagnostics":{k:v.diagnostics for k,v in fams.items()},"development_candidates":dev_records,"selected_family":selected_family,"frontier":frontier,"selected_threshold":selected["threshold"],"test":test_metrics,"relative_excess_gain":excess_gain,"relative_f1_gain":f1_gain,"status":"PROMOTED" if promoted else "CERTIFIED_NO_GAIN"})
        print(json.dumps({"experiment":"ABC_v10","seed":seed,"family":selected_family,"threshold":selected["threshold"],"edge_rate":r["use"],"status":audits[-1]["status"]}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={m:{k:interval([r[k] for r in rows if r["method"]==m]) for k in ("risk","incremental","rescue","recall","precision","f1","excess","use")} for m in METHODS}
    base={r["seed"]:r for r in rows if r["method"]=="scalar"};comparisons={}
    for m in ("per_edge","router"):
        cur={r["seed"]:r for r in rows if r["method"]==m};comparisons[f"{m}_minus_scalar"]={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("risk","incremental","rescue","f1","excess","use")}
    promoted=sum(a["status"]=="PROMOTED" for a in audits)>=4
    result={"experiment":"ABC_v10","protocol":protocol,"summary":summary,"comparisons":comparisons,"audit":audits,"promotion":{"status":"PROMOTED" if promoted else "CERTIFIED_NO_GAIN","promoted_seeds":sum(a["status"]=="PROMOTED" for a in audits)},"elapsed_seconds":time.perf_counter()-started,"limitations":["Synthetic fixed-correspondence four-object geometry; no class errors, missing proposals, or NMS.","The family is selected on development data and the threshold is selected on an independent policy-calibration split."]}
    write_json(out/"summary.json",result);return result


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--output",default=None);ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true");args=ap.parse_args();run(args.root,tuple(args.seeds),args.quick,args.output)
