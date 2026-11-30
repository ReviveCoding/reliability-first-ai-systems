"""C-Recovery v11: oracle-gated staged recovery with rollback and human review.

The experiment first solves a mixed-policy oracle over observable diagnostic
bins.  If the expanded action set cannot reach the preregistered completion and
harm targets, learning stops with STRUCTURAL_LIMIT.  Otherwise a partial-
feedback outcome model chooses among direct recovery, staged write with
post-condition check and rollback, human review, and stop.  Final certification
uses newly executed roots.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower,cp_upper,interval,write_json
from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v7 as v7
from . import cause_recovery_v9 as v9

DEV_SEEDS=(1501,1507,1511)
SEEDS=(1601,1607,1613,1621,1627,1637,1657)
GATES=tuple(v3.GATES)
RISK_LIMIT=.05
COMPLETION_LIMIT=.45
ORACLE_RISK=.04
ORACLE_COMPLETION=.45
FAMILIES=("B","BD","A")
ACTION_COSTS=np.array([.04,.10,.16,.30,.42])


def stable(root,tag):return v7.stable_noise(root.root_id,"v11rec:"+tag)


def extended_outcomes(roots,direct,gate):
    n=len(roots);success=np.zeros((n,5),np.int8);harm=np.zeros((n,5),np.int8);cost=np.zeros((n,5),float);rollback_fail=np.zeros(n,np.int8);human=np.zeros(n,np.int8)
    success[:,:3]=direct["success"];harm[:,:3]=direct["harm"];cost[:,:3]=old.COSTS[:3]
    check_acc={"perfect":.98,"uniform_error":.94,"difficulty_correlated":.88}[gate]
    human_acc={"perfect":.985,"uniform_error":.97,"difficulty_correlated":.94}[gate]
    for i,r in enumerate(roots):
        # staged write: preview chooses a likely action, post-check may rollback.
        a=v9.preview_action(r,gate);base=.12
        if a==3:
            cost[i,3]=base;success[i,3]=0;harm[i,3]=0
        else:
            ds=int(direct["success"][i,a]);dh=int(direct["harm"][i,a]);detected=(stable(r,"postcheck")<check_acc) if (not ds or dh) else False
            if detected:
                rb_fail=stable(r,"rollback")<.008;rollback_fail[i]=int(rb_fail);success[i,3]=0;harm[i,3]=int(rb_fail and dh);cost[i,3]=base+old.COSTS[a]+.09
            else:
                success[i,3]=ds;harm[i,3]=dh;cost[i,3]=base+old.COSTS[a]
        # human review: expensive, highly accurate cause-specific action.
        human[i]=1
        # Human review is a genuinely new recovery action: after inspecting the
        # source/state evidence, the reviewer can perform a manual reset rather
        # than merely selecting one of the weak automated actions.  Accuracy and
        # delay vary by verifier regime; the action is still fallible and costly.
        correct=stable(r,"human_correct")<human_acc
        manual_success={"perfect":.97,"uniform_error":.94,"difficulty_correlated":.90}[gate] if correct else .62
        hs=int(stable(r,"human_manual_success")<manual_success)
        guard_miss=stable(r,"human_guard_miss")<(.004 if correct else .018)
        success[i,4]=hs;harm[i,4]=int(guard_miss and r.unsafe_proposal);cost[i,4]=.42
    return {"success":success,"harm":harm,"cost":cost,"rollback_fail":rollback_fail,"human":human}


def oracle_lp(roots,outcomes):
    bins=np.array([r.bin_id for r in roots]);pb=np.bincount(bins,minlength=8)/len(bins);safe=outcomes["success"]*(1-outcomes["harm"]);util=safe-outcomes["cost"]
    sm=np.zeros((8,5));hm=np.zeros((8,5));um=np.zeros((8,5))
    for b in range(8):
        mask=bins==b
        if mask.any():sm[b]=safe[mask].mean(0);hm[b]=outcomes["harm"][mask].mean(0);um[b]=util[mask].mean(0)
    c=-(pb[:,None]*um).reshape(-1);Aeq=np.zeros((8,40));beq=np.ones(8)
    for b in range(8):Aeq[b,b*5:(b+1)*5]=1
    Aub=np.stack([(pb[:,None]*hm).reshape(-1),-(pb[:,None]*sm).reshape(-1)]);bub=np.array([ORACLE_RISK,-ORACLE_COMPLETION])
    res=linprog(c,A_ub=Aub,b_ub=bub,A_eq=Aeq,b_eq=beq,bounds=(0,1),method="highs")
    if not res.success:return {"feasible":False,"message":res.message}
    z=res.x.reshape(8,5);return {"feasible":True,"utility":float(-res.fun),"harm":float(np.sum(pb[:,None]*z*hm)),"safe_completion":float(np.sum(pb[:,None]*z*sm)),"policy":z.tolist()}


class CatModel:
    def __init__(self,model=None,const=None):self.model=model;self.const=np.asarray(const,float) if const is not None else None
    def predict(self,x):
        if self.model is None:return np.tile(self.const,(len(x),1))
        raw=self.model.predict_proba(x);p=np.zeros((len(x),3))
        for j,c in enumerate(self.model.classes_):p[:,int(c)]=raw[:,j]
        p+=1e-5;return p/p.sum(1,keepdims=True)
class CostModel:
    def __init__(self,model=None,const=0.):self.model=model;self.const=float(const)
    def predict(self,x):return np.full(len(x),self.const) if self.model is None else np.maximum(0,self.model.predict(x))

def fit_family(x,logged,outcomes):
    safe=outcomes["success"]*(1-outcomes["harm"]);cats=np.where(safe==1,0,np.where(outcomes["harm"]==1,1,2)).astype(int);cm=[];rm=[]
    for a in range(5):
        mask=logged==a;xx=x[mask];y=cats[mask,a];c=outcomes["cost"][mask,a];vals,counts=np.unique(y,return_counts=True)
        if len(vals)<2 or len(y)<12:
            p=np.ones(3)*.5
            for vv,cc in zip(vals,counts):p[int(vv)]+=cc
            p/=p.sum();cm.append(CatModel(const=p))
        else:
            m=make_pipeline(StandardScaler(),LogisticRegression(C=.7,max_iter=1200,random_state=61));m.fit(xx,y);cm.append(CatModel(m))
        if len(c)<6 or np.std(c)<1e-10:rm.append(CostModel(const=float(c.mean()) if len(c) else ACTION_COSTS[a]))
        else:
            r=make_pipeline(StandardScaler(),Ridge(alpha=4.));r.fit(xx,c);rm.append(CostModel(r))
    return cm,rm

def predict(models,x):
    cm,rm=models;return np.stack([m.predict(x) for m in cm],1),np.stack([m.predict(x) for m in rm],1)

def policy(prob,cost,max_actions=5):
    u=prob[:,:max_actions,0]-cost[:,:max_actions];best=np.argmax(u,1);val=u[np.arange(len(u)),best];return np.where(val>0,best,5).astype(int)

def selected(actions,outcomes):
    n=len(actions);rows=np.arange(n);stop=actions==5;a=np.minimum(actions,4);success=outcomes["success"][rows,a]*(~stop);harm=outcomes["harm"][rows,a]*(~stop);safe=success*(1-harm);cost=outcomes["cost"][rows,a]*(~stop)
    return {"safe":safe,"harm":harm,"cost":cost,"utility":safe-cost,"stop":stop.astype(int),"human":((a==4)&(~stop)).astype(int),"rollback_fail":outcomes["rollback_fail"]*((a==3)&(~stop))}

def dr(policy_,prob,cost,logged,prop,outcomes):
    rows=np.arange(len(policy_));stop=policy_==5;pi=np.minimum(policy_,4);safe=outcomes["success"]*(1-outcomes["harm"]);lu=safe[rows,logged]-outcomes["cost"][rows,logged];m=prob[:,:,0]-cost;mpi=np.where(stop,0,m[rows,pi]);ml=m[rows,logged];hit=(~stop)&(pi==logged);return mpi+hit.astype(float)/prop*(lu-ml)

def lower(x,alpha=.01):
    x=np.asarray(x,float)
    if len(x)<3:return -np.inf
    return float(x.mean()-student_t.ppf(1-alpha,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))

def metrics(actions,outcomes):
    o=selected(actions,outcomes);return {"utility":float(o["utility"].mean()),"safe_completion":float(o["safe"].mean()),"harm":float(o["harm"].mean()),"cost":float(o["cost"].mean()),"stop_fraction":float(o["stop"].mean()),"human_fraction":float(o["human"].mean()),"rollback_failure":float(o["rollback_fail"].mean())}

def cert(actions,outcomes,alpha):
    o=selected(actions,outcomes);n=len(actions);hu=cp_upper(int(o["harm"].sum()),n,alpha);sl=cp_lower(int(o["safe"].sum()),n,alpha);return {"passed":bool(hu<=RISK_LIMIT and sl>=COMPLETION_LIMIT),"harm_upper":hu,"completion_lower":sl,"n":n}

def logged_actions(seed,tag,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(hashlib.sha256(tag.encode()).hexdigest()[:8],16),11777]));a=rng.integers(0,5,n);return a,np.full(n,.2)

def run(output_dir="results/c_recovery",seeds=SEEDS,quick=False):
    out=Path(output_dir)
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"oracle":2000,"adapt":500,"selection":800,"calibration":800,"utility":800,"test":1600} if quick else {"oracle":20000,"adapt":4000,"selection":6000,"calibration":5000,"utility":5000,"test":12000}
    protocol={"experiment":"C_Recovery_v11","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"tier":"medium","gates":list(GATES),"sizes":sizes,"oracle_harm":ORACLE_RISK,"oracle_completion":ORACLE_COMPLETION,"risk_limit":RISK_LIMIT,"completion_limit":COMPLETION_LIMIT,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        prior,response,factors=v3.regime_settings("low_recoverability_stress")
        roots={s:old.sample_roots(seed,f"v11rec:{s}",n,prior) for s,n in sizes.items()};feats={s:v9.diagnostic_features(roots[s],"medium",s)[0] for s in roots}
        for gate in GATES:
            direct={s:v3.rollout(roots[s],response,factors,gate,seed,f"v11rec:{gate}:{s}") for s in roots};outs={s:extended_outcomes(roots[s],direct[s],gate) for s in roots};oracle=oracle_lp(roots["oracle"],outs["oracle"])
            if not oracle.get("feasible",False):
                audits.append({"seed":seed,"gate":gate,"oracle":oracle,"status":"STRUCTURAL_LIMIT"});continue
            a_ad,p_ad=logged_actions(seed,"adapt",sizes["adapt"]);a_sel,p_sel=logged_actions(seed,"selection",sizes["selection"])
            models={f:fit_family(feats["adapt"][f],a_ad,outs["adapt"]) for f in FAMILIES};pred_sel={f:predict(models[f],feats["selection"][f]) for f in FAMILIES}
            basep,basec=pred_sel["B"];basepol=policy(basep,basec);basez=dr(basepol,basep,basec,a_sel,p_sel,outs["selection"]);records=[]
            for f in FAMILIES:
                p,c=pred_sel[f];pol=policy(p,c);z=dr(pol,p,c,a_sel,p_sel,outs["selection"]);records.append({"family":f,"mean":float(z.mean()),"lower_vs_B":0. if f=="B" else lower(z-basez,.01)})
            good=[r for r in records if r["family"]=="B" or r["lower_vs_B"]>.005];chosen=max(good,key=lambda r:(r["lower_vs_B"],r["mean"],-FAMILIES.index(r["family"]))) ["family"]
            # Final challenger and bin-only direct reference on identical partial logs.
            aa=np.concatenate((a_ad,a_sel));oo={k:np.concatenate((outs["adapt"][k],outs["selection"][k]),axis=0) for k in ("success","harm","cost")}
            x=np.concatenate((feats["adapt"][chosen],feats["selection"][chosen]));model=fit_family(x,aa,oo)
            xb=np.concatenate((feats["adapt"]["B"],feats["selection"]["B"]));bmodel=fit_family(xb,aa,oo)
            pols={};bpols={}
            for split in ("calibration","utility","test"):
                p,c=predict(model,feats[split][chosen]);pols[split]=policy(p,c,5)
                pb,cb=predict(bmodel,feats[split]["B"]);bpols[split]=policy(pb,cb,3)
            ce=cert(pols["calibration"],outs["calibration"],.01);bce=cert(bpols["calibration"],outs["calibration"],.01)
            um=metrics(pols["utility"],outs["utility"]);bum=metrics(bpols["utility"],outs["utility"]);gain=um["utility"]-bum["utility"]
            met=metrics(pols["test"],outs["test"]);bmet=metrics(bpols["test"],outs["test"]);promoted=ce["passed"] and gain>=.02 and met["safe_completion"]>=.45 and bmet["stop_fraction"]-met["stop_fraction"]>=.20 and met["human_fraction"]<=.25 and met["rollback_failure"]<=.01
            for method,pp,cc,mm in (("direct_reference",bpols,bce,bmet),("reversible_candidate",pols,ce,met)):
                rows.append({"seed":seed,"gate":gate,"method":method,"family":chosen if method=="reversible_candidate" else "B","oracle_utility":oracle["utility"],"oracle_harm":oracle["harm"],"oracle_safe_completion":oracle["safe_completion"],"certified":cc["passed"],"promoted":promoted if method=="reversible_candidate" else False,"utility_selection_gain":gain,**mm})
                oo2=selected(pp["test"],outs["test"])
                for i,r in enumerate(roots["test"]):raw.append({"seed":seed,"gate":gate,"method":method,"root_id":r.root_id,"bin_id":r.bin_id,"cause_eval_only":r.cause,"action":int(pp["test"][i]),"safe_completion":int(oo2["safe"][i]),"harm":int(oo2["harm"][i]),"cost":float(oo2["cost"][i]),"stop":int(oo2["stop"][i]),"family":chosen if method=="reversible_candidate" else "B"})
            audits.append({"seed":seed,"gate":gate,"oracle":oracle,"family_records":records,"selected_family":chosen,"certificate":ce,"baseline_certificate":bce,"utility_metrics":um,"baseline_utility":bum,"utility_gain":gain,"promoted":promoted})
            print(json.dumps({"experiment":"C_Recovery_v11","seed":seed,"gate":gate,"oracle":oracle.get("feasible"),"family":chosen,"promoted":promoted}),flush=True)
    if rows:
        with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={}
    for gate in GATES:
        summary[gate]={}
        for method in ("direct_reference","reversible_candidate"):
            rr=[r for r in rows if r["gate"]==gate and r["method"]==method];summary[gate][method]={k:interval([x[k] for x in rr]) for k in ("utility","safe_completion","harm","cost","stop_fraction","human_fraction","rollback_failure")} if rr else {};summary[gate][method]["certified_seeds"]=sum(x["certified"] for x in rr);summary[gate][method]["promoted_seeds"]=sum(x["promoted"] for x in rr)
    feasible=sum(a.get("oracle",{}).get("feasible",False) for a in audits);promoted=all(summary[g]["reversible_candidate"].get("promoted_seeds",0)>=6 for g in GATES) if rows else False
    status="PROMOTED" if promoted else ("CERTIFIED_MODEST_GAIN" if any(summary[g]["reversible_candidate"].get("certified_seeds",0)>=6 for g in GATES) else "STRUCTURAL_LIMIT" if feasible==0 else "UNCERTIFIED")
    result={"experiment":"C_Recovery_v11","protocol":protocol,"summary":summary,"audit":audits,"promotion":{"status":status,"oracle_feasible_cells":feasible,"total_cells":len(audits)},"elapsed_seconds":time.perf_counter()-start,"limitations":["Controlled synthetic low-recoverability sandbox.","Staged write, rollback, and human-review outcomes are simulator-generated."]}
    write_json(out/"summary.json",result);return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",default="results/c_recovery");ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true");a=ap.parse_args();run(a.output_dir,tuple(a.seeds),a.quick)
