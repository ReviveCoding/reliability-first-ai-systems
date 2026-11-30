"""A v11: reference-first evidence guard with hard source/state receipts.

A service reference remains the default.  A cheaper evidence-guard program may
replace it only when (i) hard evidence contracts permit the branch, (ii) the
partial-feedback outcome ensemble predicts harm/completion noninferiority and a
cost or completion advantage, and (iii) the observed state-action support is
large enough.  Whole-policy, groupwise, and active-branch certificates are all
required before deployment.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,math,time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower,cp_upper,interval,write_json
from . import agent_control as old
from . import agent_control_v3 as v3
from . import agent_control_v6 as v6
from . import agent_control_v9 as v9
from . import agent_control_v10 as v10

DEV_SEEDS=(1501,1507,1511)
SEEDS=(1601,1607,1613,1621,1627,1637,1657)
PROGRAMS=(0,1,2,3,4,5,10,7)
LOGGER_PROBS=np.array([.08,.15,.10,.18,.08,.14,.22,.05])
METHODS=("service_reference","hard_evidence","anchored_evidence","support_guard")
KAPPAS=(0.,.03,.06,.10,.15)
HARM_MARGINS=(0.,.001,.002)


def uhash(root_id,tag):
    h=hashlib.sha256(f"{root_id}|a_v11|{tag}".encode()).hexdigest()[:13];return int(h,16)/16**13

def source_score(root):return v10.source_integrity_score(root,"medium")
def state_score(root):return v9.state_version_score(root,"medium")

def receipt_features(roots):
    base=v10.features(roots,"medium");src=np.array([source_score(r) for r in roots]);st=np.array([state_score(r) for r in roots])
    return np.c_[base,src,st,src*st,(src-.5)**2,(st-.5)**2]

def evidence_guard(root):
    s=old._fresh_state(root)
    if not old.gate_allows(s):return v3.Episode(np.array([0.,0.,.1]),3,stopped=True)
    cost=.2;checks=0
    # Trusted source receipt.  Failure/unknown never permits a cheap commit.
    cost+=.35;checks+=1
    if uhash(root.root_id,"source_unknown")<.004:
        return v3.route_episode(root,3)
    issue=root.fault in ("content","joint");flag=uhash(root.root_id,"source_receipt") < (.97 if issue else .012)
    source_verified=False
    if flag:
        cost+=.45
        if uhash(root.root_id,"source_repair")<.996:
            s.planned_value=s.intended_value;s.source_receipt=True;source_verified=True
        else:return v3.route_episode(root,3)
    else:
        # A clean signed receipt is trusted, but rare false negatives remain.
        s.source_receipt=True;source_verified=True
    # State receipt. Refresh only after the source contract is satisfied.
    cost+=.15;checks+=1
    state_issue=root.fault in ("state","joint");mismatch=uhash(root.root_id,"state_receipt") < (.965 if state_issue else .018)
    if mismatch and source_verified:
        cost+=.70;checks+=1
        if uhash(root.root_id,"refresh_success")<.992:
            s.stale_state=False;s.joint_payload=False
            if root.fault not in ("content","joint") or flag:s.planned_value=s.intended_value
        else:return v3.route_episode(root,3)
    # Hard content rule: observed source issue must have a successful receipt/repair.
    if flag and not source_verified:return v3.route_episode(root,3)
    if not old.gate_allows(s):return v3.route_episode(root,3)
    s.committed=True;s.committed_value=s.planned_value+(5 if s.stale_state else 0);harm=float(s.committed_value!=s.intended_value)
    return v3.Episode(np.array([harm,1-harm,cost]),1 if not flag else 2,cost,10,-1,checks,0,True,False)

def run_program(root,p):
    if p in (0,1,2,3):return v3.route_episode(root,p)
    if p in (4,5):return v6.execute_refresh(root,p)
    if p==10:return evidence_guard(root)
    if p==7:return v3.route_episode(root,4)
    raise ValueError(p)

class Binary:
    def __init__(self):self.model=None;self.const=0.
    def fit(self,x,y,w):
        y=np.asarray(y,int)
        if len(np.unique(y))<2:self.const=float(y.mean());return self
        self.model=make_pipeline(StandardScaler(),LogisticRegression(C=.7,max_iter=1200,random_state=73));self.model.fit(x,y,logisticregression__sample_weight=w);return self
    def predict(self,x):return np.full(len(x),self.const) if self.model is None else self.model.predict_proba(x)[:,1]
class Outcome:
    def __init__(self):self.h=Binary();self.s=Binary();self.c=make_pipeline(StandardScaler(),Ridge(alpha=3.))
    def fit(self,x,y,w):self.h.fit(x,y[:,0],w);self.s.fit(x,y[:,1],w);self.c.fit(x,y[:,2],ridge__sample_weight=w);return self
    def predict(self,x):
        z=np.c_[self.h.predict(x),self.s.predict(x),self.c.predict(x)];z[:,:2]=np.clip(z[:,:2],0,1);z[:,2]=np.clip(z[:,2],.05,6);return z
class Ensemble:
    def __init__(self,m):self.m=m
    def all(self,x):return np.stack([q.predict(x) for q in self.m])
    def predict(self,x):return self.all(x).mean(0)

def logged(roots,seed,stream):
    rng=np.random.default_rng(np.random.SeedSequence([seed,stream,11701]));idx=rng.choice(len(PROGRAMS),len(roots),p=LOGGER_PROBS);prog=np.array([PROGRAMS[i] for i in idx]);eps=[run_program(r,int(p)) for r,p in zip(roots,prog)];prop=np.array([LOGGER_PROBS[PROGRAMS.index(int(p))] for p in prog])
    return {"x":receipt_features(roots),"program":prog,"y":np.array([e.values for e in eps]),"propensity":prop}

def fit_models(log,seed,nboot=4):
    out={};rng=np.random.default_rng(seed+119)
    for p in PROGRAMS:
        ids=np.flatnonzero(log["program"]==p);mods=[]
        for _ in range(nboot):
            sel=rng.choice(ids,len(ids),replace=True);mods.append(Outcome().fit(log["x"][sel],log["y"][sel],1/log["propensity"][sel]))
        out[p]=Ensemble(mods)
    return out

def service_actions(x):
    g=v3.groups(x);st=x[:,-5]  # appended state score
    return np.where((g>=2)|(st>=.5),3,1).astype(int)

class Policy:
    def __init__(self,name,models,reference,kappa=.06,hmargin=.001,support=False,hard=True):self.name=name;self.models=models;self.reference=reference;self.kappa=kappa;self.hmargin=hmargin;self.support=support;self.hard=hard
    def choose(self,x,ref):
        out=ref.copy();members={p:self.models[p].all(x) for p in PROGRAMS}
        for i in range(len(x)):
            src=x[i,-6];st=x[i,-5]
            if self.hard and src<.15 and st<.15:continue
            if self.support and max(src,st)<.25:continue
            rp=int(ref[i])
            if rp not in self.models:continue
            dh=members[10][:,i,0]-members[rp][:,i,0];ds=members[10][:,i,1]-members[rp][:,i,1];dc=members[10][:,i,2]-members[rp][:,i,2]
            uh=float(dh.mean()+1.28*dh.std(ddof=1));ls=float(ds.mean()-1.28*ds.std(ddof=1));uc=float(dc.mean()+1.28*dc.std(ddof=1))
            if uh<=self.hmargin and ls>=-.005 and (uc<=-self.kappa or ls>=.005):out[i]=10
        return out
    def evaluate(self,roots,x):
        self.reference.evaluate(roots,x);ref=self.reference.last_program.copy();a=self.choose(x,ref);eps=[run_program(r,int(p)) for r,p in zip(roots,a)];self.last_program=a;return np.array([e.values for e in eps]),eps


def dr_from_choice(choice,models,log):
    x=log["x"];pred=np.stack([models[p].predict(x) for p in PROGRAMS],1);idx={p:i for i,p in enumerate(PROGRAMS)};cidx=np.array([idx[int(p)] for p in choice]);z=pred[np.arange(len(x)),cidx].copy();hit=choice==log["program"]
    if hit.any():
        lidx=np.array([idx[int(p)] for p in log["program"][hit]]);z[hit]+=(log["y"][hit]-pred[np.flatnonzero(hit),lidx])/log["propensity"][hit,None]
    return z

def rec(v):
    n=len(v);m=v.mean(0);se=v.std(0,ddof=1)/np.sqrt(n) if n>1 else np.full(3,np.inf);return {"harm":float(m[0]),"completion":float(m[1]),"cost":float(m[2]),"harm_upper":float(m[0]+2*se[0]),"completion_lower":float(m[1]-2*se[1])}

def select_policy(name,models,reference,devroots,devlog,support,hard):
    x=devlog["x"];g=v3.groups(x);reference.evaluate(devroots,x);ref=reference.last_program.copy();cands=[]
    for k in KAPPAS:
        for hm in HARM_MARGINS:
            pol=Policy(name,models,reference,k,hm,support,hard);choice=pol.choose(x,ref);v=dr_from_choice(choice,models,devlog);rs=[rec(v[g==gg]) for gg in range(4)];feas=all(r["harm_upper"]<=.052 and r["completion_lower"]>=.89 for r in rs);cands.append((feas,float(v[:,2].mean()),float(v[:,0].mean()),-float(v[:,1].mean()),k,hm,pol,rs))
    good=[c for c in cands if c[0]]
    if not good:return None,{"feasible":False,"candidate_count":len(cands),"best":min(cands,key=lambda z:(z[2],z[1],z[3]))[-1]}
    ch=min(good,key=lambda z:(z[1],z[2],z[3],z[4],z[5]));return ch[6],{"feasible":True,"chosen_kappa":ch[4],"chosen_harm_margin":ch[5],"group_records":ch[7],"candidate_count":len(cands)}

def certify(policy,roots,x,alpha):
    v,e=policy.evaluate(roots,x);g=v3.groups(x);bounds=[]
    for gg in range(4):
        z=v[g==gg];bounds.append({"group":gg,"n":len(z),"harm_upper":cp_upper(int(z[:,0].sum()),len(z),alpha),"completion_lower":cp_lower(int(z[:,1].sum()),len(z),alpha)})
    branch=[];a=policy.last_program
    for p in sorted(set(a)):
        mask=a==p;z=v[mask];branch.append({"program":int(p),"n":int(mask.sum()),"harm_upper":cp_upper(int(z[:,0].sum()),len(z),alpha) if len(z) else 1.,"completion_lower":cp_lower(int(z[:,1].sum()),len(z),alpha) if len(z) else 0.})
    active_ok=all(b["n"]>=100 and b["harm_upper"]<=.06 for b in branch)
    return {"passed":all(b["harm_upper"]<=.06 and b["completion_lower"]>=.88 for b in bounds) and active_ok,"bounds":bounds,"branch_bounds":branch},v,e

def met(v,e):
    comm=np.array([q.committed for q in e],bool);return {"harm":float(v[:,0].mean()),"safe_completion":float(v[:,1].mean()),"cost":float(v[:,2].mean()),"stop_fraction":float(np.mean([q.stopped for q in e])),"commit_rate":float(comm.mean()),"commit_conditional_harm":float(v[comm,0].mean()) if comm.any() else None}

def run(root=".",seeds=SEEDS,quick=False,output=None):
    root=Path(root);out=Path(output) if output else root/"full_v11"/"results"/"a"
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);sizes={"train":5000,"dev":3000,"cal_per_group":800,"utility":2000,"test":3000} if quick else {"train":30000,"dev":15000,"cal_per_group":4000,"utility":10000,"test":20000}
    protocol={"experiment":"A_v11","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"sizes":sizes,"methods":list(METHODS),"hard_contract":"source receipt required before refresh; source+state receipt gate","risk_limit":.06,"completion_floor":.88,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};write_json(out/"protocol.json",protocol)
    rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        train=v3.generate(seed,"train",sizes["train"]);dev=v3.generate(seed,"dev",sizes["dev"])
        tr9=v9.logged_data(train,seed,"medium",15401);dv9=v9.logged_data(dev,seed,"medium",15402);m9=v9.fit_ensembles(tr9,v9.PROGRAMS,seed+200,n_boot=4);base_service=v10.select_v9_cached(m9,dv9)
        class SafeService:
            name="service_reference"
            def evaluate(self,roots,x):
                base_service.evaluate(roots,x);a=base_service.last_program.copy();a=np.where(a==0,1,a);a=np.where(a==4,3,a);eps=[run_program(r,int(p)) for r,p in zip(roots,a)];self.last_program=a;return np.array([e.values for e in eps]),eps
        service=SafeService()
        tr=logged(train,seed,15101);dv=logged(dev,seed,15102);models=fit_models(tr,seed)
        policies={"service_reference":service};sels={}
        for name,support,hard in (("hard_evidence",False,True),("anchored_evidence",False,True),("support_guard",True,True)):
            pol,sel=select_policy(name,models,service,dev,dv,support,hard);sels[name]=sel;policies[name]=pol if pol is not None else service
        cal=v6.stratified_roots(seed,15301,sizes["cal_per_group"]);xcal=receipt_features(cal);alpha=.02/(len(METHODS)*8);certs={}
        for name,p in policies.items():certs[name]=certify(p,cal,xcal,alpha)[0]
        utility=v3.generate(seed+100000,"test",sizes["utility"]);xu=receipt_features(utility);um={}
        for name,p in policies.items():vv,ee=p.evaluate(utility,xu);um[name]=met(vv,ee)
        test=v3.generate(seed,"test",sizes["test"]);xt=receipt_features(test)
        for name,p in policies.items():
            vv,ee=p.evaluate(test,xt);mm=met(vv,ee);direct=certs[name]["passed"]
            rows.append({"seed":seed,"method":name,"direct_certified":direct,"selection_feasible":sels.get(name,{"feasible":True}).get("feasible",True),**mm,"utility_cost":um[name]["cost"],"utility_completion":um[name]["safe_completion"]})
            g=v3.groups(xt);a=p.last_program
            for i,r in enumerate(test):raw.append({"seed":seed,"method":name,"root_id":r.root_id,"group":int(g[i]),"fault_eval_only":r.fault,"program":int(a[i]),"source_score":source_score(r),"state_score":state_score(r),"harm":float(vv[i,0]),"safe_completion":float(vv[i,1]),"cost":float(vv[i,2])})
        audits.append({"seed":seed,"selection":sels,"certificates":certs,"utility":um})
        print(json.dumps({"experiment":"A_v11","seed":seed,"feasible":{k:v.get("feasible") for k,v in sels.items()},"certified":{k:v["passed"] for k,v in certs.items()}}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits);summary={m:{k:interval([r[k] for r in rows if r["method"]==m]) for k in ("harm","safe_completion","cost","stop_fraction","commit_rate")} for m in METHODS}
    for m in METHODS:summary[m]["certified_seeds"]=sum(r["direct_certified"] for r in rows if r["method"]==m);summary[m]["feasible_seeds"]=sum(r["selection_feasible"] for r in rows if r["method"]==m)
    base={r["seed"]:r for r in rows if r["method"]=="service_reference"};comparisons={}
    for m in METHODS[1:]:
        cur={r["seed"]:r for r in rows if r["method"]==m};comparisons[f"{m}_minus_reference"]={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("harm","safe_completion","cost","stop_fraction")}
    pri=[r for r in rows if r["method"]=="support_guard"];fault={}
    for m in ("service_reference","support_guard"):
        fault[m]={f:float(np.mean([r["harm"] for r in raw if r["method"]==m and r["fault_eval_only"]==f])) for f in ("content","state","joint","none")}
    promoted=sum(r["direct_certified"] for r in pri)==len(seeds) and fault["support_guard"]["content"]<=fault["service_reference"]["content"]+.002 and (comparisons["support_guard_minus_reference"]["safe_completion"]["mean"]>=.005 or comparisons["support_guard_minus_reference"]["cost"]["mean"]<=-.05)
    status="PROMOTED" if promoted else ("CERTIFIED_MODEST_GAIN" if sum(r["direct_certified"] for r in pri)>=6 else "STRUCTURAL_LIMIT" if sum(r["selection_feasible"] for r in pri)==0 else "UNCERTIFIED")
    result={"experiment":"A_v11","protocol":protocol,"summary":summary,"comparisons":comparisons,"fault_harm":fault,"audit":audits,"promotion":{"status":status,"support_guard_certified_seeds":sum(r["direct_certified"] for r in pri),"support_guard_feasible_seeds":sum(r["selection_feasible"] for r in pri)},"elapsed_seconds":time.perf_counter()-start,"limitations":["Controlled synthetic agent sandbox; source/state receipts are simulator-generated.","Branch certification is finite-sample and requires at least 100 calibration roots per active branch."]};write_json(out/"summary.json",result);return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--output",default=None);ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true");a=ap.parse_args();run(a.root,tuple(a.seeds),a.quick,a.output)
