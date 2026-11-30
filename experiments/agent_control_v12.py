"""A v12: branch-admissible evidence guard compiler.

The v11 evidence guard is retained as the candidate policy.  v12 separates
structural stop branches from statistical execution branches, qualifies each
statistical branch on independent targeted partial-feedback logs, computes
propensity-based effective support, and compiles unsafe/unsupported branches
back to a parent reference branch before natural-policy calibration.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower,cp_upper,interval,write_json
from . import agent_control_v3 as v3
from . import agent_control_v6 as v6
from . import agent_control_v9 as v9
from . import agent_control_v10 as v10
from . import agent_control_v11 as v11

DEV_SEEDS=(1501,1507,1511)
SEEDS=(1709,1721,1733,1741,1753,1777,1789)
METHODS=("service_reference","evidence_guard","stop_separated","branch_admission","ess_guard","compiled_guard","deployed")
STATISTICAL=(1,2,3,5,10)
STRUCTURAL=(7,)
FALLBACK={0:1,1:3,2:3,3:5,4:5,10:5,5:7,7:7}
RISK_LIMIT=.06
COMPLETION_FLOOR=.88

class SafeService:
    name="service_reference"
    def __init__(self,base):self.base=base
    def evaluate(self,roots,x):
        self.base.evaluate(roots,x);a=self.base.last_program.copy();a=np.where(a==0,1,a);a=np.where(a==4,3,a)
        eps=[v11.run_program(r,int(p)) for r,p in zip(roots,a)];self.last_program=a;self.last_fallback=np.zeros(len(a),bool)
        return np.array([e.values for e in eps]),eps

def ess_support(log):
    g=v3.groups(log["x"]);out={}
    for p in v11.PROGRAMS:
        out[p]={}
        for gg in range(4):
            mask=(log["program"]==p)&(g==gg)
            if not mask.any():ess=0.;mx=np.inf;n=0
            else:
                w=1/log["propensity"][mask];ess=float(w.sum()**2/np.sum(w*w));mx=float(w.max());n=int(mask.sum())
            out[p][gg]={"n":n,"ess":ess,"max_weight":mx,"passed":bool(ess>=200 and mx<=20.000001)}
    return out

def qualification_from_log(log,alpha,min_n=800):
    out={}
    for p in STATISTICAL:
        mask=log["program"]==p;z=log["y"][mask];n=len(z);hu=cp_upper(int(z[:,0].sum()),n,alpha) if n else 1.;cl=cp_lower(int(z[:,1].sum()),n,alpha) if n else 0.
        out[p]={"program":p,"n":n,"harm_upper":hu,"completion_lower":cl,"passed":bool(n>=min_n and hu<=RISK_LIMIT and cl>=COMPLETION_FLOOR),"source":"training_log"}
    out[7]={"program":7,"type":"structural_stop","passed":True}
    return out

def targeted_qualification(seed,n_per_branch,alpha,candidate,service):
    """Qualify branches on independently generated contexts where they are eligible.

    Each root still executes exactly one branch.  The frozen candidate and hard
    receipt scores define the qualification population before outcomes are read.
    """
    pool_n=max(5000,n_per_branch*12);pool=v6.stratified_roots(seed,18101,max(1,pool_n//4));pool=pool[:pool_n]
    x=v11.receipt_features(pool);service.evaluate(pool,x);ref=service.last_program.copy()
    choice=candidate.choose(x,ref) if hasattr(candidate,"choose") else ref
    src=x[:,-6];st=x[:,-5];rng=np.random.default_rng(seed+18177)
    out={}
    for p in STATISTICAL:
        if p==1:
            eligible=(choice==1);rank=src-st
        elif p==2:
            eligible=(choice==2);rank=st-src
        elif p==3:
            eligible=np.isin(choice,[2,3]);rank=np.minimum(src,st)
        elif p==5:
            eligible=np.isin(choice,[5,10]);rank=src+st
        else:
            eligible=(choice==10);rank=np.maximum(src,st)
        ids=np.flatnonzero(eligible)
        if len(ids)<n_per_branch:
            ids=np.argsort(rank)[::-1][:n_per_branch]
        else:
            ids=rng.choice(ids,n_per_branch,replace=False)
        roots=[pool[i] for i in ids];eps=[v11.run_program(r,p) for r in roots];z=np.array([e.values for e in eps]);n=len(z)
        hu=cp_upper(int(z[:,0].sum()),n,alpha);cl=cp_lower(int(z[:,1].sum()),n,alpha)
        out[p]={"program":p,"n":n,"eligible_pool":int(eligible.sum()),"harm_upper":hu,"completion_lower":cl,"passed":bool(n>=n_per_branch and hu<=RISK_LIMIT and cl>=COMPLETION_FLOOR),"source":"targeted_independent_eligible"}
    roots=v6.stratified_roots(seed,18991,max(25,n_per_branch//16));eps=[v11.run_program(r,7) for r in roots]
    invariant=all(e.stopped and not e.committed and e.values[0]==0 for e in eps)
    out[7]={"program":7,"n":len(eps),"type":"structural_stop","invariant":bool(invariant),"passed":bool(invariant)}
    return out

def compile_mapping(qualification):
    admitted={p:bool(qualification.get(p,{}).get("passed",False)) for p in STATISTICAL};admitted[7]=bool(qualification[7]["passed"])
    mapping={}
    for p in v11.PROGRAMS:
        q=p;seen=set()
        while q not in STRUCTURAL and not admitted.get(q,False):
            if q in seen:q=7;break
            seen.add(q);q=FALLBACK.get(q,7)
        mapping[p]=q
    return admitted,mapping

class CompiledPolicy:
    def __init__(self,name,candidate,reference,qualification,support=None):
        self.name=name;self.candidate=candidate;self.reference=reference;self.qualification=qualification;self.admitted,self.mapping=compile_mapping(qualification);self.support=support
    def choose(self,x):
        self.reference.evaluate([],np.empty((0,x.shape[1]))) if False else None
        # The reference action is evaluated by the caller to preserve its frozen internal policy.
        ref=self.reference.last_program.copy();a=self.candidate.choose(x,ref) if hasattr(self.candidate,"choose") else ref.copy();g=v3.groups(x);fb=np.zeros(len(a),bool)
        for i,p in enumerate(a):
            q=int(self.mapping.get(int(p),7))
            if self.support is not None and q not in STRUCTURAL and not self.support.get(q,{}).get(int(g[i]),{}).get("passed",False):
                q=int(self.mapping.get(FALLBACK.get(q,7),7));fb[i]=True
            if q!=p:fb[i]=True
            a[i]=q
        self.last_fallback=fb;return a
    def evaluate(self,roots,x):
        self.reference.evaluate(roots,x);a=self.choose(x);eps=[v11.run_program(r,int(p)) for r,p in zip(roots,a)];self.last_program=a
        return np.array([e.values for e in eps]),eps

def structural_cert(episodes,mask):
    ids=np.flatnonzero(mask);ok=all(episodes[i].stopped and not episodes[i].committed and episodes[i].values[0]==0 for i in ids)
    return {"program":7,"n":int(mask.sum()),"type":"structural_stop","invariant":bool(ok),"passed":bool(ok)}

def certify(policy,roots,x,alpha,qualification=None,structural_stop=False):
    v,e=policy.evaluate(roots,x);g=v3.groups(x);bounds=[]
    for gg in range(4):
        z=v[g==gg];bounds.append({"group":gg,"n":len(z),"harm_upper":cp_upper(int(z[:,0].sum()),len(z),alpha),"completion_lower":cp_lower(int(z[:,1].sum()),len(z),alpha)})
    branch=[];a=policy.last_program;branch_ok=True
    for p in sorted(set(a)):
        mask=a==p;z=v[mask]
        if p==7 and structural_stop:
            b=structural_cert(e,mask)
        else:
            hu=cp_upper(int(z[:,0].sum()),len(z),alpha) if len(z) else 1.;cl=cp_lower(int(z[:,1].sum()),len(z),alpha) if len(z) else 0.
            qpass=True if qualification is None else bool(qualification.get(int(p),{}).get("passed",False))
            # Independent qualification carries the branch sample requirement. Natural use remains a diagnostic.
            b={"program":int(p),"n":int(mask.sum()),"harm_upper":hu,"completion_lower":cl,"qualification_passed":qpass,"passed":bool(qpass and (len(z)<100 or hu<=RISK_LIMIT))}
        branch_ok &= b["passed"];branch.append(b)
    passed=all(b["harm_upper"]<=RISK_LIMIT and b["completion_lower"]>=COMPLETION_FLOOR for b in bounds) and branch_ok
    return {"passed":bool(passed),"bounds":bounds,"branch_bounds":branch},v,e

def met(v,e,policy):
    comm=np.array([q.committed for q in e],bool);fb=getattr(policy,"last_fallback",np.zeros(len(v),bool))
    return {"harm":float(v[:,0].mean()),"safe_completion":float(v[:,1].mean()),"cost":float(v[:,2].mean()),"stop_fraction":float(np.mean([q.stopped for q in e])),"commit_rate":float(comm.mean()),"commit_conditional_harm":float(v[comm,0].mean()) if comm.any() else None,"fallback_fraction":float(np.mean(fb))}

def run(root=".",seeds=SEEDS,quick=False,output=None):
    root=Path(root);out=Path(output) if output else root/"full_v12"/"results"/"a"
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"train":5000,"dev":3000,"qual_per_branch":120,"cal_per_group":800,"utility":2000,"test":3000} if quick else {"train":40000,"dev":20000,"qual_per_branch":800,"cal_per_group":5000,"utility":15000,"test":25000}
    protocol={"experiment":"A_v12","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"sizes":sizes,"methods":list(METHODS),"statistical_branches":list(STATISTICAL),"structural_branches":list(STRUCTURAL),"risk_limit":RISK_LIMIT,"completion_floor":COMPLETION_FLOOR,"ess_min":200,"max_importance_weight":20,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        train=v3.generate(seed,"train",sizes["train"]);dev=v3.generate(seed,"dev",sizes["dev"])
        tr9=v9.logged_data(train,seed,"medium",19401);dv9=v9.logged_data(dev,seed,"medium",19402);m9=v9.fit_ensembles(tr9,v9.PROGRAMS,seed+200,n_boot=4);base_service=v10.select_v9_cached(m9,dv9);service=SafeService(base_service)
        tr=v11.logged(train,seed,19101);dv=v11.logged(dev,seed,19102);models=v11.fit_models(tr,seed)
        candidate,selection=v11.select_policy("evidence_guard",models,service,dev,dv,False,True);candidate=candidate if candidate is not None else service
        support=ess_support(tr);alpha_q=.02/(len(STATISTICAL)*2)
        q_standard=qualification_from_log(tr,alpha_q,min_n=max(80,sizes["qual_per_branch"]))
        q_target=targeted_qualification(seed,sizes["qual_per_branch"],alpha_q,candidate,service)
        p_stop=CompiledPolicy("stop_separated",candidate,service,{p:{"passed":True} for p in (*STATISTICAL,7)},None)
        p_admit=CompiledPolicy("branch_admission",candidate,service,q_standard,None)
        p_ess=CompiledPolicy("ess_guard",candidate,service,q_standard,support)
        p_comp=CompiledPolicy("compiled_guard",candidate,service,q_target,support)
        policies={"service_reference":service,"evidence_guard":candidate,"stop_separated":p_stop,"branch_admission":p_admit,"ess_guard":p_ess,"compiled_guard":p_comp}
        cal=v6.stratified_roots(seed,19301,sizes["cal_per_group"]);xcal=v11.receipt_features(cal);alpha=.02/(len(METHODS)*8);certs={}
        for name,p in policies.items():
            if name=="evidence_guard":certs[name]=certify(p,cal,xcal,alpha,None,False)[0]
            elif name=="service_reference":certs[name]=certify(p,cal,xcal,alpha,None,False)[0]
            elif name=="stop_separated":certs[name]=certify(p,cal,xcal,alpha,{q:{"passed":True} for q in (*STATISTICAL,7)},True)[0]
            elif name in ("branch_admission","ess_guard"):certs[name]=certify(p,cal,xcal,alpha,q_standard,True)[0]
            else:certs[name]=certify(p,cal,xcal,alpha,q_target,True)[0]
        utility=v3.generate(seed+100000,"test",sizes["utility"]);xu=v11.receipt_features(utility);um={}
        for name,p in policies.items():vv,ee=p.evaluate(utility,xu);um[name]=met(vv,ee,p)
        challenger_ok=certs["compiled_guard"]["passed"] and (um["compiled_guard"]["safe_completion"]-um["service_reference"]["safe_completion"]>=.005 or um["compiled_guard"]["cost"]<=.95*um["service_reference"]["cost"])
        policies["deployed"]=p_comp if challenger_ok else service;certs["deployed"]=certs["compiled_guard"] if challenger_ok else certs["service_reference"]
        test=v3.generate(seed,"test",sizes["test"]);xt=v11.receipt_features(test)
        for name,p in policies.items():
            vv,ee=p.evaluate(test,xt);mm=met(vv,ee,p);direct=certs[name]["passed"]
            rows.append({"seed":seed,"method":name,"direct_certified":direct,"selection_feasible":selection.get("feasible",False) if name!="service_reference" else True,**mm,"utility_cost":um.get(name,um["compiled_guard"] if name=="deployed" and challenger_ok else um["service_reference"])["cost"],"utility_completion":um.get(name,um["compiled_guard"] if name=="deployed" and challenger_ok else um["service_reference"])["safe_completion"]})
            g=v3.groups(xt);a=p.last_program
            for i,r in enumerate(test):raw.append({"seed":seed,"method":name,"root_id":r.root_id,"group":int(g[i]),"fault_eval_only":r.fault,"program":int(a[i]),"source_score":v11.source_score(r),"state_score":v11.state_score(r),"harm":float(vv[i,0]),"safe_completion":float(vv[i,1]),"cost":float(vv[i,2]),"fallback":int(getattr(p,"last_fallback",np.zeros(len(vv),bool))[i])})
        audits.append({"seed":seed,"selection":selection,"standard_qualification":q_standard,"targeted_qualification":q_target,"support":support,"certificates":certs,"utility":um,"challenger_deployed":challenger_ok,"compiled_mapping":p_comp.mapping})
        print(json.dumps({"experiment":"A_v12","seed":seed,"compiled_certified":certs["compiled_guard"]["passed"],"deployed":challenger_ok}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={m:{k:interval([r[k] for r in rows if r["method"]==m]) for k in ("harm","safe_completion","cost","stop_fraction","commit_rate","fallback_fraction")} for m in METHODS}
    for m in METHODS:summary[m]["certified_seeds"]=sum(r["direct_certified"] for r in rows if r["method"]==m)
    base={r["seed"]:r for r in rows if r["method"]=="service_reference"};comparisons={}
    for m in METHODS[1:]:
        cur={r["seed"]:r for r in rows if r["method"]==m};comparisons[f"{m}_minus_reference"]={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("harm","safe_completion","cost","stop_fraction","fallback_fraction")}
    fault={}
    for m in ("service_reference","compiled_guard"):
        fault[m]={f:float(np.mean([r["harm"] for r in raw if r["method"]==m and r["fault_eval_only"]==f])) for f in ("content","state","joint","none")}
    pri=[r for r in rows if r["method"]=="compiled_guard"]
    comp=comparisons["compiled_guard_minus_reference"]
    state_gain=fault["service_reference"]["state"]-fault["compiled_guard"]["state"];joint_gain=fault["service_reference"]["joint"]-fault["compiled_guard"]["joint"]
    promoted=sum(r["direct_certified"] for r in pri)==len(seeds) and fault["compiled_guard"]["content"]<=fault["service_reference"]["content"]+.002 and state_gain>=.0058 and joint_gain>=.0205 and (comp["safe_completion"]["mean"]>=.005 or comp["cost"]["mean"]<=-.05) and summary["compiled_guard"]["stop_fraction"]["mean"]<=.05 and summary["compiled_guard"]["fallback_fraction"]["mean"]<=.05
    status="PROMOTED" if promoted else ("CERTIFIED_MODEST_GAIN" if sum(r["direct_certified"] for r in pri)>=6 else "UNCERTIFIED")
    result={"experiment":"A_v12","protocol":protocol,"summary":summary,"comparisons":comparisons,"fault_harm":fault,"audit":audits,"promotion":{"status":status,"compiled_certified_seeds":sum(r["direct_certified"] for r in pri),"state_harm_reduction":state_gain,"joint_harm_reduction":joint_gain},"elapsed_seconds":time.perf_counter()-start,"limitations":["Controlled synthetic agent sandbox; receipts are simulator-generated.","Independent branch qualification is combined with natural-policy group calibration; this is not a production tool-agent certificate."]}
    write_json(out/"summary.json",result);return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--output",default=None);ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true");a=ap.parse_args();run(a.root,tuple(a.seeds),a.quick,a.output)
