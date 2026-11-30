"""A v13: receipt-stratified branch compiler with seed-tail fallback limits."""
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
from . import agent_control_v12 as v12

DEV_SEEDS=(1801,1807,1811)
SEEDS=(1901,1907,1913,1931,1933,1949,1951)
METHODS=("service_reference","v12_compiled","receipt_stratified","deployed")
STATISTICAL=v12.STATISTICAL; STRUCTURAL=v12.STRUCTURAL
RISK_LIMIT=.06; COMPLETION_FLOOR=.88
DIFF_GRID=(.06,.09,.12,.15,.20)
MAX_GRID=(.18,.25,.35,.50,.75)

def program3_strong(x,diff_thr,max_thr):
    src=x[:,-6];st=x[:,-5]
    return (np.abs(src-st)<=diff_thr)&(np.maximum(src,st)<=max_thr)

def develop_p3_rule(quick=False):
    records=[];best=None
    ntrain=5000 if quick else 18000;ndev=3000 if quick else 9000
    for seed in DEV_SEEDS:
        train=v3.generate(seed,"train",ntrain);dev=v3.generate(seed,"dev",ndev)
        tr9=v9.logged_data(train,seed,"medium",21401);dv9=v9.logged_data(dev,seed,"medium",21402)
        m9=v9.fit_ensembles(tr9,v9.PROGRAMS,seed+200,n_boot=4);service=v12.SafeService(v10.select_v9_cached(m9,dv9))
        tr=v11.logged(train,seed,21101);dv=v11.logged(dev,seed,21102);models=v11.fit_models(tr,seed)
        cand,_=v11.select_policy("evidence_guard",models,service,dev,dv,False,True);cand=cand if cand is not None else service
        pool=v6.stratified_roots(seed,21801,max(1,ndev//4))[:ndev];x=v11.receipt_features(pool)
        service.evaluate(pool,x);ref=service.last_program.copy();choice=cand.choose(x,ref) if hasattr(cand,"choose") else ref
        elig=np.isin(choice,[2,3]);eps=[v11.run_program(r,3) for r in pool];y=np.array([e.values for e in eps])
        for d in DIFF_GRID:
            for m in MAX_GRID:
                mask=elig&program3_strong(x,d,m);n=int(mask.sum())
                if n<150:records.append((seed,d,m,n,1.,0.,0.));continue
                h=float(y[mask,0].mean());s=float(y[mask,1].mean());cov=float(mask.sum()/max(elig.sum(),1))
                records.append((seed,d,m,n,h,s,cov))
    for d in DIFF_GRID:
        for m in MAX_GRID:
            rr=[r for r in records if r[1]==d and r[2]==m]
            feasible=all(r[3]>=150 and r[4]<=.04 and r[5]>=.90 for r in rr)
            score=(min(r[6] for r in rr),-max(r[4] for r in rr),min(r[5] for r in rr),d,m)
            if feasible and (best is None or score>best[0]):best=(score,d,m)
    if best is None:return .09,.25,records
    return float(best[1]),float(best[2]),records

def targeted_qualification(seed,n_per_branch,alpha,candidate,service,diff_thr,max_thr):
    pool_n=max(8000,n_per_branch*16);pool=v6.stratified_roots(seed,22101,max(1,pool_n//4))[:pool_n]
    x=v11.receipt_features(pool);service.evaluate(pool,x);ref=service.last_program.copy();choice=candidate.choose(x,ref) if hasattr(candidate,"choose") else ref
    src=x[:,-6];st=x[:,-5];rng=np.random.default_rng(seed+22177);out={};strong=program3_strong(x,diff_thr,max_thr)
    for p in STATISTICAL:
        if p==1:eligible=(choice==1);rank=src-st
        elif p==2:eligible=np.zeros(len(choice),bool);rank=st-src
        elif p==3:eligible=np.isin(choice,[2,3])&strong;rank=-(np.abs(src-st)+.25*np.maximum(src,st))
        elif p==5:eligible=np.isin(choice,[5,10])|((np.isin(choice,[2,3]))&(~strong));rank=src+st
        else:eligible=(choice==10);rank=np.maximum(src,st)
        ids=np.flatnonzero(eligible)
        if len(ids)<n_per_branch:ids=np.argsort(rank)[::-1][:n_per_branch]
        else:ids=rng.choice(ids,n_per_branch,replace=False)
        roots=[pool[i] for i in ids];eps=[v11.run_program(r,p) for r in roots];z=np.array([e.values for e in eps]);n=len(z)
        hu=cp_upper(int(z[:,0].sum()),n,alpha);cl=cp_lower(int(z[:,1].sum()),n,alpha)
        out[p]={"program":p,"n":n,"eligible_pool":int(eligible.sum()),"harm_upper":hu,"completion_lower":cl,"passed":bool(n>=n_per_branch and hu<=RISK_LIMIT and cl>=COMPLETION_FLOOR),"source":"receipt_stratified_targeted"}
    roots=v6.stratified_roots(seed,22991,max(25,n_per_branch//16));eps=[v11.run_program(r,7) for r in roots]
    inv=all(e.stopped and not e.committed and e.values[0]==0 for e in eps)
    out[7]={"program":7,"n":len(eps),"type":"structural_stop","invariant":bool(inv),"passed":bool(inv)}
    return out

class StratifiedPolicy(v12.CompiledPolicy):
    def __init__(self,name,candidate,reference,qualification,support,diff_thr,max_thr):
        super().__init__(name,candidate,reference,qualification,support);self.diff_thr=diff_thr;self.max_thr=max_thr
    def choose(self,x):
        ref=self.reference.last_program.copy();a=self.candidate.choose(x,ref) if hasattr(self.candidate,"choose") else ref.copy();g=v3.groups(x)
        fb=np.zeros(len(a),bool);strong=program3_strong(x,self.diff_thr,self.max_thr)
        for i,p in enumerate(a):
            if int(p) in (2,3) and not strong[i]:q=5
            else:q=int(self.mapping.get(int(p),7))
            if self.support is not None and q not in STRUCTURAL and not self.support.get(q,{}).get(int(g[i]),{}).get("passed",False):
                q=int(self.mapping.get(v12.FALLBACK.get(q,7),7));fb[i]=True
            if q!=p:fb[i]=True
            a[i]=q
        self.last_fallback=fb;return a

def fault_summary(raw,method):
    return {f:float(np.mean([r["harm"] for r in raw if r["method"]==method and r["fault_eval_only"]==f])) for f in ("content","state","joint","none")}

def run(root=".",seeds=SEEDS,quick=False,output=None):
    root=Path(root);out=Path(output) if output else root/"full_v13"/"results"/"a"
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"train":5000,"dev":3000,"qual_per_branch":160,"cal_per_group":1000,"utility":2500,"test":3500} if quick else {"train":40000,"dev":20000,"qual_per_branch":1000,"cal_per_group":6000,"utility":18000,"test":30000}
    dthr,mthr,devrec=develop_p3_rule(quick)
    protocol={"experiment":"A_v13","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"sizes":sizes,"p3_diff_threshold":dthr,"p3_max_threshold":mthr,"mean_fallback_limit":.03,"max_seed_fallback_limit":.05,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        train=v3.generate(seed,"train",sizes["train"]);dev=v3.generate(seed,"dev",sizes["dev"])
        tr9=v9.logged_data(train,seed,"medium",22401);dv9=v9.logged_data(dev,seed,"medium",22402);m9=v9.fit_ensembles(tr9,v9.PROGRAMS,seed+200,n_boot=4);service=v12.SafeService(v10.select_v9_cached(m9,dv9))
        tr=v11.logged(train,seed,22101);dv=v11.logged(dev,seed,22102);models=v11.fit_models(tr,seed);candidate,selection=v11.select_policy("evidence_guard",models,service,dev,dv,False,True);candidate=candidate if candidate is not None else service
        support=v12.ess_support(tr);alpha_q=.02/(len(STATISTICAL)*2);q12=v12.targeted_qualification(seed,sizes["qual_per_branch"],alpha_q,candidate,service);q13=targeted_qualification(seed,sizes["qual_per_branch"],alpha_q,candidate,service,dthr,mthr)
        p12=v12.CompiledPolicy("v12_compiled",candidate,service,q12,support);p13=StratifiedPolicy("receipt_stratified",candidate,service,q13,support,dthr,mthr)
        policies={"service_reference":service,"v12_compiled":p12,"receipt_stratified":p13}
        cal=v6.stratified_roots(seed,22301,sizes["cal_per_group"]);xcal=v11.receipt_features(cal);alpha=.02/(len(METHODS)*8)
        certs={"service_reference":v12.certify(service,cal,xcal,alpha,None,False)[0],"v12_compiled":v12.certify(p12,cal,xcal,alpha,q12,True)[0],"receipt_stratified":v12.certify(p13,cal,xcal,alpha,q13,True)[0]}
        utility=v3.generate(seed+200000,"test",sizes["utility"]);xu=v11.receipt_features(utility);um={}
        for name,p in policies.items():vv,ee=p.evaluate(utility,xu);um[name]=v12.met(vv,ee,p)
        gain_ok=certs["receipt_stratified"]["passed"] and (um["receipt_stratified"]["safe_completion"]-um["service_reference"]["safe_completion"]>=.005 or um["receipt_stratified"]["cost"]<=.95*um["service_reference"]["cost"])
        policies["deployed"]=p13 if gain_ok else service;certs["deployed"]=certs["receipt_stratified"] if gain_ok else certs["service_reference"]
        test=v3.generate(seed,"test",sizes["test"]);xt=v11.receipt_features(test)
        for name,p in policies.items():
            vv,ee=p.evaluate(test,xt);mm=v12.met(vv,ee,p);rows.append({"seed":seed,"method":name,"direct_certified":certs[name]["passed"],**mm})
            g=v3.groups(xt);a=p.last_program
            for i,r in enumerate(test):raw.append({"seed":seed,"method":name,"root_id":r.root_id,"group":int(g[i]),"fault_eval_only":r.fault,"program":int(a[i]),"source_score":v11.source_score(r),"state_score":v11.state_score(r),"harm":float(vv[i,0]),"safe_completion":float(vv[i,1]),"cost":float(vv[i,2]),"fallback":int(getattr(p,"last_fallback",np.zeros(len(vv),bool))[i])})
        audits.append({"seed":seed,"selection":selection,"v12_qualification":q12,"stratified_qualification":q13,"certificates":certs,"utility":um,"deployed":gain_ok,"v12_mapping":p12.mapping,"v13_mapping":p13.mapping})
        print(json.dumps({"experiment":"A_v13","seed":seed,"certified":certs["receipt_stratified"]["passed"],"fallback":rows[-2]["fallback_fraction"],"deployed":gain_ok}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={m:{k:interval([r[k] for r in rows if r["method"]==m]) for k in ("harm","safe_completion","cost","stop_fraction","fallback_fraction")} for m in METHODS}
    for m in METHODS:summary[m]["certified_seeds"]=sum(r["direct_certified"] for r in rows if r["method"]==m)
    base={r["seed"]:r for r in rows if r["method"]=="service_reference"};cur={r["seed"]:r for r in rows if r["method"]=="receipt_stratified"};comp={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("harm","safe_completion","cost","stop_fraction","fallback_fraction")}
    faults={m:fault_summary(raw,m) for m in ("service_reference","receipt_stratified")};fall=[r["fallback_fraction"] for r in rows if r["method"]=="receipt_stratified"]
    promoted=summary["receipt_stratified"]["certified_seeds"]==len(seeds) and np.mean(fall)<=.03 and max(fall)<=.05 and faults["receipt_stratified"]["content"]<=faults["service_reference"]["content"]+.002 and (comp["safe_completion"]["mean"]>=.005 or comp["cost"]["mean"]<=-.05)
    status="PROMOTED" if promoted else ("PROMOTED_WITH_TAIL_CAVEAT" if summary["receipt_stratified"]["certified_seeds"]==len(seeds) and np.mean(fall)<=.03 else "CERTIFIED_MODEST_GAIN" if summary["receipt_stratified"]["certified_seeds"]>=6 else "UNCERTIFIED")
    result={"experiment":"A_v13","protocol":protocol,"development_p3_records":devrec,"summary":summary,"comparison":comp,"fault_harm":faults,"audit":audits,"promotion":{"status":status,"certified_seeds":summary["receipt_stratified"]["certified_seeds"],"mean_fallback":float(np.mean(fall)),"max_seed_fallback":float(max(fall))},"elapsed_seconds":time.perf_counter()-start,"limitations":["Controlled synthetic agent sandbox.","Receipt strata are frozen from development data; external receipt attacks are audited separately."]}
    write_json(out/"summary.json",result);return result
