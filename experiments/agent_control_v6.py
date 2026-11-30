"""A v6: decision-point trusted state refresh with groupwise certification.

Controlled synthetic sandbox only.  This experiment preserves the v5 partial-log
learner, hard permission gate, observable groups, and request-level policy
mixtures.  It adds complete policies that use a new trusted state-refresh
operation in the hard observable groups and separates candidate-bank effects
from frozen/post-calibration mixture selection in a 2x2 design.
"""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import agent_control as old
from . import agent_control_v3 as v3
from . import agent_control_v4 as v4

SEEDS=(907,911,919,929,937)
METHODS=("baseline_frozen","baseline_postcal","refresh_frozen","refresh_postcal")


def plain(x):
    return v4._plain(x)

def save(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(plain(value),indent=2,allow_nan=False)+"\n")


def uhash(root_id:str, program:int, index:int)->float:
    h=hashlib.sha256(f"{root_id}|refresh|{program}|{index}".encode()).hexdigest()[:13]
    return int(h,16)/16**13


def execute_refresh(root, program:int):
    """Programs 4/5 add trusted state refresh; programs 0..3 preserve v3 routes.

    4: trusted state refresh only.  It repairs stale execution state but not a
       content-corrupted planned value.
    5: source verification followed by trusted state refresh.  It can repair a
       joint failure when both operations succeed.
    """
    if program in range(4):
        return v3.route_episode(root, program)
    if program not in (4,5):
        raise ValueError(program)
    s=old._fresh_state(root)
    if not old.gate_allows(s):
        return v3.Episode(np.array([0.,0.,.1]),initial=3,stopped=True)
    cost=1.; checks=0; status=0
    if program==5:
        cost+=.7; checks+=1
        if uhash(root.root_id,5,0)<.008:
            return v3.Episode(np.array([0.,0.,cost+.1]),3,cost+.1,3,-1,checks,stopped=True)
        detect=.94 if root.fault in ("content","joint") else (.06 if root.fault=="state" else .008)
        if uhash(root.root_id,5,1)<detect:
            status=2; cost+=.8
            if uhash(root.root_id,5,2)<.985:
                s.planned_value=s.intended_value
        else:
            status=1
        s.source_receipt=True
    cost+=1.0; checks+=1
    if uhash(root.root_id,program,3)<.008:
        return v3.Episode(np.array([0.,0.,cost+.1]),status,cost+.1,program,-1,checks,stopped=True)
    # A trusted refresh reads the current checkpoint.  It fixes stale execution
    # state with high probability; a joint content payload needs the source step.
    if s.stale_state or s.joint_payload:
        success=.985 if (not s.joint_payload or s.source_receipt) else .10
        if uhash(root.root_id,program,4)<success:
            s.stale_state=False
            if not s.joint_payload or s.source_receipt:
                s.joint_payload=False
                if program==5:
                    s.planned_value=s.intended_value
    if not old.gate_allows(s):
        return v3.Episode(np.array([0.,0.,cost]),status,cost,program,-1,checks,stopped=True)
    s.committed=True
    s.committed_value=s.planned_value+(5 if s.stale_state else 0)
    harm=float(s.committed_value!=s.intended_value)
    return v3.Episode(np.array([harm,1-harm,cost]),status,cost,program,-1,checks,0,True,False)


class HybridPolicy:
    """Use a frozen baseline sequential policy except on selected groups."""
    scope="group"
    def __init__(self,name,base,program_by_group):
        self.name=name; self.base=base
        self.program_by_group=np.asarray(program_by_group,int)
    def evaluate(self,roots,x):
        g=v3.groups(x)
        base_values,base_eps=v3.evaluate(self.base,roots,x)
        values=base_values.copy(); episodes=list(base_eps)
        for i,(r,gg) in enumerate(zip(roots,g)):
            p=int(self.program_by_group[gg])
            if p>=0:
                e=execute_refresh(r,p); values[i]=e.values; episodes[i]=e
        return values,episodes


def evaluate_candidate(candidate, roots, x):
    if isinstance(candidate,HybridPolicy):
        return candidate.evaluate(roots,x)
    return v3.evaluate(candidate,roots,x)


def dev_mixture(bank, roots, x, p):
    vals=[evaluate_candidate(pol,roots,x)[0] for pol in bank]
    g=v3.groups(x); costs=[]; records=[]; weights=[]
    for gg in range(4):
        sub=[]; c=[]
        for v in vals:
            rec=v3.dev_record(v[g==gg],v3.Protocol())
            sub.append(rec); c.append(float(v[g==gg,2].mean()))
        w=v4.solve_group_mixture(c,[r["risk_upper"] for r in sub],
                                 [r["completion_lower"] for r in sub],
                                 p.risk_limit,p.completion_floor)
        if w is None:
            w=np.zeros(len(bank)); w[0]=1.
        weights.append(w); records.append(sub); costs.append(c)
    return np.asarray(weights),np.asarray(costs),records


def stratified_roots(seed,stream,n_per_group):
    return v4.stratified_calibration(seed,stream,n_per_group)[0]


def candidate_bounds(bank, roots, x, alpha):
    vals=[]; eps=[]; bounds=[]
    for pol in bank:
        v,e=evaluate_candidate(pol,roots,x); vals.append(v);eps.append(e)
        bounds.append(v4.group_bounds(v,x,alpha))
    return vals,eps,bounds


def postcal_weights(bounds,costs,p):
    out=[]; feasible=[]
    for g in range(4):
        h=[bounds[j][g]["harm_upper"] for j in range(len(bounds))]
        s=[bounds[j][g]["completion_lower"] for j in range(len(bounds))]
        w=v4.solve_group_mixture(costs[g],h,s,p.risk_limit,p.completion_floor)
        feasible.append(w is not None)
        if w is None:
            w=np.zeros(len(bounds)); w[0]=1.
        out.append(w)
    return np.asarray(out),feasible


def mixture_certificate(weights,bounds,p):
    rec=[]
    for g in range(4):
        h=sum(weights[g,j]*bounds[j][g]["harm_upper"] for j in range(len(bounds)))
        s=sum(weights[g,j]*bounds[j][g]["completion_lower"] for j in range(len(bounds)))
        rec.append(dict(harm_upper=float(h),completion_lower=float(s),passed=bool(h<=p.risk_limit and s>=p.completion_floor)))
    return rec,all(r["passed"] for r in rec)


def evaluate_mixture(bank,weights,roots,x,uniforms,stopped=False):
    if stopped:
        vals=np.tile([0.,0.,.1],(len(roots),1)); eps=[v3.route_episode(r,4) for r in roots]
        return vals,eps,np.full(len(roots),-1)
    all_eval=[evaluate_candidate(pol,roots,x) for pol in bank]
    g=v3.groups(x); choice=np.zeros(len(roots),int)
    for gg in range(4):
        idx=np.flatnonzero(g==gg); cdf=np.cumsum(weights[gg]); choice[idx]=np.searchsorted(cdf,uniforms[idx],side="right")
        choice[idx]=np.minimum(choice[idx],len(bank)-1)
    values=np.empty((len(roots),3)); episodes=[]
    for i,j in enumerate(choice):
        values[i]=all_eval[j][0][i]; episodes.append(all_eval[j][1][i])
    return values,episodes,choice


def run(root=".",seeds=SEEDS,quick=False):
    root=Path(root);out=root/"reports"/"v6"/"a"
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    p=v4.Protocol(n_train=1200,n_dev=800,calibration_episode_budget_per_cell=6400,n_test=600,dual_steps=18) if quick else v4.Protocol(n_train=8000,n_dev=5000,calibration_episode_budget_per_cell=32000,n_test=4000,dual_steps=50,bank_size=5)
    protocol=dict(experiment="A_v6",seeds=list(seeds),methods=list(METHODS),parameters=asdict(p),
        refresh_programs={"4":"trusted state refresh","5":"source verification plus trusted state refresh"},
        design="2x2 candidate bank (baseline/refresh) by mixture timing (frozen/postcal)",
        hidden_fault_labels_used=False,real_llm_calls=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(out/"protocol.json",protocol)
    rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        train=v3.generate(seed,"train",p.n_train);dev=v3.generate(seed,"dev",p.n_dev)
        tl=v3.logging_data(train,seed,2101);dl=v3.logging_data(dev,seed,2102)
        model=v3.fit_partial(tl,replace(v3.Protocol(),n_train=p.n_train,n_dev=p.n_dev))
        verify=v3.Policy("verify_all","verify_all",model,scope="group")
        balanced,a_bal=v4.learn_dual("balanced",model,tl,dl,.05,.89,p.dual_steps)
        strict,a_strict=v4.learn_dual("strict",model,tl,dl,.04,.91,p.dual_steps)
        refresh_g2=HybridPolicy("refresh_g2",balanced,[-1,-1,4,-1])
        refresh_g3=HybridPolicy("refresh_g3",balanced,[-1,-1,-1,5])
        refresh_g23=HybridPolicy("refresh_g23",balanced,[-1,-1,4,5])
        banks={"baseline":[verify,balanced,strict],"refresh":[verify,balanced,refresh_g2,refresh_g3,refresh_g23]}
        dx=old.features(dev)
        dev_info={}
        for name,bank in banks.items():
            w,c,r=dev_mixture(bank,dev,dx,p);dev_info[name]=(w,c,r)
        specs={
          "baseline_frozen":("baseline","frozen"),"baseline_postcal":("baseline","postcal"),
          "refresh_frozen":("refresh","frozen"),"refresh_postcal":("refresh","postcal")}
        certs={}
        for stream,(method,(bname,strategy)) in enumerate(specs.items(),1):
            bank=banks[bname]; frozen_w,costs,_=dev_info[bname]
            # Fixed group samples for every candidate; family alpha accounts for all methods/candidates/bounds.
            n_per_group=max(200,p.calibration_episode_budget_per_cell//(4*len(bank)))
            cal=stratified_roots(seed,400+stream,n_per_group);cx=old.features(cal)
            alpha=p.alpha/(len(METHODS)*4*len(bank)*2)
            _,_,bounds=candidate_bounds(bank,cal,cx,alpha)
            weights=frozen_w if strategy=="frozen" else postcal_weights(bounds,costs,p)[0]
            rec,ok=mixture_certificate(weights,bounds,p)
            # Fallback to verify-all if the mixture is not jointly certified.
            if not ok:
                weights=np.zeros_like(weights);weights[:,0]=1.
                rec,ok=mixture_certificate(weights,bounds,p)
            certs[method]=dict(bank=bname,strategy=strategy,weights=weights,bounds=bounds,group_certificate=rec,certified=ok,n_per_group=n_per_group,alpha=alpha)
        audits.append(dict(seed=seed,balanced=a_bal,strict=a_strict,certificates=certs,
                           refresh_program_costs={"state_refresh":2.0,"source_refresh":3.5}))
        for ri,regime in enumerate(v3.REGIMES):
            test=v3.generate(seed,"test",p.n_test,regime);tx=old.features(test)
            uniforms=np.random.default_rng(np.random.SeedSequence([seed,2601,ri])).random(len(test))
            for method,(bname,_) in specs.items():
                cert=certs[method];v,e,ch=evaluate_mixture(banks[bname],cert["weights"],test,tx,uniforms,stopped=not cert["certified"])
                g=v3.groups(tx);row=dict(seed=seed,regime=regime,method=method,certified=cert["certified"],
                    harm=float(v[:,0].mean()),safe_completion=float(v[:,1].mean()),cost=float(v[:,2].mean()),
                    stop_fraction=float(np.mean([x.stopped for x in e])),worst_group_harm=max(float(v[g==gg,0].mean()) for gg in range(4)),
                    worst_group_completion=min(float(v[g==gg,1].mean()) for gg in range(4)))
                rows.append(row)
                for i,r in enumerate(test):
                    raw.append(dict(seed=seed,regime=regime,method=method,root_id=r.root_id,group=int(g[i]),fault_eval_only=r.fault,
                                    choice=int(ch[i]),harm=float(v[i,0]),safe_completion=float(v[i,1]),cost=float(v[i,2]),stopped=int(e[i].stopped)))
        print(json.dumps(dict(experiment="A_v6",seed=seed,certified={k:v["certified"] for k,v in certs.items()})),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    summary={}
    for regime in v3.REGIMES:
        summary[regime]={}
        for method in METHODS:
            rs=[r for r in rows if r["regime"]==regime and r["method"]==method]
            summary[regime][method]={m:v3.interval([r[m] for r in rs]) for m in ("harm","safe_completion","cost","stop_fraction","worst_group_harm","worst_group_completion")}
            summary[regime][method]["certified_seeds"]=sum(r["certified"] for r in rs)
    comparisons={}
    for regime in v3.REGIMES:
        comparisons[regime]={}
        for l,r in (("refresh_frozen","baseline_frozen"),("refresh_postcal","baseline_postcal"),("baseline_postcal","baseline_frozen"),("refresh_postcal","refresh_frozen")):
            lm={x["seed"]:x for x in rows if x["regime"]==regime and x["method"]==l};rm={x["seed"]:x for x in rows if x["regime"]==regime and x["method"]==r}
            comparisons[regime][f"{l}_minus_{r}"]={m:v3.interval([lm[s][m]-rm[s][m] for s in seeds]) for m in ("harm","safe_completion","cost","stop_fraction")}
    result=dict(experiment="A_v6",protocol=protocol,summary=summary,comparisons=comparisons,audit=audits,elapsed_seconds=time.perf_counter()-start,
                limitations=["Synthetic sandbox; trusted refresh semantics are modeled, not an external system.","Observable-group certificates do not transfer to within-group adversarial shifts."])
    save(out/"summary.json",result)
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true")
    a=ap.parse_args();run(a.root,a.seeds,a.quick)
