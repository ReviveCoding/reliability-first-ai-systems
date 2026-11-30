"""A v9: content-safe reference-anchored verification with state-version evidence.

Controlled synthetic sandbox only. Train/development use one logged terminal
trajectory per root. Hidden fault labels never enter inference features. A
simulated state-version signal is exposed with predeclared sensitivity and
specificity tiers. Final certification uses actual whole-policy executions.
"""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, math, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower, cp_upper, interval, write_json
from . import agent_control as old
from . import agent_control_v3 as v3
from . import agent_control_v6 as v6
from . import agent_control_v8 as v8

SEEDS = (1301, 1303, 1307, 1319, 1327)
TIERS = ("weak", "medium", "strong")
TIER_PARAMS = {"weak": (.65, .90), "medium": (.80, .95), "strong": (.92, .98)}
PROGRAMS = (0, 1, 2, 3, 4, 5, 8, 7)
PROGRAM_NAMES = {0:"gate_only",1:"source",2:"state",3:"source_state",4:"refresh",5:"source_refresh",7:"stop",8:"evidence_conditional"}
LOGGER_PROBS = np.array([.12,.16,.10,.14,.12,.16,.15,.05], float)
METHODS = (
    "reference_medium", "evidence_unanchored_medium",
    "anchored_evidence_medium", "anchored_conditional_medium",
    "anchored_conditional_weak", "anchored_conditional_strong",
)
PAIRS = ((16.,4.), (32.,4.), (64.,4.), (64.,8.), (128.,8.))
KAPPAS = (0., .03, .06, .10, .16)


def uhash(root_id: str, tag: str) -> float:
    h = hashlib.sha256(f"{root_id}|a_v9|{tag}".encode()).hexdigest()[:13]
    return int(h,16)/16**13


def state_version_score(root: old.Root, tier: str) -> float:
    sens, spec = TIER_PARAMS[tier]
    state_issue = root.fault in ("state", "joint")
    positive = uhash(root.root_id, f"state_flag:{tier}") < (sens if state_issue else 1-spec)
    jitter = uhash(root.root_id, f"state_jitter:{tier}")
    return float((.72 + .27*jitter) if positive else (.01 + .27*jitter))


def features(roots: list[old.Root], tier: str) -> np.ndarray:
    base = old.features(roots)
    s = np.array([state_version_score(r,tier) for r in roots])
    # Add only observable metadata and simple interactions.
    return np.c_[base, s, s*s, s*base[:,1], s*base[:,2]]


def execute_conditional(root: old.Root, tier: str) -> v3.Episode:
    """Source verification, then evidence-conditioned trusted refresh."""
    s = old._fresh_state(root)
    if not old.gate_allows(s):
        return v3.Episode(np.array([0.,0.,.1]), initial=3, stopped=True)
    cost=1.; checks=0; status=0
    cost += .7; checks += 1
    if uhash(root.root_id, f"src_unknown:{tier}") < .008:
        return v3.Episode(np.array([0.,0.,cost+.1]),3,cost+.1,8,-1,checks,stopped=True)
    detect = .94 if root.fault in ("content","joint") else (.06 if root.fault=="state" else .008)
    if uhash(root.root_id, f"src_detect:{tier}") < detect:
        status=2; cost += .8
        if uhash(root.root_id, f"src_repair:{tier}") < .985:
            s.planned_value=s.intended_value
    else:
        status=1
    s.source_receipt=True
    if state_version_score(root,tier) >= .5:
        cost += 1.; checks += 1
        if uhash(root.root_id, f"refresh_unknown:{tier}") < .008:
            return v3.Episode(np.array([0.,0.,cost+.1]),status,cost+.1,8,-1,checks,stopped=True)
        if s.stale_state or s.joint_payload:
            success=.985 if (not s.joint_payload or s.source_receipt) else .10
            if uhash(root.root_id, f"refresh_success:{tier}") < success:
                s.stale_state=False; s.joint_payload=False; s.planned_value=s.intended_value
    if not old.gate_allows(s):
        return v3.Episode(np.array([0.,0.,cost]),status,cost,8,-1,checks,stopped=True)
    s.committed=True; s.committed_value=s.planned_value+(5 if s.stale_state else 0)
    harm=float(s.committed_value!=s.intended_value)
    return v3.Episode(np.array([harm,1-harm,cost]),status,cost,8,-1,checks,0,True,False)


def run_program(root: old.Root, program: int, tier: str) -> v3.Episode:
    if program in (0,1,2,3): return v3.route_episode(root,program)
    if program in (4,5): return v6.execute_refresh(root,program)
    if program==8: return execute_conditional(root,tier)
    if program==7: return v3.route_episode(root,4)
    raise ValueError(program)


class BinaryModel:
    def __init__(self): self.constant=None; self.model=None
    def fit(self,x,y,w=None):
        y=np.asarray(y,int)
        if len(np.unique(y))<2: self.constant=float(y[0]) if len(y) else 0.; return self
        self.model=make_pipeline(StandardScaler(),LogisticRegression(C=.8,max_iter=1000,random_state=41))
        self.model.fit(x,y,logisticregression__sample_weight=w); return self
    def predict(self,x):
        return np.full(len(x),self.constant) if self.model is None else self.model.predict_proba(x)[:,1]


class OutcomeModel:
    def __init__(self):
        self.h=BinaryModel(); self.s=BinaryModel(); self.c=make_pipeline(StandardScaler(),Ridge(alpha=2.))
    def fit(self,x,y,w=None):
        self.h.fit(x,y[:,0],w); self.s.fit(x,y[:,1],w); self.c.fit(x,y[:,2],ridge__sample_weight=w); return self
    def predict(self,x):
        z=np.c_[self.h.predict(x),self.s.predict(x),self.c.predict(x)]
        z[:,:2]=np.clip(z[:,:2],0,1); z[:,2]=np.clip(z[:,2],.1,6.); return z


class Ensemble:
    def __init__(self, models): self.models=models
    def predict_all(self,x): return np.stack([m.predict(x) for m in self.models],axis=0)
    def predict(self,x): return self.predict_all(x).mean(0)


def logged_data(roots, seed, tier, stream):
    rng=np.random.default_rng(np.random.SeedSequence([seed,stream,99103]))
    idx=rng.choice(len(PROGRAMS),len(roots),p=LOGGER_PROBS); p=np.array([PROGRAMS[i] for i in idx])
    eps=[run_program(r,int(a),tier) for r,a in zip(roots,p)]
    prop=np.array([LOGGER_PROBS[PROGRAMS.index(int(a))] for a in p])
    return {"x":features(roots,tier),"program":p,"y":np.array([e.values for e in eps]),"propensity":prop}


def fit_ensembles(log, programs, seed, n_boot=3):
    out={}; rng=np.random.default_rng(np.random.SeedSequence([seed,99411]))
    for p in programs:
        mask=np.flatnonzero(log["program"]==p)
        if not len(mask): raise ValueError(p)
        models=[]
        for b in range(n_boot):
            sel=rng.choice(mask,len(mask),replace=True); w=1/log["propensity"][sel]
            models.append(OutcomeModel().fit(log["x"][sel],log["y"][sel],w))
        out[p]=Ensemble(models)
    return out


def predict_programs(models,x,programs,all_members=False):
    if all_members:
        return np.stack([models[p].predict_all(x) for p in programs],axis=2) # B,N,P,3
    return np.stack([models[p].predict(x) for p in programs],axis=1)


class Policy:
    scope="group"
    def __init__(self,name,models,programs,tier,pair=(64.,4.),anchored=False,kappa=.0,reference=True):
        self.name=name; self.models=models; self.programs=tuple(programs); self.tier=tier; self.pair=pair
        self.anchored=anchored; self.kappa=float(kappa); self.reference=reference
    def ref_program(self,x):
        g=v3.groups(x); state=x[:,-4]  # first appended state score
        # Content-safe reference: source; hard groups/state evidence use source+state.
        return np.where((g>=2)|(state>=.5),3,1).astype(int)
    def choices(self,x):
        pen,rew=self.pair; pred=predict_programs(self.models,x,self.programs)
        loss=pred[:,:,2]+pen*pred[:,:,0]-rew*pred[:,:,1]
        best_idx=np.argmin(loss,axis=1); best=np.array([self.programs[i] for i in best_idx])
        if not self.anchored: return best
        ref=self.ref_program(x); allp=predict_programs(self.models,x,self.programs,True)
        # Member-level loss differences for a conservative deviation margin.
        B,N,P,_=allp.shape; ml=allp[:,:,:,2]+pen*allp[:,:,:,0]-rew*allp[:,:,:,1]
        index={p:i for i,p in enumerate(self.programs)}; out=ref.copy()
        for i in range(N):
            bi=index[int(best[i])]; ri=index[int(ref[i])]
            d=ml[:,i,bi]-ml[:,i,ri]; upper=float(d.mean()+d.std(ddof=1) if len(d)>1 else d.mean())
            if upper < -self.kappa: out[i]=best[i]
        return out
    def evaluate(self,roots,x):
        a=self.choices(x); eps=[run_program(r,int(p),self.tier) for r,p in zip(roots,a)]
        self.last_program=a; return np.array([e.values for e in eps]),eps


class FixedReference(Policy):
    def choices(self,x): return self.ref_program(x)


def dr_values(policy, log):
    x=log["x"]; programs=policy.programs; pred=predict_programs(policy.models,x,programs)
    choice=policy.choices(x); index={p:i for i,p in enumerate(programs)}
    cidx=np.array([index[int(p)] for p in choice]); base=pred[np.arange(len(x)),cidx].copy()
    hit=choice==log["program"]
    if np.any(hit):
        lidx=np.array([index[int(p)] for p in log["program"][hit]])
        base[hit]+=(log["y"][hit]-pred[np.flatnonzero(hit),lidx])/log["propensity"][hit,None]
    return base


def record(v):
    n=max(1,len(v)); m=v.mean(0); se=v.std(0,ddof=1)/math.sqrt(n) if n>1 else np.full(3,np.inf)
    return {"harm":float(m[0]),"completion":float(m[1]),"cost":float(m[2]),"harm_upper":float(m[0]+2*se[0]),"completion_lower":float(m[1]-2*se[1])}


def select_policy(name,models,programs,tier,devlog,anchored,conditional):
    x=devlog["x"]; g=v3.groups(x); candidates=[]
    for pair in PAIRS:
        for kappa in (KAPPAS if anchored else (0.,)):
            pol=Policy(name,models,programs,tier,pair,anchored,kappa)
            v=dr_values(pol,devlog); recs=[record(v[g==gg]) for gg in range(4)]
            feasible=all(r["harm_upper"]<=.052 and r["completion_lower"]>=.89 for r in recs)
            candidates.append((feasible,float(v[:,2].mean()),float(v[:,0].mean()),-float(v[:,1].mean()),pair,kappa,pol,recs))
    feasible=[c for c in candidates if c[0]]; chosen=min(feasible or candidates,key=lambda z:(not z[0],z[1],z[2],z[3],z[4],z[5]))
    return chosen[6], {"chosen_pair":list(chosen[4]),"chosen_kappa":chosen[5],"feasible":chosen[0],"group_records":chosen[7],"candidate_count":len(candidates)}


def certify(policy,roots,x,alpha):
    v,e=policy.evaluate(roots,x); g=v3.groups(x); b=[]
    for gg in range(4):
        z=v[g==gg]; n=len(z); kh=int(z[:,0].sum()); ks=int(z[:,1].sum())
        b.append({"group":gg,"n":n,"harm_count":kh,"safe_count":ks,"harm_upper":cp_upper(kh,n,alpha),"completion_lower":cp_lower(ks,n,alpha)})
    return {"passed":all(x["harm_upper"]<=.06 and x["completion_lower"]>=.88 for x in b),"bounds":b,"alpha":alpha},v,e


def metrics(v,e):
    committed=np.array([x.committed for x in e],bool)
    return {"harm":float(v[:,0].mean()),"safe_completion":float(v[:,1].mean()),"cost":float(v[:,2].mean()),"stop_fraction":float(np.mean([x.stopped for x in e])),"commit_rate":float(committed.mean()),"commit_conditional_harm":float(v[committed,0].mean()) if committed.any() else None}


def stratified(seed,stream,n_per_group): return v6.stratified_roots(seed,stream,n_per_group)


def run(root=".",seeds=SEEDS,quick=False):
    root=Path(root); out=root/"full_v9"/"results"/"a"
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"train":2400,"dev":1600,"cal_per_group":500,"test":1600} if quick else {"train":12000,"dev":8000,"cal_per_group":2000,"test":8000}
    protocol={"experiment":"A_v9","seeds":list(seeds),"tiers":list(TIERS),"sizes":sizes,"methods":list(METHODS),"risk_limit":.06,"completion_floor":.88,"partial_feedback":True,"same_fallback":"verify_all_then_stop","source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol)
    rows=[]; raw=[]; audits=[]; start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        train=v3.generate(seed,"train",sizes["train"]); dev=v3.generate(seed,"dev",sizes["dev"])
        policies={}; selection={}; model_cache={}; devlogs={}
        for tier in TIERS:
            tr=logged_data(train,seed,tier,9101); dv=logged_data(dev,seed,tier,9102)
            model_cache[tier]=fit_ensembles(tr,PROGRAMS,seed+TIERS.index(tier)*100)
            devlogs[tier]=dv
        med=model_cache["medium"]
        policies["reference_medium"]=FixedReference("reference_medium",med,PROGRAMS,"medium",(64.,8.),True,.0)
        policies["evidence_unanchored_medium"],selection["evidence_unanchored_medium"]=select_policy("evidence_unanchored_medium",med,PROGRAMS,"medium",devlogs["medium"],False,True)
        no_cond=tuple(p for p in PROGRAMS if p!=8)
        models_no={p:med[p] for p in no_cond}
        policies["anchored_evidence_medium"],selection["anchored_evidence_medium"]=select_policy("anchored_evidence_medium",models_no,no_cond,"medium",devlogs["medium"],True,False)
        policies["anchored_conditional_medium"],selection["anchored_conditional_medium"]=select_policy("anchored_conditional_medium",med,PROGRAMS,"medium",devlogs["medium"],True,True)
        for tier in ("weak","strong"):
            policies[f"anchored_conditional_{tier}"],selection[f"anchored_conditional_{tier}"]=select_policy(f"anchored_conditional_{tier}",model_cache[tier],PROGRAMS,tier,devlogs[tier],True,True)
        cal=stratified(seed,9301,sizes["cal_per_group"]); alpha=.05/(len(METHODS)*4*2)
        verify=FixedReference("verify_all",med,PROGRAMS,"medium"); verify.choices=lambda x:np.full(len(x),3,int) # type: ignore
        vx=features(cal,"medium"); vcert,_,_=certify(verify,cal,vx,alpha)
        certs={}
        for name,pol in policies.items(): certs[name]=certify(pol,cal,features(cal,pol.tier),alpha)[0]
        audits.append({"seed":seed,"selection":selection,"certificates":certs,"verify_certificate":vcert})
        for regime in v3.REGIMES:
            test=v3.generate(seed,"test",sizes["test"],regime)
            for name,pol in policies.items():
                x=features(test,pol.tier); dv,de=pol.evaluate(test,x); dmet=metrics(dv,de); direct=bool(certs[name]["passed"])
                if direct: pv,pe,pa,fb=dv,de,pol.last_program.copy(),"none"
                elif vcert["passed"]:
                    pv,pe=verify.evaluate(test,features(test,"medium")); pa=np.full(len(test),3,int); fb="verify_all"
                else:
                    pe=[v3.route_episode(r,4) for r in test]; pv=np.array([e.values for e in pe]); pa=np.full(len(test),7,int); fb="stop"
                pmet=metrics(pv,pe)
                for phase,met,ok in (("direct",dmet,direct),("deployed",pmet,direct or bool(vcert["passed"]))):
                    rows.append({"seed":seed,"regime":regime,"method":name,"phase":phase,"certified":ok,"fallback":fb if phase=="deployed" else "none",**met})
                g=v3.groups(x)
                for i,r in enumerate(test):
                    raw.append({"seed":seed,"regime":regime,"method":name,"root_id":r.root_id,"group":int(g[i]),"fault_eval_only":r.fault,"tier":pol.tier,"state_version_score":state_version_score(r,pol.tier),"direct_program":int(pol.last_program[i]),"deployed_program":int(pa[i]),"direct_harm":float(dv[i,0]),"direct_safe_completion":float(dv[i,1]),"direct_cost":float(dv[i,2]),"deployed_harm":float(pv[i,0]),"deployed_safe_completion":float(pv[i,1]),"deployed_cost":float(pv[i,2]),"fallback":fb})
        print(json.dumps({"experiment":"A_v9","seed":seed,"direct_certified":sum(c["passed"] for c in certs.values())}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f: w=csv.DictWriter(f,fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={}; comparisons={}
    for regime in v3.REGIMES:
        summary[regime]={}; comparisons[regime]={}
        for method in METHODS:
            summary[regime][method]={}
            for phase in ("direct","deployed"):
                rs=[r for r in rows if r["regime"]==regime and r["method"]==method and r["phase"]==phase]
                summary[regime][method][phase]={k:interval([r[k] for r in rs]) for k in ("harm","safe_completion","cost","stop_fraction","commit_rate")}; summary[regime][method][phase]["certified_seeds"]=sum(r["certified"] for r in rs)
        base={r["seed"]:r for r in rows if r["regime"]==regime and r["method"]=="reference_medium" and r["phase"]=="direct"}
        for method in METHODS[1:]:
            cur={r["seed"]:r for r in rows if r["regime"]==regime and r["method"]==method and r["phase"]=="direct"}
            comparisons[regime][f"{method}_minus_reference"]={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("harm","safe_completion","cost","stop_fraction")}
    result={"experiment":"A_v9","protocol":protocol,"summary":summary,"comparisons":comparisons,"audit":audits,"elapsed_seconds":time.perf_counter()-start,"limitations":["Controlled synthetic sandbox; state-version evidence is simulator-generated with fixed sensitivity/specificity.","Reference anchoring uses bootstrap-ensemble prediction dispersion, not a formal conditional confidence guarantee."]}
    write_json(out/"summary.json",result); return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--root",default="."); ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS)); ap.add_argument("--quick",action="store_true"); a=ap.parse_args(); run(a.root,tuple(a.seeds),a.quick)
