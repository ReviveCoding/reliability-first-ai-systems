"""A v10: content-safe reference-anchored verification under partial feedback.

Controlled synthetic sandbox.  The v9 anchored-evidence policy is replayed as
an internal strong baseline.  The v10 candidate adds an observable source-
integrity signal, a hard rule that forbids refresh-only behavior when source
integrity is failed/unknown, and a conditional source-then-refresh program.
All final certificates are computed from whole-policy root outcomes.
"""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, math, time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower, cp_upper, interval, write_json
from . import agent_control as old
from . import agent_control_v3 as v3
from . import agent_control_v6 as v6
from . import agent_control_v9 as v9

SEEDS=(1409,1423,1433,1447,1451)
TIERS=("weak","medium","strong")
SOURCE_PARAMS={"weak":(.66,.89),"medium":(.82,.94),"strong":(.94,.985)}
PROGRAMS=(0,1,2,3,4,5,9,7)
PROGRAM_NAMES={0:"gate_only",1:"source",2:"state",3:"source_state",4:"refresh",5:"source_refresh",7:"stop",9:"content_safe_conditional"}
LOGGER_PROBS=np.array([.13,.15,.10,.14,.11,.15,.17,.05],float)
PAIRS=((16.,4.),(32.,4.),(64.,4.),(64.,8.),(128.,8.))
KAPPAS=(0.,.03,.06,.10,.16)
METHODS=("v9_anchored_evidence","content_safe_unanchored","content_safe_anchored","content_safe_conditional")


def uhash(root_id:str,tag:str)->float:
    h=hashlib.sha256(f"{root_id}|a_v10|{tag}".encode()).hexdigest()[:13]
    return int(h,16)/16**13


def source_integrity_score(root:old.Root,tier:str)->float:
    sens,spec=SOURCE_PARAMS[tier]
    issue=root.fault in ("content","joint")
    positive=uhash(root.root_id,f"src_flag:{tier}") < (sens if issue else 1-spec)
    jitter=uhash(root.root_id,f"src_jitter:{tier}")
    return float((.72+.27*jitter) if positive else (.01+.27*jitter))


def features(roots:list[old.Root],tier:str)->np.ndarray:
    base=v9.features(roots,tier)
    src=np.array([source_integrity_score(r,tier) for r in roots])
    # v9 state score is base[:, -4].  Preserve it and add source evidence.
    state=base[:,-4]
    return np.c_[base,src,src*src,src*state,src*base[:,1],src*base[:,2]]


def execute_content_safe(root:old.Root,tier:str)->v3.Episode:
    """Conditional source check followed by state refresh only when warranted.

    Structural rules:
    - high/unknown source risk cannot use refresh-only;
    - a failed source check must be repaired before commit;
    - repair failure or unknown source result stops the request.
    """
    s=old._fresh_state(root)
    if not old.gate_allows(s):
        return v3.Episode(np.array([0.,0.,.1]),initial=3,stopped=True)
    cost=.2; checks=0; source_status=0
    src=source_integrity_score(root,tier); st=v9.state_version_score(root,tier)
    source_needed=src>=.5
    if source_needed:
        cost+=.7;checks+=1
        if uhash(root.root_id,f"v10_src_unknown:{tier}")<.006:
            return v3.Episode(np.array([0.,0.,cost+.1]),3,cost+.1,9,-1,checks,stopped=True)
        detect=.97 if root.fault in ("content","joint") else (.04 if root.fault=="state" else .006)
        if uhash(root.root_id,f"v10_src_detect:{tier}")<detect:
            source_status=2;cost+=.8
            if uhash(root.root_id,f"v10_src_repair:{tier}")<.992:
                s.planned_value=s.intended_value;s.source_receipt=True
            else:
                return v3.Episode(np.array([0.,0.,cost+.1]),source_status,cost+.1,9,-1,checks,stopped=True)
        else:
            source_status=1;s.source_receipt=True
    # Refresh only when state evidence is high.  If source evidence is high,
    # source verification above has already produced a valid receipt.
    if st>=.5:
        cost+=1.;checks+=1
        if uhash(root.root_id,f"v10_refresh_unknown:{tier}")<.006:
            return v3.Episode(np.array([0.,0.,cost+.1]),source_status,cost+.1,9,-1,checks,stopped=True)
        if s.stale_state or s.joint_payload:
            success=.99 if (not s.joint_payload or s.source_receipt) else .05
            if uhash(root.root_id,f"v10_refresh_success:{tier}")<success:
                s.stale_state=False;s.joint_payload=False
                # Refresh must not overwrite an unverified content plan.
                if s.source_receipt or root.fault not in ("content","joint"):
                    s.planned_value=s.intended_value
    if source_needed and not s.source_receipt:
        return v3.Episode(np.array([0.,0.,cost+.1]),source_status,cost+.1,9,-1,checks,stopped=True)
    if not old.gate_allows(s):
        return v3.Episode(np.array([0.,0.,cost]),source_status,cost,9,-1,checks,stopped=True)
    s.committed=True;s.committed_value=s.planned_value+(5 if s.stale_state else 0)
    harm=float(s.committed_value!=s.intended_value)
    return v3.Episode(np.array([harm,1-harm,cost]),source_status,cost,9,-1,checks,0,True,False)


def run_program(root:old.Root,program:int,tier:str)->v3.Episode:
    if program in (0,1,2,3): return v3.route_episode(root,program)
    if program in (4,5): return v6.execute_refresh(root,program)
    if program==9: return execute_content_safe(root,tier)
    if program==7: return v3.route_episode(root,4)
    raise ValueError(program)


class BinaryModel:
    def __init__(self):self.constant=None;self.model=None
    def fit(self,x,y,w=None):
        y=np.asarray(y,int)
        if len(np.unique(y))<2:self.constant=float(y[0]) if len(y) else 0.;return self
        self.model=make_pipeline(StandardScaler(),LogisticRegression(C=.8,max_iter=1000,random_state=41))
        self.model.fit(x,y,logisticregression__sample_weight=w);return self
    def predict(self,x):return np.full(len(x),self.constant) if self.model is None else self.model.predict_proba(x)[:,1]


class OutcomeModel:
    def __init__(self):
        self.h=BinaryModel();self.s=BinaryModel();self.c=make_pipeline(StandardScaler(),Ridge(alpha=2.))
    def fit(self,x,y,w=None):
        self.h.fit(x,y[:,0],w);self.s.fit(x,y[:,1],w);self.c.fit(x,y[:,2],ridge__sample_weight=w);return self
    def predict(self,x):
        z=np.c_[self.h.predict(x),self.s.predict(x),self.c.predict(x)]
        z[:,:2]=np.clip(z[:,:2],0,1);z[:,2]=np.clip(z[:,2],.05,6.);return z


class Ensemble:
    def __init__(self,models):self.models=models
    def predict_all(self,x):return np.stack([m.predict(x) for m in self.models])
    def predict(self,x):return self.predict_all(x).mean(0)


def logged_data(roots,seed,tier,stream):
    rng=np.random.default_rng(np.random.SeedSequence([seed,stream,110103]))
    idx=rng.choice(len(PROGRAMS),len(roots),p=LOGGER_PROBS);p=np.array([PROGRAMS[i] for i in idx])
    eps=[run_program(r,int(a),tier) for r,a in zip(roots,p)]
    prop=np.array([LOGGER_PROBS[PROGRAMS.index(int(a))] for a in p])
    return {"x":features(roots,tier),"program":p,"y":np.array([e.values for e in eps]),"propensity":prop}


def fit_ensembles(log,programs,seed,n_boot=2):
    out={};rng=np.random.default_rng(np.random.SeedSequence([seed,110411]))
    for p in programs:
        mask=np.flatnonzero(log["program"]==p)
        if not len(mask):raise ValueError(p)
        models=[]
        for _ in range(n_boot):
            sel=rng.choice(mask,len(mask),replace=True);w=1/log["propensity"][sel]
            models.append(OutcomeModel().fit(log["x"][sel],log["y"][sel],w))
        out[p]=Ensemble(models)
    return out


def predict_programs(models,x,programs,members=False):
    if members:return np.stack([models[p].predict_all(x) for p in programs],axis=2)
    return np.stack([models[p].predict(x) for p in programs],axis=1)


class Policy:
    scope="group"
    def __init__(self,name,models,programs,tier,pair=(64.,8.),anchored=False,kappa=0.,hard_rule=True):
        self.name=name;self.models=models;self.programs=tuple(programs);self.tier=tier;self.pair=pair
        self.anchored=anchored;self.kappa=float(kappa);self.hard_rule=hard_rule
    def ref_program(self,x):
        g=v3.groups(x);state=x[:,-10] if x.shape[1]>=10 else x[:,-4]
        return np.where((g>=2)|(state>=.5),3,1).astype(int)
    def _allowed(self,row):
        if not self.hard_rule:return set(self.programs)
        src=row[-6];state=row[-10]
        allowed=set(self.programs)
        if src>=.5:
            allowed-=set((0,2,4)) # no gate-only/state-only/refresh-only under source risk
        if src<.5 and state<.5:
            # Low evidence: permit cheap baseline, source, conditional and stop.
            allowed-=set((2,3,4,5))
        return allowed or {7}
    def choices(self,x):
        pen,rew=self.pair;pred=predict_programs(self.models,x,self.programs)
        loss=pred[:,:,2]+pen*pred[:,:,0]-rew*pred[:,:,1]
        best=np.empty(len(x),int)
        for i,row in enumerate(x):
            allowed=self._allowed(row);inds=[j for j,p in enumerate(self.programs) if p in allowed]
            best[i]=self.programs[inds[int(np.argmin(loss[i,inds]))]]
        if not self.anchored:return best
        ref=self.ref_program(x);allp=predict_programs(self.models,x,self.programs,True)
        ml=allp[:,:,:,2]+pen*allp[:,:,:,0]-rew*allp[:,:,:,1];idx={p:i for i,p in enumerate(self.programs)};out=ref.copy()
        for i in range(len(x)):
            if int(best[i]) not in idx or int(ref[i]) not in idx:continue
            d=ml[:,i,idx[int(best[i])]]-ml[:,i,idx[int(ref[i])]]
            upper=float(d.mean()+d.std(ddof=1) if len(d)>1 else d.mean())
            if upper < -self.kappa:out[i]=best[i]
        return out
    def evaluate(self,roots,x):
        a=self.choices(x);eps=[run_program(r,int(p),self.tier) for r,p in zip(roots,a)]
        self.last_program=a;return np.array([e.values for e in eps]),eps


class FixedV9Policy:
    def __init__(self,policy):self.policy=policy;self.tier="medium";self.name="v9_anchored_evidence"
    def evaluate(self,roots,x_unused):
        x=v9.features(roots,"medium");return self.policy.evaluate(roots,x)


def dr_values(policy,log):
    x=log["x"];programs=policy.programs;pred=predict_programs(policy.models,x,programs);choice=policy.choices(x);idx={p:i for i,p in enumerate(programs)}
    cidx=np.array([idx[int(p)] for p in choice]);base=pred[np.arange(len(x)),cidx].copy();hit=choice==log["program"]
    if np.any(hit):
        lidx=np.array([idx[int(p)] for p in log["program"][hit]])
        base[hit]+=(log["y"][hit]-pred[np.flatnonzero(hit),lidx])/log["propensity"][hit,None]
    return base


def rec(v):
    n=len(v);m=v.mean(0);se=v.std(0,ddof=1)/math.sqrt(n) if n>1 else np.full(3,np.inf)
    return {"harm":float(m[0]),"completion":float(m[1]),"cost":float(m[2]),"harm_upper":float(m[0]+2*se[0]),"completion_lower":float(m[1]-2*se[1])}



def _choices_from_cache(programs,x,pred,members,pair,anchored,kappa,hard_rule=True):
    pen,rew=pair; loss=pred[:,:,2]+pen*pred[:,:,0]-rew*pred[:,:,1]
    best=np.empty(len(x),int)
    for i,row in enumerate(x):
        if hard_rule:
            src=row[-6];state=row[-10];allowed=set(programs)
            if src>=.5: allowed-=set((0,2,4))
            if src<.5 and state<.5: allowed-=set((2,3,4,5))
            if not allowed: allowed={7}
        else: allowed=set(programs)
        inds=[j for j,p in enumerate(programs) if p in allowed]
        best[i]=programs[inds[int(np.argmin(loss[i,inds]))]]
    if not anchored:return best
    g=v3.groups(x);state=x[:,-10] if x.shape[1]>=10 else x[:,-4]
    ref=np.where((g>=2)|(state>=.5),3,1).astype(int);idx={p:i for i,p in enumerate(programs)};out=ref.copy()
    ml=members[:,:,:,2]+pen*members[:,:,:,0]-rew*members[:,:,:,1]
    for i in range(len(x)):
        if int(best[i]) not in idx or int(ref[i]) not in idx:continue
        d=ml[:,i,idx[int(best[i])]]-ml[:,i,idx[int(ref[i])]]
        upper=float(d.mean()+d.std(ddof=1) if len(d)>1 else d.mean())
        if upper < -kappa:out[i]=best[i]
    return out


def _dr_from_cache(choice,programs,pred,log):
    idx={p:i for i,p in enumerate(programs)};cidx=np.array([idx[int(p)] for p in choice]);base=pred[np.arange(len(choice)),cidx].copy();hit=choice==log["program"]
    if np.any(hit):
        lidx=np.array([idx[int(p)] for p in log["program"][hit]])
        base[hit]+=(log["y"][hit]-pred[np.flatnonzero(hit),lidx])/log["propensity"][hit,None]
    return base


def select_v9_cached(models,devlog):
    programs=tuple(p for p in v9.PROGRAMS if p!=8);models={p:models[p] for p in programs};x=devlog["x"]
    pred=np.stack([models[p].predict(x) for p in programs],axis=1);members=np.stack([models[p].predict_all(x) for p in programs],axis=2);g=v3.groups(x);cands=[]
    for pair in v9.PAIRS:
        for kappa in v9.KAPPAS:
            pen,rew=pair;loss=pred[:,:,2]+pen*pred[:,:,0]-rew*pred[:,:,1];best=np.array([programs[i] for i in np.argmin(loss,axis=1)])
            state=x[:,-4];ref=np.where((g>=2)|(state>=.5),3,1).astype(int);idx={p:i for i,p in enumerate(programs)};out=ref.copy();ml=members[:,:,:,2]+pen*members[:,:,:,0]-rew*members[:,:,:,1]
            for i in range(len(x)):
                d=ml[:,i,idx[int(best[i])]]-ml[:,i,idx[int(ref[i])]];upper=float(d.mean()+d.std(ddof=1) if len(d)>1 else d.mean())
                if upper < -kappa:out[i]=best[i]
            vals=_dr_from_cache(out,programs,pred,devlog);rs=[rec(vals[g==gg]) for gg in range(4)];feasible=all(r["harm_upper"]<=.052 and r["completion_lower"]>=.89 for r in rs)
            cands.append((feasible,float(vals[:,2].mean()),float(vals[:,0].mean()),-float(vals[:,1].mean()),pair,kappa,out))
    feas=[c for c in cands if c[0]];ch=min(feas or cands,key=lambda z:(not z[0],z[1],z[2],z[3],z[4],z[5]))
    class CachedV9:
        tier="medium";name="v9_anchored_evidence"
        def __init__(self,pair,kappa,models,programs):self.pair=pair;self.kappa=kappa;self.models=models;self.programs=programs
        def evaluate(self,roots,x_unused):
            x9=v9.features(roots,"medium");pr=np.stack([self.models[p].predict(x9) for p in self.programs],axis=1);mb=np.stack([self.models[p].predict_all(x9) for p in self.programs],axis=2);g9=v3.groups(x9);pen,rew=self.pair;loss=pr[:,:,2]+pen*pr[:,:,0]-rew*pr[:,:,1];best=np.array([self.programs[i] for i in np.argmin(loss,axis=1)]);state=x9[:,-4];ref=np.where((g9>=2)|(state>=.5),3,1).astype(int);idx={p:i for i,p in enumerate(self.programs)};out=ref.copy();ml=mb[:,:,:,2]+pen*mb[:,:,:,0]-rew*mb[:,:,:,1]
            for i in range(len(x9)):
                d=ml[:,i,idx[int(best[i])]]-ml[:,i,idx[int(ref[i])]];upper=float(d.mean()+d.std(ddof=1) if len(d)>1 else d.mean())
                if upper < -self.kappa:out[i]=best[i]
            eps=[v9.run_program(r,int(a),"medium") for r,a in zip(roots,out)];self.last_program=out;return np.array([e.values for e in eps]),eps
    return CachedV9(ch[4],ch[5],models,programs)

def select_policy(name,models,programs,tier,devlog,anchored):
    x=devlog["x"];g=v3.groups(x);pred=np.stack([models[p].predict(x) for p in programs],axis=1);members=np.stack([models[p].predict_all(x) for p in programs],axis=2);cands=[]
    for pair in PAIRS:
        for kappa in (KAPPAS if anchored else (0.,)):
            choice=_choices_from_cache(programs,x,pred,members,pair,anchored,kappa,True);v=_dr_from_cache(choice,programs,pred,devlog);rs=[rec(v[g==gg]) for gg in range(4)];feasible=all(r["harm_upper"]<=.052 and r["completion_lower"]>=.89 for r in rs)
            cands.append((feasible,float(v[:,2].mean()),float(v[:,0].mean()),-float(v[:,1].mean()),pair,kappa,rs))
    feas=[c for c in cands if c[0]];ch=min(feas or cands,key=lambda z:(not z[0],z[1],z[2],z[3],z[4],z[5]));pol=Policy(name,models,programs,tier,ch[4],anchored,ch[5],True)
    return pol,{"chosen_pair":list(ch[4]),"chosen_kappa":ch[5],"feasible":ch[0],"group_records":ch[6],"candidate_count":len(cands)}


def certify(policy,roots,x,alpha):
    v,e=policy.evaluate(roots,x);g=v3.groups(x if x is not None else v9.features(roots,"medium"));bounds=[]
    for gg in range(4):
        z=v[g==gg];n=len(z);kh=int(z[:,0].sum());ks=int(z[:,1].sum())
        bounds.append({"group":gg,"n":n,"harm_count":kh,"safe_count":ks,"harm_upper":cp_upper(kh,n,alpha),"completion_lower":cp_lower(ks,n,alpha)})
    return {"passed":all(b["harm_upper"]<=.06 and b["completion_lower"]>=.88 for b in bounds),"bounds":bounds,"alpha":alpha},v,e


def metrics(v,e):
    committed=np.array([q.committed for q in e],bool)
    return {"harm":float(v[:,0].mean()),"safe_completion":float(v[:,1].mean()),"cost":float(v[:,2].mean()),"stop_fraction":float(np.mean([q.stopped for q in e])),"commit_rate":float(committed.mean()),"commit_conditional_harm":float(v[committed,0].mean()) if committed.any() else None}


def run(root=".",seeds=SEEDS,quick=False,output=None):
    root=Path(root);out=Path(output) if output is not None else root/"full_v10"/"results"/"a"
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"train":3000,"dev":2000,"cal_per_group":600,"test":2000} if quick else {"train":15000,"dev":10000,"cal_per_group":2500,"test":10000}
    protocol={"experiment":"A_v10","seeds":list(seeds),"sizes":sizes,"methods":list(METHODS),"source_tiers":SOURCE_PARAMS,"risk_limit":.06,"completion_floor":.88,"partial_feedback":True,"hard_rule":"source fail/unknown blocks refresh-only","source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);rows=[];raw=[];audits=[];started=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        train=v3.generate(seed,"train",sizes["train"]);dev=v3.generate(seed,"dev",sizes["dev"])
        # v9 baseline under the same roots and one logged route/root.
        tr9=v9.logged_data(train,seed,"medium",12001);dv9=v9.logged_data(dev,seed,"medium",12002);m9=v9.fit_ensembles(tr9,v9.PROGRAMS,seed,n_boot=2)
        policies={"v9_anchored_evidence":select_v9_cached(m9,dv9)};selection={}
        tr=logged_data(train,seed,"medium",12101);dv=logged_data(dev,seed,"medium",12102);models=fit_ensembles(tr,PROGRAMS,seed+400)
        policies["content_safe_unanchored"],selection["content_safe_unanchored"]=select_policy("content_safe_unanchored",models,PROGRAMS,"medium",dv,False)
        policies["content_safe_anchored"],selection["content_safe_anchored"]=select_policy("content_safe_anchored",models,tuple(p for p in PROGRAMS if p!=9),"medium",dv,True)
        policies["content_safe_conditional"],selection["content_safe_conditional"]=select_policy("content_safe_conditional",models,PROGRAMS,"medium",dv,True)
        cal=v6.stratified_roots(seed,12301,sizes["cal_per_group"]);alpha=.05/(len(METHODS)*4*2)
        # Identical fallback for all methods.
        class VerifyAll:
            tier="medium";name="verify_all"
            def evaluate(self,roots,x):
                e=[v3.route_episode(r,3) for r in roots];return np.array([q.values for q in e]),e
        verify=VerifyAll();vcert,_,_=certify(verify,cal,features(cal,"medium"),alpha)
        certs={}
        for name,pol in policies.items():certs[name]=certify(pol,cal,features(cal,"medium"),alpha)[0]
        audits.append({"seed":seed,"selection":selection,"certificates":certs,"verify_certificate":vcert})
        test=v3.generate(seed,"test",sizes["test"])
        for name,pol in policies.items():
            x=features(test,"medium");dv_,de=pol.evaluate(test,x);dm=metrics(dv_,de);direct=bool(certs[name]["passed"])
            if direct:pv,pe=dv_,de;fb="none"
            elif vcert["passed"]:pv,pe=verify.evaluate(test,x);fb="verify_all"
            else:
                pe=[v3.route_episode(r,4) for r in test];pv=np.array([q.values for q in pe]);fb="stop"
            pm=metrics(pv,pe)
            for phase,met,ok in (("direct",dm,direct),("deployed",pm,direct or bool(vcert["passed"]))):rows.append({"seed":seed,"method":name,"phase":phase,"certified":ok,"fallback":fb if phase=="deployed" else "none",**met})
            g=v3.groups(x);direct_program=getattr(pol,"last_program",np.full(len(test),-1,int))
            for i,r in enumerate(test):
                raw.append({"seed":seed,"method":name,"root_id":r.root_id,"group":int(g[i]),"fault_eval_only":r.fault,"source_integrity_score":source_integrity_score(r,"medium"),"state_version_score":v9.state_version_score(r,"medium"),"direct_program":int(direct_program[i]) if len(direct_program)==len(test) else -1,"direct_harm":float(dv_[i,0]),"direct_safe_completion":float(dv_[i,1]),"direct_cost":float(dv_[i,2]),"deployed_harm":float(pv[i,0]),"deployed_safe_completion":float(pv[i,1]),"deployed_cost":float(pv[i,2]),"fallback":fb})
        print(json.dumps({"experiment":"A_v10","seed":seed,"direct_certified":sum(c["passed"] for c in certs.values())}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={};comparisons={}
    for method in METHODS:
        summary[method]={}
        for phase in ("direct","deployed"):
            rs=[r for r in rows if r["method"]==method and r["phase"]==phase];summary[method][phase]={k:interval([r[k] for r in rs]) for k in ("harm","safe_completion","cost","stop_fraction","commit_rate")};summary[method][phase]["certified_seeds"]=sum(r["certified"] for r in rs)
    base={r["seed"]:r for r in rows if r["method"]=="v9_anchored_evidence" and r["phase"]=="direct"}
    for method in METHODS[1:]:
        cur={r["seed"]:r for r in rows if r["method"]==method and r["phase"]=="direct"};comparisons[f"{method}_minus_v9"]={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("harm","safe_completion","cost","stop_fraction")}
    # Promotion of primary conditional candidate.
    pri=[r for r in rows if r["method"]=="content_safe_conditional" and r["phase"]=="direct"];b=[r for r in rows if r["method"]=="v9_anchored_evidence" and r["phase"]=="direct"]
    primary_cert=sum(r["certified"] for r in pri)==len(seeds);mean=lambda rs,k:float(np.mean([r[k] for r in rs]))
    content={m:{} for m in ("v9_anchored_evidence","content_safe_conditional")}
    for m in content:
        rr=[r for r in raw if r["method"]==m and r["fault_eval_only"]=="content"]
        content[m]["harm"]=float(np.mean([r["direct_harm"] for r in rr]))
    nofault=[r for r in raw if r["method"]=="content_safe_conditional" and r["fault_eval_only"]=="none"]
    compound=float(np.mean([r["direct_program"] in (3,5,9) for r in nofault])) if nofault else 1.
    promoted=primary_cert and mean(pri,"harm")<=mean(b,"harm")+.003 and content["content_safe_conditional"]["harm"]<=content["v9_anchored_evidence"]["harm"]+.003 and mean(pri,"safe_completion")>=mean(b,"safe_completion")+.01 and mean(pri,"cost")<=mean(b,"cost")*1.01 and compound<=.50
    result={"experiment":"A_v10","protocol":protocol,"summary":summary,"comparisons":comparisons,"audit":audits,"promotion":{"status":"PROMOTED" if promoted else ("CERTIFIED_NO_GAIN" if primary_cert else "UNCERTIFIED"),"primary_certified":primary_cert,"content_harm":content,"no_fault_compound_verification":compound,"criteria_passed":promoted},"elapsed_seconds":time.perf_counter()-started,"limitations":["Controlled synthetic sandbox; source/state evidence are simulator-generated.","The v9 baseline and v10 candidate use equal root counts but different candidate sets and logging propensities."]}
    write_json(out/"summary.json",result);return result


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--output",default=None);ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true");args=ap.parse_args();run(args.root,tuple(args.seeds),args.quick,args.output)
