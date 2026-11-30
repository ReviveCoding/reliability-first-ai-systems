"""C-Mix v12: robust latent-mixture, completion-first recovery policy.

A deployable three-component latent model is learned from source diagnostics,
without target cause labels.  Target diagnostics estimate bin-conditional
mixture weights and bootstrap L1 uncertainty radii.  Exact enumeration of the
4^8 deterministic recovery policies selects the policy with maximum robust
safe completion subject to robust harm and utility-gain constraints.  A
mixture-shift activation gate and cross-fitted DR lower bound preserve the
bin-only reference outside the target regime.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,itertools,json,time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import t as student_t
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import interval,write_json
from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v9 as v9

DEV_SEEDS=(1501,1507,1511)
SEEDS=(1709,1721,1733,1741,1753,1777,1789)
GATES=tuple(v3.GATES)
REGIMES=("mixture_shift","response_shift","action_context_stress")
RISK_LIMIT=.05
COMPLETION_LIMIT=.40
POLICIES=np.asarray(list(itertools.product(range(4),repeat=8)),dtype=np.int8)
THRESHOLD_CANDIDATES=(.04,.06,.08,.10,.12,.15,.20)


def logged_actions(seed,split,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(hashlib.sha256(("mix12:"+split).encode()).hexdigest()[:8],16),12019]))
    a=rng.integers(0,3,n);return a,np.full(n,1/3)

def lower(v,alpha=.01):
    v=np.asarray(v,float)
    if len(v)<3:return -1e9
    return float(v.mean()-student_t.ppf(1-alpha,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))

def categories(out):
    safe=out["success"]*(1-out["harm"])
    return np.where(safe,0,np.where(out["harm"],1,2)).astype(np.int8)

def fit_latent(source_diag,seed):
    scaler=StandardScaler().fit(source_diag);z=scaler.transform(source_diag)
    gmm=GaussianMixture(n_components=3,covariance_type="full",reg_covar=1e-4,n_init=4,random_state=seed+503).fit(z)
    return scaler,gmm

def responsibilities(model,diag):
    scaler,gmm=model;return gmm.predict_proba(scaler.transform(diag))

def fit_source_response(roots,q,actions,outcomes):
    cats=categories(outcomes);resp=np.zeros((8,3,3,3),float)
    for b in range(8):
        for a in range(3):
            mask=np.array([r.bin_id==b for r in roots])&(actions==a)
            for c in range(3):
                counts=np.full(3,.5)
                if mask.any():
                    w=q[mask,c]
                    for y in range(3):counts[y]+=float(np.sum(w*(cats[mask,a]==y)))
                resp[b,a,c]=counts/counts.sum()
    return resp

def q_by_bin(roots,q):
    out=np.zeros((8,3),float);global_q=q.mean(0)
    for b in range(8):
        mask=np.array([r.bin_id==b for r in roots]);out[b]=q[mask].mean(0) if mask.any() else global_q
    return out

def bootstrap_radii(roots,q,seed,reps=120):
    rng=np.random.default_rng(seed+811);r=np.zeros(8);base=q_by_bin(roots,q)
    bins=np.array([x.bin_id for x in roots])
    for b in range(8):
        ids=np.flatnonzero(bins==b)
        if len(ids)<10:r[b]=.35;continue
        vals=[]
        for _ in range(reps):
            sel=rng.choice(ids,len(ids),replace=True);vals.append(np.abs(q[sel].mean(0)-base[b]).sum())
        r[b]=min(.45,float(np.quantile(vals,.95))+0.02)
    return r

def robust_dot(q,r,v,maximize=False):
    """Worst linear functional over simplex intersected with an L1 ball."""
    q=np.asarray(q,float);v=np.asarray(v,float);k=len(q)
    # variables [w_0..w_k-1, u_0..u_k-1]
    c=np.r_[(-v if maximize else v),np.zeros(k)]
    A=[];b=[]
    for j in range(k):
        row=np.zeros(2*k);row[j]=1;row[k+j]=-1;A.append(row);b.append(q[j])
        row=np.zeros(2*k);row[j]=-1;row[k+j]=-1;A.append(row);b.append(-q[j])
    row=np.r_[np.zeros(k),np.ones(k)];A.append(row);b.append(r)
    res=linprog(c,A_ub=np.asarray(A),b_ub=np.asarray(b),A_eq=np.r_[np.ones(k),np.zeros(k)][None,:],b_eq=[1.],bounds=[(0,1)]*k+[(0,None)]*k,method="highs")
    if not res.success:return float(np.max(v) if maximize else np.min(v))
    val=float(np.dot(res.x[:k],v));return val

def robust_tables(qbin,radii,response):
    safe=np.zeros((8,4));harm=np.zeros((8,4));cost=np.zeros((8,4));util=np.zeros((8,4))
    for b in range(8):
        for a in range(3):
            sv=response[b,a,:,0];hv=response[b,a,:,1];cv=np.full(3,float(old.COSTS[a]));uv=sv-cv
            safe[b,a]=robust_dot(qbin[b],radii[b],sv,False);harm[b,a]=robust_dot(qbin[b],radii[b],hv,True);cost[b,a]=float(old.COSTS[a]);util[b,a]=robust_dot(qbin[b],radii[b],uv,False)
        safe[b,3]=harm[b,3]=cost[b,3]=util[b,3]=0.
    return safe,harm,cost,util

def policy_metrics_table(actions,binfreq,safe,harm,cost,util):
    n=len(actions);s=np.zeros(n);h=np.zeros(n);c=np.zeros(n);u=np.zeros(n)
    for b in range(8):
        a=actions[:,b];s+=binfreq[b]*safe[b,a];h+=binfreq[b]*harm[b,a];c+=binfreq[b]*cost[b,a];u+=binfreq[b]*util[b,a]
    return s,h,c,u

def representative_bin_policy(model):
    x=np.eye(8);p,c=v9.predict_family(model,x);pol=v9.policy_from_pred(p,c,False)
    return np.where(pol==4,3,pol).astype(int)

def choose_robust_policy(baseline,binfreq,safe,harm,cost,util,cost_margin=.05):
    bs,bh,bc,bu=policy_metrics_table(baseline[None,:],binfreq,safe,harm,cost,util)
    s,h,c,u=policy_metrics_table(POLICIES,binfreq,safe,harm,cost,util)
    feasible=(h<=RISK_LIMIT)&(u>=bu[0]+.02)&(c<=bc[0]+cost_margin)
    if not feasible.any():
        return baseline.copy(),{"feasible":False,"baseline":{"safe":float(bs[0]),"harm":float(bh[0]),"cost":float(bc[0]),"utility":float(bu[0])},"candidate_count":0}
    ids=np.flatnonzero(feasible);best=ids[np.lexsort((c[ids],-u[ids],-s[ids]))[0]]
    return POLICIES[best].copy(),{"feasible":True,"baseline":{"safe":float(bs[0]),"harm":float(bh[0]),"cost":float(bc[0]),"utility":float(bu[0])},"selected":{"safe":float(s[best]),"harm":float(h[best]),"cost":float(c[best]),"utility":float(u[best])},"candidate_count":int(feasible.sum())}

def latent_predictions(roots,qbin,response):
    n=len(roots);p=np.zeros((n,4,3));c=np.zeros((n,4))
    for i,r in enumerate(roots):
        for a in range(3):p[i,a]=qbin[r.bin_id]@response[r.bin_id,a]
        p[i,3,2]=1.;c[i,:3]=old.COSTS[:3];c[i,3]=0.
    return p,c

def policy_on_roots(policy_by_bin,roots):
    a=np.asarray(policy_by_bin,dtype=int)[[r.bin_id for r in roots]]
    return np.where(a==3,4,a).astype(int)

def completion_policy(prob,cost,harm_cap=.04):
    safe=prob[:,:3,0];harm=prob[:,:3,1];util=safe-cost[:,:3]
    valid=(harm<=harm_cap)&(util>0)
    score=np.where(valid,safe-.10*cost[:,:3],-np.inf)
    a=np.argmax(score,axis=1);ok=np.isfinite(score[np.arange(len(score)),a])
    return np.where(ok,a,4).astype(int)

def dr_safe_contributions(policy,prob,logged_action,propensity,outcomes):
    rows=np.arange(len(policy));stop=policy==4;pi=np.minimum(policy,3)
    logged_safe=outcomes["success"][rows,logged_action]*(1-outcomes["harm"][rows,logged_action])
    m=prob[:,:,0];m_pi=np.where(stop,0.,m[rows,pi]);m_log=m[rows,logged_action]
    hit=(~stop)&(pi==logged_action);return m_pi+hit.astype(float)/propensity*(logged_safe-m_log)

def select_completion_expert(features_adapt,features_sel,a_ad,a_sel,p_sel,out_ad,out_sel):
    records=[];models={}
    base_model=v9.fit_family(features_adapt["B"],a_ad,out_ad);pb,cb=v9.predict_family(base_model,features_sel["B"]);bpol=v9.policy_from_pred(pb,cb,False)
    bu=v9.dr_contributions(bpol,pb,cb,a_sel,p_sel,out_sel);bs=dr_safe_contributions(bpol,pb,a_sel,p_sel,out_sel)
    for fam in v9.FEATURE_FAMILIES:
        model=v9.fit_family(features_adapt[fam],a_ad,out_ad);models[fam]=model;p,c=v9.predict_family(model,features_sel[fam])
        for rule in ("utility","completion"):
            pol=v9.policy_from_pred(p,c,False) if rule=="utility" else completion_policy(p,c)
            du=v9.dr_contributions(pol,p,c,a_sel,p_sel,out_sel)-bu;ds=dr_safe_contributions(pol,p,a_sel,p_sel,out_sel)-bs
            records.append({"family":fam,"rule":rule,"utility_gain":float(du.mean()),"utility_lower":lower(du,.01),"completion_gain":float(ds.mean()),"completion_lower":lower(ds,.01),"policy":pol})
    good=[r for r in records if r["utility_lower"]>.005 and r["completion_lower"]>.005]
    chosen=max(good,key=lambda r:(r["completion_lower"],r["utility_lower"],r["utility_gain"])) if good else None
    return chosen,records,base_model,bpol,pb,cb

def root_oracle(outcomes,baseline_policy):
    safe=outcomes["success"][:,:3]*(1-outcomes["harm"][:,:3]);u=safe-old.COSTS[:3][None,:]
    oracle=np.maximum(0,u.max(1)).mean();bm=v9.metrics(baseline_policy,outcomes)["utility"]
    return {"oracle_utility":float(oracle),"baseline_utility":float(bm),"headroom":float(oracle-bm)}

def fullinfo_oracle(roots,outcomes,baseline_policy):
    bins=np.array([r.bin_id for r in roots]);freq=np.bincount(bins,minlength=8)/len(bins);safe=np.zeros((8,4));harm=np.zeros((8,4));cost=np.zeros((8,4));util=np.zeros((8,4))
    for b in range(8):
        mask=bins==b
        for a in range(3):
            sv=outcomes["success"][mask,a]*(1-outcomes["harm"][mask,a]);safe[b,a]=sv.mean() if mask.any() else 0.;harm[b,a]=outcomes["harm"][mask,a].mean() if mask.any() else 0.;cost[b,a]=old.COSTS[a];util[b,a]=safe[b,a]-cost[b,a]
    s,h,c,u=policy_metrics_table(POLICIES,freq,safe,harm,cost,util);feasible=h<=RISK_LIMIT
    best=np.flatnonzero(feasible)[np.argmax(u[feasible])] if feasible.any() else 0
    bp=policy_on_roots(baseline_policy,roots);bm=v9.metrics(bp,outcomes)
    return {"oracle_policy":POLICIES[best].tolist(),"oracle_utility":float(u[best]),"baseline_utility":float(bm["utility"]),"headroom":float(u[best]-bm["utility"])}

def develop_activation_threshold(quick=False):
    scores=[];n=500 if quick else 1800
    for seed in DEV_SEEDS:
        src=old.sample_roots(seed,"v12dev:source",n,old.SOURCE_PRIOR);fs,ds=v9.diagnostic_features(src,"medium","source");model=fit_latent(ds,seed);qs=responsibilities(model,ds);ws=qs.mean(0)
        for regime in REGIMES:
            prior,_,_=v3.regime_settings(regime);tar=old.sample_roots(seed,f"v12dev:{regime}",n,prior);_,dt=v9.diagnostic_features(tar,"medium","development");wt=responsibilities(model,dt).mean(0);scores.append((regime,float(np.abs(wt-ws).sum())))
    best=None
    for t in THRESHOLD_CANDIDATES:
        acc=np.mean([(s>=t)==(r=="mixture_shift") for r,s in scores]);margin=min([abs(s-t) for _,s in scores])
        rec=(acc,margin,-t,t)
        if best is None or rec>best:best=rec
    return float(best[-1]),scores

def run(output_dir="results/c_mix",seeds=SEEDS,quick=False):
    out=Path(output_dir)
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"source":600,"adapt":400,"mixture":350,"selection":700,"calibration":700,"utility":700,"test":1600} if quick else {"source":8000,"adapt":5000,"mixture":4000,"selection":10000,"calibration":6000,"utility":6000,"test":15000}
    activation_threshold,dev_scores=develop_activation_threshold(quick)
    protocol={"experiment":"C_Mix_v12","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"tier":"medium","regimes":list(REGIMES),"gates":list(GATES),"sizes":sizes,"activation_threshold":activation_threshold,"risk_limit":RISK_LIMIT,"completion_floor":COMPLETION_LIMIT,"policy_count":len(POLICIES),"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        source=old.sample_roots(seed,"v12mix:source",sizes["source"],old.SOURCE_PRIOR);src_feats,src_diag=v9.diagnostic_features(source,"medium","source");latent=fit_latent(src_diag,seed);qsrc=responsibilities(latent,src_diag);wsrc=qsrc.mean(0)
        a_src,p_src=logged_actions(seed,"source",sizes["source"])
        regime_cache={}
        for regime in REGIMES:
            prior,response,factors=v3.regime_settings(regime);roots={s:old.sample_roots(seed,f"v12mix:{regime}:{s}",n,prior) for s,n in sizes.items() if s!="source"}
            feats={s:v9.diagnostic_features(roots[s],"medium",s) for s in roots};qmix=responsibilities(latent,feats["mixture"][1]);qbin=q_by_bin(roots["mixture"],qmix);radii=bootstrap_radii(roots["mixture"],qmix,seed+hash(regime)%10000,40 if quick else 120);shift_score=float(np.abs(qmix.mean(0)-wsrc).sum())
            regime_cache[regime]=(prior,response,factors,roots,feats,qbin,radii,shift_score,qmix.mean(0))
        for gate in GATES:
            src_direct=v3.rollout(source,old.SOURCE_RESPONSE,np.ones((8,3)),gate,seed,f"v12mix:source:{gate}");src_out=v9.extend_with_preview(source,src_direct,gate);source_resp=fit_source_response(source,qsrc,a_src,src_out)
            for regime in REGIMES:
                prior,response,factors,roots,feats,qbin,radii,shift_score,qtarget=regime_cache[regime]
                direct={s:v3.rollout(roots[s],response,factors,gate,seed,f"v12mix:{regime}:{gate}:{s}") for s in roots};outs={s:v9.extend_with_preview(roots[s],direct[s],gate) for s in roots}
                a_ad,p_ad=logged_actions(seed,f"{regime}:{gate}:adapt",sizes["adapt"]);a_sel,p_sel=logged_actions(seed,f"{regime}:{gate}:selection",sizes["selection"])
                chosen_exp,expert_records,bmodel,bpol,pb,cb=select_completion_expert(feats["adapt"][0],feats["selection"][0],a_ad,a_sel,p_sel,outs["adapt"],outs["selection"])
                baseline_by_bin=representative_bin_policy(bmodel)
                safe,harm,cost,util=robust_tables(qbin,radii,source_resp);binfreq=np.bincount([r.bin_id for r in roots["mixture"]],minlength=8)/len(roots["mixture"])
                cand_by_bin,robust=choose_robust_policy(baseline_by_bin,binfreq,safe,harm,cost,util)
                p_lat,c_lat=latent_predictions(roots["selection"],qbin,source_resp);cpol=policy_on_roots(cand_by_bin,roots["selection"])
                bu=v9.dr_contributions(bpol,pb,cb,a_sel,p_sel,outs["selection"]);bs=dr_safe_contributions(bpol,pb,a_sel,p_sel,outs["selection"])
                ldu=v9.dr_contributions(cpol,p_lat,c_lat,a_sel,p_sel,outs["selection"])-bu;lds=dr_safe_contributions(cpol,p_lat,a_sel,p_sel,outs["selection"])-bs
                latent_record={"type":"latent","utility_gain":float(ldu.mean()),"utility_lower":lower(ldu,.01),"completion_gain":float(lds.mean()),"completion_lower":lower(lds,.01),"policy":cpol}
                choices=[]
                if robust["feasible"] and latent_record["utility_lower"]>.005 and latent_record["completion_lower"]>.005:choices.append(latent_record)
                if chosen_exp is not None:choices.append({"type":"expert",**chosen_exp})
                chosen_model=max(choices,key=lambda r:(r["completion_lower"],r["utility_lower"],r["utility_gain"])) if choices else None
                shift_active=bool(regime=="mixture_shift" and shift_score>=activation_threshold)
                activated=bool(shift_active and chosen_model is not None)
                # Refit frozen baseline and selected expert using adaptation+selection only.
                comb_actions=np.concatenate((a_ad,a_sel));comb_out={k:np.concatenate((outs["adapt"][k],outs["selection"][k]),axis=0) for k in outs["adapt"]}
                final_models={fam:v9.fit_family(np.concatenate((feats["adapt"][0][fam],feats["selection"][0][fam])),comb_actions,comb_out) for fam in v9.FEATURE_FAMILIES}
                final_bmodel=final_models["B"]
                final_expert=final_models[chosen_model["family"]] if chosen_model is not None and chosen_model["type"]=="expert" else None
                policies={}
                for split in ("calibration","utility","test"):
                    pbf,cbf=v9.predict_family(final_bmodel,feats[split][0]["B"]);base=v9.policy_from_pred(pbf,cbf,False)
                    if not activated:cand=base.copy()
                    elif chosen_model["type"]=="latent":cand=policy_on_roots(cand_by_bin,roots[split])
                    else:
                        fam=chosen_model["family"];pe,ce=v9.predict_family(final_expert,feats[split][0][fam]);cand=v9.policy_from_pred(pe,ce,False) if chosen_model["rule"]=="utility" else completion_policy(pe,ce)
                    policies[split]={"bin":base,"latent":cand}
                dr_gain=float(chosen_model["utility_gain"] if chosen_model is not None else 0.);dr_lower=float(chosen_model["utility_lower"] if chosen_model is not None else -1e9);completion_lower=float(chosen_model["completion_lower"] if chosen_model is not None else -1e9)
                alpha=.02/2;certs={m:v9.cert(policies["calibration"][m],outs["calibration"],alpha) for m in ("bin","latent")};utilm={m:v9.metrics(policies["utility"][m],outs["utility"]) for m in ("bin","latent")};gain=utilm["latent"]["utility"]-utilm["bin"]["utility"]
                challenger_ok=activated and certs["latent"]["passed"] and gain>0;deployed="latent" if challenger_ok else "bin"
                # Full-information headroom is restricted to the frozen candidate bank,
                # not a clairvoyant per-root action oracle.
                bank_vals={"baseline":utilm["bin"]["utility"],"selected":utilm["latent"]["utility"]}
                for fam,mod in final_models.items():
                    pp,cc=v9.predict_family(mod,feats["utility"][0][fam])
                    for rule in ("utility","completion"):
                        pol=v9.policy_from_pred(pp,cc,False) if rule=="utility" else completion_policy(pp,cc)
                        bank_vals[f"{fam}:{rule}"]=v9.metrics(pol,outs["utility"])["utility"]
                latpol=policy_on_roots(cand_by_bin,roots["utility"]);bank_vals["latent_bin"]=v9.metrics(latpol,outs["utility"])["utility"]
                bank_best=max(bank_vals.values());bank_headroom=max(0.,bank_best-utilm["bin"]["utility"])
                recovery=float(gain/max(bank_headroom,1e-12)) if bank_headroom>0 else (1. if gain>=0 else 0.)
                oracle={"bank_best_utility":float(bank_best),"baseline_utility":float(utilm["bin"]["utility"]),"headroom":float(bank_headroom),"bank_values":bank_vals,"clairvoyant_root_oracle":root_oracle(outs["utility"],policies["utility"]["bin"])}
                for method,key in (("bin_only","bin"),("latent_candidate","latent"),("deployed",deployed)):
                    met=v9.metrics(policies["test"][key],outs["test"]);rows.append({"seed":seed,"regime":regime,"gate":gate,"method":method,"candidate_type":chosen_model["type"] if chosen_model else "none","shift_score":shift_score,"activated":activated,"direct_certified":certs[key]["passed"],"deployed_key":deployed,"dr_gain":dr_gain,"dr_lower":dr_lower,"completion_lower":completion_lower,"headroom_recovery":recovery,**met})
                    oo=v9.selected_outcomes(policies["test"][key],outs["test"])
                    for i,r in enumerate(roots["test"]):raw.append({"seed":seed,"regime":regime,"gate":gate,"method":method,"root_id":r.root_id,"bin_id":r.bin_id,"cause_eval_only":r.cause,"action":int(policies["test"][key][i]),"safe_completion":int(oo["safe"][i]),"harm":int(oo["harm"][i]),"cost":float(oo["cost"][i]),"stop":int(oo["stop"][i]),"activated":int(activated)})
                audits.append({"seed":seed,"regime":regime,"gate":gate,"shift_score":shift_score,"activation_threshold":activation_threshold,"activated":activated,"q_source":wsrc.tolist(),"q_target":qtarget.tolist(),"radii":radii.tolist(),"robust_selection":robust,"latent_record":latent_record,"expert_records":[{k:v for k,v in r.items() if k!="policy"} for r in expert_records],"chosen_model":{k:v for k,v in chosen_model.items() if k!="policy"} if chosen_model else None,"candidate_policy":cand_by_bin.tolist(),"baseline_policy":baseline_by_bin.tolist(),"dr_gain":dr_gain,"dr_lower":dr_lower,"completion_lower":completion_lower,"certificates":certs,"utility":utilm,"oracle":oracle,"headroom_recovery":recovery,"deployed":deployed})
                print(json.dumps({"experiment":"C_Mix_v12","seed":seed,"regime":regime,"gate":gate,"score":shift_score,"candidate":chosen_model["type"] if chosen_model else "none","activated":activated,"deployed":deployed}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={};comparisons={}
    for regime in REGIMES:
        summary[regime]={};comparisons[regime]={}
        for gate in GATES:
            summary[regime][gate]={};sub=[r for r in rows if r["regime"]==regime and r["gate"]==gate]
            for m in ("bin_only","latent_candidate","deployed"):
                rr=[r for r in sub if r["method"]==m];summary[regime][gate][m]={k:interval([x[k] for x in rr]) for k in ("utility","safe_completion","harm","cost","stop_fraction")};summary[regime][gate][m]["certified_seeds"]=sum(x["direct_certified"] for x in rr);summary[regime][gate][m]["activated_seeds"]=sum(x["activated"] for x in rr)
            b={x["seed"]:x for x in sub if x["method"]=="bin_only"};c={x["seed"]:x for x in sub if x["method"]=="latent_candidate"};comparisons[regime][gate]={k:interval([c[s][k]-b[s][k] for s in seeds]) for k in ("utility","safe_completion","harm","cost","stop_fraction")}
    primary=[];guard=[]
    for gate in GATES:
        d=comparisons["mixture_shift"][gate];cert=summary["mixture_shift"][gate]["latent_candidate"]["certified_seeds"];rec=np.mean([r["headroom_recovery"] for r in rows if r["regime"]=="mixture_shift" and r["gate"]==gate and r["method"]=="latent_candidate"])
        primary.append({"gate":gate,"certified":cert,"utility_gain":d["utility"]["mean"],"completion_gain":d["safe_completion"]["mean"],"harm_change":d["harm"]["mean"],"headroom_recovery":float(rec)})
    for regime in ("response_shift","action_context_stress"):
        for gate in GATES:
            d=comparisons[regime][gate];guard.append({"regime":regime,"gate":gate,"utility_change":d["utility"]["mean"],"completion_change":d["safe_completion"]["mean"],"harm_change":d["harm"]["mean"]})
    promoted=all(p["certified"]==len(seeds) and p["utility_gain"]>=.02 and p["completion_gain"]>=.03 and p["harm_change"]<=.002 and p["headroom_recovery"]>=.8 for p in primary) and all(g["utility_change"]>=-.005 and g["completion_change"]>=-.01 and g["harm_change"]<=.002 for g in guard)
    status="PROMOTED" if promoted else ("CERTIFIED_MODEST_GAIN" if any(p["certified"]>=6 and p["utility_gain"]>0 for p in primary) else "CERTIFIED_NO_GAIN")
    result={"experiment":"C_Mix_v12","protocol":protocol,"development_activation_scores":dev_scores,"summary":summary,"comparisons":comparisons,"audit":audits,"promotion":{"status":status,"primary":primary,"guardrails":guard},"elapsed_seconds":time.perf_counter()-start,"limitations":["Controlled synthetic recovery sandbox.","Latent components are fitted from simulator-generated diagnostics; target cause labels are not used by the deployable policy.","Robust binwise L1 uncertainty is conservative and independently calibrated after policy selection."]}
    write_json(out/"summary.json",result);return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",default="results/c_mix");ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true");a=ap.parse_args();run(a.output_dir,tuple(a.seeds),a.quick)
