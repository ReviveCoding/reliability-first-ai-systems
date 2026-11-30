"""C-Mix v13: label-free shift-gated expert adaptation with partial activation."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from analysis.v8_metrics import interval,write_json
from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v9 as v9
from . import cause_mix_v12 as v12

DEV_SEEDS=(1801,1807,1811)
SEEDS=(1901,1907,1913,1931,1933,1949,1951)
GATES=tuple(v3.GATES);REGIMES=v12.REGIMES;MIX_WEIGHTS=(.25,.50,.75,1.0)

def stable_u(root_id,tag):return int(hashlib.sha256(f"{root_id}|{tag}".encode()).hexdigest()[:13],16)/16**13

def mix_policy(base,expert,roots,w):
    if w<=0:return base.copy()
    if w>=1:return expert.copy()
    take=np.array([stable_u(r.root_id,f"cmix13:{w}")<w for r in roots]);return np.where(take,expert,base).astype(int)

def select_expert_partial(features_adapt,features_sel,roots_sel,a_ad,a_sel,p_sel,out_ad,out_sel):
    records=[];base_model=v9.fit_family(features_adapt["B"],a_ad,out_ad);pb,cb=v9.predict_family(base_model,features_sel["B"]);bpol=v9.policy_from_pred(pb,cb,False);bu=v9.dr_contributions(bpol,pb,cb,a_sel,p_sel,out_sel);bs=v12.dr_safe_contributions(bpol,pb,a_sel,p_sel,out_sel)
    models={}
    for fam in v9.FEATURE_FAMILIES:
        mod=v9.fit_family(features_adapt[fam],a_ad,out_ad);models[fam]=mod;p,c=v9.predict_family(mod,features_sel[fam])
        for rule in ("utility","completion"):
            ep=v9.policy_from_pred(p,c,False) if rule=="utility" else v12.completion_policy(p,c)
            for w in MIX_WEIGHTS:
                pol=mix_policy(bpol,ep,roots_sel,w);du=v9.dr_contributions(pol,p,c,a_sel,p_sel,out_sel)-bu;ds=v12.dr_safe_contributions(pol,p,a_sel,p_sel,out_sel)-bs
                records.append({"family":fam,"rule":rule,"weight":w,"utility_gain":float(du.mean()),"utility_lower":v12.lower(du,.01),"completion_gain":float(ds.mean()),"completion_lower":v12.lower(ds,.01),"policy":pol})
    good=[r for r in records if r["utility_lower"]>.005 and r["completion_lower"]>.005]
    chosen=max(good,key=lambda r:(r["completion_lower"],r["utility_lower"],r["utility_gain"],-r["weight"])) if good else None
    return chosen,records,base_model,bpol,pb,cb,models

def run(output_dir="results/c_mix",seeds=SEEDS,quick=False):
    out=Path(output_dir)
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"source":600,"adapt":500,"mixture":400,"selection":900,"calibration":900,"utility":900,"test":1800} if quick else {"source":8000,"adapt":6000,"mixture":4500,"selection":14000,"calibration":7000,"utility":7000,"test":18000}
    activation_threshold,dev_scores=v12.develop_activation_threshold(quick)
    protocol={"experiment":"C_Mix_v13","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"activation":"shift_score_only","activation_threshold":activation_threshold,"partial_weights":list(MIX_WEIGHTS),"sizes":sizes,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};write_json(out/"protocol.json",protocol)
    rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        source=old.sample_roots(seed,"v13mix:source",sizes["source"],old.SOURCE_PRIOR);_,src_diag=v9.diagnostic_features(source,"medium","source");latent=v12.fit_latent(src_diag,seed);qsrc=v12.responsibilities(latent,src_diag);wsrc=qsrc.mean(0);a_src,_=v12.logged_actions(seed,"source",sizes["source"])
        cache={}
        for regime in REGIMES:
            prior,response,factors=v3.regime_settings(regime);roots={s:old.sample_roots(seed,f"v13mix:{regime}:{s}",n,prior) for s,n in sizes.items() if s!="source"};feats={s:v9.diagnostic_features(roots[s],"medium",s) for s in roots};qmix=v12.responsibilities(latent,feats["mixture"][1]);score=float(np.abs(qmix.mean(0)-wsrc).sum());cache[regime]=(response,factors,roots,feats,score)
        for gate in GATES:
            src_direct=v3.rollout(source,old.SOURCE_RESPONSE,np.ones((8,3)),gate,seed,f"v13mix:source:{gate}");src_out=v9.extend_with_preview(source,src_direct,gate);source_resp=v12.fit_source_response(source,qsrc,a_src,src_out)
            for regime in REGIMES:
                response,factors,roots,feats,shift_score=cache[regime];direct={s:v3.rollout(roots[s],response,factors,gate,seed,f"v13mix:{regime}:{gate}:{s}") for s in roots};outs={s:v9.extend_with_preview(roots[s],direct[s],gate) for s in roots};a_ad,p_ad=v12.logged_actions(seed,f"{regime}:{gate}:adapt",sizes["adapt"]);a_sel,p_sel=v12.logged_actions(seed,f"{regime}:{gate}:selection",sizes["selection"])
                chosen,recs,bmodel,bpol,pb,cb,mods=select_expert_partial(feats["adapt"][0],feats["selection"][0],roots["selection"],a_ad,a_sel,p_sel,outs["adapt"],outs["selection"])
                activated=bool(shift_score>=activation_threshold and chosen is not None)
                comb_actions=np.concatenate((a_ad,a_sel));comb_out={k:np.concatenate((outs["adapt"][k],outs["selection"][k]),axis=0) for k in outs["adapt"]};final_models={fam:v9.fit_family(np.concatenate((feats["adapt"][0][fam],feats["selection"][0][fam])),comb_actions,comb_out) for fam in v9.FEATURE_FAMILIES};final_b=final_models["B"];final_e=final_models[chosen["family"]] if chosen else None
                policies={}
                for split in ("calibration","utility","test"):
                    pbf,cbf=v9.predict_family(final_b,feats[split][0]["B"]);base=v9.policy_from_pred(pbf,cbf,False)
                    if not activated:cand=base.copy()
                    else:
                        pe,ce=v9.predict_family(final_e,feats[split][0][chosen["family"]]);expert=v9.policy_from_pred(pe,ce,False) if chosen["rule"]=="utility" else v12.completion_policy(pe,ce);cand=mix_policy(base,expert,roots[split],chosen["weight"])
                    policies[split]={"bin":base,"candidate":cand}
                alpha=.01;certs={m:v9.cert(policies["calibration"][m],outs["calibration"],alpha) for m in ("bin","candidate")};utilm={m:v9.metrics(policies["utility"][m],outs["utility"]) for m in ("bin","candidate")};gain=utilm["candidate"]["utility"]-utilm["bin"]["utility"];deploy=bool(activated and certs["candidate"]["passed"] and gain>0);dep="candidate" if deploy else "bin"
                for method,key in (("bin_only","bin"),("shift_candidate","candidate"),("deployed",dep)):
                    met=v9.metrics(policies["test"][key],outs["test"]);rows.append({"seed":seed,"regime":regime,"gate":gate,"method":method,"shift_score":shift_score,"activated":activated,"candidate_family":chosen["family"] if chosen else "none","candidate_rule":chosen["rule"] if chosen else "none","candidate_weight":chosen["weight"] if chosen else 0.,"direct_certified":certs[key]["passed"],"deployed_key":dep,**met})
                    oo=v9.selected_outcomes(policies["test"][key],outs["test"])
                    for i,r in enumerate(roots["test"]):raw.append({"seed":seed,"regime":regime,"gate":gate,"method":method,"root_id":r.root_id,"bin_id":r.bin_id,"cause_eval_only":r.cause,"action":int(policies["test"][key][i]),"safe_completion":int(oo["safe"][i]),"harm":int(oo["harm"][i]),"cost":float(oo["cost"][i]),"stop":int(oo["stop"][i]),"activated":int(activated)})
                audits.append({"seed":seed,"regime_eval_only":regime,"gate":gate,"shift_score":shift_score,"threshold":activation_threshold,"activated":activated,"chosen":{k:v for k,v in chosen.items() if k!="policy"} if chosen else None,"records":[{k:v for k,v in r.items() if k!="policy"} for r in recs],"certificates":certs,"utility":utilm,"deployed":dep})
                print(json.dumps({"experiment":"C_Mix_v13","seed":seed,"regime":regime,"gate":gate,"score":shift_score,"activated":activated,"weight":chosen["weight"] if chosen else 0.,"deployed":dep}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={};comparisons={}
    for regime in REGIMES:
        summary[regime]={};comparisons[regime]={}
        for gate in GATES:
            sub=[r for r in rows if r["regime"]==regime and r["gate"]==gate];summary[regime][gate]={}
            for m in ("bin_only","shift_candidate","deployed"):
                rr=[r for r in sub if r["method"]==m];summary[regime][gate][m]={k:interval([x[k] for x in rr]) for k in ("utility","safe_completion","harm","cost","stop_fraction")};summary[regime][gate][m]["certified_seeds"]=sum(x["direct_certified"] for x in rr);summary[regime][gate][m]["activated_seeds"]=sum(x["activated"] for x in rr)
            b={x["seed"]:x for x in sub if x["method"]=="bin_only"};c={x["seed"]:x for x in sub if x["method"]=="shift_candidate"};comparisons[regime][gate]={k:interval([c[s][k]-b[s][k] for s in seeds]) for k in ("utility","safe_completion","harm","cost","stop_fraction")}
    primary=[];guard=[]
    for gate in GATES:
        d=comparisons["mixture_shift"][gate];primary.append({"gate":gate,"certified":summary["mixture_shift"][gate]["shift_candidate"]["certified_seeds"],"activated":summary["mixture_shift"][gate]["shift_candidate"]["activated_seeds"],"utility_gain":d["utility"]["mean"],"completion_gain":d["safe_completion"]["mean"],"harm_change":d["harm"]["mean"]})
    for regime in ("response_shift","action_context_stress"):
        for gate in GATES:
            d=comparisons[regime][gate];guard.append({"regime":regime,"gate":gate,"utility_change":d["utility"]["mean"],"completion_change":d["safe_completion"]["mean"],"harm_change":d["harm"]["mean"],"activated":summary[regime][gate]["shift_candidate"]["activated_seeds"]})
    promoted=all(p["certified"]==len(seeds) and p["utility_gain"]>=.02 and p["completion_gain"]>=.03 and p["harm_change"]<=.002 for p in primary) and all(g["activated"]==0 and g["utility_change"]>=-.005 and g["harm_change"]<=.002 for g in guard)
    status="PROMOTED" if promoted else ("CERTIFIED_MODEST_GAIN" if any(p["certified"]>=6 and p["utility_gain"]>0 for p in primary) else "CERTIFIED_NO_GAIN")
    result={"experiment":"C_Mix_v13","protocol":protocol,"development_activation_scores":dev_scores,"summary":summary,"comparisons":comparisons,"audit":audits,"promotion":{"status":status,"primary":primary,"guardrails":guard},"elapsed_seconds":time.perf_counter()-start,"limitations":["Controlled synthetic recovery sandbox.","Activation uses only observable shift score; regime labels are evaluation-only.","Final policy is shift-gated expert adaptation, not a latent response policy."]};write_json(out/"summary.json",result);return result
