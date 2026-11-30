"""C v10: cross-fitted feature-bank selection and reversible recovery.

The primary analysis uses the medium diagnostic tier.  Each adaptation or
selection root logs one of four plans.  A five-fold DR selector chooses among
B/D/BD/A feature families.  A reversible plan performs preview, temporary
execution, post-condition checking, rollback, and at most one retry.  Final
certification uses newly executed root outcomes.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,time
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import interval,write_json
from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v7 as v7
from . import cause_recovery_v9 as v9

SEEDS=(1409,1423,1433,1447,1451)
REGIMES=tuple(v3.REGIMES)
GATES=tuple(v3.GATES)
FAMILIES=tuple(v9.FEATURE_FAMILIES)
METHODS=("bin_only_direct","legacy_bank_direct","crossfit_bank_direct","bin_only_reversible","legacy_bank_reversible","crossfit_bank_reversible","fullinfo_reversible_diag")
RISK_LIMIT=.05
COMPLETION_LIMIT=.40
FAMILY_GAIN=.005
PREVIEW_COST=.08
TEMP_COST=.04
CHECK_COST=.06
ROLLBACK_COST=.08


def reversible_outcomes(roots,direct,gate):
    """Add a fifth? no: fourth plan is reversible preview/retry.

    The plan never receives the hidden cause as an input.  The simulator uses
    cause to generate noisy preview and post-check evidence, as it would for any
    synthetic observation model.
    """
    n=len(roots);success=np.zeros((n,4),np.int8);harm=np.zeros((n,4),np.int8);cost=np.zeros((n,4),float)
    success[:,:3]=direct["success"];harm[:,:3]=direct["harm"];cost[:,:3]=old.COSTS[:3]
    preview_acc={"perfect":.90,"uniform_error":.82,"difficulty_correlated":.72}[gate]
    check_acc={"perfect":.99,"uniform_error":.92,"difficulty_correlated":.78}[gate]
    rollback_acc={"perfect":.995,"uniform_error":.96,"difficulty_correlated":.88}[gate]
    retry_acc={"perfect":.90,"uniform_error":.80,"difficulty_correlated":.68}[gate]
    for i,r in enumerate(roots):
        c=PREVIEW_COST+TEMP_COST+CHECK_COST
        if v7.stable_noise(r.root_id,"v10_preview_unknown")<.06:
            cost[i,3]=PREVIEW_COST;continue
        if v7.stable_noise(r.root_id,"v10_preview_correct")<preview_acc:a1=int(r.cause)
        else:a1=int((r.cause+1+int(v7.stable_noise(r.root_id,"v10_preview_alt")>.5))%3)
        s1=int(direct["success"][i,a1]);h1=int(direct["harm"][i,a1]);c+=float(old.COSTS[a1])
        if s1 and not h1:
            success[i,3]=1;cost[i,3]=c;continue
        detect=v7.stable_noise(r.root_id,"v10_postcheck")<check_acc
        if not detect:
            success[i,3]=s1;harm[i,3]=h1;cost[i,3]=c;continue
        # Detected unsafe/failed temporary action: rollback before retry.
        c+=ROLLBACK_COST
        if v7.stable_noise(r.root_id,"v10_rollback")>=rollback_acc:
            harm[i,3]=max(1,h1);cost[i,3]=c;continue
        # A second diagnostic recommendation can retry one recovery action.
        if v7.stable_noise(r.root_id,"v10_retry_correct")<retry_acc:a2=int(r.cause)
        else:a2=int((r.cause+2)%3)
        c+=float(old.COSTS[a2]);success[i,3]=int(direct["success"][i,a2]);harm[i,3]=int(direct["harm"][i,a2]);cost[i,3]=c
    return {"success":success,"harm":harm,"cost":cost}


def concat_outcomes(parts):return {k:np.concatenate([p[k] for p in parts],axis=0) for k in ("success","harm","cost")}


def fit_predict_family(fam,xtrain,atrain,otrain,targets):
    models=v9.fit_family(xtrain,atrain,otrain)
    return models,{name:v9.predict_family(models,x) for name,x in targets.items()}


def crossfit_select(seed,features_adapt,features_sel,actions_adapt,actions_sel,prop_adapt,prop_sel,out_adapt,out_sel,allow_reversible,folds=5):
    n=len(actions_sel);rng=np.random.default_rng(np.random.SeedSequence([seed,101011,1 if allow_reversible else 0]));order=rng.permutation(n);fold_ids=np.empty(n,int)
    for j,idx in enumerate(np.array_split(order,folds)):fold_ids[idx]=j
    contrib={f:np.empty(n,float) for f in FAMILIES};full={f:[] for f in FAMILIES}
    for fold in range(folds):
        tr=fold_ids!=fold;va=~tr
        for fam in FAMILIES:
            xtr=np.concatenate([features_adapt[fam],features_sel[fam][tr]])
            atr=np.concatenate([actions_adapt,actions_sel[tr]]);ptr=np.concatenate([prop_adapt,prop_sel[tr]])
            otr=concat_outcomes([out_adapt,{k:v[tr] for k,v in out_sel.items()}])
            models=v9.fit_family(xtr,atr,otr);prob,cost=v9.predict_family(models,features_sel[fam][va]);pol=v9.policy_from_pred(prob,cost,allow_reversible)
            contrib[fam][va]=v9.dr_contributions(pol,prob,cost,actions_sel[va],prop_sel[va],{k:v[va] for k,v in out_sel.items()})
            full[fam].append(float(v9.selected_outcomes(pol,{k:v[va] for k,v in out_sel.items()})["utility"].mean()))
    base=contrib["B"];candidates=[("B",-np.inf,0)];details={"B":{"mean":float(base.mean()),"fullinfo":float(np.mean(full["B"]))}}
    for idx,fam in enumerate(FAMILIES[1:],1):
        diff=contrib[fam]-base;l=v9.one_sided_lower(diff);details[fam]={"mean":float(contrib[fam].mean()),"fullinfo":float(np.mean(full[fam])),"lower_vs_B":l}
        if l>FAMILY_GAIN:candidates.append((fam,l,-idx))
    chosen=max(candidates,key=lambda z:(z[1],z[2]))[0]
    return chosen,details


def legacy_select(features_adapt,features_sel,actions_adapt,actions_sel,prop_sel,out_adapt,out_sel,allow_reversible):
    # Fit once on adaptation data and reuse the v9 two-independent-half rule.
    families={}
    mid=len(actions_sel)//2
    for fam in FAMILIES:
        models=v9.fit_family(features_adapt[fam],actions_adapt,out_adapt)
        families[fam]={"selection1":v9.predict_family(models,features_sel[fam][:mid]),"selection2":v9.predict_family(models,features_sel[fam][mid:])}
    sel1=({f:x[:mid] for f,x in features_sel.items()},actions_sel[:mid],prop_sel[:mid],{k:v[:mid] for k,v in out_sel.items()})
    sel2=({f:x[mid:] for f,x in features_sel.items()},actions_sel[mid:],prop_sel[mid:],{k:v[mid:] for k,v in out_sel.items()})
    return v9.select_stable(families,sel1,sel2,allow_reversible)


def fullinfo_family(features_adapt,features_sel,actions_adapt,out_adapt,out_sel,allow_reversible):
    scores={}
    for fam in FAMILIES:
        models=v9.fit_family(features_adapt[fam],actions_adapt,out_adapt);p,c=v9.predict_family(models,features_sel[fam]);pol=v9.policy_from_pred(p,c,allow_reversible);scores[fam]=float(v9.selected_outcomes(pol,out_sel)["utility"].mean())
    return max(FAMILIES,key=lambda f:(scores[f],-FAMILIES.index(f))),scores


def final_family_model(fam,features_adapt,features_sel,actions_adapt,actions_sel,out_adapt,out_sel):
    x=np.concatenate([features_adapt[fam],features_sel[fam]]);a=np.concatenate([actions_adapt,actions_sel]);o=concat_outcomes([out_adapt,out_sel]);return v9.fit_family(x,a,o)


def run(output_dir="results/c",seeds=SEEDS,quick=False,regimes=None):
    out=Path(output_dir);regimes=tuple(REGIMES if regimes is None else regimes)
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"source":800,"adapt":400,"selection":1000,"calibration":500,"test":1200} if quick else {"source":3000,"adapt":1500,"selection":5000,"calibration":2000,"test":8000}
    protocol={"experiment":"C_v10","seeds":list(seeds),"tier":"medium","regimes":list(regimes),"gates":list(GATES),"sizes":sizes,"methods":list(METHODS),"families":list(FAMILIES),"selector":"five-fold cross-fitted DR lower bound > 0.005","reversible_plan":"preview -> temporary action -> post-check -> rollback -> one retry","risk_limit":RISK_LIMIT,"completion_floor":COMPLETION_LIMIT,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);rows=[];raw=[];audits=[];started=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        for regime in regimes:
            prior,response,factors=v3.regime_settings(regime)
            roots={s:old.sample_roots(seed,f"v10:{regime}:{s}",n,prior) for s,n in sizes.items()}
            causes={s:np.array([r.cause for r in rr]) for s,rr in roots.items()}
            # Tier audit only; medium is the primary fitted feature tier.
            tier_auc={}
            for tier in ("weak","medium","strong"):
                fa,_=v9.diagnostic_features(roots["adapt"],tier,"adapt");fs,_=v9.diagnostic_features(roots["selection"],tier,"selection")
                tier_auc[tier]={fam:v9.cause_auc(fa[fam],causes["adapt"],fs[fam],causes["selection"]) for fam in FAMILIES}
            feats={s:v9.diagnostic_features(roots[s],"medium",s)[0] for s in roots}
            a_adapt,p_adapt=v9.logged_actions(seed,f"v10:{regime}:adapt",sizes["adapt"]);a_sel,p_sel=v9.logged_actions(seed,f"v10:{regime}:selection",sizes["selection"])
            for gate in GATES:
                direct={s:v3.rollout(roots[s],response,factors,gate,seed,f"v10:{regime}:{gate}:{s}") for s in roots}
                outcomes={s:reversible_outcomes(roots[s],direct[s],gate) for s in roots}
                # Family selection.
                legacy_d,ldet=legacy_select(feats["adapt"],feats["selection"],a_adapt,a_sel,p_sel,outcomes["adapt"],outcomes["selection"],False)
                legacy_r,lrdet=legacy_select(feats["adapt"],feats["selection"],a_adapt,a_sel,p_sel,outcomes["adapt"],outcomes["selection"],True)
                cross_d,cdet=crossfit_select(seed,feats["adapt"],feats["selection"],a_adapt,a_sel,p_adapt,p_sel,outcomes["adapt"],outcomes["selection"],False,3 if quick else 5)
                cross_r,crdet=crossfit_select(seed+7,feats["adapt"],feats["selection"],a_adapt,a_sel,p_adapt,p_sel,outcomes["adapt"],outcomes["selection"],True,3 if quick else 5)
                full_r,full_scores=fullinfo_family(feats["adapt"],feats["selection"],a_adapt,outcomes["adapt"],outcomes["selection"],True)
                methods={"bin_only_direct":("B",False),"legacy_bank_direct":(legacy_d,False),"crossfit_bank_direct":(cross_d,False),"bin_only_reversible":("B",True),"legacy_bank_reversible":(legacy_r,True),"crossfit_bank_reversible":(cross_r,True),"fullinfo_reversible_diag":(full_r,True)}
                policies={}
                for m,(fam,allow) in methods.items():
                    model=final_family_model(fam,feats["adapt"],feats["selection"],a_adapt,a_sel,outcomes["adapt"],outcomes["selection"])
                    policies[m]={}
                    for split in ("calibration","test"):
                        p,c=v9.predict_family(model,feats[split][fam]);pol=v9.policy_from_pred(p,c,allow);policies[m][split]=pol
                alpha=.05/(len(METHODS)*2);certs={m:v9.cert(policies[m]["calibration"],outcomes["calibration"],alpha) for m in METHODS};base_ok=certs["bin_only_direct"]["passed"]
                for m in METHODS:
                    direct_actions=policies[m]["test"];dm=v9.metrics(direct_actions,outcomes["test"])
                    if certs[m]["passed"]:actions=direct_actions;fallback="none";dep=True
                    elif base_ok:actions=policies["bin_only_direct"]["test"];fallback="bin_only_direct";dep=True
                    else:actions=np.full(sizes["test"],4);fallback="stop";dep=False
                    met=v9.metrics(actions,outcomes["test"]);rows.append({"seed":seed,"regime":regime,"gate":gate,"tier":"medium","method":m,"selected_family":methods[m][0],"direct_certified":certs[m]["passed"],"deployed_certified":dep,"fallback":fallback,**met,"direct_utility":dm["utility"],"direct_safe_completion":dm["safe_completion"],"direct_harm":dm["harm"],"harm_upper":certs[m]["harm_upper"],"completion_lower":certs[m]["completion_lower"]})
                    oo=v9.selected_outcomes(actions,outcomes["test"])
                    for i,r in enumerate(roots["test"]):raw.append({"seed":seed,"regime":regime,"gate":gate,"tier":"medium","method":m,"root_id":r.root_id,"bin_id":r.bin_id,"cause_eval_only":r.cause,"action":int(actions[i]),"success":int(oo["success"][i]),"harm":int(oo["harm"][i]),"safe_completion":int(oo["safe"][i]),"cost":float(oo["cost"][i]),"stop":int(oo["stop"][i]),"selected_family":methods[m][0],"fallback":fallback})
                audits.append({"seed":seed,"regime":regime,"gate":gate,"tier_auc":tier_auc,"selected":{"legacy_direct":legacy_d,"legacy_reversible":legacy_r,"crossfit_direct":cross_d,"crossfit_reversible":cross_r,"fullinfo_reversible":full_r},"legacy_details":{"direct":ldet,"reversible":lrdet},"crossfit_details":{"direct":cdet,"reversible":crdet},"fullinfo_scores":full_scores,"certificates":certs})
            print(json.dumps({"experiment":"C_v10","seed":seed,"regime":regime}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    aggregate={};comparisons={}
    for regime in regimes:
        aggregate[regime]={};comparisons[regime]={}
        for gate in GATES:
            sub=[r for r in rows if r["regime"]==regime and r["gate"]==gate];aggregate[regime][gate]={};comparisons[regime][gate]={}
            for m in METHODS:
                rs=[r for r in sub if r["method"]==m];aggregate[regime][gate][m]={k:interval([r[k] for r in rs]) for k in ("utility","safe_completion","harm","cost","stop_fraction")};aggregate[regime][gate][m]["direct_certified_seeds"]=sum(r["direct_certified"] for r in rs);aggregate[regime][gate][m]["selection_counts"]=dict(Counter(r["selected_family"] for r in rs))
            base={r["seed"]:r for r in sub if r["method"]=="bin_only_direct"}
            for m in METHODS[1:]:
                cur={r["seed"]:r for r in sub if r["method"]==m};comparisons[regime][gate][f"{m}_minus_bin"]={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("utility","safe_completion","harm","cost","stop_fraction")}
    # Promotion is evaluated separately for mixture/response and low-recovery.
    primary=[]
    for regime in ("mixture_shift","response_shift"):
        for gate in GATES:
            base=[r for r in rows if r["regime"]==regime and r["gate"]==gate and r["method"]=="bin_only_direct"]
            cur=[r for r in rows if r["regime"]==regime and r["gate"]==gate and r["method"]=="crossfit_bank_direct"]
            if not base or not cur:
                continue
            primary.append({"regime":regime,"gate":gate,"certified":sum(r["direct_certified"] for r in cur),"utility_gain":float(np.mean([c["utility"]-b["utility"] for b,c in zip(base,cur)])),"completion_gain":float(np.mean([c["safe_completion"]-b["safe_completion"] for b,c in zip(base,cur)]))})
    low=[]
    for gate in GATES:
        base=[r for r in rows if r["regime"]=="low_recoverability_stress" and r["gate"]==gate and r["method"]=="bin_only_direct"]
        cur=[r for r in rows if r["regime"]=="low_recoverability_stress" and r["gate"]==gate and r["method"]=="crossfit_bank_reversible"]
        if not base or not cur:
            continue
        low.append({"gate":gate,"certified":sum(r["direct_certified"] for r in cur),"utility_gain":float(np.mean([c["utility"]-b["utility"] for b,c in zip(base,cur)])),"completion":float(np.mean([c["safe_completion"] for c in cur])),"stop_reduction":float(np.mean([b["stop_fraction"]-c["stop_fraction"] for b,c in zip(base,cur)]))})
    promoted_primary=bool(primary) and all(x["certified"]>=4 and x["utility_gain"]>=.02 and x["completion_gain"]>=.03 for x in primary)
    promoted_low=bool(low) and any(x["certified"]>=4 and x["utility_gain"]>=.02 and x["completion"]>=.40 and x["stop_reduction"]>=.20 for x in low)
    status="PROMOTED" if promoted_primary and promoted_low else ("CERTIFIED_NO_GAIN" if any(x["certified"]>=4 for x in primary+low) else "STRUCTURAL_LIMIT")
    result={"experiment":"C_v10","protocol":protocol,"aggregate":aggregate,"comparisons":comparisons,"audit":audits,"promotion":{"status":status,"primary":primary,"low_recoverability":low,"primary_passed":promoted_primary,"low_recovery_passed":promoted_low},"elapsed_seconds":time.perf_counter()-started,"limitations":["Synthetic sandbox; diagnostics and reversible outcomes are simulator-generated.","The full-information method is diagnostic only and not a deployable partial-feedback estimator."]}
    write_json(out/"summary.json",result);return result


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",default="results/c");ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--regimes",nargs="+",default=None);ap.add_argument("--quick",action="store_true");args=ap.parse_args();run(args.output_dir,tuple(args.seeds),args.quick,args.regimes)
