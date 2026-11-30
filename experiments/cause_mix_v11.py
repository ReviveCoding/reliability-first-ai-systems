"""C-Mix v11: baseline-shrunk stacking for mixture-shift recovery.

Four feature experts are trained from partial action feedback.  Candidate
stacking weights retain at least half of the bin-only reference.  Cross-fitted
doubly-robust lower bounds choose a mixture-shift challenger; the completed
stacked policy is independently calibrated.  Response/action-context regimes
serve as noninferiority guardrails rather than universal improvement targets.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import interval,write_json
from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v9 as v9

DEV_SEEDS=(1501,1507,1511)
SEEDS=(1601,1607,1613,1621,1627,1637,1657)
FAMILIES=tuple(v9.FEATURE_FAMILIES)
GATES=tuple(v3.GATES)
REGIMES=("mixture_shift","response_shift","action_context_stress")
RISK_LIMIT=.05
COMPLETION_LIMIT=.40


def logged_actions(seed,split,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(hashlib.sha256(split.encode()).hexdigest()[:8],16),11137]))
    a=rng.integers(0,4,n);return a,np.full(n,.25)


def lower(v,alpha=.01):
    v=np.asarray(v,float)
    if len(v)<3:return -np.inf
    return float(v.mean()-student_t.ppf(1-alpha,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))


def candidate_weights():
    out=[]
    unit=np.eye(4)
    out.append(("B",np.array([1.,0,0,0.])))
    for wb in (.9,.7,.5):
        for j,name in enumerate(FAMILIES[1:],1):
            w=np.zeros(4);w[0]=wb;w[j]=1-wb;out.append((f"B{wb:g}_{name}",w))
    out.extend([
        ("B50_D25_BD25",np.array([.5,.25,.25,0.])),
        ("B50_BD25_A25",np.array([.5,0,.25,.25])),
        ("B50_equal",np.array([.5,1/6,1/6,1/6])),
        ("B70_equal",np.array([.7,.1,.1,.1])),
    ])
    return out

WEIGHTS=tuple(candidate_weights())


def stack_predictions(preds,weights):
    p=sum(weights[i]*preds[FAMILIES[i]][0] for i in range(4));c=sum(weights[i]*preds[FAMILIES[i]][1] for i in range(4))
    return p,c


def policy(p,c):return v9.policy_from_pred(p,c,False)


def fit_models(features,actions,outcomes):return {f:v9.fit_family(features[f],actions,outcomes) for f in FAMILIES}

def predict_models(models,features):return {f:v9.predict_family(models[f],features[f]) for f in FAMILIES}


def select_weight(seed,features_adapt,features_sel,actions_adapt,actions_sel,prop_sel,out_adapt,out_sel,folds=5):
    n=len(actions_sel);rng=np.random.default_rng(seed+551);perm=rng.permutation(n);chunks=np.array_split(perm,folds)
    contrib={name:np.empty(n,float) for name,_ in WEIGHTS};full={name:[] for name,_ in WEIGHTS}
    for hold in chunks:
        keep=np.setdiff1d(np.arange(n),hold,assume_unique=True)
        # Fit on adaptation plus selection-training portion.
        feats={f:np.concatenate((features_adapt[f],features_sel[f][keep])) for f in FAMILIES}
        acts=np.concatenate((actions_adapt,actions_sel[keep]));outs={k:np.concatenate((out_adapt[k],out_sel[k][keep]),axis=0) for k in out_adapt}
        mods=fit_models(feats,acts,outs);pr=predict_models(mods,{f:features_sel[f][hold] for f in FAMILIES})
        for name,w in WEIGHTS:
            p,c=stack_predictions(pr,w);pol=policy(p,c);contrib[name][hold]=v9.dr_contributions(pol,p,c,actions_sel[hold],prop_sel[hold],{k:out_sel[k][hold] for k in out_sel});full[name].append(float(v9.selected_outcomes(pol,{k:out_sel[k][hold] for k in out_sel})["utility"].mean()))
    b=contrib["B"];records=[]
    for order,(name,w) in enumerate(WEIGHTS):
        d=contrib[name]-b;l=lower(d,.01);records.append({"name":name,"weights":w.tolist(),"mean_dr":float(contrib[name].mean()),"lower_vs_B":l,"fullinfo":float(np.mean(full[name])),"order":order})
    good=[r for r in records if r["name"]=="B" or r["lower_vs_B"]>.005]
    chosen=max(good,key=lambda r:(r["lower_vs_B"] if r["name"]!="B" else 0.,r["mean_dr"],-r["order"]))
    return chosen,records


def final_models(features_adapt,features_sel,actions_adapt,actions_sel,out_adapt,out_sel):
    feats={f:np.concatenate((features_adapt[f],features_sel[f])) for f in FAMILIES};acts=np.concatenate((actions_adapt,actions_sel));outs={k:np.concatenate((out_adapt[k],out_sel[k]),axis=0) for k in out_adapt}
    return fit_models(feats,acts,outs)


def run(output_dir="results/c_mix",seeds=SEEDS,quick=False):
    out=Path(output_dir)
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"adapt":400,"selection":700,"calibration":700,"utility":700,"test":1600} if quick else {"adapt":3000,"selection":7500,"calibration":4000,"utility":4000,"test":12000}
    protocol={"experiment":"C_Mix_v11","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"tier":"medium","regimes":list(REGIMES),"gates":list(GATES),"sizes":sizes,"weights":[{"name":n,"weights":w.tolist()} for n,w in WEIGHTS],"risk_limit":RISK_LIMIT,"completion_floor":COMPLETION_LIMIT,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json",protocol);rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        for regime in REGIMES:
            prior,response,factors=v3.regime_settings(regime);roots={s:old.sample_roots(seed,f"v11mix:{regime}:{s}",n,prior) for s,n in sizes.items()}
            feats={s:v9.diagnostic_features(roots[s],"medium",s)[0] for s in roots};a_ad,p_ad=logged_actions(seed,f"{regime}:adapt",sizes["adapt"]);a_sel,p_sel=logged_actions(seed,f"{regime}:selection",sizes["selection"])
            for gate in GATES:
                direct={s:v3.rollout(roots[s],response,factors,gate,seed,f"v11mix:{regime}:{gate}:{s}") for s in roots};outs={s:v9.extend_with_preview(roots[s],direct[s],gate) for s in roots}
                chosen,recs=select_weight(seed,feats["adapt"],feats["selection"],a_ad,a_sel,p_sel,outs["adapt"],outs["selection"],3 if quick else 5)
                mods=final_models(feats["adapt"],feats["selection"],a_ad,a_sel,outs["adapt"],outs["selection"]);weight=np.array(chosen["weights"])
                policies={}
                for split in ("calibration","utility","test"):
                    pr=predict_models(mods,feats[split]);pb,cb=pr["B"];ps,cs=stack_predictions(pr,weight);policies[split]={"bin":policy(pb,cb),"stack":policy(ps,cs)}
                alpha=.02/2;certs={m:v9.cert(policies["calibration"][m],outs["calibration"],alpha) for m in ("bin","stack")}
                util={m:v9.metrics(policies["utility"][m],outs["utility"]) for m in ("bin","stack")};gain=util["stack"]["utility"]-util["bin"]["utility"]
                # If challenger is uncertified or has no positive utility evidence, deploy B.
                challenger_ok=certs["stack"]["passed"] and gain>0
                deployed="stack" if challenger_ok else "bin"
                for method,key in (("bin_only","bin"),("stacked_candidate","stack"),("deployed",deployed)):
                    met=v9.metrics(policies["test"][key],outs["test"]);rows.append({"seed":seed,"regime":regime,"gate":gate,"method":method,"selected_weight":chosen["name"],"direct_certified":certs[key]["passed"],"deployed_key":deployed,**met,"utility_selection_gain":gain})
                    oo=v9.selected_outcomes(policies["test"][key],outs["test"])
                    for i,r in enumerate(roots["test"]):raw.append({"seed":seed,"regime":regime,"gate":gate,"method":method,"root_id":r.root_id,"bin_id":r.bin_id,"cause_eval_only":r.cause,"action":int(policies["test"][key][i]),"safe_completion":int(oo["safe"][i]),"harm":int(oo["harm"][i]),"cost":float(oo["cost"][i]),"stop":int(oo["stop"][i]),"selected_weight":chosen["name"]})
                audits.append({"seed":seed,"regime":regime,"gate":gate,"selected":chosen,"candidate_records":recs,"certificates":certs,"utility":util,"deployed":deployed})
                print(json.dumps({"experiment":"C_Mix_v11","seed":seed,"regime":regime,"gate":gate,"weight":chosen["name"],"deployed":deployed}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={};comparisons={}
    for regime in REGIMES:
        summary[regime]={};comparisons[regime]={}
        for gate in GATES:
            summary[regime][gate]={};sub=[r for r in rows if r["regime"]==regime and r["gate"]==gate]
            for m in ("bin_only","stacked_candidate","deployed"):
                rr=[r for r in sub if r["method"]==m];summary[regime][gate][m]={k:interval([x[k] for x in rr]) for k in ("utility","safe_completion","harm","cost","stop_fraction")};summary[regime][gate][m]["certified_seeds"]=sum(x["direct_certified"] for x in rr);summary[regime][gate][m]["weight_counts"]=dict(Counter(x["selected_weight"] for x in rr))
            b={x["seed"]:x for x in sub if x["method"]=="bin_only"};c={x["seed"]:x for x in sub if x["method"]=="stacked_candidate"};comparisons[regime][gate]={k:interval([c[s][k]-b[s][k] for s in seeds]) for k in ("utility","safe_completion","harm","cost","stop_fraction")}
    primary=[];guard=[]
    for gate in GATES:
        d=comparisons["mixture_shift"][gate];cert=summary["mixture_shift"][gate]["stacked_candidate"]["certified_seeds"];primary.append({"gate":gate,"certified":cert,"utility_gain":d["utility"]["mean"],"completion_gain":d["safe_completion"]["mean"],"harm_change":d["harm"]["mean"]})
    for regime in ("response_shift","action_context_stress"):
        for gate in GATES:
            d=comparisons[regime][gate];guard.append({"regime":regime,"gate":gate,"utility_change":d["utility"]["mean"],"completion_change":d["safe_completion"]["mean"],"harm_change":d["harm"]["mean"]})
    promoted=all(p["certified"]==len(seeds) and p["utility_gain"]>=.02 and p["completion_gain"]>=.03 and p["harm_change"]<=.002 for p in primary) and all(g["utility_change"]>=-.005 and g["completion_change"]>=-.01 and g["harm_change"]<=.002 for g in guard)
    status="PROMOTED" if promoted else ("CERTIFIED_MODEST_GAIN" if any(p["certified"]>=6 and p["utility_gain"]>0 for p in primary) else "CERTIFIED_NO_GAIN")
    result={"experiment":"C_Mix_v11","protocol":protocol,"summary":summary,"comparisons":comparisons,"audit":audits,"promotion":{"status":status,"primary":primary,"guardrails":guard},"elapsed_seconds":time.perf_counter()-start,"limitations":["Controlled synthetic recovery sandbox.","Diagnostic features are noisy simulator-generated observables; hidden cause is used only for evaluation.","Stacked policy, not individual experts, is independently certified."]}
    write_json(out/"summary.json",result);return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",default="results/c_mix");ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true");a=ap.parse_args();run(a.output_dir,tuple(a.seeds),a.quick)
