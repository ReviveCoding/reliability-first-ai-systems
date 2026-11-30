"""ABC v13: risk-matched allocator evaluation with safety deployment separated from scientific promotion."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from analysis.v8_metrics import interval,write_json
from . import box_correction_v6 as v6
from . import box_correction_v8 as v8
from . import box_correction_v12 as v12

DEV_SEEDS=(1801,1807,1811)
SEEDS=(1901,1907,1913,1931,1933,1949,1951)
METHODS=("scalar","per_edge","allocator_candidate","safety_deployed","science_deployed")
TARGET_RISK=.05

def lambda_frontier(data,u,grid,target=TARGET_RISK):
    vals=[]
    for lam in grid:
        ev=v6.evaluate(data,u,float(lam));vals.append({"lambda":float(lam),"risk":float(ev["risk"].mean()),"excess":float(ev["excess"].mean()),"f1":float(ev["f1"].mean())})
    good=[z for z in vals if z["risk"]<=target]
    ch=max(good,key=lambda z:(z["lambda"],-z["excess"])) if good else min(vals,key=lambda z:(z["risk"],z["excess"]))
    return ch,vals

def run(root=".",seeds=SEEDS,quick=False,output=None):
    root=Path(root);out=Path(output) if output else root/"full_v13"/"results"/"abc"
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    sizes={"head_train":1200,"lambda_dev":1200,"risk_train":3000,"probcal":1200,"selection":1500,"policy_cal":2200,"utility":1500,"test":2200} if quick else {"head_train":8000,"lambda_dev":9000,"risk_train":50000,"probcal":12000,"selection":18000,"policy_cal":30000,"utility":18000,"test":35000}
    protocol={"experiment":"ABC_v13","development_seeds":list(DEV_SEEDS),"confirmation_seeds":list(seeds),"target_risk":TARGET_RISK,"sizes":sizes,"actions":v12.ACTIONS.tolist(),"budgets":list(v12.BUDGETS),"safety_deployment_rule":"deploy if certified and positive utility; practical thresholds only affect scientific promotion","source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};write_json(out/"protocol.json",protocol)
    rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        data={s:v8.generate(n,seed,f"v13:{s}") for s,n in sizes.items()};heads=v8.fit_heads(data["head_train"]);us={s:v8.predict_head(d,heads,"scalar") for s,d in data.items()};ue={s:v8.predict_head(d,heads,"per_edge") for s,d in data.items()};grid=np.linspace(.35,.9,23)
        sch,sfront=lambda_frontier(data["lambda_dev"],us["lambda_dev"],grid);ech,efront=lambda_frontier(data["lambda_dev"],ue["lambda_dev"],grid);ls=sch["lambda"];le=ech["lambda"]
        models=v12.fit_models(data["risk_train"],data["probcal"],us["risk_train"],ue["risk_train"],us["probcal"],ue["probcal"],ls,le)
        sr,sg=v12.model_scores(models,data["selection"],us["selection"],ue["selection"],ls,le);dev=[]
        for b in v12.BUDGETS:
            m,st=v12.chunk_stability(data["selection"],us["selection"],ue["selection"],ls,le,sr,sg,b)
            feas=m["incremental"]<=.0035 and (m["incremental"]-m["rescue"])<=.0015 and st["max_chunk_incremental"]<=.0055
            dev.append({"budget":b,"feasible":bool(feas),"metrics":m,"stability":st})
        good=[d for d in dev if d["feasible"]]
        chosen=max(good,key=lambda d:(d["stability"]["excess_q20"],d["stability"]["f1_q20"],d["metrics"]["positive_object_fraction"],-d["budget"])) if good else {"budget":0.,"feasible":False,"metrics":{},"stability":{}}
        cr,cg=v12.model_scores(models,data["policy_cal"],us["policy_cal"],ue["policy_cal"],ls,le);ca=v12.allocate(cr,cg,chosen["budget"]) if chosen["budget"]>0 else np.zeros(data["policy_cal"]["gt"].shape[:2],np.int8);co=v12.evaluate_actions(data["policy_cal"],us["policy_cal"],ue["policy_cal"],ls,le,ca);alpha=.02/6;cert={"passed":True,"reference_only":True} if chosen["budget"]<=0 else v12.certificate(co,alpha)
        ur,ug=v12.model_scores(models,data["utility"],us["utility"],ue["utility"],ls,le);ua=v12.allocate(ur,ug,chosen["budget"]) if chosen["budget"]>0 else np.zeros(data["utility"]["gt"].shape[:2],np.int8);uo=v12.evaluate_actions(data["utility"],us["utility"],ue["utility"],ls,le,ua);ub=v12.evaluate_actions(data["utility"],us["utility"],ue["utility"],ls,le,np.zeros_like(ua))
        ugain={"excess_reduction":float((np.mean(ub["excess"])-np.mean(uo["excess"]))/np.mean(ub["excess"])),"absolute_excess_reduction":float(np.mean(ub["excess"])-np.mean(uo["excess"])),"f1_relative_gain":float((np.mean(uo["f1"])-np.mean(ub["f1"]))/np.mean(ub["f1"])),"risk_change":float(np.mean(uo["risk"])-np.mean(ub["risk"]))}
        safety_ok=bool(cert["passed"] and ugain["absolute_excess_reduction"]>0 and ugain["f1_relative_gain"]>0);science_ok=bool(safety_ok and ugain["excess_reduction"]>=.07 and ugain["f1_relative_gain"]>=.015)
        tr,tg=v12.model_scores(models,data["test"],us["test"],ue["test"],ls,le);alloc=v12.allocate(tr,tg,chosen["budget"]) if chosen["budget"]>0 else np.zeros(data["test"]["gt"].shape[:2],np.int8);zero=np.zeros_like(alloc);full=np.full_like(alloc,len(v12.ACTIONS)-1)
        amap={"scalar":zero,"per_edge":full,"allocator_candidate":alloc,"safety_deployed":alloc if safety_ok else zero,"science_deployed":alloc if science_ok else zero};tm={}
        for method,acts in amap.items():
            o=v12.evaluate_actions(data["test"],us["test"],ue["test"],ls,le,acts);m=v12.metric(o);c={"passed":True} if method=="scalar" else v12.certificate(o,alpha)
            rows.append({"seed":seed,"method":method,"budget":chosen["budget"],"lambda_scalar":ls,"lambda_edge":le,"calibration_certified":bool(cert["passed"] if method!="scalar" else True),"test_reconfirmed":bool(c.get("passed",False)),**m});tm[method]={**m,"certificate":c}
            for i,rid in enumerate(data["test"]["root_id"]):raw.append({"seed":seed,"method":method,"root_id":rid,"risk":int(o["risk"][i]),"incremental_failure":int(o["incremental"][i]),"rescue":int(o["rescue"][i]),"f1":float(o["f1"][i]),"excess":float(o["excess"][i]),"mean_alpha":float(np.mean(o["alpha"][i]))})
        b=tm["scalar"];r=tm["allocator_candidate"]
        tgain={"excess_reduction":float((b["excess"]-r["excess"])/b["excess"]),"absolute_excess_reduction":float(b["excess"]-r["excess"]),"f1_relative_gain":float((r["f1"]-b["f1"])/b["f1"]),"risk_change":float(r["risk"]-b["risk"]),"rescue_ratio":float(r["rescue"]/max(r["incremental"],1e-12))}
        science_pass=bool(cert["passed"] and r["certificate"].get("passed",False) and tgain["excess_reduction"]>=.07 and tgain["f1_relative_gain"]>=.015 and r["rescue"]>r["incremental"])
        audits.append({"seed":seed,"scalar_frontier":sfront,"edge_frontier":efront,"selected_scalar":sch,"selected_edge":ech,"development":dev,"selected":chosen,"model_diagnostics":models.diag,"calibration_certificate":cert,"utility_gain":ugain,"test_gain":tgain,"test_certificate":r["certificate"],"safety_deployed":safety_ok,"science_promoted_seed":science_pass})
        print(json.dumps({"experiment":"ABC_v13","seed":seed,"ls":ls,"budget":chosen["budget"],"cert":cert["passed"],"science":science_pass}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    summary={m:{k:interval([r[k] for r in rows if r["method"]==m]) for k in ("risk","incremental","rescue","f1","excess","use","mean_alpha")} for m in METHODS};base={r["seed"]:r for r in rows if r["method"]=="scalar"};cur={r["seed"]:r for r in rows if r["method"]=="allocator_candidate"};comp={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("risk","incremental","rescue","f1","excess","use","mean_alpha")}
    science_count=sum(a["science_promoted_seed"] for a in audits);cal_count=sum(a["calibration_certificate"]["passed"] for a in audits);test_count=sum(a["test_certificate"].get("passed",False) for a in audits);safety_count=sum(a["safety_deployed"] for a in audits)
    status="PROMOTED" if science_count>=6 and cal_count==len(seeds) and test_count==len(seeds) else ("CERTIFIED_MODEST_GAIN" if cal_count==len(seeds) and safety_count==len(seeds) else "UNCERTIFIED")
    result={"experiment":"ABC_v13","protocol":protocol,"summary":summary,"comparison":comp,"audit":audits,"promotion":{"status":status,"science_promoted_seeds":science_count,"calibration_certified_seeds":cal_count,"test_reconfirmed_seeds":test_count,"safety_deployed_seeds":safety_count},"elapsed_seconds":time.perf_counter()-start,"limitations":["Synthetic fixed-correspondence geometry.","Safety deployment and scientific promotion are reported separately.","External proposal headroom is audited separately."]};write_json(out/"summary.json",result);return result
