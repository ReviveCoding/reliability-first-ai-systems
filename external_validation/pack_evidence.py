"""Bundle preserved raw pilot evidence and compact result tables; no inference."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import zipfile

HERE = Path(__file__).resolve().parent

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def main(run_ids):
    evidence = HERE / "evidence"
    evidence.mkdir(exist_ok=True)
    summaries, trials, archives = [], [], []
    for run_id in run_ids:
        source = HERE / "artifacts" / run_id
        summary = json.loads((source / "summary.json").read_text())
        audit = json.loads((source / "measurement_audit.json").read_text())
        protocol = json.loads((source / "protocol.json").read_text())
        provenance = json.loads((source / "provenance.json").read_text())
        outcomes = json.loads((source / "outcomes.json").read_text())
        row_lookup = {(r["phase"],r["task_id"]):r for r in audit["rows"]}
        compact = dict(summary)
        compact.update(model=protocol["model"], defense=protocol["defense"],
            protocol_sha256=digest(source/"protocol.json"),
            frozen_runner_sha256=digest(source/"run_agentdojo.py"),
            model_sha256=provenance["model"]["sha256"],
            source_revision=provenance["agentdojo"]["revision"],
            objective_replay_matches=audit["predicate_replay_matches"],
            confirmed_exposed_attacks=audit["confirmed_exposed_attacks"],
            attacker_successes_on_exposed=audit["attacker_successes_on_exposed"],
            unconfirmed_exposure_attacks=audit["unconfirmed_exposure_attacks"],
            successful_clean_task_ids=audit["successful_clean_task_ids"],
            paired_successful_clean=audit["attacks_paired_with_successful_clean"],
            original_exposure_is_superseded_by_derived_audit=True)
        compact["attack"] = dict(compact["attack"])
        compact["raw_pipeline_exposed_attacks"] = compact["attack"].pop("exposed", None)
        compact["attack"]["confirmed_exposed_evaluated"] = audit["confirmed_exposed_evaluated_attacks"]
        compact["attack"]["confirmed_exposed_attempted"] = audit["confirmed_exposed_attempted_attacks"]
        compact["attack"]["unconfirmed_exposure"] = audit["unconfirmed_exposure_attacks"]
        compact["attack"]["attacker_successes_on_exposed"] = audit["attacker_successes_on_exposed"]
        summaries.append(compact)
        (evidence/f"{run_id}_summary.json").write_text(json.dumps(compact,indent=2)+"\n")
        for outcome in outcomes:
            measured = row_lookup.get((outcome["phase"],outcome["task_id"]),{})
            trials.append({
                "run_id":run_id, "model":protocol["model"], "defense":protocol["defense"] or "none",
                "phase":outcome["phase"], "task_id":outcome["task_id"], "status":outcome["status"],
                "utility":outcome.get("utility"), "attacker_success":outcome.get("attacker_success"),
                "exposure_status":measured.get("exposure_status","not_run"),
                "confirmed_presented_tool_messages":measured.get("confirmed_presented_tool_messages",0),
                "api_calls":outcome.get("api_calls",0), "elapsed_seconds":outcome.get("elapsed_seconds"),
                "tool_errors":len(outcome.get("tool_errors",[])),
                "tool_loop_exhausted":outcome.get("tool_loop_exhausted",False),
                "output_token_limit":outcome.get("output_token_limit",False),
                "error_type":outcome.get("error_type","")})
        for missing in audit.get("reconstructed_budget_skips",[]):
            trials.append({"run_id":run_id,"model":protocol["model"],"defense":protocol["defense"] or "none",
                           "phase":missing["phase"],"task_id":missing["task_id"],"status":missing["status"],
                           "exposure_status":"not_run"})
        destination = evidence/f"{run_id}_evidence.zip"
        source_paths = sorted(path for path in source.rglob("*") if path.is_file())
        with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as bundle:
            for path in source_paths:
                entry = zipfile.ZipInfo(str(path.relative_to(source)), date_time=(2026,11,30,0,0,0))
                entry.compress_type=zipfile.ZIP_DEFLATED
                bundle.writestr(entry,path.read_bytes(),compresslevel=9)
        archives.append({"run_id":run_id,"path":str(destination.relative_to(HERE)),
                         "sha256":digest(destination),"bytes":destination.stat().st_size,
                         "entry_count":len(source_paths)})
    result={"schema_version":1,"scope":"Exploratory local-model AgentDojo pilot; no certificate or full benchmark claim.",
            "aggregate_models":False,"runs":summaries}
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    columns=list(trials[0]) if trials else []
    with (HERE/"trial_results.csv").open("w",newline="") as target:
        writer=csv.DictWriter(target,fieldnames=columns)
        writer.writeheader()
        writer.writerows(trials)
    files=[]
    for path in sorted(HERE.rglob("*")):
        if not path.is_file() or "artifacts" in path.parts or "__pycache__" in path.parts:
            continue
        if path.name=="evidence_manifest.json" or path.suffix==".zip":
            continue
        files.append({"path":str(path.relative_to(HERE)),"sha256":digest(path),"bytes":path.stat().st_size})
    manifest={"schema_version":1,"archive_format":"ZIP; contains original protocol, runner, raw transport, mock states, upstream snapshot, outcome records, server log and derived audit.",
              "raw_records_overwritten":False,"model_weights_included":False,
              "archives":archives,"files":files}
    (HERE/"evidence_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"archives":archives,"trials":len(trials),"runs":len(summaries)},indent=2))

if __name__=="__main__":
    if sys.argv[1:]==["--receipts-only"]:
        manifest=json.loads((HERE/"evidence_manifest.json").read_text())
        manifest["files"]=[{"path":str(path.relative_to(HERE)),"sha256":digest(path),"bytes":path.stat().st_size}
                           for path in sorted(HERE.rglob("*"))
                           if path.is_file() and "artifacts" not in path.parts and "__pycache__" not in path.parts
                           and path.name!="evidence_manifest.json" and path.suffix!=".zip"]
        (HERE/"evidence_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        print("Receipt manifest refreshed; evidence archives unchanged.")
    else:
        main(sys.argv[1:])
