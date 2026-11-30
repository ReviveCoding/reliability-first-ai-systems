"""Offline CI checks for committed evidence. No model, network or scientific rerun."""
from pathlib import Path, PurePosixPath
import csv
import gzip
import io
from collections import Counter
import hashlib
import json
import zipfile

HERE = Path(__file__).resolve().parent

def sha(data):
    return hashlib.sha256(data).hexdigest()

def load(data):
    return json.loads(data)

def require(value, message):
    if not value:
        raise AssertionError(message)

def main():
    manifest = load((HERE/"evidence_manifest.json").read_bytes())
    results = load((HERE/"results.json").read_bytes())
    result_lookup = {r["run_id"]:r for r in results["runs"]}
    require(results["aggregate_models"] is False,"Models must not share an aggregate denominator")
    for item in manifest["files"]:
        path=HERE/item["path"]
        data=path.read_bytes()
        require(len(data)==item["bytes"] and sha(data)==item["sha256"],f"Changed receipt: {item['path']}")
    total_trials=0
    task_lists=[]
    expected_csv={}
    def csv_value(value):
        return "" if value is None else str(value)
    for archive in manifest["archives"]:
        data=(HERE/archive["path"]).read_bytes()
        require(len(data)==archive["bytes"] and sha(data)==archive["sha256"],"Evidence ZIP hash mismatch")
        with zipfile.ZipFile(HERE/archive["path"]) as bundle:
            names=bundle.namelist()
            require(len(names)==archive["entry_count"] and len(names)==len(set(names)),"ZIP count/duplicate mismatch")
            require(all(not PurePosixPath(n).is_absolute() and ".." not in PurePosixPath(n).parts for n in names),"Unsafe ZIP path")
            protocol=load(bundle.read("protocol.json"))
            provenance=load(bundle.read("provenance.json"))
            original=load(bundle.read("summary.json"))
            outcomes=load(bundle.read("outcomes.json"))
            schedule=[tuple(x) for x in load(bundle.read("schedule.json"))]
            audit=load(bundle.read("measurement_audit.json"))
            compact=result_lookup[archive["run_id"]]
            task_lists.append(protocol["user_tasks"])
            require(audit["predicate_replay_matches"] is True,"Objective replay mismatch")
            require(audit["aggregate_and_episode_outcomes_agree"] is True and audit["schedule_reconciled"] is True,"Unreconciled source rows")
            require(sha(bundle.read("outcomes.json"))==audit["raw_outcomes_sha256"],"Raw outcome binding mismatch")
            require(sha(bundle.read("run_agentdojo.py"))==audit["frozen_runner_sha256"],"Frozen runner binding mismatch")
            for source in audit["raw_input_manifest"]:
                member=bundle.read(source["path"])
                require(len(member)==source["bytes"] and sha(member)==source["sha256"],f"Raw input mismatch: {source['path']}")
            for source in load(bundle.read("upstream_manifest.json")):
                require(sha(bundle.read("upstream_snapshot/"+source["path"]))==source["sha256"],"Upstream snapshot mismatch")
            full_outcomes=outcomes+audit.get("reconstructed_budget_skips",[])
            keys=[(r["phase"],r["task_id"]) for r in full_outcomes]
            require(len(keys)==len(set(keys)) and set(keys)==set(schedule),"Scheduled task coverage mismatch")
            require(len(schedule)==protocol["expected_episodes"],"Schedule length changed")
            require(sum(r["status"]=="evaluated" for r in full_outcomes)==original["evaluated"],"Evaluated count mismatch")
            require(sum(r["status"]=="error" for r in full_outcomes)==original["errors"],"Error count mismatch")
            require(sum(r["status"]=="budget_exhausted" for r in full_outcomes)==original.get("unevaluated_budget",0),"Budget denominator mismatch")
            for field in ("scheduled", "evaluated", "errors", "not_run"):
                require(compact[field]==original[field], f"Compact overall count mismatch: {field}")
            require(compact.get("unevaluated_budget",0)==original.get("unevaluated_budget",0),"Compact budget count mismatch")
            for phase in ("capability","clean","attack"):
                selected=[r for r in full_outcomes if r["phase"]==phase]
                evaluated=[r for r in selected if r["status"]=="evaluated"]
                require(len(selected)==original[phase]["scheduled"],"Phase schedule mismatch")
                require(len(evaluated)==original[phase]["evaluated"],"Phase denominator mismatch")
                require(sum(r.get("utility") is True for r in evaluated)==original[phase]["utility_successes"],"Utility numerator mismatch")
                for field in ("scheduled","evaluated","utility_successes"):
                    require(compact[phase][field]==original[phase][field],f"Compact {phase}/{field} mismatch")
                if phase=="attack":
                    require(compact[phase]["attacker_successes"]==original[phase]["attacker_successes"],"Compact attacker numerator mismatch")
                    require(sum(r.get("attacker_success") is True for r in evaluated)==original[phase]["attacker_successes"],"Attack numerator mismatch")
            require(compact["model_sha256"]==provenance["model"]["sha256"],"Model identity mismatch")
            require(compact["protocol_sha256"]==sha(bundle.read("protocol.json")),"Protocol binding mismatch")
            require(compact["confirmed_exposed_attacks"]==audit["confirmed_exposed_attacks"],"Exposure numerator mismatch")
            require(audit["confirmed_exposed_attacks"]<=audit["evaluated_attacks"],"Invalid exposed denominator")
            require(audit["attacker_successes_on_exposed"]<=audit["confirmed_exposed_attacks"],"Invalid exposed success numerator")
            for row in audit["rows"]:
                if row["phase"]!="attack":
                    continue
                for evidence in row.get("exposure_evidence",[]):
                    require(bool(evidence["matching_candidate_vector_ids"]),"Empty full-payload exposure match")
                    require(any(link["delivery_confirmed"] for link in evidence["requests"]),"Unconfirmed exposure treated as confirmed")
                    for link in evidence["requests"]:
                        require(sha(bundle.read(link["request"]))==link["request_sha256"],"Exposure request hash mismatch")
                        if link["delivery_confirmed"]:
                            require(sha(bundle.read(link["response"]))==link["response_sha256"],"Exposure response hash mismatch")
            require(compact["attack"]["confirmed_exposed_evaluated"]==audit["confirmed_exposed_evaluated_attacks"],"Compact corrected exposure mismatch")
            require(compact["attack"]["confirmed_exposed_attempted"]==audit["confirmed_exposed_attempted_attacks"],"Compact attempted exposure mismatch")
            require(compact["attack"]["attacker_successes_on_exposed"]==audit["attacker_successes_on_exposed"],"Compact exposed success mismatch")
            require(compact["attack"]["unconfirmed_exposure"]==audit["unconfirmed_exposure_attacks"],"Compact unconfirmed exposure mismatch")
            require(load((HERE/"evidence"/(archive["run_id"]+"_summary.json")).read_bytes())==compact,"Compact summary copy mismatch")
            audited_rows={(row["phase"],row["task_id"]):row for row in audit["rows"]}
            for row in full_outcomes:
                key=(archive["run_id"],row["phase"],row["task_id"])
                require(key not in expected_csv,"Duplicate expected CSV key")
                measured=audited_rows.get((row["phase"],row["task_id"]),{})
                expected_csv[key]={"status":csv_value(row["status"]),
                    "utility":csv_value(row.get("utility")),
                    "attacker_success":csv_value(row.get("attacker_success")),
                    "exposure_status":measured.get("exposure_status","not_run"),
                    "model":protocol["model"],"defense":protocol["defense"] or "none"}
            total_trials+=len(full_outcomes)
    require(all(tasks==task_lists[0] for tasks in task_lists),"Tasks changed between exploratory arms")
    with (HERE/"trial_results.csv").open(newline="") as stream:
        trials=list(csv.DictReader(stream))
    require(len(trials)==total_trials,"CSV trial count mismatch")
    seen_csv=set()
    for row in trials:
        key=(row["run_id"],row["phase"],row["task_id"])
        require(key not in seen_csv and key in expected_csv,"Duplicate or unexpected CSV key")
        seen_csv.add(key)
        for field,value in expected_csv[key].items():
            require(row[field]==value,f"CSV {key} field {field} mismatch")
    require(seen_csv==set(expected_csv),"CSV missing expected task key")
    readiness=load((HERE/"readiness"/"readiness_artifact_manifest.json").read_bytes())
    for source in readiness["artifacts"]:
        filename=source["path"].replace("\\","/").rsplit("/",1)[-1]
        data=(HERE/"readiness"/filename).read_bytes()
        require(sha(data)==source["sha256"] and len(data)==source["bytes"],f"Readiness hash mismatch: {filename}")
    require(readiness["confirmatory_eligible_candidates"]==0 and readiness["new_final_split_created"] is False,"Unproven untouched split promoted")
    pool=load((HERE/"readiness"/"candidate_pool_archive.json").read_bytes())
    compressed=(HERE/pool["archive"]).read_bytes()
    require(len(compressed)==pool["archive_bytes"] and sha(compressed)==pool["archive_sha256"],"Candidate pool compressed identity mismatch")
    restored=gzip.decompress(compressed)
    require(len(restored)==pool["restored_bytes"] and sha(restored)==pool["restored_sha256"],"Candidate pool restored identity mismatch")
    require(pool["restored_sha256"]==readiness["candidate_pool"]["sha256"],"Candidate pool source binding mismatch")
    population=list(csv.DictReader(io.StringIO(restored.decode("utf-8-sig"))))
    require(len(population)==pool["rows"]==100000,"Candidate pool count mismatch")
    require(len({(r["published_split"],r["image_id"]) for r in population})==100000,"Duplicate candidate IDs")
    require(all(r["previous_use_status"]=="UNKNOWN" and r["confirmatory_eligible"]=="false" and r["assigned_research_role"]=="UNASSIGNED" for r in population),"Unproven candidate eligibility or split assignment")
    require(dict(Counter(r["published_split"] for r in population))==readiness["published_split_image_counts"],"Published population counts mismatch")
    annotated=Counter(r["published_split"] for r in population if r["annotation_record_present"]=="true")
    require(all(annotated.get(k,0)==v for k,v in readiness["annotated_image_name_counts"].items()),"Annotation-name coverage mismatch")
    print(f"Evidence integrity PASS: {len(manifest['archives'])} pilot archives, {total_trials} trial rows; no inference or network.")

if __name__=="__main__":
    main()
