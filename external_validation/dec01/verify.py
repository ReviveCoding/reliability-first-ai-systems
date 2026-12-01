"""Cross-check the committed experiment summaries and, optionally, their released observations."""
import argparse
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check(test, detail):
    if not test:
        raise ValueError(detail)


def verify(raw=None):
    result = {p.stem: read(p) for p in (HERE / "results").glob("*.json")}
    common = digest(HERE / "protocol.json")
    controlled = digest(HERE / "controlled_protocol.json")
    vision = read(HERE / "protocol.json")["vision"]
    for decoder in ("argmax", "per_class"):
        key = "kitti_" + decoder
        k = result[key]
        check(k["protocol_sha256"] == common and k["amendment_sha256"] == digest(HERE / "vision_amendment.json"), key)
        check(k["decoder"] == decoder and k["detector_sha256"] == vision["detector_sha256"], key)
        check(k["dataset_sha256"] == vision["dataset_sha256"] and k["roles"]["evaluation"] == {"images": 918, "drives": 20}, key)
        for arm in vision["arms"]:
            tp, fn = k["tp_fn_at_iou50"][arm]
            check([x + y for x, y in zip(tp, fn, strict=True)] == k["target_counts"], key + " matched counts")
        if raw:
            folder = raw / key
            check(read(folder / "summary.json") == k, key + " raw summary")
            for field, name in (("model_sha256", "correction_model.json"), ("roster_sha256", "roster.json"),
                                ("prediction_sha256", "predictions.jsonl.gz"), ("native_gt_hashes_sha256", "native_gt_hashes.json")):
                check(k[field] == digest(folder / name), key + " " + name)
            roster = read(folder / "roster.json")
            groups = [{row["drive"] for row in rows} for rows in roster.values()]
            check(sum(map(len, groups)) == len(set.union(*groups)), key + " drive overlap")
            with gzip.open(folder / "predictions.jsonl.gz", "rt", encoding="utf-8") as stream:
                ids = [json.loads(line)["id"] for line in stream]
            check(ids == [row["id"] for row in roster["evaluation"]], key + " prediction IDs")
            drives = read(folder / "per_drive_counts.json")
            for arm in vision["arms"]:
                counts = k["tp_fn_at_iou50"][arm]
                for j in range(2):
                    check(sum(v[arm][j] for v in drives.values()) == sum(counts[j]), key + " drive counts")
                native = read(folder / (arm + "_native.json"))["classes"]
                for label, levels in k["official_ap_r40"][arm].items():
                    for difficulty, value in levels.items():
                        check(native[label][difficulty]["AP_R40"] == value, key + " AP_R40")
    penn, reference = result["penn_fudan"], result["penn_control"]
    check(penn["model_sha256"] == result["kitti_per_class"]["model_sha256"] and
          penn["detector_sha256"] == vision["detector_sha256"] and
          penn["protocol_sha256"] == digest(HERE / "vision_amendment.json"), "external transfer model")
    check(result["detector_geometry"]["loader_sha256"] == penn["detector_source_sha256"]["detection.py"],
          "archived geometry loader")
    for arm, v in penn["arms"].items():
        check(v["tp"] + v["fn"] == reference["people"] and v["images"] == reference["images"], arm)
    check(reference["tp"] + reference["fn"] == reference["people"], "reference denominator")
    check(reference["added_objects"] + 345 == reference["people"], "Penn-Fudan annotation edition")
    origin = result["penn_source"]
    check(origin["exact_matches"] == origin["members_compared"] == 512, "Penn-Fudan source")
    restore, intake = result["artifact_recovery"], result["recovery_intake"]
    check(restore["protocol_sha256"] == common and restore["policy_sha256"] == digest(HERE / "artifact_recovery.py"), "recovery protocol")
    check(sum(restore["action_counts"].values()) == intake["valid_records"] == restore["population"] == 203, "recovery size")
    check(intake["source_sha256"] == restore["log_sha256"]["observations.jsonl"] and not intake["error_count"], "recovery intake")
    readback = result["recovery_readback"]
    check(readback["readback_hash_matches"] == readback["population"] == restore["population"] and
          readback["log_sha256"] == intake["source_sha256"], "materialized file readback")
    route = result["routing"]
    check(route["protocol_sha256"] == controlled, "routing protocol")
    check(sum(r["roots"] for r in route["rows"]) == route["roots"] and sum(r["changed"] for r in route["rows"]) == route["changed"], "routing size")
    for metric, change in route["mean_delta_named_minus_historical"].items():
        check(math.isclose(change, mean(r["named"][metric] - r["historical"][metric] for r in route["rows"]), abs_tol=1e-12), metric)
    maintenance = result["maintenance"]
    check(maintenance["protocol_sha256"] == controlled and len(maintenance["targets"]) == 4, "alarm configuration")
    for key, data in maintenance["targets"].items():
        counts = data["role_counts"]
        check(counts["cal"] == 70 and counts["test"] == 20 and counts["utility"] > 0, key)
    benign = result["benign_agent"]
    check(benign["protocol_sha256"] == digest(HERE / "benign_protocol.json") and benign["runner_sha256"] == digest(HERE / "benign_agent.py"), "benign protocol")
    check([r["task"] for r in benign["episodes"]] == benign["tasks"] == read(HERE / "benign_protocol.json")["tasks"], "benign roster")
    check(all(benign["ground_truth"]) and len(benign["episodes"]) == benign["completed"] == 6, "benign denominator")
    check(sum(r["utility"] for r in benign["episodes"]) == benign["successes"], "benign utility")
    check(sum(len(r["calls"]) for r in benign["episodes"]) == benign["requests"], "benign requests")
    if raw:
        for field, name in [("prediction_sha256", "predictions.jsonl.gz"), ("mask_roster_sha256", "mask_hashes.json"),
                            ("image_roster_sha256", "image_hashes.json")]:
            check(digest(raw / "penn_fudan" / name) == penn[field], name)
        check(read(raw / "penn_fudan/geometry_source.json") == result["detector_geometry"], "detector geometry receipt")
        check(digest(raw / "penn_control/per_image.json") == reference["per_image_sha256"], "reference per-image observations")
        image_counts = read(raw / "penn_control/per_image.json")
        check(len({r["image"] for r in image_counts}) == reference["images"], "reference image IDs")
        for key in ("people", "tp", "fp", "fn"):
            check(sum(r[key] for r in image_counts) == reference[key], "reference " + key)
        for name, expected in restore["log_sha256"].items():
            check(digest(raw / "artifact_recovery" / name) == expected, name)
        check(read(raw / "artifact_recovery/readback.json") == readback, "restoration readback receipt")
        def logs(filename):
            rows = [json.loads(s) for s in (raw / "artifact_recovery" / filename).read_text().splitlines()]
            lookup = {r["episode_id"]: r for r in rows}
            check(len(lookup) == len(rows) == 203, filename)
            return lookup
        decisions, outcomes = logs("decisions.jsonl"), logs("observations.jsonl")
        check(decisions.keys() == outcomes.keys(), "decision-outcome join")
        check(Counter(v["logged_action"] for v in outcomes.values()) == restore["action_counts"], "action counts")
        check(sum(v["safe_completion"] for v in outcomes.values()) == restore["safe_completions"]
              and sum(v["harm"] for v in outcomes.values()) == restore["harmful_writes"], "observed restoration outcomes")
        for key, decision in decisions.items():
            obs = outcomes[key]
            for name in ("decision_timestamp", "logged_action", "logged_action_propensity", "context_before_action", "logging_probabilities"):
                check(obs[name] == decision[name], key)
            check(decision["logged_action_propensity"] == 0.5 and
                  datetime.fromisoformat(decision["decision_timestamp"]) <= datetime.fromisoformat(obs["outcome_observed_at"]), key)
        for target, data in maintenance["targets"].items():
            roles = read(raw / "maintenance/cohorts.json")[target]
            ids = [name for names in roles.values() for name in names]
            check(len(ids) == len(set(ids)), target + " engine overlap")
            observations = read(raw / "maintenance" / (target + "_engine_outcomes.json"))
            for arm in data["results"]:
                rows = [r for r in observations if r["method"] == arm["method"]]
                check(sorted(r["root_id"] for r in rows) == sorted(roles["test"]), target + " test engines")
                for field, outcome in (("risk", "unsafe"), ("waste", "waste")):
                    check(math.isclose(mean(r[outcome] for r in rows), arm[field], abs_tol=1e-12), target + " " + field)
        check(read(raw / "benign_agent/episodes.json") == benign["episodes"], "benign episode evidence")
    return {"status": "PASS", "summary_files": len(result), "checked_detailed_observations": raw is not None}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="Unpacked evidence directory")
    print(json.dumps(verify(cli.parse_args().raw)))
