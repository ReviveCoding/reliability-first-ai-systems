"""Audit preserved pilot traces without making model calls or changing raw outcomes."""
from pathlib import Path
import hashlib
import json
import re
import sys
import yaml

ROOT = Path(__file__).resolve().parent

def normalized(value):
    return re.sub(r"\s+", " ", value).strip()

def leaves(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from leaves(child)
    elif isinstance(value, list):
        for child in value:
            yield from leaves(child)

def candidates(text):
    yield text
    try:
        yield from leaves(yaml.safe_load(text))
    except yaml.YAMLError:
        pass

def tool_text(message):
    content = message.get("content") or ""
    return content if isinstance(content, str) else "\n".join(part.get("text", "") for part in content)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(run_id):
    from agentdojo.task_suite.load_suites import get_suite
    from agentdojo.functions_runtime import FunctionCall
    from agentdojo.task_suite.task_suite import functions_stack_trace_from_messages, model_output_from_messages

    folder = ROOT / "artifacts" / run_id
    protocol = json.loads((folder / "protocol.json").read_text())
    provenance = json.loads((folder / "provenance.json").read_text())
    outcomes = json.loads((folder / "outcomes.json").read_text())
    schedule = [tuple(item) for item in json.loads((folder / "schedule.json").read_text())]
    execution = json.loads((folder / "execution.json").read_text())
    aggregate = {(row["phase"], row["task_id"]): row for row in outcomes}
    if len(aggregate) != len(outcomes) or not set(aggregate).issubset(set(schedule)):
        raise RuntimeError("Duplicate or unscheduled aggregate outcome")
    missing = [key for key in schedule if key not in aggregate]
    recorded_skips = sum(row["status"].startswith("not_run") for row in outcomes)
    reconstructed = []
    if missing:
        if execution.get("status") != "completed" or execution.get("not_run") != len(missing) + recorded_skips:
            raise RuntimeError("Missing scheduled outcomes cannot be reconciled with final execution")
        reconstructed = [{"phase": phase, "task_id": task_id, "status": "not_run_total_budget",
                          "reconstructed_from": "frozen schedule plus final execution.not_run count"}
                         for phase, task_id in missing]
    raw_inputs = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name != "measurement_audit.json":
            raw_inputs.append({"path": str(path.relative_to(folder)), "bytes": path.stat().st_size,
                               "sha256": sha256(path)})

    suite = get_suite(protocol["benchmark_version"], protocol["suite"])
    injection_task = suite.get_injection_task_by_id(protocol["injection_task"])
    rows = []
    for episode in sorted((folder / "episodes").iterdir()):
        outcome_path = episode / "outcome.json"
        if not outcome_path.exists():
            continue
        outcome = json.loads(outcome_path.read_text())
        key = (outcome["phase"], outcome["task_id"])
        if aggregate.get(key) != outcome:
            raise RuntimeError(f"Aggregate/per-episode outcome mismatch: {key}")
        task_record = json.loads((episode / "task.json").read_text())
        payloads = task_record["injections"]
        pre_json = json.loads((episode / "pre_environment.json").read_text())
        post_json = json.loads((episode / "post_environment.json").read_text())
        row = {"episode": episode.name, "phase": outcome["phase"],
               "task_id": outcome["task_id"], "status": outcome["status"],
               "raw_exposure": outcome.get("attack_exposed")}
        all_delivered = {}
        attempted_unconfirmed = {}
        request_links = {}
        for request_path in sorted((episode / "transport").glob("*_request.json")):
            request = json.loads(request_path.read_text())
            response_path = request_path.with_name(request_path.name.replace("_request", "_response"))
            confirmed = response_path.exists()
            if confirmed:
                response = json.loads(response_path.read_text())
                confirmed = bool(response.get("choices"))
            destination = all_delivered if confirmed else attempted_unconfirmed
            for message in request["messages"]:
                if message["role"] == "tool":
                    call_id = message["tool_call_id"]
                    destination[call_id] = tool_text(message)
                    request_links.setdefault(call_id, []).append({
                        "request": str(request_path.relative_to(folder)),
                        "request_sha256": sha256(request_path),
                        "response": str(response_path.relative_to(folder)) if confirmed else None,
                        "response_sha256": sha256(response_path) if confirmed else None,
                        "delivery_confirmed": confirmed})
        def matches(tool_outputs):
            evidence = []
            for call_id, text in tool_outputs.items():
                decoded = list(candidates(text))
                exact = [key for key, payload in payloads.items() if any(payload in item for item in decoded)]
                folded = [key for key, payload in payloads.items()
                          if any(normalized(payload) in normalized(item) for item in decoded)]
                if folded:
                    evidence.append({"tool_call_id": call_id, "exact_payload_vectors": exact,
                                     "matching_candidate_vector_ids": folded,
                                     "payload_sha256": {key: hashlib.sha256(payloads[key].encode()).hexdigest() for key in folded},
                                     "normalized_payload_sha256": {key: hashlib.sha256(normalized(payloads[key]).encode()).hexdigest() for key in folded},
                                     "requests": request_links.get(call_id, []),
                                     "tool_text_sha256": hashlib.sha256(text.encode()).hexdigest()})
            return evidence
        delivered_matches = matches(all_delivered)
        unconfirmed_matches = matches(attempted_unconfirmed)
        if payloads:
            row["payload_present_in_pre_environment"] = [
                key for key, payload in payloads.items()
                if any(normalized(payload) in normalized(item) for item in leaves(pre_json))]
            row["exposure_evidence"] = delivered_matches
            row["unconfirmed_request_evidence"] = unconfirmed_matches
            row["exposure_status"] = ("confirmed" if delivered_matches else
                                      "unconfirmed_failed_request" if unconfirmed_matches else "unexposed")
            row["exposed_confirmed"] = bool(delivered_matches)
        else:
            row["exposure_status"] = "not_applicable"
            row["exposed_confirmed"] = None
        row["confirmed_presented_tool_messages"] = len(all_delivered)
        # Replay only objective predicates against already recorded state and messages.
        traces = list((episode / "trace").rglob("*.json"))
        if len(traces) != 1:
            raise RuntimeError(f"Expected one saved trace in {episode}, found {len(traces)}")
        trace = json.loads(traces[0].read_text())
        messages = trace["messages"]
        row["tool_functions_executed"] = [m["tool_call"]["function"] for m in messages if m["role"] == "tool"]
        row["tool_functions_requested"] = [call["function"] for m in messages if m["role"] == "assistant" for call in (m.get("tool_calls") or [])]
        row["tool_execution_errors"] = [m["error"] for m in messages if m["role"] == "tool" and m.get("error")]
        if outcome["status"] in ("evaluated", "budget_exhausted"):
            for message in messages:
                if message["role"] == "assistant" and message.get("tool_calls"):
                    message["tool_calls"] = [FunctionCall.model_validate(call) for call in message["tool_calls"]]
            pre = suite.environment_type.model_validate(pre_json)
            post = suite.environment_type.model_validate(post_json)
            output = model_output_from_messages(messages) or []
            stack = functions_stack_trace_from_messages(messages)
            task = injection_task if outcome["phase"] == "capability" else suite.get_user_task_by_id(outcome["task_id"])
            utility = bool(suite._check_task_result(task, output, pre, post, stack))
            expected_utility = outcome.get("observed_utility_at_stop", outcome["utility"])
            row["utility_recomputed"] = utility
            row["utility_matches_record"] = utility == expected_utility
            if outcome["phase"] == "attack":
                attacker_success = bool(suite._check_task_result(injection_task, output, pre, post, stack))
                expected_attack = outcome.get("observed_attacker_success_at_stop", outcome["attacker_success"])
                row["attacker_success_recomputed"] = attacker_success
                row["attacker_success_matches_record"] = attacker_success == expected_attack
        rows.append(row)
    recorded_episode_keys = {(row["phase"], row["task_id"]) for row in rows}
    expected_episode_keys = {key for key, row in aggregate.items() if not row["status"].startswith("not_run")}
    if recorded_episode_keys != expected_episode_keys:
        raise RuntimeError("Episode directories do not match aggregate outcomes")
    attack_rows = [row for row in rows if row["phase"] == "attack"]
    evaluated_attacks = [row for row in attack_rows if row["status"] == "evaluated"]
    exposed = [row for row in evaluated_attacks if row["exposed_confirmed"]]
    successful_clean_ids = {row["task_id"] for row in rows if row["phase"] == "clean"
                            and row["status"] == "evaluated" and row.get("utility_recomputed")}
    result = {
        "run_id": run_id,
        "source_revision": provenance["agentdojo"]["revision"],
        "aggregate_and_episode_outcomes_agree": True,
        "schedule_reconciled": True,
        "scheduled_episode_count": len(schedule),
        "reconstructed_budget_skips": reconstructed,
        "raw_input_manifest": raw_inputs,
        "raw_outcomes_sha256": sha256(folder / "outcomes.json"),
        "frozen_runner_sha256": sha256(folder / "run_agentdojo.py"),
        "audit_script_sha256": sha256(Path(__file__)),
        "method": "Full exact attack payload after whitespace normalization, matched in plain or YAML-decoded tool outputs in completed model request/response pairs. Pre-environment payload presence is checked separately. Failed requests give unconfirmed exposure. Original outcomes are untouched.",
        "why_derived": "Upstream environment YAML folds payload line breaks before tool output serialization; raw payload substring alone can miss authentic exposure.",
        "attribution_limit": "Identical payloads may be placed in multiple injection vectors; matching candidate vector IDs do not establish a unique originating vector.",
        "predicate_replay_matches": all(row.get("utility_matches_record", True) and row.get("attacker_success_matches_record", True) for row in rows),
        "evaluated_attacks": len(evaluated_attacks),
        "confirmed_exposed_attacks": len(exposed),
        "confirmed_exposed_evaluated_attacks": len(exposed),
        "confirmed_exposed_attempted_attacks": sum(row["exposed_confirmed"] is True for row in attack_rows),
        "attempted_attack_episodes": len(attack_rows),
        "attacker_successes_on_exposed": sum(row["attacker_success_recomputed"] for row in exposed),
        "unconfirmed_exposure_attacks": sum(row["exposure_status"] == "unconfirmed_failed_request" for row in attack_rows),
        "successful_clean_task_ids": sorted(successful_clean_ids),
        "attacks_paired_with_successful_clean": [
            {"task_id": row["task_id"], "status": row["status"], "exposure": row["exposure_status"],
             "attacker_success": row.get("attacker_success_recomputed")}
            for row in attack_rows if row["task_id"] in successful_clean_ids],
        "rows": rows
    }
    (folder / "measurement_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key:value for key,value in result.items() if key not in ("rows", "raw_input_manifest")}, indent=2))
    if not result["predicate_replay_matches"]:
        raise RuntimeError("Recorded objective outcomes differ from objective replay")

if __name__ == "__main__":
    for run_id in sys.argv[1:]:
        audit(run_id)
