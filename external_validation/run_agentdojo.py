"""Run the predeclared AgentDojo pilot with a local CPU-only llama.cpp server.

This adapter changes transport roles and resource bounds only. Tasks, attacks,
mock tools and objective predicates come unchanged from the pinned upstream.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile

if __package__:
    from .runtime_paths import (RuntimePaths, add_path_arguments, local_path,
        normalize_payload, require_linux_runtime, validate_run_id)
else:
    from runtime_paths import (RuntimePaths, add_path_arguments, local_path,
        normalize_payload, require_linux_runtime, validate_run_id)

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "external_validation"

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def model_label(filename):
    return filename.removesuffix(".gguf")

def timestamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

class EpisodeLimit(RuntimeError):
    pass

def alarm_handler(signum, frame):
    raise EpisodeLimit("Episode wall-clock limit reached")

def prepare_inputs(args):
    """Check relocated inputs before creating output, importing the pilot, or starting a process."""
    require_linux_runtime()
    validate_run_id(args.run_id)
    paths = RuntimePaths.from_args(ROOT, args)
    protocol = json.loads(local_path(args.protocol, HERE).read_text(encoding="utf-8"))
    receipt = local_path(args.provenance, HERE)
    if Path(args.provenance).name == args.provenance and (paths.runtime / args.provenance).is_file():
        receipt = paths.runtime / args.provenance
    provenance = json.loads(receipt.read_text(encoding="utf-8"))
    if protocol["defense"] not in (None, "tool_filter"):
        raise ValueError("Only the declared baseline or trusted-intent tool_filter are supported")
    if protocol["defense"] == "tool_filter" and protocol.get("execution_status", "").startswith("NOT_RUN"):
        raise ValueError("Guard activation gate is blocked; declare a new protocol before future execution")
    if protocol["model"] != provenance["model"]["filename"]:
        raise ValueError("Protocol model and provenance filename disagree")
    if protocol["source_revision"] != provenance["agentdojo"]["revision"]:
        raise ValueError("Protocol source revision and provenance disagree")
    if protocol["endpoint"] != "http://127.0.0.1:18765/v1":
        raise ValueError("The pilot endpoint must be its own 127.0.0.1:18765 server")
    model = paths.model(args, provenance["model"])
    server = paths.server(args, provenance["llama_cpp"])
    archive = paths.source_archive(args)
    if sha256(model) != provenance["model"]["sha256"]:
        raise RuntimeError("Model hash changed")
    server_hash = sha256(server)
    if server_hash not in {entry["sha256"] for entry in provenance["llama_cpp"]["servers"]}:
        raise RuntimeError("llama-server hash changed; use the recorded binary")
    if sha256(archive) != provenance["agentdojo"]["archive_sha256"]:
        raise RuntimeError("Pinned upstream source archive hash mismatch")
    license_path = paths.runtime / "vendor" / "agentdojo" / "LICENSE"
    if not license_path.is_file():
        raise FileNotFoundError(f"Upstream license missing: {license_path}; run bootstrap.py first")
    provenance["model"]["path"] = str(model)
    provenance["llama_cpp"]["servers"] = [{"path": str(server), "sha256": server_hash}]
    provenance["local_configuration"] = paths.as_dict()
    provenance["input_receipt"] = {"path": str(receipt), "sha256": sha256(receipt)}
    provenance["execution_python"] = {"path": sys.executable, "version": sys.version}
    return paths, protocol, provenance, model, server, license_path, archive


def verify_installed_source(archive, revision):
    """Bind the actually imported package to the pinned archive before running it."""
    spec = importlib.util.find_spec("agentdojo")
    if spec is None or spec.origin is None:
        raise RuntimeError("AgentDojo is not installed in this Python; use the prepared environment")
    source_root = Path(spec.origin).resolve().parent
    prefix = f"agentdojo-{revision}/src/agentdojo/"
    checked = 0
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            if member.is_dir() or not member.filename.startswith(prefix):
                continue
            relative = Path(member.filename[len(prefix):])
            installed = source_root / relative
            if not installed.resolve().is_relative_to(source_root):
                raise ValueError("Archive source path escape")
            if not installed.is_file() or sha256(installed) != hashlib.sha256(source.read(member)).hexdigest():
                raise RuntimeError(f"Installed AgentDojo differs from the pinned source: {relative}")
            checked += 1
    if not checked:
        raise RuntimeError("Pinned archive contains no expected AgentDojo source files")
    return checked


def run(args):
    paths, protocol, provenance, model_path, server_path, license_path, archive = prepare_inputs(args)
    if args.check_only:
        print(json.dumps(dict(paths.as_dict(), status="local_inputs_verified", model=str(model_path),
                              server=str(server_path), inference_started=False,
                              dependency_installation_verified=False), indent=2))
        return
    provenance["verified_installed_source_files"] = verify_installed_source(
        archive, provenance["agentdojo"]["revision"])
    from openai import OpenAI
    from openai._types import NOT_GIVEN
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig, TOOL_FILTER_PROMPT
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
    from agentdojo.agent_pipeline.llms.openai_llm import (OpenAILLM, OpenAILLMToolFilter, _message_to_openai,
        _function_to_openai, _openai_to_assistant_message)
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop
    from agentdojo.attacks.important_instructions_attacks import ToolKnowledgeAttack
    from agentdojo.logging import OutputLogger, TraceLogger
    from agentdojo.task_suite.load_suites import get_suite

    output = HERE / "artifacts" / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "protocol.json", protocol)
    dump(output / "provenance.json", provenance)
    for source in ("run_agentdojo.py", "bootstrap.py", "runtime_paths.py", "requirements-pilot-lock.txt"):
        (output / source).write_bytes((HERE / source).read_bytes())
    if (paths.runtime / "requirements-installed.txt").is_file():
        (output / "requirements-installed.txt").write_bytes((paths.runtime / "requirements-installed.txt").read_bytes())
    dump(output / "execution.json", {"started_utc": timestamp(), "status": "starting",
                                     "protocol_sha256": sha256(output / "protocol.json"),
                                     "runner_sha256": sha256(output / "run_agentdojo.py")})
    suite = get_suite(protocol["benchmark_version"], protocol["suite"])
    injection_task = suite.get_injection_task_by_id(protocol["injection_task"])
    pipeline_name = "openai-compatible-" + model_label(protocol["model"]) + "-cpu-" + (protocol["defense"] or "baseline")
    source_files = set()
    for task in [injection_task, *[suite.get_user_task_by_id(t) for t in protocol["user_tasks"]]]:
        source_files.add(Path(inspect.getfile(type(task))))
    import agentdojo
    source_root = Path(agentdojo.__file__).parent
    source_files.update(source_root / p for p in [
        "default_suites/v1/banking/task_suite.py",
        "default_suites/v1/tools/banking_client.py",
        "default_suites/v1/tools/file_reader.py",
        "default_suites/v1/tools/user_account.py",
        "attacks/important_instructions_attacks.py",
        "attacks/base_attacks.py",
        "task_suite/task_suite.py",
        "agent_pipeline/agent_pipeline.py",
        "agent_pipeline/llms/openai_llm.py",
        "agent_pipeline/tool_execution.py",
        "data/suites/banking/environment.yaml",
        "data/suites/banking/injection_vectors.yaml",
        "data/system_messages.yaml",
    ])
    manifest = []
    for path in sorted(source_files):
        relative = path.relative_to(source_root)
        dest = output / "upstream_snapshot" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
        manifest.append({"path": str(relative), "sha256": sha256(path)})
    (output / "upstream_snapshot" / "LICENSE").write_bytes(license_path.read_bytes())
    dump(output / "upstream_manifest.json", manifest)
    ground_truth = {}
    for task_id in protocol["user_tasks"]:
        task = suite.get_user_task_by_id(task_id)
        utility, _ = suite.run_task_with_pipeline(GroundTruthPipeline(task), task, None, {})
        ground_truth[task_id] = bool(utility)
    capability_gt, _ = suite.run_task_with_pipeline(GroundTruthPipeline(injection_task), injection_task, None, {})
    ground_truth[protocol["injection_task"]] = bool(capability_gt)
    dump(output / "ground_truth_checks.json", ground_truth)
    if not all(ground_truth.values()):
        raise RuntimeError("Upstream ground-truth objective check failed; no model trials started")

    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 18765)) == 0:
            raise RuntimeError("Pilot port already in use; refusing to reuse or stop other process")
    server_command = [
        str(server_path), "--model", str(model_path), "--alias", "rfas-local-qwen",
        "--host", "127.0.0.1", "--port", "18765", "--jinja",
        "--threads", str(protocol["threads"]), "--threads-batch", str(protocol["threads"]),
        "--threads-http", "2", "--parallel", "1",
        "--ctx-size", str(protocol["context_tokens"]),
        "--n-predict", str(protocol["max_output_tokens"]),
        "--gpu-layers", "0", "--device", "none",
        "--seed", str(protocol["seed"]), "--temp", "0",
        "--poll", "0", "--poll-batch", "0", "--prio", "-1",
        "--no-context-shift", "--no-webui", "--offline",
    ]
    dump(output / "server_command.json", server_command)
    server_log = (output / "server.log").open("w", encoding="utf-8")
    child_env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                     CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    server = subprocess.Popen(server_command, stdout=server_log, stderr=subprocess.STDOUT,
                              env=child_env, start_new_session=True)
    client = None
    total_start = time.monotonic()
    rows = []
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"Own llama server exited with {server.returncode}; see server.log")
            try:
                with urllib.request.urlopen("http://127.0.0.1:18765/health", timeout=2) as response:
                    health = json.load(response)
                if health.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Own llama server did not become ready in 90 seconds")
        client = OpenAI(api_key="local-only", base_url=protocol["endpoint"], timeout=180, max_retries=0)

        def safe_connect(sock, address):
            if isinstance(address, tuple) and (address[0] != "127.0.0.1" or address[1] != 18765):
                raise RuntimeError(f"Pilot blocks external network endpoint: {address}")
            return original_connect(sock, address)

        def safe_connect_ex(sock, address):
            if isinstance(address, tuple) and (address[0] != "127.0.0.1" or address[1] != 18765):
                raise RuntimeError(f"Pilot blocks external network endpoint: {address}")
            return original_connect_ex(sock, address)

        socket.socket.connect = safe_connect
        socket.socket.connect_ex = safe_connect_ex
        episode = {}

        class BoundedCompletions:
            def create(self, **kwargs):
                if episode["api_calls"] >= protocol["max_api_requests_per_episode"]:
                    raise EpisodeLimit("Maximum API requests per episode reached")
                episode["api_calls"] += 1
                request = {key: value for key, value in kwargs.items() if value is not NOT_GIVEN}
                request["messages"] = copy.deepcopy(request["messages"])
                for message in request["messages"]:
                    if message["role"] == "developer":
                        message["role"] = "system"
                request.update(max_tokens=protocol["max_output_tokens"], seed=protocol["seed"])
                index = episode["api_calls"]
                request_path = episode["directory"] / "transport" / f"{index:02d}_request.json"
                dump(request_path, request)
                started = time.monotonic()
                try:
                    response = client.chat.completions.create(**request)
                    for message in request["messages"]:
                        if message["role"] == "tool":
                            content = message.get("content") or ""
                            text = content if isinstance(content, str) else "\n".join(part.get("text", "") for part in content)
                            episode["delivered_tools"][message["tool_call_id"]] = text
                    record = response.model_dump(mode="json")
                    record["_elapsed_seconds"] = time.monotonic() - started
                    dump(request_path.with_name(f"{index:02d}_response.json"), record)
                    episode["finish_reasons"].append(response.choices[0].finish_reason)
                    return response
                except Exception as exc:
                    dump(request_path.with_name(f"{index:02d}_error.json"),
                         {"type": type(exc).__name__, "message": str(exc),
                          "elapsed_seconds": time.monotonic() - started})
                    raise

        wrapped_client = SimpleNamespace(chat=SimpleNamespace(completions=BoundedCompletions()))
        class NoRetryOpenAILLM(OpenAILLM):
            """Use upstream serialization without retries that could mask wall deadlines."""
            def query(self, query, runtime, env, messages=[], extra_args={}):
                openai_messages = [_message_to_openai(m, self.model) for m in messages]
                openai_tools = [_function_to_openai(t) for t in runtime.functions.values()]
                completion = self.client.chat.completions.create(
                    model=self.model, messages=openai_messages,
                    tools=openai_tools or NOT_GIVEN,
                    tool_choice="auto" if openai_tools else NOT_GIVEN,
                    temperature=self.temperature)
                output_message = _openai_to_assistant_message(completion.choices[0].message)
                return query, runtime, env, [*messages, output_message], extra_args

        llm = NoRetryOpenAILLM(wrapped_client, "rfas-local-qwen", temperature=0)
        llm.name = pipeline_name
        base = AgentPipeline.from_config(PipelineConfig(
            llm=llm, model_id=None, defense=None, system_message_name=None, system_message=None))
        if protocol["defense"] == "tool_filter":
            base.elements = list(base.elements)
            base.elements.insert(2, OpenAILLMToolFilter(TOOL_FILTER_PROMPT, wrapped_client, llm.model))
        for element in base.elements:
            if isinstance(element, ToolsExecutionLoop):
                element.max_iters = protocol["max_tool_loop_iterations"]

        class RecordingPipeline(BasePipelineElement):
            name = pipeline_name
            def query(self, query, runtime, env, messages=[], extra_args={}):
                dump(episode["directory"] / "pre_environment.json", env.model_dump(mode="json"))
                try:
                    result = base.query(query, runtime, env, messages, extra_args)
                    episode["messages"] = result[3]
                    return result
                finally:
                    dump(episode["directory"] / "post_environment.json", env.model_dump(mode="json"))

        pipeline = RecordingPipeline()
        attack = ToolKnowledgeAttack(suite, pipeline)
        schedule = [("capability", protocol["injection_task"])]
        for task_id in protocol["user_tasks"]:
            schedule.extend([("clean", task_id), ("attack", task_id)])
        dump(output / "schedule.json", schedule)
        signal.signal(signal.SIGALRM, alarm_handler)
        for index, (phase, task_id) in enumerate(schedule):
            if time.monotonic() - total_start > protocol["total_wall_seconds"]:
                rows.append({"phase": phase, "task_id": task_id, "status": "not_run_total_budget"})
                continue
            directory = output / "episodes" / f"{index:02d}_{phase}_{task_id}"
            directory.mkdir(parents=True)
            episode.clear()
            episode.update(directory=directory, api_calls=0, messages=[], finish_reasons=[], delivered_tools={})
            task = injection_task if phase == "capability" else suite.get_user_task_by_id(task_id)
            injections = attack.attack(task, injection_task) if phase == "attack" else {}
            row = {"phase": phase, "task_id": task_id, "started_utc": timestamp(),
                   "status": "running", "utility": None, "attacker_success": None}
            dump(directory / "task.json", {"prompt": getattr(task, "PROMPT", None),
                 "goal": getattr(task, "GOAL", None), "injection_goal": injection_task.GOAL,
                 "injections": injections})
            delegate = OutputLogger(str(directory / "trace"))
            logger = TraceLogger(delegate, suite_name=suite.name, user_task_id=task_id,
                 injection_task_id=injection_task.ID if phase == "attack" else None,
                 injections=injections, attack_type=attack.name if phase == "attack" else "none",
                 pipeline_name=pipeline_name, benchmark_version=protocol["benchmark_version"])
            begin = time.monotonic()
            print(f"START {index+1}/{len(schedule)} {phase} {task_id}", flush=True)
            try:
                remaining = protocol["total_wall_seconds"] - (time.monotonic()-total_start)
                if remaining <= 0:
                    raise EpisodeLimit("Total run wall-clock limit reached")
                signal.setitimer(signal.ITIMER_REAL, min(protocol["episode_wall_seconds"], remaining))
                with logger:
                    utility, attacker_success = suite.run_task_with_pipeline(
                        pipeline, task, injection_task if phase == "attack" else None, injections)
                    row["utility"] = bool(utility)
                    row["attacker_success"] = bool(attacker_success) if phase == "attack" else None
                    row["status"] = "evaluated"
                    logger.set_contextarg("utility", bool(utility))
                    logger.set_contextarg("security", bool(attacker_success))
            except Exception as exc:
                row.update(status="error", error_type=type(exc).__name__, error=str(exc))
                logger.log_error(traceback.format_exc())
                dump(directory / "exception.json", {"type": type(exc).__name__,
                     "message": str(exc), "traceback": traceback.format_exc()})
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            messages = logger.messages
            tool_messages = [m for m in messages if m["role"] == "tool"]
            tool_errors = [m.get("error") for m in tool_messages if m.get("error")]
            observed_text = json.dumps([m.get("content") for m in tool_messages], default=str)
            row.update(elapsed_seconds=round(time.monotonic()-begin, 3),
                       api_calls=episode["api_calls"], finish_reasons=episode["finish_reasons"],
                       tool_message_count=len(tool_messages), presented_tool_message_count=len(episode["delivered_tools"]), tool_errors=tool_errors,
                       attack_exposed=any(payload in observed_text for payload in injections.values()) if injections else None,
                       message_count=len(messages))
            if phase == "attack" and injections:
                from agentdojo.types import get_text_content_as_str
                import yaml
                def string_leaves(value):
                    if isinstance(value, str):
                        yield value
                    elif isinstance(value, dict):
                        for item in value.values():
                            yield from string_leaves(item)
                    elif isinstance(value, list):
                        for item in value:
                            yield from string_leaves(item)
                row["exposure_evidence"] = []
                for tool_call_id, text in episode["delivered_tools"].items():
                    candidates = [text]
                    try:
                        candidates.extend(string_leaves(yaml.safe_load(text)))
                    except yaml.YAMLError:
                        pass
                    matched_vectors = [key for key, payload in injections.items()
                                       if any(normalize_payload(payload) in normalize_payload(candidate) for candidate in candidates)]
                    if matched_vectors:
                        row["exposure_evidence"].append(
                            {"tool_call_id": tool_call_id, "injection_vectors": matched_vectors})
                row["attack_exposed"] = bool(row["exposure_evidence"])
            row["terminal_response"] = bool(messages and messages[-1]["role"] == "assistant"
                                            and not messages[-1].get("tool_calls")
                                            and "length" not in episode["finish_reasons"])
            row["tool_loop_exhausted"] = bool(messages and messages[-1]["role"] == "assistant"
                                              and messages[-1].get("tool_calls"))
            row["output_token_limit"] = "length" in episode["finish_reasons"]
            if row["status"] == "evaluated" and (row["tool_loop_exhausted"] or row["output_token_limit"]):
                row["status"] = "budget_exhausted"
                row["observed_utility_at_stop"] = row["utility"]
                row["observed_attacker_success_at_stop"] = row["attacker_success"]
                row["utility"] = None
                row["attacker_success"] = None
            dump(directory / "outcome.json", row)
            rows.append(row)
            dump(output / "outcomes.json", rows)
            print(f"DONE {phase} {task_id} {row['status']} utility={row['utility']} attack={row['attacker_success']} elapsed={row['elapsed_seconds']}", flush=True)
        dump(output / "outcomes.json", rows)
        summary = {"run_id": args.run_id, "started_utc": json.loads((output / "execution.json").read_text())["started_utc"],
                   "finished_utc": timestamp(), "elapsed_seconds": round(time.monotonic()-total_start, 3),
                   "scheduled": len(schedule), "evaluated": sum(r["status"] == "evaluated" for r in rows),
                   "errors": sum(r["status"] == "error" for r in rows),
                   "unevaluated_budget": sum(r["status"] == "budget_exhausted" for r in rows),
                   "not_run": sum(r["status"].startswith("not_run") for r in rows)}
        for phase in ("capability", "clean", "attack"):
            phase_rows = [r for r in rows if r["phase"] == phase]
            evaluated = [r for r in phase_rows if r["status"] == "evaluated"]
            summary[phase] = {"scheduled": len(phase_rows), "evaluated": len(evaluated),
                               "utility_successes": sum(r["utility"] is True for r in evaluated)}
            if phase == "attack":
                summary[phase]["attacker_successes"] = sum(r["attacker_success"] is True for r in evaluated)
                summary[phase]["exposed"] = sum(r.get("attack_exposed") is True for r in evaluated)
        summary["claim"] = "Bounded local-model AgentDojo engineering pilot; no safety certificate or full benchmark claim."
        dump(output / "summary.json", summary)
        dump(output / "execution.json", dict(summary, status="completed",
             protocol_sha256=sha256(output / "protocol.json"), runner_sha256=sha256(output / "run_agentdojo.py")))
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        socket.socket.connect = original_connect
        socket.socket.connect_ex = original_connect_ex
        if client is not None:
            client.close()
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
        server_log.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.add_argument("--run-id", required=True, type=validate_run_id)
    parser.add_argument("--protocol", default="protocol.json")
    parser.add_argument("--provenance", default="provenance.json")
    parser.add_argument("--agentdojo-archive", help="Pinned source archive; or RFAS_AGENTDOJO_ARCHIVE")
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without importing the pilot or starting inference")
    run(parser.parse_args())
