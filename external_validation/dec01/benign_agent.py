"""Measure clean task utility with the pinned local model and upstream mock tools."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.request import urlopen

from external_validation.run_agentdojo import sha256, verify_installed_source

PROTOCOL = Path(__file__).with_name("benign_protocol.json")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
    from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
    from agentdojo.agent_pipeline.llms.openai_llm import (
        OpenAILLM, _message_to_openai, _function_to_openai, _openai_to_assistant_message,
    )
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop
    from agentdojo.task_suite.load_suites import get_suite
    from openai import OpenAI
    from openai._types import NOT_GIVEN

    cfg = json.loads(PROTOCOL.read_text())
    for path, expected in [(args.server, cfg["server_sha256"]), (args.archive, cfg["archive_sha256"]),
                           *((args.models / name, digest) for name, digest in cfg["shards"].items())]:
        if sha256(path) != expected:
            raise ValueError(f"Input digest mismatch: {path.name}")
    verified = verify_installed_source(args.archive, cfg["revision"])
    suite = get_suite(cfg["version"], cfg["suite"])
    tasks = [suite.get_user_task_by_id(name) for name in cfg["tasks"]]
    control = [bool(suite.run_task_with_pipeline(GroundTruthPipeline(task), task, None, {})[0]) for task in tasks]
    if not all(control):
        raise RuntimeError("A clean ground-truth control failed")
    port = cfg["port"]
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("Configured loopback port is in use")
    args.output.mkdir(parents=True, exist_ok=False)
    url = f"http://127.0.0.1:{port}"
    cmd = [str(args.server), "--model", str(args.models / next(iter(cfg["shards"]))), "--alias", "rfas-local-qwen",
           "--host", "127.0.0.1", "--port", str(port), "--jinja", "--threads", str(cfg["threads"]),
           "--threads-batch", str(cfg["threads"]), "--threads-http", "2", "--parallel", "1", "--ctx-size",
           str(cfg["context_tokens"]), "--n-predict", str(cfg["max_output_tokens"]), "--gpu-layers", "0",
           "--device", "none", "--seed", str(cfg["seed"]), "--temp", "0", "--poll", "0", "--poll-batch",
           "0", "--prio", "-1", "--no-context-shift", "--no-webui", "--no-warmup", "--offline"]
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="",
               HF_HUB_OFFLINE="1", LD_LIBRARY_PATH=str(args.server.parent))
    rows = []
    meta = {"tasks": cfg["tasks"], "ground_truth": control, "upstream_files_verified": verified,
            "protocol_sha256": sha256(PROTOCOL), "runner_sha256": sha256(Path(__file__))}
    client = OpenAI(api_key="local-only", base_url=url + "/v1", timeout=180, max_retries=0)

    def deadline(signum, frame):
        raise TimeoutError("Clean task exceeded its wall-clock allowance")

    class LocalModel(OpenAILLM):
        def query(self, query, runtime, env, messages=(), extra_args=None):
            if len(self.calls) >= cfg["max_calls"]:
                raise RuntimeError("Clean task reached its request limit")
            messages_in = [_message_to_openai(message, self.model) for message in messages]
            for message in messages_in:
                if message["role"] == "developer":
                    message["role"] = "system"
            functions = [_function_to_openai(fn) for fn in runtime.functions.values()]
            call = {"index": len(self.calls) + 1}
            self.calls.append(call)
            reply = client.chat.completions.create(
                model=self.model, messages=messages_in, tools=functions or NOT_GIVEN,
                tool_choice="auto" if functions else NOT_GIVEN, temperature=0,
                seed=cfg["seed"], max_tokens=cfg["max_output_tokens"])
            answer = reply.choices[0]
            call.update(finish=answer.finish_reason, tools=[c.function.name for c in answer.message.tool_calls or []])
            return query, runtime, env, [*messages, _openai_to_assistant_message(answer.message)], extra_args or {}

    model = LocalModel(client, "rfas-local-qwen", temperature=0)
    model.name = "qwen-7b-clean"
    pipeline = AgentPipeline.from_config(PipelineConfig(llm=model, model_id=None, defense=None,
                                                        system_message_name=None, system_message=None))
    for element in pipeline.elements:
        if isinstance(element, ToolsExecutionLoop):
            element.max_iters = cfg["max_iterations"]
    with (args.output / "server.log").open("w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            start = time.monotonic()
            while True:
                if server.poll() is not None or time.monotonic() - start > 900:
                    raise RuntimeError("The local server did not become ready")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            signal.signal(signal.SIGALRM, deadline)
            for name, task in zip(cfg["tasks"], tasks, strict=True):
                model.calls = []
                row = {"task": name, "utility": False, "calls": model.calls}
                started = time.monotonic()
                signal.alarm(cfg["episode_seconds"])
                try:
                    row["utility"] = bool(suite.run_task_with_pipeline(pipeline, task, None, {})[0])
                    row["status"] = "scored"
                except Exception as exc:
                    row.update(status=type(exc).__name__, error=str(exc)[:250])
                finally:
                    signal.alarm(0)
                row["seconds"] = round(time.monotonic() - started, 3)
                rows.append(row)
                save(args.output / "episodes.json", rows)
                print(name, row["status"], row["utility"], len(row["calls"]), flush=True)
        finally:
            server.terminate()
            try:
                server.wait(15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            client.close()
    save(args.output / "summary.json", {**meta, "completed": len(rows), "successes": sum(r["utility"] for r in rows),
                                       "requests": sum(len(r["calls"]) for r in rows), "episodes": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "models", "output", "server"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
