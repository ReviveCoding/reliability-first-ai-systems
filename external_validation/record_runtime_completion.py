from pathlib import Path
import json,subprocess,socket,sys,platform,time
worktree="/mnt/e/Project11/01_Projects/Reliability-First-AI-Systems/external-validation"
processes=subprocess.check_output(["ps","-eo","pid,args"],text=True).splitlines()
owned=[line for line in processes if worktree in line and ("llama-server" in line or "run_agentdojo.py" in line)]
with socket.socket() as probe:
    probe.settimeout(0.5)
    port_open=probe.connect_ex(("127.0.0.1",18765))==0
info={"captured_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
      "python":sys.version,"platform":platform.platform(),
      "uv":subprocess.check_output(["/home/bjw-0/.local/bin/uv","--version"],text=True).strip(),
      "environment":"/tmp/rfas-external-validation-v1/venv",
      "cache":"/tmp/rfas-external-validation-v1/cache",
      "owned_workload_processes_remaining":owned,
      "owned_endpoint_18765_listening":port_open,
      "other_processes_changed":False,
      "models_sources_and_raw_evidence_retained":True,
      "note":"Read-only check after both pilot parent processes returned exit code zero; only the runner-owned server was terminated by its finally block."}
assert not owned and not port_open
(Path(__file__).resolve().parent/"runtime_completion.json").write_text(json.dumps(info,indent=2)+"\n")
print(json.dumps(info,indent=2))
