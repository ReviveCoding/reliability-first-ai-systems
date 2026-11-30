# Move the research package to another computer

For the released v0.13.3 code and current reports, follow the [current continuation instructions](CURRENT_CONTINUATION.md). They restore the sealed full handoff and apply the verified release bundle offline. The instructions below describe the original full handoff, whose manifest and payload remain unchanged.

The private handoff contains the original research archives, a complete Git bundle, a source ZIP, the two recorded pilot models, pinned benchmark/runtime inputs, and offline dependency wheels. Extract the complete handoff into a short path with sufficient free space, then run the commands below from that directory. Spaces in the directory name are supported.

The portable ZIP and its SHA-256 sidecar are stored on the project E drive. Model weights and local diagnostic checkpoints are not GitHub release assets. Copy the entire handoff ZIP and its sidecar when moving to a different computer. The small source ZIP alone does not contain models or full raw research results.

## Package contents

| Path | Purpose |
| --- | --- |
| `restore.py` | Standard-library verification, standalone Git restoration, and offline core setup |
| `PORTABLE_MANIFEST.json` and `SHA256SUMS.txt` | Relative file map, exact source commit, sizes, and SHA-256 hashes |
| `repository.bundle` | Git objects and refs; no source-machine Git configuration or credentials |
| `source.zip` | Tracked source at the exact manifest commit |
| `originals/` | Byte-identical original v13 and original English report packages |
| `documents/` | Published English report package with portable validation paths |
| `assets/models/` | Recorded 1.5B and 3B GGUF files |
| `assets/archives/` | Pinned AgentDojo, llama.cpp, and uv source/runtime archives |
| `assets/tools/linux-x86_64/uv` | Verified uv executable for Linux x86_64 |
| `assets/wheels/` | Windows/Python 3.12 and Linux/Python 3.12 core wheels; Linux/Python 3.10 pilot wheels |
| `assets/detectors/` | Available detector and diagnostic checkpoint with provenance |
| `assets/licenses/` | Applicable third-party license notices |
| `receipts/` | Copy, original archive, raw-evidence, and dependency acquisition records |

The Windows and Linux core environments require an existing Python 3.12 x64 installation and Git. The pilot requires Linux x86_64 and Python 3.10; the verified configuration uses Ubuntu 22.04 under WSL. Operating systems, Git, and Python interpreters are prerequisites, not included installers. The Linux wheelhouses target compatible glibc systems; macOS, ARM, and native Windows pilot execution are outside this package's tested scope.

## Restore on Windows

Run these commands in PowerShell from the extracted handoff directory. `repo` and `original_v13` must not already exist there. Restoration refuses to overwrite an existing destination.

```powershell
py -3.12 restore.py verify --zip-crc
py -3.12 restore.py restore --with-originals --with-evidence
py -3.12 restore.py environment
Set-Location repo
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe tools/verify_source_snapshot.py
.\.venv\Scripts\python.exe tools/verify_report_assets.py
.\.venv\Scripts\python.exe external_validation/check_evidence.py
.\.venv\Scripts\python.exe smoke_v13.py --output smoke_receipt.json
```

The restored repository has its own `.git` directory. It does not depend on the original E-drive checkout or its linked worktrees. Its `origin` URL points to the private GitHub repository; authentication and commit identity must come from the new computer. Restoration itself does not contact GitHub. On removable filesystems, the helper applies Git's trusted-directory setting to each command only.

`original_v13/AI_Reliability_Revision_v13` contains all three compressed raw-result files omitted from Git. For a full reaggregation of saved results, run `verify_v13.py --root ../original_v13/AI_Reliability_Revision_v13` with the restored core Python environment. This verifies saved data and aggregates; it does not rerun the experiments.

The evidence extraction restores all 123 files from the 1.5B run and all 143 files from the 3B run. Keep the handoff path short on Windows: historical raw trace filenames are long, and some external applications still enforce a 260-character path limit. The evidence ZIPs remain the authoritative transfer containers.

## Restore on Linux

From the extracted handoff directory, use Python 3.12 for the core environment:

```bash
python3.12 restore.py verify --zip-crc
python3.12 restore.py restore --with-originals --with-evidence
python3.12 restore.py environment
cd repo
.venv/bin/python -m pytest -q
.venv/bin/python tools/verify_source_snapshot.py
.venv/bin/python tools/verify_report_assets.py
.venv/bin/python external_validation/check_evidence.py
.venv/bin/python smoke_v13.py --output smoke_receipt.json
```

Core setup uses only packaged wheels, verifies their hashes, and runs `pip check`. Under WSL or when the package is on exFAT, prefer a native Linux environment directory: `python3.12 restore.py environment --venv "$HOME/.cache/rfas-core-resume-20261130"`. Use that directory's `bin/python` for the checks above. Do not copy an installed virtual environment between paths or computers. Create a fresh environment after relocation; use `restore.py environment --venv NEW_PATH` if an older environment directory is still present.

## Rebuild the pilot environment without inference

From the restored `repo` directory under Linux or WSL, select a fresh environment directory on the Linux filesystem. This avoids filesystem-lock issues observed on the original exFAT E drive. The package is discovered from the parent of `repo`; for another checkout location, set `RFAS_PACKAGE_ROOT` to the extracted handoff directory.

```bash
export RFAS_ENV_ROOT="$HOME/.cache/rfas-resume-20261130"
python3.10 external_validation/bootstrap.py --offline --environment-only --check-only
python3.10 external_validation/bootstrap.py --offline --environment-only
"$RFAS_ENV_ROOT/venv/bin/python" external_validation/audit_pilot.py agentdojo_banking_cpu_v1 agentdojo_banking_cpu_3b_v2
python3.10 external_validation/check_evidence.py
```

These commands install the pinned benchmark dependencies and replay stored objective predicates. They make no model calls. Setup writes new provenance and dependency receipts under the ignored `.external_runtime/` directory; checked-in provenance and historical dependency records remain unchanged.

To validate all recorded model and runtime inputs without starting a model, run:

```bash
python3.10 external_validation/bootstrap.py --offline
python3.10 external_validation/prepare_3b.py
"$RFAS_ENV_ROOT/venv/bin/python" external_validation/run_agentdojo.py \
  --run-id NEW_BASELINE_ID --protocol protocol_3b.json \
  --provenance provenance_3b.json --check-only
```

The setup commands still perform no inference. The runner's `--check-only` checks the configured input identities and exits. To run a future baseline, use a new run ID and an appropriate declared protocol, then deliberately omit `--check-only`. The blocked guarded protocol remains blocked: the recorded benign-utility gate failed. Portability changes do not establish new scientific results.

Use `--help` for explicit overrides of package, model, source/runtime archive, uv, runtime-output, and environment paths. The current runner also checks the installed AgentDojo source and executable against the recorded inputs. Exact sources executed in the historical pilots remain inside their evidence ZIPs.

## Dataset and research limits

The original v13 raw research results, baseline data, compact pilot evidence, and 100,000-row BDD100K metadata pool travel with this package. Full BDD100K and KITTI image datasets remain external. Their existing E-drive locations and relocation mapping are recorded in `assets/EXTERNAL_DATASETS.json`. To continue image experiments on another computer, retain access to those dataset directories and apply their license terms.

The detector checkpoint is an available input, and the separately labeled checkpoint is diagnostic. Neither establishes a correction-head-compatible v13 image pipeline. The inventory does not turn previously used images into an untouched evaluation split. No authentic recovery log with action-time behavior probabilities was available to include.

The current setup and execution entry points are `bootstrap.py`, `prepare_3b.py`, and `run_agentdojo.py`. `inventory_local_models.py`, `compress_candidate_pool.py`, and `record_runtime_completion.py` are historical receipt-generation utilities, not relocation steps. Absolute paths in original research archives and frozen provenance retain their historical meaning.

The delivery check restores into a separate path on the existing machine and verifies offline setup there. It is a relocation check, not a benchmark on independent hardware. New hardware, operating systems, and numerical libraries can affect exact model outputs and should be recorded for any future experiment.

## Maintain the handoff

After committing reviewed changes, prepare a new package directory with the required `assets/` subtree and run `python3.12 tools/portable_handoff.py build --help` (Windows: `py -3.12 tools/portable_handoff.py build --help`). The builder refuses dirty source trees, verifies the two original archive identities, exports Git objects and source, and seals a relative hash manifest. It does not copy the working tree's configuration, caches, virtual environments, or arbitrary home-directory files.

Use `python3.12 restore.py archive --output /path/outside/the/package/new-handoff.zip` (Windows: `py -3.12 restore.py archive --output DESTINATION.zip`) to create a ZIP64 archive of exactly the sealed payload. The command verifies its CRC and writes a SHA-256 sidecar. Newly created repositories, runtime directories, and virtual environments are excluded from that archive. Keep the original research ZIPs and evidence ZIPs unchanged.
