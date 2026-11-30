# Continue from the v0.13.3 release on another computer

Restore the sealed full handoff, then update its fresh repository offline using the verified v0.13.3 Git bundle. This brings the current reports and publication checks into the restored checkout while retaining the original research archives, models, runtime inputs, dependency wheels, and evidence. The sealed handoff manifest and payload remain unchanged.

The release bundle restores commit `2c74d8272d9f11c0be9bd52b02c60862cae7b0b3`. It does not follow later changes on `main`; these instructions may be newer than the released code.

## Files to transfer

Copy these items from `E:/Project11/01_Projects/Reliability-First-AI-Systems/handoff/` into one transfer directory on the destination computer, retaining the relative paths:

| Relative path | Purpose |
| --- | --- |
| `Reliability_First_AI_Systems_Resume_20261130.zip` | Sealed full handoff at research commit `3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151` |
| `Reliability_First_AI_Systems_Resume_20261130.zip.sha256` | Original transfer checksum |
| `releases/v0.13.3-research-preview/` | Published reports, source ZIP, Git bundle, release verification, and checksums |

The commands below use the Git bundle inside the release directory. The source ZIP is an additional source snapshot; it is not needed for this restoration procedure. The release files are also available from the private [v0.13.3 release](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/tag/v0.13.3-research-preview).

For future image experiments, copy the separate `E:/datasets/image/bdd100k` and `E:/datasets/image/KITTI/object` directories as well. Full image datasets are outside the handoff ZIP. Retain `assets/EXTERNAL_DATASETS.json` as the source-location record and configure the destination dataset paths when resuming those experiments.

## Prerequisites and identities

Install Git and Python 3.12 x64 for core restoration on Windows x64 or Linux x86_64. The recorded pilot additionally requires Python 3.10 on Linux x86_64, with Ubuntu 22.04 under WSL as the verified configuration. Interpreters and operating systems are separate prerequisites. No GitHub connection is needed for the offline commands below.

| Item | Required identity |
| --- | --- |
| Sealed handoff ZIP SHA-256 | `a25305a26f4729b338f4246b40eb82c6b27a87643f227a5c823e548b53bf22b9` |
| Release Git bundle SHA-256 | `0b63f75a7ab50a28df84ea2edbb0d6c2984f48b064781e69c66bac0b8d854c68` |
| Base repository commit | `3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151` |
| Released repository commit | `2c74d8272d9f11c0be9bd52b02c60862cae7b0b3` |

Use a short, new extraction path. The extraction and restoration destinations must not exist. Keep installed virtual environments local to the destination computer and create a fresh environment there.

## Windows PowerShell

Adjust the first two paths. The helper functions stop on a failed native command. Git's trusted-directory setting applies only to each command, including on exFAT; no global Git setting is changed.

```powershell
$ErrorActionPreference = 'Stop'
$RfasTransfer = 'E:/RFAS-transfer'
$RfasPackage = 'E:/RFAS-v0133'
$RfasArchive = Join-Path $RfasTransfer 'Reliability_First_AI_Systems_Resume_20261130.zip'
$RfasBundle = Join-Path $RfasTransfer 'releases/v0.13.3-research-preview/Reliability_First_AI_Systems_v0.13.3_Repository.bundle'
$RfasRepo = Join-Path $RfasPackage 'repo'
$RfasRepoGit = $RfasRepo.Replace('\', '/')
$RfasCoreEnv = Join-Path $RfasPackage 'core_env'
$RfasCorePython = Join-Path $RfasCoreEnv 'Scripts/python.exe'
$RfasBase = '3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151'
$RfasExpected = '2c74d8272d9f11c0be9bd52b02c60862cae7b0b3'

function Invoke-RfasPython {
    & py -3.12 @args
    if ($LASTEXITCODE -ne 0) { throw 'Python command failed.' }
}
function Invoke-RfasGit {
    & git -c "safe.directory=$RfasRepoGit" -C $RfasRepo @args
    if ($LASTEXITCODE -ne 0) { throw 'Git command failed.' }
}
function Invoke-RfasCore {
    & $RfasCorePython @args
    if ($LASTEXITCODE -ne 0) { throw 'Core verification failed.' }
}

if (Test-Path $RfasPackage) { throw 'Choose a new extraction directory.' }
$RfasHashCheck = "import hashlib,pathlib,sys; p=pathlib.Path(sys.argv[1]); h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(); print(h); sys.exit(0 if h == sys.argv[2] else 'SHA-256 mismatch')"
Invoke-RfasPython -c $RfasHashCheck $RfasArchive 'a25305a26f4729b338f4246b40eb82c6b27a87643f227a5c823e548b53bf22b9'
Invoke-RfasPython -c $RfasHashCheck $RfasBundle '0b63f75a7ab50a28df84ea2edbb0d6c2984f48b064781e69c66bac0b8d854c68'
Invoke-RfasPython -m zipfile -e $RfasArchive $RfasPackage
Invoke-RfasPython "$RfasPackage/restore.py" verify --zip-crc
Invoke-RfasPython "$RfasPackage/restore.py" restore --with-originals --with-evidence

if ((Invoke-RfasGit rev-parse HEAD) -ne $RfasBase) { throw 'Unexpected base commit.' }
if (Invoke-RfasGit status --porcelain) { throw 'The restored checkout has local changes.' }
Invoke-RfasGit bundle verify $RfasBundle
Invoke-RfasGit fetch --no-tags $RfasBundle refs/heads/main
if ((Invoke-RfasGit rev-parse FETCH_HEAD) -ne $RfasExpected) { throw 'Unexpected release commit.' }
Invoke-RfasGit merge --ff-only FETCH_HEAD
if ((Invoke-RfasGit rev-parse HEAD) -ne $RfasExpected) { throw 'Release update did not complete.' }
if (-not (Test-Path "$RfasRepo/.git" -PathType Container)) { throw 'Standalone Git directory required.' }
if (Invoke-RfasGit status --porcelain) { throw 'The updated checkout has local changes.' }

Invoke-RfasPython "$RfasPackage/restore.py" environment --venv $RfasCoreEnv
Set-Location $RfasRepo
Invoke-RfasCore tools/verify_source_snapshot.py
Invoke-RfasCore tools/verify_report_assets.py
Invoke-RfasCore tools/verify_publication.py
Invoke-RfasCore external_validation/check_evidence.py
Invoke-RfasCore -m pytest -q
Invoke-RfasCore smoke_v13.py --output smoke_receipt.json
```

## Linux or WSL Bash

Adjust the transfer and extraction paths. Keep the environment directory on the native Linux filesystem when the package is on exFAT. Choose a new environment path if the example already exists.

```bash
set -euo pipefail
rfas_transfer='/path/to/RFAS-transfer'
rfas_package="$HOME/RFAS-v0133"
rfas_archive="$rfas_transfer/Reliability_First_AI_Systems_Resume_20261130.zip"
rfas_bundle="$rfas_transfer/releases/v0.13.3-research-preview/Reliability_First_AI_Systems_v0.13.3_Repository.bundle"
rfas_repo="$rfas_package/repo"
rfas_core_env="$HOME/.cache/rfas-v0133-core"
rfas_base='3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151'
rfas_expected='2c74d8272d9f11c0be9bd52b02c60862cae7b0b3'

rfas_hash() {
    python3.12 -c 'import hashlib,pathlib,sys; p=pathlib.Path(sys.argv[1]); h=hashlib.file_digest(p.open("rb"),"sha256").hexdigest(); print(h); sys.exit(0 if h == sys.argv[2] else "SHA-256 mismatch")' "$1" "$2"
}
rfas_git() {
    git -c "safe.directory=$rfas_repo" -C "$rfas_repo" "$@"
}

test ! -e "$rfas_package"
test ! -e "$rfas_core_env"
rfas_hash "$rfas_archive" 'a25305a26f4729b338f4246b40eb82c6b27a87643f227a5c823e548b53bf22b9'
rfas_hash "$rfas_bundle" '0b63f75a7ab50a28df84ea2edbb0d6c2984f48b064781e69c66bac0b8d854c68'
python3.12 -m zipfile -e "$rfas_archive" "$rfas_package"
python3.12 "$rfas_package/restore.py" verify --zip-crc
python3.12 "$rfas_package/restore.py" restore --with-originals --with-evidence

test "$(rfas_git rev-parse HEAD)" = "$rfas_base"
test -z "$(rfas_git status --porcelain)"
rfas_git bundle verify "$rfas_bundle"
rfas_git fetch --no-tags "$rfas_bundle" refs/heads/main
test "$(rfas_git rev-parse FETCH_HEAD)" = "$rfas_expected"
rfas_git merge --ff-only FETCH_HEAD
test "$(rfas_git rev-parse HEAD)" = "$rfas_expected"
test -d "$rfas_repo/.git"
test -z "$(rfas_git status --porcelain)"

python3.12 "$rfas_package/restore.py" environment --venv "$rfas_core_env"
cd "$rfas_repo"
"$rfas_core_env/bin/python" tools/verify_source_snapshot.py
"$rfas_core_env/bin/python" tools/verify_report_assets.py
"$rfas_core_env/bin/python" tools/verify_publication.py
"$rfas_core_env/bin/python" external_validation/check_evidence.py
"$rfas_core_env/bin/python" -m pytest -q
"$rfas_core_env/bin/python" smoke_v13.py --output smoke_receipt.json
```

## Continue research

The restored `original_v13/AI_Reliability_Revision_v13/` directory contains the complete original raw-result files. The updated repository contains the v0.13.3 comprehensive report, resume brief, and publication manifest. The package still contains the recorded models, source/runtime archives, and offline wheelhouses. Both original archive identities remain enforced by `restore.py verify`.

For the pilot environment, follow [Rebuild the pilot environment without inference](PORTABLE_HANDOFF.md#rebuild-the-pilot-environment-without-inference). If the checkout is outside the extracted handoff, set `RFAS_PACKAGE_ROOT` to that handoff directory before using the pilot commands. Keep pilot environments on the native Linux filesystem and use a new run ID for any future evaluation.

Configure Git identity and private-repository authentication on the destination computer when ready to push work. The offline restore does not transfer credentials. Contract tests, document checks, and stored-evidence verification establish restoration integrity; future experimental runs should record their own hardware, environment, and results.
