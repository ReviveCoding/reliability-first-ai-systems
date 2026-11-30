from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
from pathlib import Path

SEEDS = (1301, 1303, 1307, 1319, 1327)
THREAD_VARS = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def _run_logged(cmd: list[str], cwd: Path, log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND: " + " ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}); see {log_path}: {' '.join(cmd)}")


def _seed_jobs(root: Path, seed_base: Path, quick: bool, logs: Path, seeds: tuple[int, ...]) -> list[tuple[str, int, list[str], Path]]:
    python = sys.executable
    jobs: list[tuple[str, int, list[str], Path]] = []
    for seed in seeds:
        a_cmd = [python, "-m", "experiments.agent_control_v9", "--root", str(seed_base / f"a_{seed}"), "--seeds", str(seed)]
        p_cmd = [python, "-m", "experiments.pht_alarm_v9", "--project-root", str(root), "--output", str(seed_base / f"pht_{seed}"), "--seeds", str(seed)]
        b_cmd = [python, "-m", "experiments.box_correction_v9", "--root", str(seed_base / f"abc_{seed}"), "--seeds", str(seed)]
        c_cmd = [python, "-m", "experiments.cause_recovery_v9", "--output-dir", str(seed_base / f"c_{seed}"), "--seeds", str(seed)]
        if quick:
            a_cmd.append("--quick")
            p_cmd.extend(["--datasets", "synthetic", "--quick"])
            b_cmd.append("--quick")
            c_cmd.extend(["--regimes", "mixture_shift", "low_recoverability_stress", "--quick"])
        jobs.extend(
            [
                ("a", seed, a_cmd, logs / f"a_{seed}.log"),
                ("pht", seed, p_cmd, logs / f"pht_{seed}.log"),
                ("abc", seed, b_cmd, logs / f"abc_{seed}.log"),
                ("c", seed, c_cmd, logs / f"c_{seed}.log"),
            ]
        )
    return jobs


def _run_project_jobs(project: str, jobs: list[tuple[str, int, list[str], Path]], cwd: Path, env: dict[str, str]) -> None:
    selected = [job for job in jobs if job[0] == project]
    # Each seed is isolated in its own process. This avoids BLAS state leakage and
    # makes a failed seed independently inspectable. Thread count stays at one.
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(selected), 5)) as pool:
        futures = {
            pool.submit(_run_logged, cmd, cwd, log_path, env): (seed, log_path)
            for _, seed, cmd, log_path in selected
        }
        for future in concurrent.futures.as_completed(futures):
            seed, log_path = futures[future]
            try:
                future.result()
                print(f"[{project}] seed {seed} complete")
            except Exception as exc:
                raise RuntimeError(f"{project} seed {seed} failed; inspect {log_path}") from exc


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce AI Reliability v9 in isolated seed processes.")
    ap.add_argument("--root", default=".", help="Path to the extracted v9 package containing experiments/ and data/")
    ap.add_argument("--quick", action="store_true", help="Use each experiment's reduced-size quick protocol")
    ap.add_argument("--force", action="store_true", help="Remove prior full_v9 and seed-run outputs")
    ap.add_argument("--skip-transfer", action="store_true", help="Skip the exploratory paper-inspired PHT transfer")
    ap.add_argument("--keep-seed-runs", action="store_true", help="Keep intermediate per-seed directories after merging")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not (root / "experiments").is_dir() or not (root / "analysis").is_dir():
        raise FileNotFoundError("--root must be the extracted v9 package directory containing experiments/ and analysis/")

    out = root / "full_v9"
    seed_base = root / ".v9_seed_runs"
    logs = root / ".v9_seed_logs"
    if args.force:
        for path in (out, seed_base, logs):
            if path.exists():
                shutil.rmtree(path)
    seed_base.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(THREAD_VARS)
    env["PYTHONHASHSEED"] = "0"

    run_seeds = (SEEDS[0],) if args.quick else SEEDS
    jobs = _seed_jobs(root, seed_base, args.quick, logs, run_seeds)
    projects = ("a", "pht", "c") if args.quick else ("a", "pht", "abc", "c")
    for project in projects:
        _run_project_jobs(project, jobs, root, env)

    if args.quick:
        quick_out = root / "quick_v9"
        quick_out.mkdir(parents=True, exist_ok=True)
        _run_logged([sys.executable, "-m", "pytest", "-q", "tests/test_v9.py"], root, logs / "quick_tests.log", env)
        receipt = {
            "mode": "quick",
            "seed": run_seeds[0],
            "projects": ["a", "pht_synthetic", "abc_contract_tests", "c_mixture_and_low_recovery"],
            "status": "PASS",
            "note": "Reduced-size smoke reproduction; not a numerical reproduction of the full-sample v9 claims.",
        }
        import json
        (quick_out / "quick_reproduction_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        quick_logs = quick_out / "logs"
        quick_logs.mkdir(exist_ok=True)
        for log in logs.glob("*.log"):
            shutil.copy2(log, quick_logs / log.name)
        print("v9 quick smoke reproduction complete")
        if not args.keep_seed_runs:
            shutil.rmtree(seed_base, ignore_errors=True)
            shutil.rmtree(logs, ignore_errors=True)
        return

    _run_logged(
        [sys.executable, "-m", "analysis.merge_v9_seed_runs", "--root", str(root), "--seed-base", str(seed_base)],
        root,
        logs / "merge.log",
        env,
    )

    report_logs = out / "reports" / "seed_logs"
    report_logs.mkdir(parents=True, exist_ok=True)
    for log in logs.glob("*.log"):
        shutil.copy2(log, report_logs / log.name)

    transfer_out = out / "results" / "pht_lstm_transfer"
    if args.skip_transfer or args.quick:
        transfer_out.mkdir(parents=True, exist_ok=True)
        status = "SKIPPED_QUICK_PROTOCOL" if args.quick else "SKIPPED_BY_FLAG"
        (transfer_out / "summary.json").write_text(
            "{\n"
            '  "experiment": "PHT_LSTM_transfer_v9",\n'
            f'  "status": "{status}",\n'
            '  "seeds": [],\n'
            '  "aggregate": {},\n'
            '  "runs": [],\n'
            '  "limitations": ["Exploratory transfer was not executed in this reproduction mode."]\n'
            "}\n",
            encoding="utf-8",
        )
    else:
        _run_logged(
            [
                sys.executable,
                "-m",
                "experiments.pht_lstm_transfer_v9",
                "--root",
                str(root),
                "--output",
                str(transfer_out),
                "--seeds",
                "1301",
                "1303",
            ],
            root,
            logs / "pht_lstm_transfer.log",
            env,
        )
        shutil.copy2(logs / "pht_lstm_transfer.log", report_logs / "pht_lstm_transfer.log")

    _run_logged([sys.executable, "-m", "experiments.integration_v9", "--root", str(root)], root, logs / "integration.log", env)
    shutil.copy2(logs / "integration.log", report_logs / "integration.log")

    _run_logged([sys.executable, "-m", "analysis.build_v9_report"], root, logs / "report.log", env)
    shutil.copy2(logs / "report.log", report_logs / "report.log")

    _run_logged([sys.executable, "verify_v9.py"], root, logs / "verify.log", env)
    shutil.copy2(logs / "verify.log", report_logs / "verify.log")
    print("v9 full reproduction, report, and verification complete")

    if not args.keep_seed_runs:
        shutil.rmtree(seed_base, ignore_errors=True)
        shutil.rmtree(logs, ignore_errors=True)


if __name__ == "__main__":
    main()
