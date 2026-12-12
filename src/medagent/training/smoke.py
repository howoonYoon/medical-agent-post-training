"""Run the SFT smoke test in two Python processes to verify checkpoint resume."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import socket
import subprocess
import sys

from medagent.training.sft import PAUSED


def _run_phase(command, env, log):
    if log is None:
        return subprocess.run(command, env=env, check=False).returncode

    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as child:
        for line in child.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        return child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("e3", "e4"))
    parser.add_argument("--beaker-job", action="store_true", help="Use the Beaker SAN paths and scheduler job ID")
    args, train_args = parser.parse_known_args()
    repo = Path(__file__).resolve().parents[3]
    os.chdir(repo)
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    log_path = None

    if args.beaker_job:
        job_id = env.get("JOB_ID", "")
        if not job_id.isascii() or not job_id.isdecimal():
            parser.error("Submit the Beaker smoke job with qsub to get a numeric JOB_ID.")
        base = Path(env["MEDAGENT_DATA_ROOT"]) / "medical-agent-post-training"
        runs = base / "runs"
        run_id = f"smoke-{job_id}"
        logs = repo / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log_path = logs / f"smoke-{args.experiment}-{run_id}.log"
        env["PYTHONUNBUFFERED"] = "1"

        env["HF_HOME"] = env.get("HF_HOME") or str(base / "model_cache")
        env["HF_HUB_CACHE"] = env.get("HF_HUB_CACHE") or str(Path(env["HF_HOME"]) / "hub")
        env["HF_XET_CACHE"] = env.get("HF_XET_CACHE") or str(Path(env["HF_HOME"]) / "xet")
        snapshot = base / "model_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
        train_args = ["--data-dir", env.get("SFT_DATA_DIR") or str(base / "processed/sft-AsKYDav1/full"),
                      "--model-dir", env.get("QWEN_MODEL_DIR") or str(snapshot),
                      "--runs-dir", str(runs), "--run-id", run_id, *train_args]
        if env.get("QWEN_MODEL_REPORT"):
            train_args += ["--model-report", env["QWEN_MODEL_REPORT"]]

    toolchain_record = Path(sys.prefix) / "bnb_toolchain.path"
    if toolchain_record.is_file():
        toolchain = toolchain_record.read_text(encoding="utf-8").strip()
        library = Path(toolchain) / "lib"
        if not toolchain or not library.is_dir():
            parser.error("The configured bitsandbytes toolchain library directory is missing.")
        parts = [str(library)]
        if env.get("LD_LIBRARY_PATH"):
            parts.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(parts)

    pause_step = env.get("MEDAGENT_SMOKE_PAUSE_STEP") or "3"
    command = [sys.executable, "-m", "medagent.training.sft", "train",
               "--config", str(repo / "configs/smoke_sft.yaml"),
               "--experiment", args.experiment, "--smoke", *train_args]
    with (log_path.open("a", encoding="utf-8") if log_path else nullcontext()) as log:
        if log is not None:
            print(f"Smoke host: {socket.gethostname()}", flush=True)
            print(f"Smoke log: {log_path}", flush=True)
        returncode = _run_phase([*command, "--stop-after-step", pause_step], env, log)
        if returncode == PAUSED:
            returncode = _run_phase([*command, "--resume", "auto", "--expect-resume-step", pause_step], env, log)
        else:
            message = f"Smoke phase 1 failed to pause at checkpoint step {pause_step} (exit {returncode})."
            print(message, file=sys.stderr, flush=True)
            if log is not None:
                print(message, file=log, flush=True)
            if returncode == 0:
                return 1
    return 128 - returncode if returncode < 0 else returncode


if __name__ == "__main__":
    raise SystemExit(main())
