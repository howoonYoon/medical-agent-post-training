"""Train E5 and E6 from a common E4 adapter using matched online FHIR rollouts."""

import argparse
from collections import Counter
import gc
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from time import monotonic

from medagent.data.tasks import stable_id
from medagent.evaluation.rollout import CONTEXT_TOKENS, TOTAL_TOKENS, TURN_TOKENS
from medagent.fhir.failures import MAX_CALLS, MAX_RETRIES
from medagent.fhir.index import INDEX_FILENAME, RECORDS_FILENAME
from medagent.training.config import load_config
from medagent.training.dataset import sha256_file
from medagent.training.grpo_data import load_training_cases
from medagent.training.model import load_tokenizer, model_directory, training_device
from medagent.training.run import atomic_json, lock_run, read_json, run_path
from medagent.training.sft import _publish_adapter


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def _print(value):
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def _e4_source(args, config, model_path, dataset_sha):
    run = run_path(args.runs_dir, "e4", args.e4_run_id, smoke=False)
    path = run / "run_manifest.json"
    manifest = read_json(path)
    expected = {"status": "completed", "experiment": "e4", "run_id": args.e4_run_id, "smoke": False,
                "model_revision": config["model_revision"], "model_path": str(model_path), "settings": config,
                "dataset_manifest_sha256": dataset_sha, "lora_weights_updated": True}
    if (any(manifest.get(key) != value for key, value in expected.items())
            or manifest["optimizer_steps"] != manifest["optimizer_target_steps"]):
        raise ValueError("E4 source run is incomplete or has different data, model, or settings")
    adapter = run / "adapter"
    return adapter, {"e4_run_id": args.e4_run_id, "e4_run_sha256": sha256_file(path),
                     "e4_adapter_sha256": {name: sha256_file(adapter / name) for name in ADAPTER_FILES}}


def _checkpoints(run):
    files = (*ADAPTER_FILES, "training_state.pt")
    return sorted((path for path in run.iterdir() if re.fullmatch(r"checkpoint-[0-9]{6}", path.name)
                   and path.is_dir() and not path.is_symlink()
                   and all((path / name).is_file() and (path / name).stat().st_size for name in files)),
                  key=lambda path: path.name, reverse=True)


def _save_checkpoint(run, trainer, initial_hash, metrics):
    import torch

    step = len(metrics)
    destination = run / f"checkpoint-{step:06d}"
    with TemporaryDirectory(prefix=".checkpoint-", dir=run) as temporary:
        stage = Path(temporary) / "ready"
        trainer.model.save_pretrained(stage, selected_adapters=["default"], safe_serialization=True)
        torch.save({"step": step, "metrics": metrics, "initial_parameter_sha256": initial_hash,
                    "optimizer": trainer.optimizer.state_dict(), "scaler": trainer.scaler.state_dict(),
                    "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state()}, stage / "training_state.pt")
        stage.rename(destination)
    for old in _checkpoints(run)[2:]:
        if old.resolve().parent == run.resolve() and not old.is_symlink():
            shutil.rmtree(old)
    return destination


def _restore(trainer, checkpoint):
    import torch

    state = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=True)
    if int(checkpoint.name.split("-")[1]) != state["step"] or len(state["metrics"]) != state["step"]:
        raise ValueError("checkpoint step and saved training metrics disagree")
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    return state["initial_parameter_sha256"], state["metrics"]


def _fit(args, run, index, cases, model_path, config, precision, dtype, e4, tokenizer, started, experiment,
         recovery_states=None):
    import torch

    from medagent.training.grpo_policy import GroupTrainer, load_policy, parameter_sha256

    run.mkdir(mode=0o700, exist_ok=True)
    manifest_path = run / "run_manifest.json"
    if manifest_path.exists():
        previous = read_json(manifest_path)
        if (previous["status"] == "completed" and not all((run / "adapter" / name).is_file() for name in ADAPTER_FILES)):
            raise ValueError(f"{experiment} completed adapter is missing")
        _print(previous)
        return previous["status"]
    if monotonic() - started >= args.time_budget_seconds:
        return "paused"
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    checkpoints = _checkpoints(run)
    checkpoint = checkpoints[0] if checkpoints else None
    model, policy = load_policy(model_path, config, dtype, checkpoint or e4, e4)
    trainer = GroupTrainer(model, tokenizer, policy, args, precision)
    if checkpoint:
        initial_hash, metrics = _restore(trainer, checkpoint)
    else:
        initial_hash, metrics = parameter_sha256(policy), []

    while len(metrics) < args.steps:
        if monotonic() - started >= args.time_budget_seconds:
            if metrics and (checkpoint is None or int(checkpoint.name.split("-")[1]) < len(metrics)):
                _save_checkpoint(run, trainer, initial_hash, metrics)
            _print({"status": "paused", "experiment": experiment, "optimizer_steps": len(metrics), "run": str(run)})
            return "paused"
        offset = len(metrics) * args.prompts_per_step
        selected = [cases[i % len(cases)] for i in range(offset, offset + args.prompts_per_step)]
        step_started = monotonic()
        reward = "e6" if experiment in ("e6-pilot-control", "e6-recovery") else experiment
        update = trainer.step(index, selected, reward, recovery_states=recovery_states)
        metrics.append({"step": len(metrics) + 1, **update, "update_seconds": monotonic() - step_started})
        _print({"event": "optimizer_step", "experiment": experiment, **metrics[-1]})
        if len(metrics) % args.save_steps == 0 or len(metrics) == args.steps:
            checkpoint = _save_checkpoint(run, trainer, initial_hash, metrics)

    updated = parameter_sha256(policy) != initial_hash
    signal_groups = sum(group["reward_std"] > 1e-8 for item in metrics for group in item["groups"])
    adapter = None
    if updated and signal_groups:
        adapter = run / "adapter"
        if not adapter.exists():
            _publish_adapter(run, tokenizer, checkpoint=checkpoint)
        elif any(sha256_file(adapter / name) != sha256_file(checkpoint / name) for name in ADAPTER_FILES):
            raise ValueError(f"{experiment} existing adapter differs from its final checkpoint")
    result = {"status": "completed" if adapter else "no_policy_update", "experiment": experiment,
              "optimizer_steps": len(metrics), "lora_weights_updated": updated, "groups_with_reward_variance": signal_groups,
              "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
              "update_seconds": sum(item.get("update_seconds", 0) for item in metrics),
              "generated_tokens": sum(item["generated_tokens"] for item in metrics),
              "adapter": str(adapter) if adapter else None}
    atomic_json(run / "metrics.json", metrics)
    atomic_json(manifest_path, result)
    _print(result)
    return result["status"]


def _recovery_cohort(output, args, manifest, index, cases, model_path, config, precision, dtype, e4, tokenizer):
    import torch

    from medagent.training.grpo_policy import GroupTrainer, load_policy

    path = output / "recovery_collection.json"
    identity = stable_id(manifest)
    if path.exists():
        collection = read_json(path)
        if collection["identity"] != identity:
            raise ValueError("recovery collection provenance does not match this pilot")
    else:
        torch.manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()
        started = monotonic()
        model, policy = load_policy(model_path, config, dtype, e4, e4)
        trainer = GroupTrainer(model, tokenizer, policy, args, precision)
        collection = trainer.collect_recovery(index, cases, args.steps * args.prompts_per_step)
        collection.update({"identity": identity, "episode_ids": list(collection["states"]),
                           "collection_seconds": monotonic() - started,
                           "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved()})
        atomic_json(path, collection)
        del trainer, model, policy
        gc.collect()
        torch.cuda.empty_cache()
    by_id = {case.scenario.episode_id: case for case in cases}
    ids = collection["episode_ids"]
    if (len(ids) != args.steps * args.prompts_per_step or len(set(ids)) != len(ids)
            or set(ids) != collection["states"].keys()
            or any(key not in by_id or by_id[key].task.split != "train" for key in ids)):
        raise ValueError("recovery collection is incomplete or leaves the train cohort")
    metrics = {key: value for key, value in collection.items() if key not in {"states", "identity"}}
    metrics["fault_counts"] = dict(Counter(state["subtype"] for state in collection["states"].values()))
    atomic_json(output / "recovery_collection_metrics.json", metrics)
    _print({"event": "recovery_collection", "states": len(ids), "attempts": metrics["attempts"],
            "fault_counts": metrics["fault_counts"]})
    return [by_id[key] for key in ids], collection["states"]


def _run(args):
    started = monotonic()
    _, training = load_config(args.config, "e4")
    model_path = model_directory(args.model_dir, training, args.model_report)
    index, cases, dataset_sha = load_training_cases(args.data_dir, args.prepared_dir, seed=args.seed, count=args.episodes)
    e4, source = _e4_source(args, training, model_path, dataset_sha)
    cohort = [{"episode_id": case.scenario.episode_id, "subtype": case.scenario.subtype} for case in cases]
    manifest = {**source, "dataset_manifest_sha256": dataset_sha, "model_revision": training["model_revision"],
                "episode_count": len(cases), "cohort_sha256": stable_id(cohort), "episode_ids": [row["episode_id"] for row in cohort],
                "fault_counts": dict(Counter(row["subtype"] for row in cohort))}
    if args.preflight:
        _print({"status": "preflight_ok", **{key: value for key, value in manifest.items() if key != "episode_ids"}})
        return 0

    import torch

    config = {**training, "compute_dtype": args.precision}
    precision, dtype = training_device(config)
    package = Path(__file__).resolve().parents[1]
    manifest.update({
        "settings": {key: getattr(args, key) for key in ("steps", "save_steps", "seed", "generations", "prompts_per_step",
                                                         "learning_rate", "temperature", "beta")},
        "precision": precision, "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "gpu_capability": list(torch.cuda.get_device_capability()),
        "rollout": {"context_tokens": CONTEXT_TOKENS, "turn_tokens": TURN_TOKENS, "total_tokens": TOTAL_TOKENS,
                    "max_calls": MAX_CALLS, "max_retries": MAX_RETRIES, "top_k": 0, "top_p": 1.0,
                    "use_model_defaults": False},
        "prepared_sha256": {name: sha256_file(args.prepared_dir / name) for name in (INDEX_FILENAME, RECORDS_FILENAME)},
        "code_sha256": stable_id({path.relative_to(package).as_posix(): sha256_file(path)
                                 for path in sorted(package.rglob("*.py"))}),
        "dependencies": {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate",
                                                           "tokenizers", "safetensors")},
    })
    output = args.output_dir.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.experiment == "recovery-pilot":
        methods = ("e6-pilot-control", "e6-recovery")
        manifest["experiment"] = args.experiment
    else:
        methods = ("e5", "e6") if args.experiment == "both" else (args.experiment,)
    with lock_run(output):
        manifest_file = output / "comparison_manifest.json"
        if manifest_file.exists():
            if read_json(manifest_file) != manifest:
                raise ValueError("GRPO comparison settings changed; resume with the same configuration and GPU")
        elif any((output / method).exists() for method in ("e5", "e6", "e6-pilot-control", "e6-recovery")):
            raise ValueError("existing GRPO results lack a comparison manifest")
        else:
            atomic_json(manifest_file, manifest)
        tokenizer = load_tokenizer(model_path)
        recovery_states = None
        if args.experiment == "recovery-pilot":
            cases, recovery_states = _recovery_cohort(output, args, manifest, index, cases, model_path, config,
                                                      precision, dtype, e4, tokenizer)
        statuses = {}
        for experiment in methods:
            statuses[experiment] = _fit(args, output / experiment, index, cases, model_path, config,
                                        precision, dtype, e4, tokenizer, started, experiment,
                                        recovery_states=recovery_states if experiment == "e6-recovery" else None)
            gc.collect()
            torch.cuda.empty_cache()
            if statuses[experiment] == "paused":
                break
    status = "paused" if "paused" in statuses.values() else "completed" if all(value == "completed" for value in statuses.values()) else "no_policy_update"
    _print({"status": status, "experiments": statuses, "output_dir": str(output)})
    return {"completed": 0, "no_policy_update": 1, "paused": 75}[status]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "prepared-dir", "model-dir", "runs-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/failure_sft.yaml"))
    parser.add_argument("--model-report", type=Path)
    parser.add_argument("--e4-run-id", default="8030033")
    parser.add_argument("--experiment", choices=("e5", "e6", "both", "recovery-pilot"), default="both")
    parser.add_argument("--episodes", type=int, default=180)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--save-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--prompts-per-step", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--time-budget-seconds", type=int, default=11700)
    parser.add_argument("--preflight", action="store_true", help="Verify the E4 source and train-only cohort on CPU")
    args = parser.parse_args()
    numeric = (args.learning_rate, args.temperature, args.beta)
    if (min(args.episodes, args.save_steps, args.time_budget_seconds) < 1 or not 1 <= args.steps <= 999999
            or not 1 <= args.prompts_per_step <= args.episodes or args.generations < 2
            or args.seed < 0 or not all(map(math.isfinite, numeric))
            or args.learning_rate <= 0 or args.temperature <= 0 or args.beta < 0):
        parser.error("invalid GRPO run settings")
    if args.experiment == "recovery-pilot" and args.steps * args.prompts_per_step > args.episodes:
        parser.error("recovery pilot needs at least one train candidate per prompt position")
    try:
        return _run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
