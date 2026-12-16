"""Run frozen validation, with optional E5/E6 evaluation and failure replay."""

import argparse
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import monotonic

from medagent.data.tasks import stable_id
from medagent.evaluation.cases import load_cases, smoke_cases
from medagent.evaluation.recovery_audit import recovery_audit
from medagent.evaluation.report import summary
from medagent.evaluation.rollout import CONTEXT_TOKENS, TOTAL_TOKENS, TURN_TOKENS, Generation, run_episode
from medagent.fhir.failures import MAX_CALLS, MAX_RETRIES
from medagent.fhir.index import INDEX_FILENAME, RECORDS_FILENAME
from medagent.training.collator import render
from medagent.training.config import load_config
from medagent.training.dataset import sha256_file
from medagent.training.model import load_base, load_tokenizer, model_directory, training_device
from medagent.training.run import atomic_json, lock_run, read_json, run_path


def _adapters(args, training, model_path, dataset_sha):
    adapters = {"e1": None}
    provenance = {}
    for experiment, run_id in (("e3", args.e3_run_id), ("e4", args.e4_run_id)):
        path = run_path(args.runs_dir, experiment, run_id, smoke=False)
        manifest = read_json(path / "run_manifest.json")
        expected = {"status": "completed", "experiment": experiment, "run_id": run_id, "smoke": False,
                    "settings": training, "model_revision": training["model_revision"], "model_path": str(model_path),
                    "dataset_manifest_sha256": dataset_sha, "lora_weights_updated": True}
        if (any(manifest.get(key) != value for key, value in expected.items())
                or manifest["optimizer_steps"] != manifest["optimizer_target_steps"]):
            raise ValueError(f"{experiment} run {run_id} is incomplete or does not match the evaluation inputs")
        adapter = path / "adapter"
        adapters[experiment] = adapter
        provenance[experiment] = {"run_id": run_id, "training_gpu": manifest["gpu_name"],
                                  "training_precision": manifest["precision"],
                                  "training_manifest_sha256": sha256_file(path / "run_manifest.json"),
                                  "adapter_sha256": {name: sha256_file(adapter / name)
                                                     for name in ("adapter_config.json", "adapter_model.safetensors")}}
    return adapters, provenance


def _grpo_adapters(path, e4, model_revision, dataset_sha, ids, *, methods=("e5", "e6")):
    comparison_path = path / "comparison_manifest.json"
    comparison = read_json(comparison_path)
    expected = {"e4_run_id": e4["run_id"], "e4_run_sha256": e4["training_manifest_sha256"],
                "e4_adapter_sha256": e4["adapter_sha256"], "model_revision": model_revision,
                "dataset_manifest_sha256": dataset_sha}
    if (any(comparison.get(key) != value for key, value in expected.items())
            or comparison["rollout"]["use_model_defaults"] is not False):
        raise ValueError("GRPO training provenance differs from the frozen E4 and decoding contract")
    trained = comparison["episode_ids"]
    if len(set(trained)) != len(trained) or len(trained) != comparison["episode_count"] or not set(ids).isdisjoint(trained):
        raise ValueError("GRPO train cohort is inconsistent or intersects validation")
    adapters, provenance = {}, {}
    collection_path = None
    if "e6-recovery" in methods:
        collection_path = path / "recovery_collection_metrics.json"
        collection = read_json(collection_path)
        selected = collection["episode_ids"]
        settings = comparison["settings"]
        if (comparison.get("experiment") != "recovery-pilot" or not set(selected) <= set(trained)
                or len(set(selected)) != settings["steps"] * settings["prompts_per_step"]
                or len(selected) != len(set(selected))):
            raise ValueError("matched recovery pilot cohort is inconsistent")
    for method in methods:
        manifest_path = path / method / "run_manifest.json"
        manifest = read_json(manifest_path)
        adapter = (path / method / "adapter").resolve()
        if (manifest["status"] != "completed" or manifest["experiment"] != method
                or manifest["lora_weights_updated"] is not True or manifest["groups_with_reward_variance"] <= 0
                or manifest["optimizer_steps"] != comparison["settings"]["steps"]
                or Path(manifest["adapter"]).resolve() != adapter):
            raise ValueError(f"{method} has no matching completed GRPO adapter")
        adapters[method] = adapter
        provenance[method] = {
            "training_manifest_sha256": sha256_file(manifest_path),
            "comparison_manifest_sha256": sha256_file(comparison_path),
            "adapter_sha256": {name: sha256_file(adapter / name)
                               for name in ("adapter_config.json", "adapter_model.safetensors")},
        }
        if collection_path is not None:
            provenance[method]["recovery_collection_sha256"] = sha256_file(collection_path)
    return adapters, provenance


def _baseline_rows(path, ids, dataset_sha, methods=("e1", "e3", "e4")):
    manifest_path = path / "evaluation_manifest.json"
    manifest = read_json(manifest_path)
    expected = {"mode": "full", "dataset_manifest_sha256": dataset_sha, "cohort_sha256": stable_id(ids),
                "episodes_per_method": len(ids), "decoding": "greedy", "use_model_defaults": False}
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("saved baseline does not match the frozen greedy validation cohort")
    results = {}
    hashes = {"evaluation_manifest.json": sha256_file(manifest_path)}
    for method in methods:
        file = path / f"{method}.jsonl"
        with file.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if [row["episode_id"] for row in rows] != ids:
            raise ValueError(f"{file.name} is incomplete or differs from the frozen validation order")
        results[method] = rows
        hashes[file.name] = sha256_file(file)
    return manifest, results, hashes


def _check_baseline_settings(baseline, provenance):
    differences = sorted(key for key, value in baseline.items()
                         if key not in {"code_sha256", "adapter_runs", "baseline_sha256"} and provenance.get(key) != value)
    for method, record in baseline["adapter_runs"].items():
        if provenance["adapter_runs"].get(method) != record:
            differences.append(f"adapter_runs.{method}")
    if differences:
        raise ValueError("baseline evaluation settings differ in: " + ", ".join(differences))


def _generator(model, tokenizer):
    import torch
    from transformers import GenerationConfig

    config = GenerationConfig(do_sample=False, use_cache=True, eos_token_id=tokenizer.eos_token_id,
                              pad_token_id=tokenizer.pad_token_id)

    def generate(messages, tools, max_new_tokens):
        prompt = render(tokenizer, messages, tools, generation=True)
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        length = inputs["input_ids"].shape[1]
        available = CONTEXT_TOKENS - length
        if available <= 0:
            return Generation("", 0, "context_limit")
        with torch.inference_mode():
            output = model.generate(**inputs.to(model.device), generation_config=config,
                                    use_model_defaults=False, max_new_tokens=min(available, max_new_tokens))
        tokens = output[0, length:]
        ended = bool(len(tokens) and tokens[-1].item() == tokenizer.eos_token_id)
        text = tokenizer.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
        stop = "eos" if ended else "context_limit" if available < max_new_tokens else "turn_limit"
        return Generation(text, len(tokens), stop)

    return generate


def _existing_episodes(path, ids):
    rows = []
    with path.open("a+b") as stream:
        stream.seek(0)
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), os.SEEK_CUR)
                stream.truncate()
                break
            rows.append(json.loads(line))
    if [row["episode_id"] for row in rows] != ids[:len(rows)]:
        raise ValueError(f"saved episodes do not match the expected cohort prefix in {path.name}")
    return rows


def _run(args):
    started = monotonic()
    index, all_cases, dataset_sha = load_cases(args.prepared_dir, args.data_dir, expected_count=args.expected_count)
    cases = smoke_cases(all_cases) if args.mode == "smoke" else all_cases
    ids = [case.scenario.episode_id for case in cases]
    output = args.output_dir.resolve()
    baseline, results, baseline_hashes = _baseline_rows(args.baseline_dir, ids, dataset_sha) if args.baseline_dir else (None, {}, {})
    prepared_hashes = {name: sha256_file(args.prepared_dir / name) for name in (INDEX_FILENAME, RECORDS_FILENAME)}
    if baseline and baseline["prepared_sha256"] != prepared_hashes:
        raise ValueError("prepared FHIR inputs differ from the baseline")
    if args.audit_only:
        output.mkdir(mode=0o700, parents=True, exist_ok=True)
        with lock_run(output):
            target = output / "recovery_baseline.json"
            atomic_json(target, {"baseline_sha256": baseline_hashes, **recovery_audit(index, cases, results)})
        print(json.dumps({"status": "audit_completed", "output": str(target)}, sort_keys=True), flush=True)
        return 0
    _, training = load_config(args.config, "e3")
    model_path = model_directory(args.model_dir, training, args.model_report)
    adapters, provenance = _adapters(args, training, model_path, dataset_sha)
    if args.grpo_dir:
        adapters, grpo = _grpo_adapters(args.grpo_dir, provenance["e4"], training["model_revision"], dataset_sha, ids)
        provenance.update(grpo)
    prior = None
    if args.recovery_dir:
        prior, prior_rows, prior_hashes = _baseline_rows(args.prior_grpo_dir, ids, dataset_sha, ("e5", "e6"))
        if prior.get("baseline_sha256") != baseline_hashes:
            raise ValueError("prior E5/E6 evaluation used a different E1/E3/E4 baseline")
        results.update(prior_rows)
        baseline_hashes.update({f"prior_grpo/{key}": value for key, value in prior_hashes.items()})
        adapters, pilot = _grpo_adapters(args.recovery_dir, provenance["e4"], training["model_revision"],
                                         dataset_sha, ids, methods=("e6-pilot-control", "e6-recovery"))
        provenance.update(pilot)
    if args.preflight:
        print(json.dumps({"status": "preflight_ok", "mode": args.mode, "episodes_per_method": len(cases),
                          "subtypes": sorted({case.scenario.subtype for case in cases}), "methods": list(adapters),
                          "dataset_manifest_sha256": dataset_sha}, sort_keys=True), flush=True)
        return 0

    import torch
    from peft import PeftModel

    config = {**training, "compute_dtype": args.precision}
    precision, dtype = training_device(config)
    package = Path(__file__).resolve().parents[1]
    provenance = {
        "mode": args.mode, "dataset_manifest_sha256": dataset_sha, "cohort_sha256": stable_id(ids),
        "episodes_per_method": len(cases), "adapter_runs": provenance,
        "prepared_sha256": prepared_hashes,
        "code_sha256": stable_id({path.relative_to(package).as_posix(): sha256_file(path)
                                 for path in sorted(package.rglob("*.py"))}),
        "model_revision": training["model_revision"], "model_path": str(model_path),
        "gpu_name": torch.cuda.get_device_name(0), "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "cuda_runtime": torch.version.cuda, "precision": precision, "quant_type": config["quant_type"],
        "double_quant": config["double_quant"], "decoding": "greedy", "use_model_defaults": False, "thinking": False,
        "context_tokens": CONTEXT_TOKENS, "max_turn_tokens": TURN_TOKENS, "max_generated_tokens": TOTAL_TOKENS,
        "max_tool_calls": MAX_CALLS, "max_retries": MAX_RETRIES,
        "dependencies": {name: version(name) for name in ("torch", "transformers", "tokenizers", "peft", "bitsandbytes",
                                                           "accelerate", "safetensors")},
    }
    if baseline:
        _check_baseline_settings(baseline, provenance)
        provenance["baseline_sha256"] = baseline_hashes
    if prior:
        _check_baseline_settings(prior, provenance)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with lock_run(output):
        manifest_file = output / "evaluation_manifest.json"
        if manifest_file.exists():
            if read_json(manifest_file) != provenance:
                raise ValueError("output directory contains a different evaluation configuration or GPU")
        elif any(output.glob("e*.jsonl")) or (output / "summary.json").exists():
            raise ValueError("output directory has results without an evaluation manifest")
        else:
            atomic_json(manifest_file, provenance)
        if baseline:
            audit_path = output / "recovery_baseline.json"
            if not audit_path.exists():
                atomic_json(audit_path, {"baseline_sha256": baseline_hashes, **recovery_audit(index, cases, results)})
            elif read_json(audit_path)["baseline_sha256"] != baseline_hashes:
                raise ValueError("saved recovery audit differs from the baseline inputs")
        tokenizer = load_tokenizer(model_path)
        for method, adapter in adapters.items():
            episode_file = output / f"{method}.jsonl"
            rows = _existing_episodes(episode_file, ids)
            results[method] = rows
            if len(rows) == len(cases):
                continue
            print(json.dumps({"event": "start_method", "method": method, "completed": len(rows),
                              "total": len(cases)}, sort_keys=True), flush=True)
            model = load_base(model_path, config, dtype)
            if adapter is not None:
                model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
            model.eval()
            generate = _generator(model, tokenizer)
            with episode_file.open("ab") as stream:
                for case in cases[len(rows):]:
                    if monotonic() - started >= args.time_budget_seconds:
                        print(json.dumps({"status": "paused", "method": method, "completed": len(rows),
                                          "output_dir": str(output)}, sort_keys=True), flush=True)
                        return 75
                    row = run_episode(index, case, generate)
                    stream.write(json.dumps(row, ensure_ascii=True, allow_nan=False).encode("utf-8") + b"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    rows.append(row)
                    if len(rows) % 25 == 0 or len(rows) == len(cases):
                        print(json.dumps({"event": "progress", "method": method, "completed": len(rows),
                                          "total": len(cases)}, sort_keys=True), flush=True)
            del generate, model
            gc.collect()
            torch.cuda.empty_cache()
        report = {"status": "completed", "episodes_per_method": len(cases), "mode": args.mode, **summary(results)}
        if baseline:
            atomic_json(output / "recovery_audit.json", {"baseline_sha256": baseline_hashes,
                                                         **recovery_audit(index, cases, results)})
        atomic_json(output / "summary.json", report)
    print(json.dumps({"status": "completed", "mode": args.mode, "episodes_per_method": len(cases),
                      "summary": str(output / "summary.json")}, sort_keys=True), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared-dir", "data-dir", "model-dir", "runs-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model-report", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/clean_sft.yaml"))
    parser.add_argument("--e3-run-id", default="8030032")
    parser.add_argument("--e4-run-id", default="8030033")
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--expected-count", type=int, default=291)
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--time-budget-seconds", type=int, default=15000)
    parser.add_argument("--preflight", action="store_true", help="Verify inputs and adapter provenance without loading CUDA")
    parser.add_argument("--baseline-dir", type=Path, help="Completed E1/E3/E4 greedy run to pair with E5/E6")
    parser.add_argument("--grpo-dir", type=Path, help="Completed matched E5/E6 training run")
    parser.add_argument("--recovery-dir", type=Path, help="Completed matched recovery pilot training run")
    parser.add_argument("--prior-grpo-dir", type=Path, help="Completed E5/E6 greedy validation to reuse")
    parser.add_argument("--audit-only", action="store_true", help="Replay baseline recovery traces on CPU")
    args = parser.parse_args()
    if args.expected_count < 1 or args.time_budget_seconds < 1:
        parser.error("expected count and time budget must be positive")
    if args.recovery_dir or args.prior_grpo_dir:
        if not (args.recovery_dir and args.prior_grpo_dir and args.grpo_dir):
            parser.error("recovery evaluation requires --recovery-dir, --prior-grpo-dir, and --grpo-dir")
        if args.output_dir.resolve() == args.prior_grpo_dir.resolve():
            parser.error("use a separate output directory for the recovery evaluation")
    if args.grpo_dir or args.audit_only or args.baseline_dir:
        if args.mode != "full" or not args.baseline_dir or bool(args.grpo_dir) == args.audit_only:
            parser.error("use full mode and --baseline-dir with either --grpo-dir or --audit-only")
        if args.output_dir.resolve() == args.baseline_dir.resolve():
            parser.error("use a separate output directory for the paired evaluation or audit")
    try:
        return _run(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
