"""CPU preflight and single-GPU matched QLoRA training entry points."""

import argparse
import gc
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from medagent.data.tasks import stable_id
from medagent.training.collator import AssistantCollator
from medagent.training.config import load_config
from medagent.training.dataset import TRAIN_FILES, load_dataset, prepare_tokens
from medagent.training.model import load_base, load_tokenizer, model_directory, new_adapter, reload_probe, training_device
from medagent.training.run import atomic_json, find_checkpoint, lock_run, mark_checkpoint, preserve_newer_checkpoints, read_json, run_path


PAUSED = 75
LIBRARIES = ("torch", "transformers", "trl", "peft", "accelerate", "bitsandbytes", "datasets", "tokenizers", "safetensors")


def _print(value):
    print(json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False), flush=True)


def _git_sha():
    repo = Path(__file__).resolve().parents[3]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def _single_probe(bundle, key, indexes):
    return next((bundle.rows[key][index] for index in indexes if bundle.metadata[key][index]["family"] == "T1"
                 and bundle.metadata[key][index]["subtype"] == "clean"), bundle.rows[key][indexes[0]])


def _publish_adapter(run, tokenizer, *, model=None, checkpoint=None):
    with TemporaryDirectory(prefix=".adapter-", dir=run) as temporary:
        pending = Path(temporary) / "ready"
        pending.mkdir()
        if model is not None:
            model.save_pretrained(pending, safe_serialization=True)
        else:
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                shutil.copy2(checkpoint / name, pending / name)
        tokenizer.save_pretrained(pending)
        adapter = run / "adapter"
        if adapter.exists():
            raise ValueError("completed adapter already exists")
        pending.rename(adapter)
    return adapter


def _inputs(args, config):
    path = model_directory(args.model_dir, config, args.model_report)
    tokenizer = load_tokenizer(path)
    bundle = load_dataset(args.data_dir)
    tokens, indexes, report = prepare_tokens(bundle, tokenizer, config)
    return path, tokenizer, bundle, tokens, indexes, report


def _trainer_arguments(SFTConfig, run, config, precision):
    return SFTConfig(
        output_dir=str(run / "checkpoints"), seed=config["seed"], data_seed=config["seed"],
        per_device_train_batch_size=config["microbatch"], per_device_eval_batch_size=config["eval_batch"],
        gradient_accumulation_steps=config["gradient_accumulation"], num_train_epochs=config["epochs"], max_steps=config["max_steps"],
        learning_rate=config["learning_rate"], optim=config["optimizer"], lr_scheduler_type=config["scheduler"],
        warmup_ratio=config["warmup_ratio"], max_grad_norm=config["max_grad_norm"], bf16=precision == "bf16", fp16=precision == "fp16",
        # PEFT preparation installs non-reentrant gradient checkpointing before wrapping.
        gradient_checkpointing=False, dataset_kwargs={"skip_prepare_dataset": True}, max_length=None, packing=False,
        assistant_only_loss=False, completion_only_loss=False, remove_unused_columns=False, label_names=["labels"],
        loss_type="nll", prediction_loss_only=True, eval_strategy="steps", eval_steps=config["eval_steps"],
        save_strategy="steps", save_steps=config["save_steps"], save_total_limit=config["save_total_limit"],
        save_only_model=False, save_safetensors=True, logging_strategy="steps", logging_steps=config["logging_steps"],
        logging_nan_inf_filter=False, disable_tqdm=True, report_to=[], dataloader_num_workers=0,
    )


def train(args, experiment, config):
    launched = monotonic()
    if args.expect_resume_step is not None and (not args.resume or args.expect_resume_step < 1):
        raise ValueError("--expect-resume-step requires a positive step and --resume")
    if args.stop_after_step is not None and (config["max_steps"] < 1 or not 0 < args.stop_after_step < config["max_steps"]):
        raise ValueError("--stop-after-step must be below a configured positive max_steps")
    run = run_path(args.runs_dir, experiment, args.run_id, smoke=args.smoke)
    if not args.resume:
        run.mkdir(parents=True, exist_ok=False)
    elif not run.is_dir():
        raise ValueError("resume requires an existing run directory")
    with lock_run(run):
        manifest_path = run / "run_manifest.json"
        if args.resume and (not manifest_path.is_file() or (run / "adapter").exists()):
            raise ValueError("resume requires an unfinished run with a manifest")
        prior_manifest = read_json(manifest_path) if args.resume else None
        manifest = {"experiment": experiment, "run_id": args.run_id, "smoke": args.smoke, "settings": config,
                    "git_commit": _git_sha(), "model_revision": config["model_revision"], "status": "preparing"}
        if not args.resume:
            atomic_json(manifest_path, manifest)
        initialized = not args.resume
        try:
            import torch
            from datasets import Dataset
            from transformers import Trainer, TrainerCallback, set_seed
            from trl import SFTConfig, SFTTrainer

            precision, dtype = training_device(config)
            model_path, tokenizer, bundle, tokens, indexes, report = _inputs(args, config)
            key = TRAIN_FILES[experiment]
            dependencies = {name: version(name) for name in LIBRARIES}
            identity = stable_id(experiment, args.run_id, args.smoke, config, manifest["git_commit"], dependencies,
                                 str(model_path), precision, bundle.manifest_sha, report["cohort_sha256"])
            counters = {"optimizer_steps": 0, "non_padding_tokens": 0, "supervised_tokens": 0, "runtime_seconds": 0.0}
            checkpoint = None
            checkpoint_progress = {}
            if args.resume:
                if prior_manifest.get("identity") != identity:
                    raise ValueError("resume would change experiment, code, cohort, model, dependencies or training settings")
                checkpoint, checkpoint_progress = find_checkpoint(run, args.resume, identity)
                counters.update({key: checkpoint_progress[key] for key in counters})
                if args.expect_resume_step is not None and counters["optimizer_steps"] != args.expect_resume_step:
                    raise ValueError("resume checkpoint is not the requested smoke step")
                if args.stop_after_step is not None and args.stop_after_step <= counters["optimizer_steps"]:
                    raise ValueError("selected stop boundary must follow the checkpoint step")
                preserve_newer_checkpoints(run, counters["optimizer_steps"])
                initialized = True
            from_step = counters["optimizer_steps"]
            prior_seconds = counters["runtime_seconds"]
            manifest.update(identity=identity, status="running", model_path=str(model_path), precision=precision, dependencies=dependencies,
                            dataset_manifest_sha256=bundle.manifest_sha, token_report=report, resume_from=str(checkpoint) if checkpoint else None,
                            resumed_from_step=from_step, effective_batch=config["microbatch"] * config["gradient_accumulation"],
                            gpu_name=torch.cuda.get_device_name())
            atomic_json(manifest_path, manifest)
            atomic_json(run / "effective_config.json", config)
            _print({"event": "preflight", "experiment": experiment, "run": str(run), "cohort": report, "precision": precision,
                    "resumed_from_step": from_step, "gpu_name": manifest["gpu_name"],
                    "gpu_compute_capability": torch.cuda.get_device_capability(), "torch_cuda": torch.version.cuda,
                    "bitsandbytes_version": dependencies["bitsandbytes"]})
            if checkpoint and from_step == read_json(checkpoint / "trainer_state.json")["max_steps"]:
                if not checkpoint_progress.get("lora_weights_updated") or "eval_loss" not in checkpoint_progress:
                    raise ValueError("final checkpoint does not contain verified training and validation metrics")
                adapter = _publish_adapter(run, tokenizer, checkpoint=checkpoint)
                manifest.update(checkpoint_progress, adapter=str(adapter), latest_checkpoint=str(checkpoint), status="completed",
                                optimizer_target_steps=from_step, recovered_final_checkpoint=True)
                if args.smoke:
                    probe = reload_probe(load_base(model_path, config, dtype), adapter, load_tokenizer(adapter),
                                         _single_probe(bundle, key, indexes[key]), max_new_tokens=config["inference_tokens"])
                    manifest["smoke_inference"] = probe
                    if not probe["valid_tool_call"]:
                        raise RuntimeError("recovered adapter did not generate a valid tool call")
                atomic_json(manifest_path, manifest)
                _print(manifest)
                return 0
            set_seed(config["seed"])
            torch.cuda.reset_peak_memory_stats()
            model = new_adapter(load_base(model_path, config, dtype), config)
            update_params = {name: value for name, value in model.named_parameters() if value.requires_grad}
            trainable, total = model.get_nb_trainable_parameters()
            if not trainable or any("lora_" not in name for name in update_params):
                raise ValueError("expected only trainable LoRA parameters")
            manifest.update(trainable_parameters=trainable, total_parameters=total)
            previous_peak = prior_manifest.get("peak_gpu_allocated_bytes", 0) if prior_manifest else 0
            previous_reserved = prior_manifest.get("peak_gpu_reserved_bytes", 0) if prior_manifest else 0
            interrupted = False
            stop_reason = None
            initial_weights = {}
            latest_checkpoint = checkpoint
            recent = {}

            def weights_changed():
                return any(not torch.equal(value.detach().cpu(), initial_weights[name]) for name, value in model.named_parameters() if value.requires_grad)

            def update_progress(step):
                counters.update(optimizer_steps=step, runtime_seconds=prior_seconds + monotonic() - launched)
                return {**counters, "non_padding_tokens_per_second": counters["non_padding_tokens"] / max(counters["runtime_seconds"], 1e-9),
                        "peak_gpu_allocated_bytes": max(previous_peak, torch.cuda.max_memory_allocated()),
                        "peak_gpu_reserved_bytes": max(previous_reserved, torch.cuda.max_memory_reserved())}

            class MeasuredSFTTrainer(SFTTrainer):
                def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                    # Skip TRL's optional full-vocabulary entropy/accuracy pass on the 16 GB allocation.
                    if model.training:
                        input_tokens = inputs["attention_mask"].sum().item()
                        supervised_tokens = (inputs["labels"][..., 1:] != -100).sum().item()
                    result = Trainer.compute_loss(self, model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
                    loss = result[0] if return_outputs else result
                    if not torch.isfinite(loss.detach()).all().item():
                        raise FloatingPointError("non-finite train or validation loss")
                    if model.training:
                        counters["non_padding_tokens"] += input_tokens
                        counters["supervised_tokens"] += supervised_tokens
                    return result

            class RunCallback(TrainerCallback):
                def on_train_begin(self, arguments, state, control, **kwargs):
                    if state.global_step != from_step:
                        raise ValueError("Trainer recovered an unexpected optimizer step")
                    initial_weights.update((name, value.detach().cpu().clone()) for name, value in model.named_parameters() if value.requires_grad)

                def on_step_end(self, arguments, state, control, **kwargs):
                    nonlocal stop_reason
                    if state.global_step >= state.max_steps:
                        control.should_save = True
                        control.should_evaluate = True
                    elif interrupted or args.stop_after_step == state.global_step or monotonic() - launched >= config["time_budget_seconds"]:
                        stop_reason = "signal" if interrupted else "requested_step" if args.stop_after_step == state.global_step else "time_budget"
                        control.should_training_stop = True
                        control.should_save = True
                        control.should_evaluate = False
                    return control

                def on_log(self, arguments, state, control, logs=None, **kwargs):
                    event = {**(logs or {}), **update_progress(state.global_step), "resume_start_step": from_step}
                    if any(isinstance(value, float) and not math.isfinite(value) for value in event.values()):
                        raise FloatingPointError("Trainer logged a non-finite metric")
                    recent.update({name: event[name] for name in ("loss", "eval_loss", "train_loss") if name in event})
                    with (run / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(event, allow_nan=False) + "\n")
                    _print({"event": "metrics", **event})

                def on_save(self, arguments, state, control, **kwargs):
                    nonlocal latest_checkpoint
                    path = run / "checkpoints" / f"checkpoint-{state.global_step}"
                    progress = {**update_progress(state.global_step), **recent, "precision": precision, "lora_weights_updated": weights_changed()}
                    mark_checkpoint(path, identity, progress)
                    latest_checkpoint = path
                    manifest.update(progress, latest_checkpoint=str(path))
                    atomic_json(manifest_path, manifest)

            arguments = _trainer_arguments(SFTConfig, run, config, precision)
            trainer = MeasuredSFTTrainer(model=model, args=arguments, processing_class=tokenizer,
                                         train_dataset=Dataset.from_list(tokens[key]), eval_dataset=Dataset.from_list(tokens["validation"]),
                                         data_collator=AssistantCollator(tokenizer.pad_token_id), callbacks=[RunCallback()])

            def request_stop(_signal, _frame):
                nonlocal interrupted
                interrupted = True

            old_signal = signal.signal(signal.SIGTERM, request_stop)
            try:
                trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
            finally:
                signal.signal(signal.SIGTERM, old_signal)
            step = trainer.state.global_step
            changed = weights_changed()
            manifest.update(update_progress(step), **recent, optimizer_target_steps=trainer.state.max_steps,
                            lora_weights_updated=changed, latest_checkpoint=str(latest_checkpoint) if latest_checkpoint else None)
            if step <= from_step or not changed or latest_checkpoint is None or latest_checkpoint.name != f"checkpoint-{step}":
                raise RuntimeError("optimizer did not produce a verified LoRA update and final checkpoint")
            if step < trainer.state.max_steps:
                manifest.update(status="paused", stop_reason=stop_reason or "trainer_stopped")
                atomic_json(manifest_path, manifest)
                _print(manifest)
                return PAUSED
            if "eval_loss" not in recent:
                raise RuntimeError("final validation loss was not recorded")
            adapter = _publish_adapter(run, tokenizer, model=model)
            manifest.update(adapter=str(adapter), status="completed")
            if args.smoke:
                # Release training model and optimizer before constructing a fresh 4-bit base for reload.
                del trainer, model, update_params, initial_weights
                gc.collect()
                torch.cuda.empty_cache()
                probe = reload_probe(load_base(model_path, config, dtype), adapter, load_tokenizer(adapter),
                                     _single_probe(bundle, key, indexes[key]), max_new_tokens=config["inference_tokens"])
                manifest.update(smoke_inference=probe)
                if not probe["valid_tool_call"]:
                    raise RuntimeError("adapter reloaded, but smoke inference did not generate a valid tool call")
            atomic_json(manifest_path, manifest)
            _print(manifest)
            return 0
        except Exception as error:
            if initialized:
                previous = read_json(manifest_path) if manifest_path.exists() else {}
                atomic_json(manifest_path, {**previous, **manifest, "status": "failed", "error": {"type": type(error).__name__, "message": str(error)}})
            raise


def _common(parser):
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment", choices=("e3", "e4"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-report", type=Path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--data-dir", type=Path, required=True)
    preflight = commands.add_parser("preflight")
    _common(preflight)
    for command in ("train", "reload"):
        sub = commands.add_parser(command)
        _common(sub)
        sub.add_argument("--runs-dir", type=Path, required=True)
        sub.add_argument("--run-id", required=True)
        sub.add_argument("--smoke", action="store_true")
        if command == "train":
            sub.add_argument("--resume", help="'auto' or absolute checkpoint path inside this run")
            sub.add_argument("--stop-after-step", type=int)
            sub.add_argument("--expect-resume-step", type=int)
    args = parser.parse_args()
    if args.command == "validate":
        bundle = load_dataset(args.data_dir)
        _print({"status": "ok", "dataset_manifest_sha256": bundle.manifest_sha, "datasets": bundle.stats["datasets"],
                "patient_leakage": 0, "base_task_leakage": 0})
        return 0
    experiment, config = load_config(args.config, args.experiment)
    if args.command == "preflight":
        _, _, _, _, _, report = _inputs(args, config)
        _print({"status": "ok", **report})
        return 0
    if args.command == "reload":
        path = run_path(args.runs_dir, experiment, args.run_id, smoke=args.smoke)
        manifest = read_json(path / "run_manifest.json")
        if config != manifest["settings"] or experiment != manifest["experiment"]:
            raise ValueError("reload config differs from the saved run")
        model_path, _, bundle, _, indexes, _ = _inputs(args, config)
        precision, dtype = training_device(config)
        if precision != manifest["precision"] or str(model_path) != manifest["model_path"] or bundle.manifest_sha != manifest["dataset_manifest_sha256"]:
            raise ValueError("reload model, dataset or precision differs from the saved run")
        adapter = path / "adapter"
        key = TRAIN_FILES[experiment]
        result = reload_probe(load_base(model_path, config, dtype), adapter, load_tokenizer(adapter),
                              _single_probe(bundle, key, indexes[key]), max_new_tokens=config["inference_tokens"])
        _print(result)
        return 0 if result["valid_tool_call"] else 1
    return train(args, experiment, config)


if __name__ == "__main__":
    raise SystemExit(main())
