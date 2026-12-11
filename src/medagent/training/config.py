"""Shared YAML settings and explicit per-experiment identity."""

import math
from pathlib import Path


EXPERIMENTS = {"e3": "clean_sft", "e4": "failure_sft"}
DEFAULTS = {
    "model_id": "Qwen/Qwen3-1.7B", "model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "seed": 42, "max_length": 2048, "quant_type": "nf4", "double_quant": True, "compute_dtype": "auto",
    "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": "all-linear",
    "learning_rate": 1e-4, "epochs": 1, "microbatch": 1, "eval_batch": 1, "gradient_accumulation": 8,
    "gradient_checkpointing": True, "optimizer": "adamw_torch", "scheduler": "linear", "warmup_ratio": 0.03,
    "max_grad_norm": 1.0, "logging_steps": 1, "save_steps": 15, "eval_steps": 15, "save_total_limit": 3,
    "time_budget_seconds": 11700, "max_steps": -1, "train_limit": 0, "validation_limit": 0, "inference_tokens": 192,
}


def validate_config(settings):
    if not isinstance(settings, dict) or set(settings) - DEFAULTS.keys():
        raise ValueError("unknown training configuration field")
    config = {**DEFAULTS, **settings}
    positive = ("max_length", "lora_rank", "lora_alpha", "microbatch", "eval_batch", "gradient_accumulation", "logging_steps",
                "save_steps", "eval_steps", "save_total_limit", "time_budget_seconds", "inference_tokens")
    if any(type(config[key]) is not int or config[key] <= 0 for key in positive):
        raise ValueError("batch, sequence, checkpoint and LoRA sizes must be positive integers")
    if config["save_total_limit"] < 2:
        raise ValueError("keep at least two checkpoints so resume can fall back from an interrupted save")
    if any(type(config[key]) is not bool for key in ("double_quant", "gradient_checkpointing")):
        raise ValueError("quantization and checkpointing switches must be booleans")
    for key in ("seed", "max_steps", "train_limit", "validation_limit"):
        if type(config[key]) is not int or (config[key] < 0 and not (key == "max_steps" and config[key] == -1)):
            raise ValueError(f"invalid integer configuration: {key}")
    if config["max_steps"] == 0:
        raise ValueError("max_steps must be -1 or positive")
    for key in ("lora_dropout", "learning_rate", "epochs", "warmup_ratio", "max_grad_norm"):
        if type(config[key]) not in {int, float} or not math.isfinite(config[key]):
            raise ValueError(f"invalid numeric configuration: {key}")
    if not 0 <= config["lora_dropout"] < 1 or not 0 <= config["warmup_ratio"] <= 1 or any(config[key] <= 0 for key in ("epochs", "learning_rate", "max_grad_norm")):
        raise ValueError("invalid optimizer or LoRA settings")
    if config["compute_dtype"] not in {"auto", "bf16", "fp16"} or config["quant_type"] not in {"nf4", "fp4"}:
        raise ValueError("unsupported compute dtype or 4-bit quantization type")
    revision = config["model_revision"]
    if config["model_id"] != DEFAULTS["model_id"] or not isinstance(revision, str) or len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision):
        raise ValueError("expected Qwen/Qwen3-1.7B and a full model revision")
    target = config["target_modules"]
    if target != "all-linear" and not (isinstance(target, list) and target and all(isinstance(name, str) and name for name in target)):
        raise ValueError("target_modules must be all-linear or a list of module names")
    return config


def load_config(path, experiment=None):
    import yaml

    path = Path(path)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) - {"base", "experiment", "settings"}:
        raise ValueError("invalid training YAML")
    base = document.get("base")
    shared = {}
    if base:
        shared = yaml.safe_load((path.parent / base).read_text(encoding="utf-8"))
        if not isinstance(shared, dict) or set(shared) != {"settings"}:
            raise ValueError("base configuration must contain settings only")
        shared = shared["settings"]
    configured = document.get("experiment")
    if configured and experiment and configured != experiment:
        raise ValueError("experiment conflicts with the selected YAML")
    chosen = configured or experiment
    if chosen not in EXPERIMENTS:
        raise ValueError("select experiment e3 or e4")
    return chosen, validate_config({**shared, **document.get("settings", {})})
