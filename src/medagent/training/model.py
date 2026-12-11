"""Load the pinned local Qwen snapshot and an optional LoRA adapter."""

import json
import os
from pathlib import Path

from medagent.fhir.tools import valid_arguments
from medagent.training.collator import parse_tool_call, render


def model_directory(path, config, model_report=None):
    path = Path(path).expanduser().resolve(strict=True)
    revision = config["model_revision"]
    snapshot = path.parent.name == "snapshots" and path.parent.parent.name == "models--Qwen--Qwen3-1.7B"
    if not snapshot or path.name != revision:
        if not model_report or snapshot:
            raise ValueError("local model must match the configured Qwen Hub revision; use --model-report for a verified flat copy")
        report = json.loads(Path(model_report).read_text(encoding="utf-8-sig"))
        if report.get("status") != "complete" or report.get("model_id") != config["model_id"] or report.get("revision") != revision or Path(report["model_path"]).resolve() != path:
            raise ValueError("Step 1 model report does not match the model path and revision")
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (path / filename).is_file():
            raise ValueError(f"model snapshot is missing {filename}")
    return path


def load_tokenizer(path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast or not tokenizer.chat_template or tokenizer.eos_token != "<|im_end|>" or tokenizer.pad_token_id is None:
        raise ValueError("expected Qwen fast tokenizer, chat template, EOS and padding token")
    tokenizer.padding_side = "right"
    return tokenizer


def training_device(config):
    import torch

    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("run this in a scheduler allocation exposing exactly one CUDA GPU")
    available = torch.cuda.is_bf16_supported(including_emulation=False)
    selected = config["compute_dtype"] if config["compute_dtype"] != "auto" else "bf16" if available else "fp16"
    if selected == "bf16" and not available:
        raise RuntimeError("selected GPU does not support BF16; use the same compute_dtype for both experiments")
    return selected, torch.bfloat16 if selected == "bf16" else torch.float16


def load_base(path, config, dtype):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=config["quant_type"],
                                      bnb_4bit_use_double_quant=config["double_quant"], bnb_4bit_compute_dtype=dtype)
    # The 4-bit loader defaults to the current CUDA device in the single-GPU allocation.
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                              use_safetensors=True, dtype=dtype,
                                              quantization_config=quantization, attn_implementation="sdpa")
    if not getattr(model, "is_loaded_in_4bit", False):
        raise ValueError("base did not load in 4-bit mode")
    model.config.use_cache = False
    return model


def new_adapter(base, config):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=config["gradient_checkpointing"],
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    return get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=config["lora_rank"], lora_alpha=config["lora_alpha"],
                                          lora_dropout=config["lora_dropout"], target_modules=config["target_modules"], bias="none"))


def reload_probe(base, adapter, tokenizer, row, *, max_new_tokens):
    import torch
    from peft import PeftModel

    model = PeftModel.from_pretrained(base, adapter, is_trainable=False, local_files_only=True)
    model.eval()
    prompt = render(tokenizer, row["messages"][:2], row["tools"], generation=True)
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    generated = output[0, inputs["input_ids"].shape[1]:]
    ends_with_eos = bool(len(generated) and generated[-1].item() == tokenizer.eos_token_id)
    text = tokenizer.decode(generated[:-1] if ends_with_eos else generated, skip_special_tokens=False)
    try:
        call = parse_tool_call(text)
        valid = valid_arguments(call["name"], call["arguments"])
        name = call["name"] if valid else None
    except ValueError:
        valid, name = False, None
    return {"adapter_reloaded": True, "valid_tool_call": valid, "tool_name": name,
            "generated_tokens": len(generated), "ended_with_eos": ends_with_eos}
