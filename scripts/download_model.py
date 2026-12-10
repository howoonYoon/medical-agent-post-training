"""Prepare a pinned Qwen3-1.7B snapshot for later offline training."""

import argparse
import json
import os
from pathlib import Path
import re


MODEL_ID = "Qwen/Qwen3-1.7B"
DEFAULT_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
JSON_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")
ALLOW_PATTERNS = (*JSON_FILES, "merges.txt", "vocab.json", "chat_template.jinja", "*.safetensors", "model.safetensors.index.json")
MODEL_CONFIG = {"model_type": "qwen3", "hidden_size": 2048, "num_hidden_layers": 28, "vocab_size": 151936}


def read_json_object(path):
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"invalid or empty JSON object in {path.name}")
    return data


def verify_safetensors(path, expected_tensors):
    """Check the header, shard length, and the tensor names from the index."""
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        header_size = int.from_bytes(stream.read(8), "little")
        if not 0 < header_size <= min(100_000_000, size - 8):
            raise ValueError(f"invalid safetensors header length in {path.name}")
        header = json.loads(stream.read(header_size))
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header in {path.name}")
    tensors = {name for name in header if name != "__metadata__"}
    if not tensors or (expected_tensors is not None and tensors != expected_tensors):
        raise ValueError(f"unexpected tensor names in {path.name}")
    offsets = []
    for name in tensors:
        metadata = header[name]
        bounds = metadata.get("data_offsets") if isinstance(metadata, dict) else None
        if not isinstance(bounds, list) or len(bounds) != 2 or any(type(offset) is not int for offset in bounds):
            raise ValueError(f"invalid tensor offsets in {path.name}")
        offsets.append(bounds)
    end = 0
    for start, stop in sorted(offsets):
        if start != end or stop < start:
            raise ValueError(f"noncontiguous tensor offsets in {path.name}")
        end = stop
    if end == 0 or size != 8 + header_size + end:
        raise ValueError(f"safetensors payload size mismatch in {path.name}")
    return size


def verify_snapshot(path):
    config, _, tokenizer, tokenizer_config = (read_json_object(path / name) for name in JSON_FILES)
    if any(config.get(key) != value for key, value in MODEL_CONFIG.items()) or not tokenizer.get("model"):
        raise ValueError("expected Qwen3-1.7B config and tokenizer data")
    template_path = path / "chat_template.jinja"
    if not tokenizer_config.get("chat_template") and not (template_path.is_file() and template_path.stat().st_size):
        raise ValueError("missing tokenizer chat template")

    index_path = path / "model.safetensors.index.json"
    if not index_path.exists():
        shard = path / "model.safetensors"
        return {shard.name: verify_safetensors(shard, None)}

    weight_map = read_json_object(index_path).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("missing weight_map in model.safetensors.index.json")
    expected = {}
    for name, shard in weight_map.items():
        if not isinstance(shard, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", shard):
            raise ValueError("invalid shard name in model.safetensors.index.json")
        expected.setdefault(shard, set()).add(name)
    return {shard: verify_safetensors(path / shard, names) for shard, names in sorted(expected.items())}


def prepare_model(model_dir, revision, cache_dir, check_only):
    if model_dir is not None:
        path = model_dir.resolve(strict=True)
        # Hub snapshot paths expose their actual revision in the final component.
        is_hub_snapshot = path.parent.name == "snapshots" and path.parent.parent.name == "models--Qwen--Qwen3-1.7B"
        if is_hub_snapshot and path.name != revision:
            raise ValueError(f"existing snapshot uses revision {path.name}, expected {revision}")
        source = "hub_snapshot" if is_hub_snapshot else "operator_supplied"
        return path, "reused", source, verify_snapshot(path)

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = dict(repo_id=MODEL_ID, revision=revision, cache_dir=cache_dir, allow_patterns=ALLOW_PATTERNS)
    try:
        path = Path(snapshot_download(**options, local_files_only=True))
        return path, "reused", "hub_snapshot", verify_snapshot(path)
    except (LocalEntryNotFoundError, OSError, ValueError):
        if check_only:
            raise
    path = Path(snapshot_download(**options))
    return path, "downloaded", "hub_snapshot", verify_snapshot(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, help="Hub cache/download directory (default: HF_HUB_CACHE or HF_HOME/hub)")
    parser.add_argument("--model-dir", type=Path, help="Reuse an existing snapshot directory (default: QWEN_MODEL_DIR)")
    parser.add_argument("--revision", default=os.environ.get("QWEN_MODEL_REVISION") or DEFAULT_REVISION, help="Full model commit SHA")
    parser.add_argument("--check-only", action="store_true", help="Validate a local snapshot without network access")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a full lowercase commit SHA")
    model_dir = args.model_dir or (Path(os.environ["QWEN_MODEL_DIR"]) if os.environ.get("QWEN_MODEL_DIR") else None)
    cache_dir = args.cache_dir or (Path(os.environ["HF_HUB_CACHE"]) if os.environ.get("HF_HUB_CACHE") else None)
    hf_home = os.environ.get("HF_HOME")
    data_root = os.environ.get("MEDAGENT_DATA_ROOT")
    if not hf_home:
        if cache_dir is not None:
            hf_home = str(cache_dir.expanduser().resolve().parent)
        elif data_root:
            hf_home = str(Path(data_root).expanduser() / "medical-agent-post-training/model_cache")
        if hf_home:
            os.environ["HF_HOME"] = hf_home
    if model_dir is None and not (cache_dir or hf_home):
        parser.error("set MEDAGENT_DATA_ROOT, HF_HOME, HF_HUB_CACHE or --cache-dir to use SAN storage")
    cache_dir = cache_dir.expanduser().resolve() if cache_dir else (Path(hf_home).expanduser().resolve() / "hub" if hf_home else None)
    if model_dir is None:
        os.environ.setdefault("HF_XET_CACHE", str(Path(hf_home).expanduser().resolve() / "xet"))
    try:
        path, action, revision_source, shards = prepare_model(model_dir.expanduser() if model_dir else None, args.revision, cache_dir, args.check_only)
    except ImportError:
        parser.exit(1, "ERROR: install the model download dependency with python -m pip install -r requirements.lock\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"ERROR: model preparation failed ({type(error).__name__}): {error}\n")
    print(json.dumps({
        "status": "complete",
        "action": action,
        "model_id": MODEL_ID,
        "revision": args.revision,
        "revision_source": revision_source,
        "model_path": str(path),
        "weight_files_bytes": shards,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
