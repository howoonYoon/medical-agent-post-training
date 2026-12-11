"""Read Step 5 artifacts and build a matched, complete tokenized training cohort."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics

from medagent.data.tasks import stable_id
from medagent.data.trajectories import validate_conversation
from medagent.training.collator import IGNORE, tokenize_trajectory


TRAIN_FILES = {"e3": "e3_train", "e4": "e4_train"}
SPLITS = {"e3_train": "train", "e4_train": "train", "validation": "validation", "internal_test": "test"}
REQUIRED_FILES = {"e3_train.jsonl", "e4_train.jsonl", "validation.jsonl", "scenario_manifest.jsonl", "statistics.json"}
MASK_CASES = {"single_step": ("e3", lambda m: m["task_steps"] == 1 and m["expected_status"] == "ok"),
              "multi_step": ("e3", lambda m: m["task_steps"] > 1 and m["expected_status"] == "ok"),
              "retry": ("e4", lambda m: m["subtype"] == "transient"),
              "pagination": ("e4", lambda m: m["subtype"] == "pagination"),
              "abstention": ("e4", lambda m: m["subtype"] == "persistent")}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                item = json.loads(line)
                if not isinstance(item, dict) or not item:
                    raise ValueError("expected a nonempty object")
            except ValueError as error:
                raise ValueError(f"{path.name}:{number}: malformed JSONL record") from error
            yield item


@dataclass
class DatasetBundle:
    rows: dict
    metadata: dict
    manifest_sha: str
    stats: dict


def load_dataset(folder):
    folder = Path(folder)
    manifest_path = folder / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not REQUIRED_FILES <= manifest.get("sha256", {}).keys():
        raise ValueError("unrecognized or incomplete Step 5 manifest")
    for name in sorted(REQUIRED_FILES):
        if sha256_file(folder / name) != manifest["sha256"][name]:
            raise ValueError(f"Step 5 checksum mismatch: {name}")
    stats = json.loads((folder / "statistics.json").read_text(encoding="utf-8"))
    if stats.get("status") != "ok" or not stats.get("matched_base_tasks_and_families") or stats["input_manifest_sha256"] != manifest["input_manifest_sha256"]:
        raise ValueError("Step 5 dataset validation did not pass")
    if any(stats.get(key) != 0 for key in ("patient_leakage", "base_task_leakage", "heldout_fault_leakage", "scenario_seed_overlap")) or stats["oracle_verification"]["fail_count"] != 0:
        raise ValueError("Step 5 leakage or oracle validation failed")
    if stats["checks"] and not all(stats["checks"].values()):
        raise ValueError("Step 5 dataset controls did not pass")

    metadata = {key: [] for key in SPLITS}
    patient_split, task_split = {}, {}
    task_identity = {}
    for item in _jsonl(folder / "scenario_manifest.jsonl"):
        dataset, split = item["dataset"], item["split"]
        if dataset not in SPLITS or SPLITS[dataset] != split or item["row"] != len(metadata[dataset]):
            raise ValueError("scenario manifest split or row alignment is invalid")
        patient, task = item["patient_id"], item["base_task_id"]
        if patient_split.setdefault(patient, split) != split or task_split.setdefault(task, split) != split:
            raise ValueError("patient or base task crosses dataset splits")
        identity = (patient, item["family"], item["template_id"])
        if task_identity.setdefault(task, identity) != identity:
            raise ValueError("base task metadata disagrees across trajectories")
        if item["subtype"] == "transient_twice" and split != "test":
            raise ValueError("held-out fault appears in a training or validation split")
        metadata[dataset].append(item)

    for key in SPLITS:
        if not metadata[key] or len(metadata[key]) != stats["datasets"][key]["trajectories"]:
            raise ValueError(f"incomplete metadata for {key}")
    clean, failure = ([item["base_task_id"] for item in metadata[name]] for name in TRAIN_FILES.values())
    if clean != failure or len(set(clean)) != len(clean) or any(item["subtype"] != "clean" for item in metadata["e3_train"]):
        raise ValueError("E3/E4 training pools are not matched")

    rows = {}
    # Internal test is audited through split metadata and never opened as training data.
    for key in (*TRAIN_FILES.values(), "validation"):
        data = list(_jsonl(folder / (key + ".jsonl")))
        if len(data) != len(metadata[key]):
            raise ValueError(f"trajectory count disagrees with manifest: {key}")
        for number, (row, item) in enumerate(zip(data, metadata[key], strict=True), 1):
            try:
                validate_conversation(row)
                final = json.loads(row["messages"][-1]["content"])
                if final != {"status": item["expected_status"], "result": item["expected_result"], "evidence_ids": item["required_evidence"]}:
                    raise ValueError("final answer disagrees with verified manifest")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{key}.jsonl:{number}: invalid trajectory: {error}") from error
        rows[key] = data
    for clean_row, aware_row, item in zip(rows["e3_train"], rows["e4_train"], metadata["e4_train"], strict=True):
        if clean_row["messages"][:2] != aware_row["messages"][:2] or (item["subtype"] == "clean" and clean_row != aware_row):
            raise ValueError("matched E3/E4 prompts or their shared clean trajectories differ")
    return DatasetBundle(rows, metadata, sha256_file(manifest_path), stats)


def _census(encoded, metadata, indexes, limit):
    lengths = sorted(len(encoded[index]["input_ids"]) for index in indexes)
    return {"samples": len(lengths), "mean_length": statistics.mean(lengths) if lengths else 0,
            "median_length": statistics.median(lengths) if lengths else 0,
            "p95_length": lengths[math.ceil(len(lengths) * 0.95) - 1] if lengths else 0,
            "max_length": max(lengths, default=0), "over_context": sum(n > limit for n in lengths),
            "input_tokens": sum(lengths), "supervised_tokens": sum(sum(label != IGNORE for label in encoded[index]["labels"]) for index in indexes),
            "task_family_distribution": Counter(metadata[i]["family"] for i in indexes),
            "failure_subtype_distribution": Counter(metadata[i]["subtype"] for i in indexes)}


def _smoke_subset(bundle, indexes, limit, seed):
    if not limit:
        return indexes
    if limit < len(MASK_CASES):
        raise ValueError("smoke subset is too small for the masking cases")
    candidates = sorted(indexes, key=lambda index: stable_id(seed, bundle.metadata["e3_train"][index]["base_task_id"]))
    if len(candidates) < limit:
        raise ValueError(f"only {len(candidates)} matched training pairs fit; smoke requires {limit}")
    featured = []
    for name, (experiment, predicate) in MASK_CASES.items():
        data = bundle.metadata[TRAIN_FILES[experiment]]
        match = next((index for index in candidates if predicate(data[index])), None)
        if match is None:
            raise ValueError(f"no matched sample remains for smoke masking case: {name}")
        featured.append(match)
    ordered = list(dict.fromkeys([*featured, *candidates]))
    return sorted(ordered[:limit])


def prepare_tokens(bundle, tokenizer, config):
    limit = config["max_length"]
    encoded = {key: [tokenize_trajectory(tokenizer, row) for row in data] for key, data in bundle.rows.items()}
    pair_lengths = [max(len(clean["input_ids"]), len(aware["input_ids"]))
                    for clean, aware in zip(encoded["e3_train"], encoded["e4_train"], strict=True)]
    n = len(pair_lengths)
    fitting = [i for i, length in enumerate(pair_lengths) if length <= limit]
    train = _smoke_subset(bundle, fitting, config["train_limit"], config["seed"])
    validation = [i for i, row in enumerate(encoded["validation"]) if len(row["input_ids"]) <= limit]
    validation_fitting_count = len(validation)
    if config["validation_limit"]:
        validation = sorted(sorted(validation, key=lambda i: stable_id(config["seed"], i))[:config["validation_limit"]])
    if not train or not validation:
        raise ValueError("no complete matched training pairs or validation rows fit; raise max_length for both experiments")
    indexes = {"e3_train": train, "e4_train": train, "validation": validation}
    selected = {key: [encoded[key][i] for i in indexes[key]] for key in encoded}
    reports = {key: {"before": _census(data, bundle.metadata[key], list(range(len(data))), limit),
                     "selected": _census(data, bundle.metadata[key], indexes[key], limit)} for key, data in encoded.items()}
    fitting_set = set(fitting)
    excluded = [i for i in range(n) if i not in fitting_set]
    train_set = set(train)
    mask_cases = {}
    for name, (experiment, predicate) in MASK_CASES.items():
        candidates = [i for i, item in enumerate(bundle.metadata[TRAIN_FILES[experiment]]) if predicate(item)]
        mask_cases[name] = {"candidate_pairs": len(candidates),
                            "minimum_pair_tokens": min((pair_lengths[i] for i in candidates), default=None),
                            "within_context_pairs": sum(i in fitting_set for i in candidates),
                            "selected_pairs": sum(i in train_set for i in candidates)}
    report = {"max_length": limit, "matched_pairs_excluded": n - len(fitting),
              "excluded_training_families": Counter(bundle.metadata["e3_train"][i]["family"] for i in excluded),
              "excluded_validation_over_context": len(encoded["validation"]) - validation_fitting_count,
              "cohort_sha256": stable_id(bundle.manifest_sha, indexes), "datasets": reports, "mask_case_coverage": mask_cases}
    return selected, indexes, report
