"""Build and validate paired SFT datasets from the prepared Synthea index."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from medagent.data.source import project_data_root, write_json
from medagent.data.split import patient_assignments
from medagent.data.tasks import generate_tasks, stable_id
from medagent.data.trajectories import generate_trajectory
from medagent.fhir.failures import MAX_CALLS, MAX_RETRIES, scenarios
from medagent.fhir.index import INDEX_FILENAME, ResourceIndex
from medagent.fhir.oracle import Oracle


DEFAULTS = {"seed": 42, "train": 500, "validation": 75, "test": 100, "failure_fraction": 0.45, "no_result_fraction": 0.15}
TRAIN_FAULTS = ("transient", "pagination", "persistent", "missing", "page_failure")
DATASETS = ("e3_train", "e4_train", "validation", "internal_test")


class _CachedIndex(ResourceIndex):
    def __init__(self, path):
        super().__init__(path)
        self.get_resources = lru_cache(maxsize=24)(self.get_resources)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _config(overrides):
    if not isinstance(overrides, dict) or set(overrides) - DEFAULTS.keys():
        raise ValueError("unknown SFT dataset configuration keys")
    config = {**DEFAULTS, **overrides}
    if any(type(config[key]) is not int or config[key] < 1 for key in ("train", "validation", "test")) or type(config["seed"]) is not int:
        raise ValueError("targets must be positive integers and seed must be an integer")
    if any(type(config[key]) not in {int, float} or not 0 <= config[key] <= 1 for key in ("failure_fraction", "no_result_fraction")):
        raise ValueError("fractions must be between zero and one")
    return config


def _choose_replacements(tasks, variants, count, seed):
    options = {task.base_task_id: {item.subtype: item for item in variants[task.base_task_id]
                                  if item.subtype in TRAIN_FAULTS and not (task.no_result and item.subtype == "transient")} for task in tasks}
    by_id = {task.base_task_id: task for task in tasks}
    selected = {}
    subtype_counts, family_counts = Counter(), Counter()
    while len(selected) < count:
        available = [(identifier, subtype) for identifier, choices in options.items() if identifier not in selected for subtype in choices]
        if not available:
            break
        identifier, subtype = min(available, key=lambda pair: (subtype_counts[pair[1]], family_counts[by_id[pair[0]].family],
                                                               len(options[pair[0]]), stable_id(seed, *pair)))
        selected[identifier] = options[identifier][subtype]
        subtype_counts[subtype] += 1
        family_counts[by_id[identifier].family] += 1
    return selected


def _write_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n")


def _summary(rows):
    count = len(rows)
    clean = [row for row in rows if row["subtype"] == "clean"]
    return {
        "trajectories": count,
        "unique_base_tasks": len({row["base_task_id"] for row in rows}),
        "task_family_distribution": Counter(row["family"] for row in rows),
        "clean_base_family_distribution": Counter(row["family"] for row in clean),
        "failure_family_distribution": Counter(row["fault_family"] for row in rows),
        "failure_subtype_distribution": Counter(row["subtype"] for row in rows),
        "step_distribution": Counter("multi_step" if row["task_steps"] > 1 else "single_step" for row in rows),
        "no_result_ratio": sum(row["expected_status"] == "not_found" for row in rows) / count if count else 0,
        "clean_no_result_ratio": sum(row["expected_status"] == "not_found" for row in clean) / len(clean) if clean else 0,
        "mean_tool_calls": sum(row["tool_calls"] for row in rows) / count if count else 0,
        "conversation_bytes": sum(row["conversation_bytes"] for row in rows),
        "assistant_bytes": sum(row["assistant_bytes"] for row in rows),
    }


def build_sft(prepared, output, config=None, *, allow_limited=False):
    config = _config({} if config is None else config)
    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(prepared):
        raise ValueError("output must be a new directory outside the prepared input")
    prepared_stats = _read_json(prepared / "resource_statistics.json")
    split_manifest = _read_json(prepared / "patient_split.json")
    data_manifest = _read_json(prepared / "data_manifest.json")
    input_hash = split_manifest["input_manifest_sha256"]
    if prepared_stats["status"] != "ok" or not prepared_stats["validation"]["validated"] or any(prepared_stats["validation"][f"{key}_leakage"] for key in ("patient", "resource")):
        raise ValueError("prepared input has unresolved Step 2 validation issues")
    if not allow_limited and prepared_stats["scope"] != "full":
        raise ValueError("prepared input has limited scope; use full Step 2 data or explicitly allow a pilot")
    if input_hash != prepared_stats["input_manifest_sha256"] or input_hash != data_manifest["input_manifest_sha256"]:
        raise ValueError("prepared split and data manifests disagree")
    index = _CachedIndex(prepared / INDEX_FILENAME)
    assignments = patient_assignments(split_manifest)
    if set(index.patient_ids) != set(assignments) or index.as_of != split_manifest["as_of"]:
        raise ValueError("prepared patient index and split manifest disagree")
    seed = config["seed"]
    oracle = Oracle(index)
    tasks = {split: generate_tasks(index, split, patients, config[split], seed, no_result_fraction=config["no_result_fraction"])
             for split, patients in split_manifest["patients"].items()}
    all_tasks = [task for group in tasks.values() for task in group]
    train_ids = [task.base_task_id for task in tasks["train"]]
    if len({task.base_task_id for task in all_tasks}) != len(all_tasks) or any(assignments[task.patient_id] != task.split for task in all_tasks):
        raise ValueError("task or patient leakage across splits")
    variants = {task.base_task_id: scenarios(task, oracle, seed) for task in all_tasks}
    target_replacements = math.floor(config["train"] * config["failure_fraction"] + 0.5)
    replacements = _choose_replacements(tasks["train"], variants, target_replacements, seed)
    exclusions = Counter()
    verification = Counter(pass_count=0, fail_count=0)
    metadata = {name: [] for name in DATASETS}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sft-", dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir(mode=0o700)
        with ExitStack() as stack:
            files = {name: stack.enter_context((stage / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n")) for name in DATASETS}
            manifest = stack.enter_context((stage / "scenario_manifest.jsonl").open("x", encoding="utf-8", newline="\n"))
            rejected = stack.enter_context((stage / "excluded_trajectories.jsonl").open("x", encoding="utf-8", newline="\n"))

            def execute(task, scenario):
                try:
                    result = generate_trajectory(index, oracle, task, scenario)
                except ValueError as error:
                    reason = str(error)
                    exclusions[reason] += 1
                    verification["fail_count"] += 1
                    _write_line(rejected, {"base_task_id": task.base_task_id, "episode_id": scenario.episode_id,
                                           "split": task.split, "subtype": scenario.subtype, "reason": reason})
                    return None
                verification["pass_count"] += 1
                return result

            def emit(dataset, task, scenario, verified):
                row, gold, trace = verified
                _write_line(files[dataset], row)
                item = {
                    "dataset": dataset, "row": len(metadata[dataset]), "base_task_id": task.base_task_id, "episode_id": scenario.episode_id,
                    "split": task.split, "patient_id": task.patient_id, "family": task.family, "template_id": task.template_id,
                    "fault_family": scenario.family, "subtype": scenario.subtype, "seed": scenario.seed, "eligible": True,
                    "recoverable": {"transient": True, "transient_twice": True, "pagination": True, "persistent": False,
                                    "page_failure": False}.get(scenario.subtype),
                    "oracle_view_hash": stable_id(input_hash, sorted(scenario.removed)),
                    "as_of": task.as_of, "expected_status": gold["status"], "expected_result": gold["result"], "required_evidence": gold["evidence_ids"],
                    "task_steps": len(task.queries), "tool_calls": len(trace), "fault_exposed": any(call["fault_exposed"] for call in trace),
                    "recovery_policy": {"target_query": scenario.target, "page_size": scenario.page_size, "max_calls": MAX_CALLS, "max_retries": MAX_RETRIES},
                    "conversation_bytes": len(json.dumps(row["messages"], ensure_ascii=True).encode()),
                    "assistant_bytes": sum(len(json.dumps(message, ensure_ascii=True).encode()) for message in row["messages"] if message["role"] == "assistant"),
                }
                metadata[dataset].append(item)
                _write_line(manifest, item)

            for task in sorted(all_tasks, key=lambda item: (item.split, item.patient_id, item.base_task_id)):
                clean, *faults = variants[task.base_task_id]
                normal = execute(task, clean)
                if task.split == "train":
                    variant = replacements.get(task.base_task_id)
                    contrasted = execute(task, variant) if normal and variant is not None else normal
                    if normal and contrasted:
                        emit("e3_train", task, clean, normal)
                        emit("e4_train", task, variant or clean, contrasted)
                    elif normal and variant is not None:
                        reason = "verified clean counterpart held back to preserve E3/E4 matching"
                        exclusions[reason] += 1
                        _write_line(rejected, {"base_task_id": task.base_task_id, "episode_id": clean.episode_id,
                                               "split": task.split, "subtype": clean.subtype, "reason": reason})
                elif normal:
                    dataset = "validation" if task.split == "validation" else "internal_test"
                    emit(dataset, task, clean, normal)
                    for fault in faults:
                        perturbed = execute(task, fault)
                        if perturbed:
                            emit(dataset, task, fault, perturbed)

        summaries = {name: _summary(rows) for name, rows in metadata.items()}
        train_e3 = [row["base_task_id"] for row in metadata["e3_train"]]
        train_e4 = [row["base_task_id"] for row in metadata["e4_train"]]
        patient_groups = {split: {row["patient_id"] for rows in metadata.values() for row in rows if row["split"] == split} for split in tasks}
        task_groups = {split: {row["base_task_id"] for rows in metadata.values() for row in rows if row["split"] == split} for split in tasks}
        seed_groups = {split: {row["seed"] for rows in metadata.values() for row in rows if row["split"] == split} for split in tasks}
        template_groups = {split: {row["template_id"] for rows in metadata.values() for row in rows if row["split"] == split} for split in tasks}
        patient_leakage = sum(len(patient_groups[key] & patient_groups[other]) for key in tasks for other in tasks if key < other)
        task_leakage = sum(len(task_groups[key] & task_groups[other]) for key in tasks for other in tasks if key < other)
        scenario_seed_overlap = sum(len(seed_groups[key] & seed_groups[other]) for key in tasks for other in tasks if key < other)
        shared_templates = {f"{key}/{other}": sorted(template_groups[key] & template_groups[other]) for key in tasks for other in tasks if key < other}
        holdout_leakage = sum(row["subtype"] == "transient_twice" for name in DATASETS[:-1] for row in metadata[name])
        family_match = summaries["e3_train"]["task_family_distribution"] == summaries["e4_train"]["task_family_distribution"]
        matched = train_e3 == train_e4 and family_match and not (patient_leakage or task_leakage or holdout_leakage or scenario_seed_overlap)
        if not matched:
            raise ValueError("E3/E4 mismatch, patient/task leakage, or held-out fault leakage")
        actual_replacements = sum(row["subtype"] != "clean" for row in metadata["e4_train"])
        clean_splits = {"train": metadata["e3_train"], "validation": metadata["validation"], "test": metadata["internal_test"]}
        checks = {"split_targets_met": all(len(task_groups[name]) == config[name] for name in tasks),
                  "all_task_families_present": all({row["family"] for row in rows} == {f"T{i}" for i in range(1, 7)} for rows in clean_splits.values()),
                  "replacement_target_met": actual_replacements == target_replacements,
                  "required_training_faults_present": not target_replacements or set(TRAIN_FAULTS).issubset(summaries["e4_train"]["failure_subtype_distribution"]),
                  "no_result_target_met": all(sum(row["expected_status"] == "not_found" for row in rows if row["subtype"] == "clean") >= math.ceil(config[name] * config["no_result_fraction"]) for name, rows in clean_splits.items())}
        missing_targets = {split: config[split] - len(tasks[split]) for split in tasks if len(tasks[split]) < config[split]}
        exclusions.update({f"insufficient eligible candidates in {split}": count for split, count in missing_targets.items()})
        if len(train_e3) < len(train_ids) and not verification["fail_count"]:
            raise ValueError("train task omitted without an oracle failure")
        stats = {
            "status": "ok" if all(checks.values()) and not verification["fail_count"] else "incomplete",
            "config": config, "input_scope": prepared_stats["scope"], "input_manifest_sha256": input_hash, "as_of": index.as_of,
            "datasets": summaries, "oracle_verification": verification, "excluded_count": sum(exclusions.values()), "exclusions": exclusions,
            "failure_fraction_e4": actual_replacements / len(train_e4) if train_e4 else 0,
            "patient_leakage": patient_leakage, "base_task_leakage": task_leakage, "heldout_fault_leakage": holdout_leakage,
            "scenario_seed_overlap": scenario_seed_overlap, "shared_task_templates": shared_templates,
            "matched_base_tasks_and_families": matched, "checks": checks,
        }
        write_json(stage / "statistics.json", stats)
        hashes = {}
        for path in stage.iterdir():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            hashes[path.name] = digest.hexdigest()
        write_json(stage / "dataset_manifest.json", {"schema_version": 1, "input_manifest_sha256": input_hash,
                   "split_manifest_sha256": stable_id(split_manifest), "config": config, "as_of": index.as_of, "sha256": hashes})
        if output.exists():
            raise ValueError("output appeared during generation")
        stage.rename(output)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, help="Step 2 output directory")
    parser.add_argument("--output-dir", type=Path, help="New directory for SFT artifacts")
    parser.add_argument("--config", type=Path, help="JSON overrides for seed, sizes and fractions")
    parser.add_argument("--allow-limited-input", action="store_true", help="Allow a successful limited-scope Step 2 pilot")
    args = parser.parse_args()
    base = project_data_root() / "medical-agent-post-training"
    prepared = args.prepared_dir or Path(os.environ.get("MEDAGENT_PREPARED_DIR") or base / "processed/step2")
    output = args.output_dir or Path(os.environ.get("MEDAGENT_SFT_DIR") or base / "processed/sft")
    try:
        stats = build_sft(prepared, output, _read_json(args.config) if args.config else None, allow_limited=args.allow_limited_input)
    except (OSError, ValueError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    print(json.dumps({"output_dir": str(output.resolve()), **stats}, indent=2, sort_keys=True))
    return 0 if stats["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
