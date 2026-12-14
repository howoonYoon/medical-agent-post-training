"""Build a deterministic GRPO cohort from the same verified train patients as E4."""

from collections import defaultdict
import json

from medagent.data.tasks import generate_tasks, stable_id
from medagent.data.trajectories import generate_trajectory
from medagent.evaluation.cases import Case
from medagent.fhir.failures import scenarios
from medagent.fhir.index import INDEX_FILENAME, ResourceIndex
from medagent.fhir.oracle import Oracle
from medagent.training.dataset import sha256_file
from medagent.training.run import read_json


RECOVERABLE = {"transient": True, "pagination": True, "persistent": False, "page_failure": False}
SUBTYPE_ORDER = ("clean", "transient", "clean", "missing", "persistent", "clean", "pagination", "page_failure")


def _training_items(data, prepared):
    manifest_path = data / "dataset_manifest.json"
    dataset = read_json(manifest_path)
    split = read_json(prepared / "patient_split.json")
    index = ResourceIndex(prepared / INDEX_FILENAME)
    if (dataset.get("schema_version") != 1 or stable_id(split) != dataset["split_manifest_sha256"]
            or split["input_manifest_sha256"] != dataset["input_manifest_sha256"]
            or index.as_of != dataset["as_of"] or index.as_of != split["as_of"]):
        raise ValueError("prepared train split and Step 5 dataset disagree")
    scenario_path = data / "scenario_manifest.jsonl"
    if sha256_file(scenario_path) != dataset["sha256"][scenario_path.name]:
        raise ValueError("Step 5 scenario manifest checksum mismatch")
    with scenario_path.open(encoding="utf-8") as stream:
        training = [item for line in stream if (item := json.loads(line))["dataset"] == "e4_train"]
    return dataset["config"], split["patients"], index, training, sha256_file(manifest_path)


def _select(tasks, oracle, scenario_seed, seed, count):
    buckets = defaultdict(list)
    for task in tasks:
        for scenario in scenarios(task, oracle, scenario_seed):
            buckets[scenario.subtype].append((task, scenario))
    for rows in buckets.values():
        rows.sort(key=lambda pair: stable_id(seed, pair[1].episode_id), reverse=True)
    selected = []
    while len(selected) < count:
        before = len(selected)
        for subtype in SUBTYPE_ORDER:
            if buckets[subtype]:
                selected.append(buckets[subtype].pop())
            if len(selected) == count:
                break
        if len(selected) == before:
            raise ValueError(f"only {len(selected)} eligible GRPO train episodes, requested {count}")
    return selected


def load_training_cases(data, prepared, *, seed, count):
    config, patients, index, training, dataset_sha = _training_items(data, prepared)
    train_patients = set(patients["train"])
    if not train_patients.isdisjoint(patients["validation"] + patients["test"]):
        raise ValueError("train patient overlaps a held-out split")
    tasks = generate_tasks(index, "train", train_patients, config["train"], config["seed"],
                           no_result_fraction=config["no_result_fraction"])
    observed = {(item["base_task_id"], item["patient_id"]) for item in training if item["split"] == "train"}
    if (len(tasks) != len(training) or len(observed) != len(training)
            or observed != {(task.base_task_id, task.patient_id) for task in tasks}):
        raise ValueError("GRPO train tasks disagree with the E4 training cohort")
    oracle = Oracle(index)
    cases = []
    for task, scenario in _select(tasks, oracle, config["seed"], seed, count):
        row, gold, _ = generate_trajectory(index, oracle, task, scenario)
        metadata = {"episode_id": scenario.episode_id, "base_task_id": task.base_task_id, "patient_id": task.patient_id,
                    "family": task.family, "subtype": scenario.subtype, "fault_family": scenario.family,
                    "task_steps": len(task.queries), "eligible": True, "recoverable": RECOVERABLE.get(scenario.subtype),
                    "expected_status": gold["status"], "expected_result": gold["result"], "required_evidence": gold["evidence_ids"]}
        cases.append(Case(task, scenario, metadata, tuple(row["messages"][:2]), row["tools"]))
    return index, cases, dataset_sha
