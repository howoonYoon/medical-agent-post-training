"""Reconstruct and verify the frozen validation episodes against the prepared index."""

from dataclasses import dataclass

from medagent.data.tasks import Task, generate_tasks, stable_id
from medagent.data.trajectories import generate_trajectory
from medagent.fhir.failures import MAX_CALLS, MAX_RETRIES, Scenario, scenarios
from medagent.fhir.index import INDEX_FILENAME, ResourceIndex
from medagent.fhir.oracle import Oracle
from medagent.training.dataset import load_dataset
from medagent.training.run import read_json


@dataclass(frozen=True)
class Case:
    task: Task
    scenario: Scenario
    metadata: dict
    prompt: tuple
    tools: list


def load_cases(prepared, data, *, expected_count=None):
    bundle = load_dataset(data)
    dataset = read_json(data / "dataset_manifest.json")
    split = read_json(prepared / "patient_split.json")
    index = ResourceIndex(prepared / INDEX_FILENAME)
    if (stable_id(split) != dataset["split_manifest_sha256"]
            or split["input_manifest_sha256"] != dataset["input_manifest_sha256"]
            or index.as_of != dataset["as_of"] or index.as_of != split["as_of"]):
        raise ValueError("prepared index and split do not match the SFT dataset")

    config = dataset["config"]
    tasks = generate_tasks(index, "validation", split["patients"]["validation"], config["validation"],
                           config["seed"], no_result_fraction=config["no_result_fraction"])
    oracle = Oracle(index)
    episodes = {scenario.episode_id: (task, scenario) for task in tasks
                for scenario in scenarios(task, oracle, config["seed"])}
    metadata = bundle.metadata["validation"]
    if expected_count is not None and len(metadata) != expected_count:
        raise ValueError(f"expected {expected_count} validation episodes, found {len(metadata)}")
    if len(metadata) != len(episodes) or {item["episode_id"] for item in metadata} != episodes.keys():
        raise ValueError("validation episode IDs do not match the frozen scenario manifest")

    cases = []
    for row, item in zip(bundle.rows["validation"], metadata, strict=True):
        task, scenario = episodes[item["episode_id"]]
        verified, _, _ = generate_trajectory(index, oracle, task, scenario)
        expected = {
            "base_task_id": task.base_task_id, "patient_id": task.patient_id, "family": task.family,
            "template_id": task.template_id, "task_steps": len(task.queries), "as_of": task.as_of,
            "seed": scenario.seed, "subtype": scenario.subtype, "fault_family": scenario.family,
            "oracle_view_hash": stable_id(dataset["input_manifest_sha256"], sorted(scenario.removed)),
            "recovery_policy": {"target_query": scenario.target, "page_size": scenario.page_size,
                                "max_calls": MAX_CALLS, "max_retries": MAX_RETRIES},
        }
        if row != verified or any(item[key] != value for key, value in expected.items()):
            raise ValueError(f"validation manifest or verified trajectory mismatch at row {item['row']}")
        cases.append(Case(task, scenario, item, tuple(row["messages"][:2]), row["tools"]))
    return index, cases, bundle.manifest_sha


def smoke_cases(cases):
    """Cover each fault subtype and multi-step tasks, with a clean partner for each."""
    selected = set()
    seen = set()
    for case in cases:
        subtype = case.scenario.subtype
        if subtype != "clean" and subtype not in seen:
            selected.add(case.scenario.episode_id)
            seen.add(subtype)
    multi_step = next((case for case in cases if case.task.family == "T6" and case.scenario.subtype == "clean"), None)
    if multi_step is not None:
        selected.add(multi_step.scenario.episode_id)
    partners = {case.task.base_task_id for case in cases if case.scenario.episode_id in selected}
    return [case for case in cases if case.scenario.episode_id in selected
            or (case.scenario.subtype == "clean" and case.task.base_task_id in partners)]
