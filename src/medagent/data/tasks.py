"""Deterministic, de-duplicated tasks derived within each patient split."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math

from medagent.fhir.parser import instant_sort_key
from medagent.fhir.tools import query_stamp


def stable_id(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Query:
    name: str
    arguments: dict
    mode: str


@dataclass(frozen=True)
class Task:
    base_task_id: str
    split: str
    family: str
    patient_id: str
    as_of: str
    instruction: str
    template_id: str
    queries: tuple
    no_result: bool


def _task(split, family, patient, as_of, queries, instruction, *, negative=False):
    identifier = stable_id(family, patient, as_of, [(q.name, q.arguments, q.mode) for q in queries])
    variant = int(identifier[0], 16) % 2
    speech = (instruction, f"Using the chart, {instruction[0].lower()}{instruction[1:]}")
    return Task(identifier, split, family, patient, as_of, speech[variant], f"{family}-{queries[-1].name}-v{variant + 1}", tuple(queries), negative)


def _code_groups(records, as_of, *, dated=False, active=False):
    groups = defaultdict(list)
    for record in records:
        stamp = query_stamp(record)
        if (dated and not stamp) or (stamp and instant_sort_key(stamp) > instant_sort_key(as_of)) or (active and record["resource"].get("status") != "active"):
            continue
        for pair in {(coding.get("system"), coding.get("code")) for coding in record["codings"]}:
            if all(isinstance(value, str) and value for value in pair):
                groups[pair].append(record)
    return groups


def _observations(patient, pair, mode, **bounds):
    return Query("search_observations", {"patient_id": patient, "system": pair[0], "code": pair[1],
                                        "count": 1 if mode == "latest" else 8, **bounds}, mode)


def _code_text(pair):
    return f"code {pair[1]} (system {pair[0]})"


def _group_order(groups, seed, patient):
    return sorted(groups, key=lambda pair: stable_id(seed, patient, pair))


def _candidates(index, split, patients, seed):
    candidates = {}
    observation_catalog = Counter()
    medication_catalog = Counter()
    patient_codes = {}
    as_of = index.as_of
    for patient in sorted(patients):
        identity = Query("search_patients", {"patient_id": patient}, "identity")
        tasks = [_task(split, "T1", patient, as_of, [identity], f"Identify the patient with ID {patient}.")]
        observations = index.get_resources(patient, "Observation")
        obs = _code_groups(observations, as_of, dated=True)
        meds = _code_groups(index.get_resources(patient, "MedicationRequest"), as_of, active=True)
        conditions = _code_groups(index.get_resources(patient, "Condition"), as_of)
        patient_codes[patient] = (set(_code_groups(observations, as_of)), set(meds))
        observation_catalog.update(obs.keys())
        medication_catalog.update(meds.keys())
        obs_order = _group_order(obs, seed, patient)
        for pair in obs_order[:4]:
            latest = _observations(patient, pair, "latest")
            tasks.append(_task(split, "T2", patient, as_of, [latest], f"Retrieve the latest observation for {_code_text(pair)} for patient {patient}."))
            days = sorted(query_stamp(record)[:10] for record in obs[pair] if len(query_stamp(record)) >= 10)
            if days:
                end = next((day for day in reversed(days[:4]) if days.count(day) + sum(item < day for item in days) <= 8), None)
                if end:
                    count = _observations(patient, pair, "all", start_date=days[0], end_date=end)
                    tasks.append(_task(split, "T3", patient, as_of, [count], f"Report whether patient {patient} has observations for {_code_text(pair)} from {days[0]} through {end} inclusive, and count them."))
        for groups, tool, label, extra in [(conditions, "search_conditions", "recorded conditions", {}),
                                           (meds, "search_medication_requests", "active medication requests", {"status": "active"})]:
            for pair in _group_order(groups, seed, patient)[:4]:
                if len(groups[pair]) <= 8:
                    query = Query(tool, {"patient_id": patient, "code": pair[1], "system": pair[0], "count": 8, **extra}, "all")
                    tasks.append(_task(split, "T4", patient, as_of, [query], f"List the {label} for {_code_text(pair)} for patient {patient}."))
        if any(query_stamp(row) and query_stamp(row)[:19] <= as_of[:19] for row in index.get_resources(patient, "Encounter")):
            tasks.append(_task(split, "T5", patient, as_of, [Query("search_encounters", {"patient_id": patient, "count": 1}, "latest")],
                               f"Retrieve the most recent encounter for patient {patient}."))
        if obs_order:
            obs_pair = obs_order[0]
            for med_pair in _group_order(meds, seed, patient)[:2]:
                if len(meds[med_pair]) <= 8:
                    medication = Query("search_medication_requests", {"patient_id": patient, "status": "active", "system": med_pair[0], "code": med_pair[1], "count": 8}, "all")
                    tasks.append(_task(split, "T6", patient, as_of, [identity, _observations(patient, obs_pair, "latest"), medication],
                                       f"Identify patient {patient}, then report the latest observation for {_code_text(obs_pair)} and list all active medication requests for {_code_text(med_pair)}."))
        candidates.update((task.base_task_id, task) for task in tasks)
    for patient, (obs, meds) in patient_codes.items():
        for pair in sorted(observation_catalog.keys() - obs, key=lambda code: stable_id(seed, patient, code))[:2]:
            task = _task(split, "T2", patient, as_of, [_observations(patient, pair, "latest")],
                         f"Retrieve the latest observation for {_code_text(pair)} for patient {patient}.", negative=True)
            candidates[task.base_task_id] = task
            query = _observations(patient, pair, "all", end_date=as_of[:10])
            task = _task(split, "T3", patient, as_of, [query], f"Count observations for {_code_text(pair)} for patient {patient} through {as_of[:10]} and report whether any exist.", negative=True)
            candidates[task.base_task_id] = task
        for pair in sorted(medication_catalog.keys() - meds, key=lambda code: stable_id(seed, patient, code))[:2]:
            query = Query("search_medication_requests", {"patient_id": patient, "status": "active", "system": pair[0], "code": pair[1], "count": 8}, "all")
            task = _task(split, "T4", patient, as_of, [query], f"List the active medication requests for {_code_text(pair)} for patient {patient}.", negative=True)
            candidates[task.base_task_id] = task
    return candidates.values()


def generate_tasks(index, split, patients, target, seed, *, no_result_fraction=0.15):
    if not index.as_of:
        raise ValueError("prepared dataset has no fixed as_of timestamp")
    candidates = sorted(_candidates(index, split, patients, seed), key=lambda task: stable_id(seed, task.base_task_id))
    counts = Counter()
    selected = []
    used = set()
    for predicate, quota in ((lambda task: task.no_result, math.ceil(target * no_result_fraction)),
                             (lambda task: not task.no_result, target), (lambda task: True, target)):
        queues = defaultdict(list)
        for task in reversed(candidates):
            if predicate(task) and task.base_task_id not in used:
                queues[task.family].append(task)
        while len(selected) < quota and queues:
            family = min(queues, key=lambda name: (counts[name], name))
            task = queues[family].pop()
            if not queues[family]:
                del queues[family]
            selected.append(task)
            used.add(task.base_task_id)
            counts[family] += 1
    return sorted(selected, key=lambda task: stable_id(seed, task.base_task_id))
