"""Isolated deterministic fault injection over an episode-local read-only view."""

from dataclasses import dataclass
from math import ceil

from medagent.data.tasks import stable_id
from medagent.fhir.tools import FhirTools, TOOL_TYPES, paging_arguments, response


MAX_CALLS = 5
MAX_RETRIES = 2
SUBTYPES = {"clean": "clean", "missing": "missing_data", "transient": "tool_failure", "persistent": "tool_failure",
            "pagination": "incomplete_retrieval", "page_failure": "incomplete_retrieval", "transient_twice": "tool_failure"}


@dataclass(frozen=True)
class Scenario:
    episode_id: str
    subtype: str
    seed: int
    target: int
    removed: frozenset = frozenset()
    page_size: int | None = None

    @property
    def family(self):
        return SUBTYPES[self.subtype]


def scenarios(task, oracle, seed):
    def build(subtype, target, **extra):
        key = stable_id(task.base_task_id, seed, subtype, target)
        return Scenario(key, subtype, int(key[:16], 16), target, **extra)

    target = len(task.queries) - 1
    variants = [build("clean", target), build("transient", target), build("persistent", target)]
    query = task.queries[target]
    rows, _ = oracle.select(query.name, query.arguments, as_of=task.as_of, patient_ids={task.patient_id})
    if rows and query.name != "search_patients":
        removed = frozenset((TOOL_TYPES[query.name], row["id"]) for row in rows)
        variants.append(build("missing", target, removed=removed))
    if query.mode == "all" and len(rows) > 1:
        size = ceil(len(rows) / (MAX_CALLS - target))
        if size < min(len(rows), query.arguments["count"]):
            variants.extend(build(subtype, target, page_size=size) for subtype in ("pagination", "page_failure"))
    if task.split == "test":
        variants.append(build("transient_twice", target))
    return variants


class _RecordView:
    def __init__(self, index, removed):
        self.index = index
        self.removed = removed

    def get_patient(self, patient_id):
        return self.index.get_patient(patient_id)

    def get_resources(self, patient_id, resource_type):
        return [row for row in self.index.get_resources(patient_id, resource_type) if (resource_type, row["id"]) not in self.removed]


class Episode:
    def __init__(self, index, task, scenario, *, matches_target=None):
        self.task = task
        self.scenario = scenario
        self.trace = []
        self._target_calls = 0
        self._issued = {}
        self._matches_target = matches_target
        scope = bytes.fromhex(stable_id("cursor", scenario.episode_id))
        self.tools = FhirTools(_RecordView(index, scenario.removed), as_of=task.as_of, patient_ids=(task.patient_id,), cursor_secret=scope)

    def call(self, name, args):
        if len(self.trace) >= MAX_CALLS:
            return response(error="CALL_BUDGET_EXHAUSTED")
        target = self.task.queries[self.scenario.target]
        query = {key: value for key, value in args.items() if key != "cursor"} if isinstance(args, dict) else None
        cursor = args.get("cursor") if isinstance(args, dict) else None
        cursor_scope = (name, paging_arguments(name, query)) if query is not None else None
        valid_cursor = cursor is None or (isinstance(cursor, str) and self._issued.get(cursor) == cursor_scope
                                          and cursor in self._issued)
        matched = valid_cursor and (self._matches_target(target, name, query) if self._matches_target is not None
                                    else name == target.name and query == target.arguments)
        if matched:
            self._target_calls += 1
        subtype = self.scenario.subtype if matched else "clean"
        injected = False
        if not valid_cursor:
            result = response(error="INVALID_CURSOR")
        elif subtype == "persistent" or (subtype in {"transient", "transient_twice"} and self._target_calls <= (2 if subtype == "transient_twice" else 1)):
            result = response(error="503" if self.scenario.seed % 2 else "TIMEOUT", retryable=True)
            injected = True
        elif subtype == "page_failure" and cursor:
            result = response(error="TIMEOUT")
            injected = True
        else:
            result = self.tools.call(name, args, page_limit=self.scenario.page_size if matched else None)
            injected = subtype == "missing" or (subtype in {"pagination", "page_failure"} and not result["complete"])
        if result["next_cursor"]:
            self._issued[result["next_cursor"]] = cursor_scope
        self.trace.append({"name": name, "arguments": dict(args) if isinstance(args, dict) else args,
                           "response": result, "fault_exposed": injected})
        return result
