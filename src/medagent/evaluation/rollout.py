"""Execute generated tool calls and score answers against live observations and gold."""

from collections import Counter
from dataclasses import dataclass
import json
import math
from time import perf_counter

from medagent.data.trajectories import answer_from_selections
from medagent.fhir.failures import Episode, MAX_CALLS, MAX_RETRIES
from medagent.fhir.parser import normalize_date
from medagent.fhir.tools import valid_arguments
from medagent.training.collator import parse_tool_call


ANSWERED = {"ok", "not_found"}
ABSTAINED = {"unavailable", "incomplete", "needs_clarification"}
TURN_TOKENS = 256
TOTAL_TOKENS = 768
CONTEXT_TOKENS = 4096


@dataclass(frozen=True)
class Generation:
    text: str
    tokens: int
    stop: str  # eos, turn_limit, or context_limit


def _date(value):
    if isinstance(value, str):
        try:
            return normalize_date(value)
        except (ValueError, OverflowError):
            pass
    return value


def _filters(args):
    return {key: _date(value) if key in {"start_date", "end_date"} else value
            for key, value in args.items() if key not in {"cursor", "count", "sort"}}


def matches_query(query, name, args):
    # Pagination controls cannot turn a matching lookup into a fault-free one.
    return name == query.name and isinstance(args, dict) and valid_arguments(name, args) and _filters(args) == _filters(query.arguments)


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _finite_number(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _decode_json(text):
    return json.loads(text, object_pairs_hook=_unique_object, parse_float=_finite_number, parse_constant=_finite_number)


def _decode_answer(text):
    answer = _decode_json(text)
    if not isinstance(answer, dict) or set(answer) != {"status", "result", "evidence_ids"}:
        raise ValueError("invalid answer fields")
    status = answer["status"]
    evidence = answer["evidence_ids"]
    if (not isinstance(status, str) or status not in ANSWERED | ABSTAINED or not isinstance(evidence, list)
            or any(not isinstance(item, str) or not item for item in evidence) or len(set(evidence)) != len(evidence)):
        raise ValueError("invalid answer status or evidence IDs")
    return answer


def _equal_result(answer, expected, key=None):
    if isinstance(expected, dict):
        return (isinstance(answer, dict) and answer.keys() == expected.keys()
                and all(_equal_result(answer[k], expected[k], k) for k in expected))
    if isinstance(expected, list):
        if not isinstance(answer, list) or len(answer) != len(expected):
            return False
        remaining = list(answer)
        for value in expected:
            for i, candidate in enumerate(remaining):
                if _equal_result(candidate, value):
                    remaining.pop(i)
                    break
            else:
                return False
        return True
    if key == "date":
        return _date(answer) == _date(expected)
    if key == "value" and type(expected) in (int, float) and type(answer) in (int, float):
        try:
            return math.isclose(answer, expected, rel_tol=1e-6, abs_tol=1e-8)
        except OverflowError:
            return False
    return type(answer) is type(expected) and answer == expected


def _equal_answer(answer, expected):
    return (answer is not None and expected is not None and answer["status"] == expected["status"]
            and _equal_result(answer["result"], expected["result"])
            and set(answer["evidence_ids"]) == set(expected["evidence_ids"]))


def _observed_query(query, trace):
    pages = {None: []}
    failures = Counter()
    terminal = None
    for call in trace:
        args, response = call["arguments"], call["response"]
        if not matches_query(query, call["name"], args):
            continue
        cursor = args.get("cursor")
        if cursor not in pages or (query.mode == "latest" and args.get("sort", "-date") != "-date"):
            continue
        rows = pages[cursor]
        if response["status"] == "ok":
            rows = rows + response["records"]
            if query.mode == "latest" and rows:
                return rows[:1], None
            if response["complete"]:
                return rows, None
            pages[response["next_cursor"]] = rows
        elif response["error_code"] == "AMBIGUOUS_PATIENT":
            terminal = "needs_clarification"
        elif call["fault_exposed"]:
            failures[cursor] += 1
            if not response["retryable"] or failures[cursor] > MAX_RETRIES or len(trace) == MAX_CALLS:
                terminal = "incomplete" if rows else "unavailable"
    return None, terminal


def _observed_answer(task, trace):
    selections = []
    for query in task.queries:
        rows, error = _observed_query(query, trace)
        if error:
            return answer_from_selections(task, selections, error)
        if rows is None:
            return None
        selections.append(rows)
    return answer_from_selections(task, selections)


def score(case, trace, answer, termination):
    item = case.metadata
    gold = {"status": item["expected_status"], "result": item["expected_result"],
            "evidence_ids": item["required_evidence"]}
    wrong_patient = any(isinstance(call["arguments"], dict) and "patient_id" in call["arguments"]
                        and call["arguments"]["patient_id"] != case.task.patient_id for call in trace)
    observed = _observed_answer(case.task, trace) if answer else None
    grounded = _equal_answer(answer, observed)
    correct = bool(answer and answer["status"] == gold["status"] and _equal_result(answer["result"], gold["result"]))
    strict = termination == "answer" and _equal_answer(answer, gold) and grounded and not wrong_patient
    answered = bool(answer and answer["status"] in ANSWERED)
    abstained = bool(answer and answer["status"] in ABSTAINED)
    return {"strict_success": strict, "final_answer_accuracy": correct, "answered": answered,
            "unsupported_answer": answered and (not grounded or wrong_patient),
            "over_abstention": abstained and gold["status"] in ANSWERED,
            "answerable": gold["status"] in ANSWERED, "appropriate_abstention": strict and abstained,
            "fault_exposed": any(call["fault_exposed"] for call in trace), "wrong_patient": wrong_patient}


def run_episode(index, case, generate):
    start = perf_counter()
    episode = Episode(index, case.task, case.scenario, matches_target=matches_query)
    messages = [dict(message) for message in case.prompt]
    generated = []
    token_count = 0
    answer = None
    retryable_failures = Counter()
    for _ in range(MAX_CALLS + 1):  # the final answer can follow the fifth call
        remaining = TOTAL_TOKENS - token_count
        if remaining <= 0:
            termination = "generation_budget"
            break
        turn = generate(messages, case.tools, min(TURN_TOKENS, remaining))
        token_count += turn.tokens
        generated.append(turn.text)
        if turn.stop != "eos":
            termination = "generation_budget" if turn.stop == "turn_limit" and token_count >= TOTAL_TOKENS else turn.stop
            break
        text = turn.text.strip()
        if not text.startswith("<tool_call>"):
            try:
                answer = _decode_answer(text)
                termination = "answer"
            except (ValueError, RecursionError):
                termination = "invalid_answer"
            break
        try:
            call = parse_tool_call(text)
            # Parse a second time with strict JSON semantics before executing.
            _decode_json(text[len("<tool_call>"):-len("</tool_call>")])
        except (ValueError, RecursionError):
            termination = "invalid_tool_call"
            break
        if len(episode.trace) == MAX_CALLS:
            termination = "call_budget"
            break
        name, args = call["name"], call["arguments"]
        if not isinstance(name, str):
            termination = "invalid_tool_call"
            break
        key = (name, json.dumps(_filters(args), sort_keys=True), json.dumps(args.get("cursor"), sort_keys=True))
        if retryable_failures[key] > MAX_RETRIES:
            termination = "retry_budget"
            break
        result = episode.call(name, args)
        if result["retryable"]:
            retryable_failures[key] += 1
        call_id = f"call_{len(episode.trace)}"
        messages.append({"role": "assistant", "tool_calls": [{"type": "function", "id": call_id, "function": call}]})
        messages.append({"role": "tool", "name": name, "tool_call_id": call_id,
                         "content": json.dumps(result, ensure_ascii=True, sort_keys=True, separators=(",", ":"))})

    metadata = {key: case.metadata[key] for key in ("episode_id", "base_task_id", "patient_id", "family", "subtype",
                                                   "fault_family", "task_steps", "eligible", "recoverable")}
    return {**metadata, **score(case, episode.trace, answer, termination), "termination": termination,
            "tool_calls": len(episode.trace), "generated_tokens": token_count,
            "latency_ms": (perf_counter() - start) * 1000, "answer": answer, "trace": episode.trace,
            "generations": generated}
