"""Execute and independently verify conversational SFT examples."""

import json

from medagent.fhir.failures import Episode, MAX_CALLS, MAX_RETRIES
from medagent.fhir.tools import TOOL_SCHEMAS, valid_arguments


SYSTEM = (
    "You are a read-only assistant for synthetic FHIR records. Use the available tools and report only what the retrieved records support. "
    "The record cutoff is {as_of}. For lists or counts, follow next_cursor until the result is complete. "
    "For a latest-record request, a correctly sorted first record is sufficient. Retry the same retryable request at most twice. "
    "Use not_found after a complete empty lookup, needs_clarification for ambiguous patients, unavailable if a needed lookup failed, "
    "and incomplete if a needed list is only partially retrieved. Active medication requests describe recorded status. "
    "Return only JSON with status, result, and evidence_ids."
)


def answer_from_selections(task, selections, error=None):
    result = None
    evidence = []
    if error:
        status = error
    else:
        status = "ok" if all(selections) else "not_found"
        if task.family == "T3":
            count = len(selections[0])
            result = {"count": count, "exists": bool(count)}
        elif status == "ok":
            if task.family == "T6":
                result = {"patient": selections[0][0], "latest_observation": selections[1][0], "active_medication_requests": selections[2]}
            elif task.queries[0].mode == "all":
                result = selections[0]
            else:
                result = selections[0][0]
        if status == "ok":
            evidence = list(dict.fromkeys(row["id"] for rows in selections for row in rows))
    return {"status": status, "result": result, "evidence_ids": evidence}


def _teacher(episode, task):
    selected = []
    for query in task.queries:
        rows = []
        args = dict(query.arguments)
        retries = 0
        while True:
            result = episode.call(query.name, args)
            if result["status"] == "error":
                if result["retryable"] and retries < MAX_RETRIES and len(episode.trace) < MAX_CALLS:
                    retries += 1
                    continue
                if result["error_code"] == "AMBIGUOUS_PATIENT":
                    return answer_from_selections(task, selected, "needs_clarification")
                return answer_from_selections(task, selected, "incomplete" if rows else "unavailable")
            retries = 0
            rows.extend(result["records"])
            if result["complete"] or (query.mode == "latest" and rows):
                selected.append(rows[:1] if query.mode == "latest" else rows)
                break
            if len(episode.trace) >= MAX_CALLS or not result["next_cursor"]:
                return answer_from_selections(task, selected, "incomplete")
            args = {**args, "cursor": result["next_cursor"]}
    return answer_from_selections(task, selected)


def verify_trace(oracle, task, scenario, trace, answer):
    """Check expected facts, page boundaries, retries and terminal status independently."""
    if not 0 < len(trace) <= MAX_CALLS:
        raise ValueError("invalid tool call count")
    call_index = 0
    selections = []
    terminal = None
    for position, query in enumerate(task.queries):
        expected, ambiguous = oracle.select(query.name, query.arguments, as_of=task.as_of,
                                            patient_ids={task.patient_id}, removed=scenario.removed)
        fault = scenario.subtype if position == scenario.target else "clean"
        cursor = None
        offset = 0
        attempts = 0
        while True:
            if call_index >= len(trace):
                raise ValueError("trajectory skipped a required query, retry or page")
            call = trace[call_index]
            call_index += 1
            attempts += 1
            args = {**query.arguments, **({"cursor": cursor} if cursor else {})}
            if call["name"] != query.name or call["arguments"] != args:
                raise ValueError("unexpected tool or query in trace")
            result = call["response"]
            transient = (fault == "transient" and attempts == 1) or (fault == "transient_twice" and attempts <= 2)
            broken_page = fault == "page_failure" and cursor is not None
            if transient or fault == "persistent" or broken_page or ambiguous:
                expected_error = "AMBIGUOUS_PATIENT" if ambiguous else "TIMEOUT" if broken_page or not scenario.seed % 2 else "503"
                retryable = not (broken_page or ambiguous)
                if result != {"status": "error", "records": [], "complete": False, "next_cursor": None,
                              "error_code": expected_error, "retryable": retryable}:
                    raise ValueError("tool error does not match expected scenario")
                if transient or (fault == "persistent" and attempts <= MAX_RETRIES and call_index < MAX_CALLS):
                    continue
                terminal = "needs_clarification" if ambiguous else "incomplete" if offset else "unavailable"
                break
            page_size = query.arguments.get("count", 20)
            if fault in {"pagination", "page_failure"}:
                page_size = min(page_size, scenario.page_size)
            page_end = min(offset + page_size, len(expected))
            if result["status"] != "ok" or result["error_code"] is not None or result["retryable"] or len(result["records"]) != page_end - offset:
                raise ValueError("successful tool page has an unexpected status or size")
            oracle.verify_page(result["records"], expected, offset)
            complete = page_end == len(expected)
            next_cursor = result["next_cursor"]
            valid_cursor = next_cursor is None if complete else isinstance(next_cursor, str) and bool(next_cursor)
            if result["complete"] is not complete or not valid_cursor or (not complete and next_cursor == cursor):
                raise ValueError("completion flag or next cursor disagrees with the oracle")
            if complete or (query.mode == "latest" and expected):
                selections.append(expected[:1] if query.mode == "latest" else expected)
                break
            offset = page_end
            cursor = next_cursor
        if terminal:
            break
    gold = answer_from_selections(task, selections, terminal)
    if call_index != len(trace) or answer != gold:
        raise ValueError("final answer or trace disagrees with independent oracle")
    if scenario.subtype == "clean" and (gold["status"] == "not_found") != task.no_result:
        raise ValueError("generated no-result label disagrees with independent oracle")
    evidence = {row["id"] for call in trace for row in call["response"]["records"]}
    if not set(answer["evidence_ids"]).issubset(evidence):
        raise ValueError("final evidence was not observed in the trace")
    return gold


def _json(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def validate_conversation(row):
    if set(row) != {"messages", "tools"} or row["tools"] != TOOL_SCHEMAS:
        raise ValueError("unexpected model-visible columns or tool schema")
    messages = row["messages"]
    if len(messages) < 5 or (len(messages) - 3) % 2 or [msg["role"] for msg in messages[:2]] != ["system", "user"]:
        raise ValueError("invalid conversation structure")
    if any(set(msg) != {"role", "content"} or not isinstance(msg["content"], str) for msg in (*messages[:2], messages[-1])):
        raise ValueError("invalid prompt or final message")
    if messages[-1]["role"] != "assistant" or set(json.loads(messages[-1]["content"])) != {"status", "result", "evidence_ids"}:
        raise ValueError("invalid final answer")
    ids = set()
    for request, result in zip(messages[2:-1:2], messages[3:-1:2]):
        if set(request) != {"role", "tool_calls"} or request["role"] != "assistant" or len(request["tool_calls"]) != 1:
            raise ValueError("invalid assistant tool call")
        call, = request["tool_calls"]
        if set(call) != {"type", "id", "function"} or call["type"] != "function" or set(call["function"]) != {"name", "arguments"} or not isinstance(call["function"]["arguments"], dict):
            raise ValueError("invalid function call structure")
        if not valid_arguments(call["function"]["name"], call["function"]["arguments"]):
            raise ValueError("unexpected arguments in conversation tool call")
        if set(result) != {"role", "name", "tool_call_id", "content"} or result["role"] != "tool" or result["tool_call_id"] != call["id"] or result["name"] != call["function"]["name"] or call["id"] in ids:
            raise ValueError("tool result does not match its assistant call")
        if set(json.loads(result["content"])) != {"status", "records", "complete", "next_cursor", "error_code", "retryable"}:
            raise ValueError("unexpected tool result fields")
        ids.add(call["id"])


def generate_trajectory(index, oracle, task, scenario):
    episode = Episode(index, task, scenario)
    answer = _teacher(episode, task)
    gold = verify_trace(oracle, task, scenario, episode.trace, answer)
    messages = [{"role": "system", "content": SYSTEM.format(as_of=task.as_of)}, {"role": "user", "content": task.instruction}]
    for number, call in enumerate(episode.trace, 1):
        index_id = f"call_{number}"
        messages.append({"role": "assistant", "tool_calls": [{"type": "function", "id": index_id,
                         "function": {"name": call["name"], "arguments": call["arguments"]}}]})
        messages.append({"role": "tool", "name": call["name"], "tool_call_id": index_id, "content": _json(call["response"])})
    messages.append({"role": "assistant", "content": _json(answer)})
    row = {"messages": messages, "tools": TOOL_SCHEMAS}
    validate_conversation(row)
    return row, gold, episode.trace
