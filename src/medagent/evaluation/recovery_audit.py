"""Replay saved recovery trajectories against fresh FHIR episode state."""

from collections import Counter

from medagent.data.trajectories import generate_trajectory
from medagent.evaluation.rollout import _decode_answer, _observed_query, matches_query, score
from medagent.fhir.failures import Episode, MAX_CALLS
from medagent.fhir.oracle import Oracle
from medagent.training.collator import parse_tool_call


def _replay(index, case, row):
    episode = Episode(index, case.task, case.scenario, matches_target=matches_query)
    trace, generations = row["trace"], row["generations"]
    if len(trace) > MAX_CALLS or len(trace) != row["tool_calls"] or len(trace) > len(generations):
        raise ValueError("stored tool trace and model generations have inconsistent lengths")
    for call, text in zip(trace, generations):
        generated = parse_tool_call(text)
        if generated != {"name": call["name"], "arguments": call["arguments"]}:
            raise ValueError("recorded tool request differs from the generated call")
        episode.call(generated["name"], generated["arguments"])
        if episode.trace[-1] != call:
            raise ValueError("fresh tool execution disagrees with recorded response or fault exposure")
    if row["termination"] == "answer" and (len(generations) != len(trace) + 1
                                            or _decode_answer(generations[-1]) != row["answer"]):
        raise ValueError("stored final answer differs from the model generation")
    rescored = score(case, episode.trace, row["answer"], row["termination"])
    if any(rescored[key] != row[key] for key in rescored):
        raise ValueError("replayed scoring disagrees with the stored episode metrics")


def _diagnose(case, row):
    trace = row["trace"]
    query = case.task.queries[case.scenario.target]
    fault_at = next((i for i, call in enumerate(trace) if call["fault_exposed"]), None)
    if fault_at is None:
        if any(matches_query(query, call["name"], call["arguments"]) for call in trace):
            return "target_query_without_fault_exposure", False, False
        if any(call["name"] == query.name for call in trace):
            return "tool_called_with_different_query_scope", False, False
        return "target_tool_not_called", False, False
    if row["strict_success"]:
        return "strict_recovery", True, True

    exposed = trace[fault_at]
    following = trace[fault_at + 1:]
    response = exposed["response"]
    expected_cursor = exposed["arguments"].get("cursor") if response["retryable"] else response["next_cursor"]
    attempted = any(matches_query(query, call["name"], call["arguments"])
                    and call["arguments"].get("cursor") == expected_cursor for call in following)
    rows, _ = _observed_query(query, trace[fault_at:])
    retrieved = rows is not None
    if not attempted:
        label = "retry" if response["retryable"] else "pagination"
        if row["over_abstention"] and not following:
            return f"abstained_before_{label}", False, retrieved
        return f"missing_{label}", False, retrieved
    if not retrieved:
        return "retry_or_pagination_did_not_complete", True, False
    if row["termination"] != "answer":
        return "recovered_tool_then_" + row["termination"], True, True
    if row["wrong_patient"]:
        return "recovered_tool_with_wrong_patient_access", True, True
    if not row["final_answer_accuracy"]:
        return "recovered_tool_but_wrong_status_or_result", True, True
    return "recovered_tool_but_final_evidence_or_other_query_failed", True, True


def _example(case, row):
    return {"episode_id": case.scenario.episode_id, "family": case.task.family, "subtype": case.scenario.subtype,
            "expected_status": case.metadata["expected_status"], "termination": row["termination"],
            "answer_status": row["answer"]["status"] if row["answer"] else None,
            "calls": [{"tool": call["name"], "error": call["response"]["error_code"],
                       "retryable": call["response"]["retryable"], "records": len(call["response"]["records"]),
                       "complete": call["response"]["complete"], "next_page": bool(call["response"]["next_cursor"]),
                       "fault_exposed": call["fault_exposed"]} for call in row["trace"]]}


def recovery_audit(index, cases, results):
    eligible = {case.scenario.episode_id: case for case in cases
                if case.metadata["eligible"] and case.metadata["recoverable"] is True}
    oracle = Oracle(index)
    teacher = Counter()
    for case in eligible.values():
        _, answer, trace = generate_trajectory(index, oracle, case.task, case.scenario)
        episode = Episode(index, case.task, case.scenario, matches_target=matches_query)
        for call in trace:
            episode.call(call["name"], call["arguments"])
        if episode.trace != trace or not score(case, episode.trace, answer, "answer")["strict_success"]:
            raise ValueError(f"verified recovery control failed for episode {case.scenario.episode_id}")
        teacher[case.scenario.subtype] += 1

    methods = {}
    for method, rows in results.items():
        if method == "e1":
            continue
        groups = {subtype: Counter() for subtype in teacher}
        examples = {}
        audited = set()
        for row in rows:
            episode_id = row["episode_id"]
            if episode_id not in eligible:
                continue
            case = eligible[episode_id]
            try:
                _replay(index, case, row)
            except ValueError as error:
                raise ValueError(f"{method} recovery audit for {episode_id}: {error}") from error
            audited.add(episode_id)
            cause, attempted, retrieved = _diagnose(case, row)
            counts = groups[case.scenario.subtype]
            counts.update({"episodes": 1, "fault_exposed": int(row["fault_exposed"]),
                           "attempted_recovery": int(attempted), "retrieved_after_fault": int(retrieved),
                           "strict_success": int(row["strict_success"]), "over_abstention": int(row["over_abstention"])})
            counts[f"outcome/{cause}"] += 1
            key = f"{case.scenario.subtype}/{cause}"
            if key not in examples:
                examples[key] = _example(case, row)
        if audited != eligible.keys():
            raise ValueError(f"{method} is missing recorded recoverable episodes")
        methods[method] = {"by_subtype": groups, "examples": examples}
    return {"teacher_controls_passed": dict(teacher), "methods": methods}
