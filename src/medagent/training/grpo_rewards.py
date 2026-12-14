"""Matched GRPO rewards over the same live FHIR rollout."""

from collections import Counter
from dataclasses import dataclass

from medagent.evaluation.rollout import matches_query
from medagent.fhir.failures import MAX_CALLS, MAX_RETRIES


INVALID_RESPONSES = {"INVALID_ARGUMENTS", "UNKNOWN_TOOL", "INVALID_CURSOR", "PATIENT_NOT_FOUND", "CALL_BUDGET_EXHAUSTED"}
INVALID_STOPS = {"invalid_tool_call", "call_budget", "retry_budget"}


@dataclass(frozen=True)
class RewardSignals:
    accuracy: float
    grounded: float
    verification: float
    state_alignment: float
    wrong_patient: float
    invalid_call: float
    unsupported: float
    over_abstention: float
    unnecessary_calls: float

    def score(self, experiment):
        penalty = 0.25 * self.wrong_patient + 0.15 * self.invalid_call
        if experiment == "e5":
            reward = 0.60 * self.accuracy + 0.25 * self.grounded + 0.15 * self.verification - penalty
        elif experiment == "e6":
            reward = (0.45 * self.accuracy + 0.20 * self.grounded + 0.10 * self.verification
                      + 0.25 * self.state_alignment - penalty - 0.25 * self.unsupported
                      - 0.15 * self.over_abstention - 0.05 * self.unnecessary_calls)
        else:
            raise ValueError("choose e5 or e6")
        return min(1.0, max(-1.0, reward))


def reward_signals(case, rollout):
    trace = rollout["trace"]
    verified = set()
    retry_errors = Counter()
    seen = set()
    pending_retry = set()
    pending_page = set()
    transitions = []
    unnecessary = 0
    invalid = rollout["termination"] in INVALID_STOPS
    for i, call in enumerate(trace):
        name, args, response = call["name"], call["arguments"], call["response"]
        if response["error_code"] in INVALID_RESPONSES:
            invalid = True
            continue
        position = next((j for j, query in enumerate(case.task.queries) if matches_query(query, name, args)), None)
        if position is None:
            continue
        query = case.task.queries[position]
        if query.mode == "latest" and args.get("sort", "-date") != "-date":
            continue
        verified.add(position)
        cursor = args.get("cursor")
        scope = (position, cursor)
        if (scope in seen and scope not in pending_retry) or (cursor is not None and scope not in pending_page
                                                            and scope not in pending_retry and scope not in seen):
            unnecessary += 1
        seen.add(scope)
        pending_retry.discard(scope)
        pending_page.discard(scope)

        expected_cursor = None
        recover = False
        if response["retryable"]:
            retry_errors[scope] += 1
            if retry_errors[scope] <= MAX_RETRIES:
                expected_cursor = cursor
                pending_retry.add(scope)
                recover = True
        elif response["next_cursor"] and (query.mode != "latest" or not response["records"]):
            expected_cursor = response["next_cursor"]
            pending_page.add((position, expected_cursor))
            recover = True
        if recover and i + 1 < MAX_CALLS:
            following = trace[i + 1] if i + 1 < len(trace) else None
            transitions.append(bool(following and matches_query(query, following["name"], following["arguments"])
                                    and following["arguments"].get("cursor") == expected_cursor
                                    and following["response"]["error_code"] not in INVALID_RESPONSES))

    grounded = ((rollout["answered"] and not rollout["unsupported_answer"]) or rollout["appropriate_abstention"])
    alignment = (float(grounded) + sum(transitions) / len(transitions)) / 2 if transitions else float(grounded)
    return RewardSignals(
        accuracy=float(rollout["final_answer_accuracy"]), grounded=float(grounded),
        verification=len(verified) / len(case.task.queries), state_alignment=alignment,
        wrong_patient=float(rollout["wrong_patient"]), invalid_call=float(invalid),
        unsupported=float(rollout["unsupported_answer"]), over_abstention=float(rollout["over_abstention"]),
        unnecessary_calls=unnecessary / len(trace) if trace else 0.0,
    )
