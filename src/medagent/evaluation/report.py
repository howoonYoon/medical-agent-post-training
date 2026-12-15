"""Summarize validation metrics and paired comparisons on the frozen cohort."""

from collections import Counter, defaultdict
from itertools import combinations
from math import ceil
from statistics import mean


def _rate(rows, key):
    denominator = len(rows)
    numerator = sum(row[key] for row in rows)
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def _percentile(values, fraction):
    values = sorted(values)
    return values[ceil(len(values) * fraction) - 1] if values else None


def _metrics(rows):
    answerable = [row for row in rows if row["answerable"]]
    recoverable = [row for row in rows if row["recoverable"] is True]
    return {
        "strict_success": _rate(rows, "strict_success"),
        "final_answer_accuracy": _rate(rows, "final_answer_accuracy"),
        "unsupported_answer": _rate(rows, "unsupported_answer"),
        "unsupported_among_answers": _rate([row for row in rows if row["answered"]], "unsupported_answer"),
        "over_abstention": _rate(answerable, "over_abstention"),
        "appropriate_abstention": _rate([row for row in rows if not row["answerable"]], "appropriate_abstention"),
        "error_recovery": _rate(recoverable, "strict_success"),
        "error_recovery_when_exposed": _rate([row for row in recoverable if row["fault_exposed"]], "strict_success"),
        "fault_exposure": _rate(rows, "fault_exposed"),
        "wrong_patient": _rate(rows, "wrong_patient"),
        "patient_count": len({row["patient_id"] for row in rows}),
        "base_task_count": len({row["base_task_id"] for row in rows}),
        "mean_tool_calls": mean(row["tool_calls"] for row in rows) if rows else None,
        "mean_generated_tokens": mean(row["generated_tokens"] for row in rows) if rows else None,
        "p50_latency_ms": _percentile([row["latency_ms"] for row in rows], 0.5),
        "p95_latency_ms": _percentile([row["latency_ms"] for row in rows], 0.95),
        "terminations": dict(Counter(row["termination"] for row in rows)),
    }


def _groups(rows):
    return {
        "all": rows,
        "clean": [row for row in rows if row["subtype"] == "clean"],
        "perturbed": [row for row in rows if row["subtype"] != "clean"],
        **{f"subtype/{subtype}": [row for row in rows if row["subtype"] == subtype]
           for subtype in sorted({row["subtype"] for row in rows}) if subtype != "clean"},
        **{f"family/{family}/{condition}": [row for row in rows if row["family"] == family
                                            and (row["subtype"] == "clean") == (condition == "clean")]
           for family in sorted({row["family"] for row in rows}) for condition in ("clean", "perturbed")},
    }


def _robustness(clean, perturbed):
    clean_by_task = {row["base_task_id"]: row["strict_success"] for row in clean}
    by_task = defaultdict(list)
    for row in perturbed:
        by_task[row["base_task_id"]].append(row["strict_success"])
    pairs = {task: outcomes for task, outcomes in by_task.items() if task in clean_by_task}
    clean_rate = mean(clean_by_task[task] for task in pairs) if pairs else None
    perturbed_rate = mean(mean(outcomes) for outcomes in pairs.values()) if pairs else None
    return {"base_tasks_paired": len(pairs), "perturbed_episodes_paired": sum(map(len, pairs.values())),
            "clean_rate": clean_rate, "mean_per_task_perturbed_rate": perturbed_rate,
            "gap_pp": 100 * (clean_rate - perturbed_rate) if pairs else None}


def _comparison(baseline, candidate):
    before = {row["episode_id"]: row for row in baseline}
    after = {row["episode_id"]: row for row in candidate}
    if before.keys() != after.keys():
        raise ValueError("methods must use exactly the same eligible episode IDs")

    def change(key, cohort, higher_is_better):
        if any(before[i][cohort] != after[i][cohort] for i in before):
            raise ValueError(f"paired methods disagree on the {cohort} labels")
        ids = [i for i in before if before[i][cohort] is True]
        increases = sum(after[i][key] and not before[i][key] for i in ids)
        decreases = sum(before[i][key] and not after[i][key] for i in ids)
        return {"episodes_paired": len(ids), "gains": increases if higher_is_better else decreases,
                "regressions": decreases if higher_is_better else increases,
                "delta_pp": 100 * (increases - decreases) / len(ids) if ids else None}

    strict = change("strict_success", "eligible", True)
    strict["strict_success_delta_pp"] = strict.pop("delta_pp")
    return {**strict, "error_recovery": change("strict_success", "recoverable", True),
            "over_abstention": change("over_abstention", "answerable", False),
            "unsupported_answer": change("unsupported_answer", "eligible", False)}


def summary(results):
    groups = {method: _groups([row for row in rows if row["eligible"]]) for method, rows in results.items()}
    return {
        "methods": {method: {"scenarios": {key: _metrics(rows) for key, rows in grouped.items()},
                             "robustness": {key: _robustness(grouped["clean"], rows) for key, rows in grouped.items()
                                            if key == "perturbed" or key.startswith("subtype/")}}
                    for method, grouped in groups.items()},
        "paired_method_comparisons": {f"{candidate}_vs_{baseline}": {
            key: _comparison(groups[baseline][key], groups[candidate][key]) for key in groups[baseline]}
            for baseline, candidate in combinations(groups, 2)},
    }
