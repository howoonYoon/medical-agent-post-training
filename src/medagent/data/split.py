"""Stable patient assignment and leakage checks."""

import hashlib


SPLIT_PERCENTAGES = {"train": 70, "validation": 15, "test": 15}
DEFAULT_SEED = 42


def patient_assignments(manifest):
    assignments = {}
    groups = manifest["patients"]
    if set(groups) != set(SPLIT_PERCENTAGES):
        raise ValueError("split manifest must contain train, validation and test")
    for split, patient_ids in groups.items():
        for patient_id in patient_ids:
            if patient_id in assignments:
                raise ValueError("duplicate or overlapping patient in split manifest")
            assignments[patient_id] = split
    return assignments


def split_patients(patient_ids, seed=DEFAULT_SEED):
    ids = list(patient_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate patient ID in split input")
    ranked = sorted(ids, key=lambda identifier: (hashlib.sha256(f"{seed}\0{identifier}".encode()).digest(), identifier))
    quotients = [divmod(len(ids) * percent, 100) for percent in SPLIT_PERCENTAGES.values()]
    sizes = [count for count, _ in quotients]
    remainder_order = sorted(range(len(sizes)), key=lambda i: -quotients[i][1])
    for i in remainder_order[:len(ids) - sum(sizes)]:
        sizes[i] += 1
    groups = {}
    start = 0
    for split, count in zip(SPLIT_PERCENTAGES, sizes):
        groups[split] = sorted(ranked[start:start + count])
        start += count
    return {"seed": seed, "percentages": SPLIT_PERCENTAGES, "algorithm": "sha256_rank_largest_remainder_v1", "patients": groups}
