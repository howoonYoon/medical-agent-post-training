"""Read-only patient lookup from a JSON index and a companion JSONL record file."""

import json
from pathlib import Path

from medagent.data.split import patient_assignments
from medagent.fhir.parser import RESOURCE_TYPES


INDEX_FILENAME = "patient_index.json"
RECORDS_FILENAME = "parsed_resources.jsonl"


class ResourceIndex:
    def __init__(self, index_path):
        index_path = Path(index_path)
        with index_path.open(encoding="utf-8") as stream:
            index = json.load(stream)
        if index.get("schema_version") != 1 or index.get("records_file") != RECORDS_FILENAME:
            raise ValueError("unrecognized patient index format")
        self.as_of = index["as_of"]
        self._patients = index["patients"]
        self._records_path = index_path.with_name(RECORDS_FILENAME)

    @property
    def patient_ids(self):
        return tuple(sorted(self._patients))

    def get_patient(self, patient_id):
        records = self.get_resources(patient_id, "Patient")
        if len(records) > 1:
            raise ValueError("index contains multiple Patient records for the same patient")
        return records[0] if records else None

    def get_resources(self, patient_id, resource_type):
        if resource_type not in RESOURCE_TYPES:
            raise ValueError(f"unsupported resource type: {resource_type}")
        offsets = self._patients.get(patient_id, {}).get(resource_type, [])
        if not offsets:
            return []
        records = []
        with self._records_path.open("rb") as stream:
            for offset in offsets:
                stream.seek(offset)
                record = json.loads(stream.readline())
                if record["patient_id"] != patient_id or record["resource_type"] != resource_type:
                    raise ValueError("patient index offset points to a different patient or resource type")
                records.append(record)
        return records


def validate_index(records_path, patients, manifest):
    """Verify coverage, patient isolation, unique keys and split membership on disk."""
    assignments = patient_assignments(manifest)
    if set(assignments) != set(patients):
        raise ValueError("patient index and split manifest cover different patients")
    offsets = {}
    for patient_id, resources in patients.items():
        if set(resources) != set(RESOURCE_TYPES) or len(resources["Patient"]) != 1:
            raise ValueError("a patient index entry must contain exactly one Patient record")
        offsets[patient_id] = {kind: iter(positions) for kind, positions in resources.items()}
    seen = set()
    with records_path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            record = json.loads(line)
            patient_id, kind, identifier = record["patient_id"], record["resource_type"], record["id"]
            split = assignments.get(patient_id)
            if split is None or split != record["split"] or (kind == "Patient" and identifier != patient_id):
                raise ValueError("record leaks across patients or splits")
            if kind not in RESOURCE_TYPES or next(offsets[patient_id][kind], None) != offset:
                raise ValueError("record is missing from its patient and resource index")
            if (kind, identifier) in seen:
                raise ValueError("duplicate parsed resource ID")
            seen.add((kind, identifier))
    if any(next(positions, None) is not None for resources in offsets.values() for positions in resources.values()):
        raise ValueError("patient index contains an offset without a record")
    return {"validated": True, "patients": len(patients), "resources": len(seen), "patient_leakage": 0, "resource_leakage": 0}
