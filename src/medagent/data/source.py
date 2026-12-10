"""Shared Synthea file and Bundle handling for inspection and preparation."""

from collections import Counter
import json
import os
from pathlib import Path


CODING_FIELDS = {
    "Observation": "code",
    "Condition": "code",
    "MedicationRequest": "medicationCodeableConcept",
    "Encounter": "type",
}
DEFAULT_SOURCE_URL = "https://synthetichealth.github.io/downloads.html"


def fhir_root():
    return Path(os.environ.get("SYNTHEA_FHIR_DIR") or project_data_root() / "synthea/fhir")


def project_data_root():
    return Path(os.environ.get("MEDAGENT_DATA_ROOT") or "datasets")


def items(value):
    return value if isinstance(value, list) else []


def fields(value):
    return value if isinstance(value, dict) else {}


def _reject_json_constant(value):
    raise ValueError(f"non-JSON numeric constant: {value}")


def load_document(contents):
    document = json.loads(contents, parse_constant=_reject_json_constant)
    kind = fields(document).get("resourceType")
    if not isinstance(kind, str) or not kind:
        raise ValueError("missing or invalid top-level resourceType")
    return document


def resource_entries(document, issues):
    """Yield valid immediate entries and count malformed entries separately."""
    if document["resourceType"] != "Bundle":
        yield {"resource": document}
        return
    entries = document.get("entry", [])
    if not isinstance(entries, list):
        issues["invalid_bundle_entry_array"] += 1
        return
    for entry in entries:
        resource = fields(fields(entry).get("resource"))
        kind = resource.get("resourceType")
        if isinstance(kind, str) and kind:
            yield entry
        elif isinstance(entry, dict) and "resource" not in entry and ("request" in entry or "response" in entry):
            issues["request_or_response_without_resource"] += 1
        else:
            issues["missing_or_invalid_entry_resource"] += 1


def discover_files(root):
    directory_counts = Counter()
    paths = []

    def raise_walk_error(error):
        raise error

    for directory, _, files in os.walk(root, onerror=raise_walk_error):
        relative = Path(directory).relative_to(root).as_posix()
        json_files = [name for name in files if name.lower().endswith(".json")]
        directory_counts[relative] = len(json_files)
        paths.extend(Path(directory) / name for name in json_files)
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix()), directory_counts


def write_json(path, report, *, compact=False):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=True, indent=None if compact else 2, sort_keys=True, allow_nan=False)
        output.write("\n")
