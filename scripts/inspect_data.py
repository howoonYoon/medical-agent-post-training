"""Inventory Synthea FHIR JSON without logging records or patient identifiers."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys


CODING_FIELDS = {
    "Observation": "code",
    "Condition": "code",
    "MedicationRequest": "medicationCodeableConcept",
    "Encounter": "type",
}
SUBJECT_TYPES = set(CODING_FIELDS)
SAMPLE_LIMITS = dict.fromkeys(SUBJECT_TYPES, 2) | {"Patient": 1}
REFERENCE_PATTERNS = {
    "urn:uuid": "urn:uuid:<id>",
    "urn:oid": "urn:oid:<id>",
    "relative_patient": "Patient/<id>",
    "absolute_patient": "https://<host>/<base>/Patient/<id>",
    "relative_other": "<resourceType>/<id>",
    "absolute_other": "https://<host>/<base>/<resourceType>/<id>",
    "contained": "#<id>",
}


def reference_shape(value):
    if not isinstance(value, str) or not value:
        return "missing_or_invalid"
    if value.startswith(("urn:uuid:", "urn:oid:")):
        return value.rsplit(":", 1)[0]
    if value.startswith("#"):
        return "contained"
    patient = re.search(r"(?:^|/)Patient/[^/]+(?:/_history/[^/]+)?$", value)
    if value.startswith(("https://", "http://")):
        return "absolute_patient" if patient else "absolute_other"
    if "/" in value:
        return "relative_patient" if patient else "relative_other"
    return "other"


def date_shape(value):
    if not isinstance(value, str):
        return type(value).__name__
    for pattern, name in ((r"\d{4}-\d\d-\d\d", "date"), (r"\d{4}-\d\d", "year-month"), (r"\d{4}", "year")):
        if re.fullmatch(pattern, value):
            return name
    if not re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d", value):
        return "other_string"
    fraction = "_fractional" if re.search(r":\d\d\.\d+", value) else ""
    if value.endswith("Z"):
        return "datetime_Z" + fraction
    if re.search(r"[+-]\d\d:\d\d$", value):
        return "datetime_offset" + fraction
    return "datetime_no_offset" + fraction


def items(value):
    return value if isinstance(value, list) else []


def fields(value):
    return value if isinstance(value, dict) else {}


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


def count_codings(concept, counts):
    for coding in items(fields(concept).get("coding")):
        system, code = fields(coding).get("system"), fields(coding).get("code")
        if isinstance(system, str) and isinstance(code, str) and system and code:
            counts[(system, code)] += 1


def summarize_resource(resource, value_shapes, date_shapes, coding_counts, section="resource"):
    """Count FHIR choice keys and JSON shapes using the field names as observed."""
    values = {key: value for key, value in resource.items() if re.match(r"^value[A-Z]", key)}
    if not values:
        value_shapes[f"{section}.(missing)"] += 1
    for key, value in values.items():
        prefix = f"{section}.{key}"
        value_shapes[f"{prefix}: {type(value).__name__}"] += 1
        for field, child in fields(value).items():
            value_shapes[f"{prefix}.{field}: {type(child).__name__}"] += 1
        if key == "valueCodeableConcept":
            count_codings(value, coding_counts[f"Observation.{section}.{key}"])
    effective = {key: value for key, value in resource.items() if re.match(r"^effective[A-Z]", key)}
    if section == "resource" and not effective:
        date_shapes["effective[x].(missing)"] += 1
    for key, value in effective.items():
        date_shapes[f"{key}: {date_shape(value)}"] += 1
        if key == "effectivePeriod":
            for end in ("start", "end"):
                if end in fields(value):
                    date_shapes[f"{key}.{end}: {date_shape(value[end])}"] += 1
        if key == "effectiveTiming":
            for event in items(fields(value).get("event")):
                date_shapes[f"{key}.event: {date_shape(event)}"] += 1
    if "issued" in resource:
        date_shapes[f"issued: {date_shape(resource['issued'])}"] += 1


def write_json(path, report):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=True, indent=2, sort_keys=True)
        output.write("\n")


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
    return sorted(paths), directory_counts


def inspect(root, limit=None, keep_manifest=False, keep_sample=False, top_codes=20):
    paths, directories = discover_files(root)
    selected = paths[:limit]
    documents, bundle_types, bundle_fields, entry_fields, resources, issues, errors = (Counter() for _ in range(7))
    observation_values, observation_dates = Counter(), Counter()
    references, full_urls, codings = (defaultdict(Counter) for _ in range(3))
    patient_ids = set()
    manifest_files = []
    sample = None
    parsed = 0
    for number, path in enumerate(selected, start=1):
        try:
            contents = path.read_bytes()
        except OSError as error:
            errors[type(error).__name__] += 1
            print(f"WARNING: input file #{number}: {type(error).__name__}", file=sys.stderr)
            if keep_manifest:
                manifest_files.append({"path": path.relative_to(root).as_posix(), "error": type(error).__name__})
            continue
        if keep_manifest:
            manifest_files.append({"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(contents).hexdigest()})
        try:
            document = json.loads(contents)
            kind = fields(document).get("resourceType")
            if not isinstance(kind, str) or not kind:
                raise ValueError("missing or invalid top-level resourceType")
        except (ValueError, RecursionError) as error:
            errors[type(error).__name__] += 1
            location = f" at line {error.lineno}, column {error.colno}" if isinstance(error, json.JSONDecodeError) else ""
            print(f"WARNING: input file #{number}: {type(error).__name__}{location}", file=sys.stderr)
            if keep_manifest:
                manifest_files[-1]["error"] = type(error).__name__
            continue
        parsed += 1
        documents[kind] += 1
        if kind == "Bundle":
            bundle_type = document.get("type")
            bundle_types[bundle_type if isinstance(bundle_type, str) else "(missing_or_invalid)"] += 1
            bundle_fields.update(document.keys())
            for entry in items(document.get("entry")):
                entry_fields.update(fields(entry).keys())
        sample_entries = []
        sample_counts = Counter()
        for entry in resource_entries(document, issues):
            resource = entry["resource"]
            resource_type = resource["resourceType"]
            resources[resource_type] += 1
            if kind == "Bundle":
                full_urls[resource_type][reference_shape(entry.get("fullUrl"))] += 1
            if resource_type == "Patient":
                patient_id = resource.get("id")
                if isinstance(patient_id, str) and patient_id:
                    patient_ids.add(patient_id)
                else:
                    issues["patient_missing_or_invalid_id"] += 1
            if resource_type in SUBJECT_TYPES:
                references[resource_type][reference_shape(fields(resource.get("subject")).get("reference"))] += 1
                field = CODING_FIELDS[resource_type]
                concepts = items(resource.get(field)) if resource_type == "Encounter" else [resource.get(field)]
                for concept in concepts:
                    count_codings(concept, codings[f"{resource_type}.{field}"])
            if resource_type == "Observation":
                summarize_resource(resource, observation_values, observation_dates, codings)
                for component in items(resource.get("component")):
                    count_codings(fields(component).get("code"), codings["Observation.component.code"])
                    summarize_resource(fields(component), observation_values, observation_dates, codings, "component")
            if keep_sample and sample is None and kind == "Bundle" and sample_counts[resource_type] < SAMPLE_LIMITS.get(resource_type, 0):
                sample_entries.append({key: entry[key] for key in ("fullUrl", "resource") if key in entry})
                sample_counts[resource_type] += 1
        if sample_counts["Patient"] and sample_counts["Observation"]:
            sample = {"resourceType": "Bundle", "type": "collection", "entry": sample_entries}

    coding_summary = {}
    for field, counts in codings.items():
        coding_summary[field] = {
            "distinct_pairs": len(counts),
            "top_pairs": [
                {"system": system, "code": code, "count": count}
                for (system, code), count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top_codes]
            ],
        }
    seen_shapes = {shape for group in (references, full_urls) for counts in group.values() for shape in counts}
    attempted = len(selected)
    malformed_entries = issues["invalid_bundle_entry_array"] or issues["missing_or_invalid_entry_resource"]
    status = "ok" if parsed and patient_ids and not errors and not malformed_entries else "incomplete"
    report = {
        "status": status,
        "scope": "full" if attempted == len(paths) else "limited",
        "json_files_found": len(paths),
        "json_files_by_directory": directories,
        "files_attempted": attempted,
        "files_parsed": parsed,
        "top_level_resource_types": documents,
        "bundle_types": bundle_types,
        "bundle_field_counts": bundle_fields,
        "bundle_entry_field_counts": entry_fields,
        "resource_counts": resources,
        "unique_patient_ids": len(patient_ids),
        "duplicate_patient_id_occurrences": resources["Patient"] - issues["patient_missing_or_invalid_id"] - len(patient_ids),
        "subject_reference_shapes": references,
        "bundle_full_url_shapes": full_urls,
        "masked_reference_examples": {shape: REFERENCE_PATTERNS[shape] for shape in seen_shapes if shape in REFERENCE_PATTERNS},
        "coding_pairs": coding_summary,
        "observation_effective_and_issued_shapes": observation_dates,
        "observation_value_shapes": observation_values,
        "file_errors": errors,
        "structure_issues": {name: count for name, count in issues.items() if count},
    }
    return report, manifest_files, sample


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="FHIR JSON directory (default: SYNTHEA_FHIR_DIR or MEDAGENT_DATA_ROOT/synthea/fhir)")
    parser.add_argument("--output", type=Path, help="Save the aggregate JSON report to a new file")
    parser.add_argument("--limit", type=positive, help="Inspect at most this many JSON files in sorted path order")
    parser.add_argument("--top-codes", type=positive, default=20, help="Maximum coding pairs per field (default: 20)")
    parser.add_argument("--manifest", type=Path, help="Write a private manifest with relative filenames and SHA-256 hashes")
    parser.add_argument("--source-url", default="https://synthetichealth.github.io/downloads.html", help="Synthea provenance URL for the manifest")
    parser.add_argument("--acquired-on", help="Known Synthea acquisition date for the manifest (YYYY-MM-DD)")
    parser.add_argument("--sample", type=Path, help="Write one small private synthetic FHIR collection with raw field values")
    args = parser.parse_args()
    root = args.data_dir or Path(os.environ.get("SYNTHEA_FHIR_DIR") or (Path(os.environ.get("MEDAGENT_DATA_ROOT") or "datasets") / "synthea/fhir"))
    if not root.is_dir():
        parser.error(f"FHIR JSON directory not found: {root}")
    root = root.resolve()
    outputs = [path.resolve() for path in (args.output, args.manifest, args.sample) if path is not None]
    if len(set(outputs)) != len(outputs):
        parser.error("report, manifest and sample paths must be distinct")
    for path in outputs:
        if path.is_relative_to(root) or path.exists() or not path.parent.is_dir():
            parser.error("each output must be a new file in an existing directory outside the FHIR input")
    try:
        report, manifest_files, sample = inspect(root, args.limit, args.manifest is not None, args.sample is not None, args.top_codes)
        if args.output:
            write_json(args.output, report)
        if args.manifest:
            write_json(args.manifest, {"source_url": args.source_url, "acquired_on": args.acquired_on, "inventory": report, "files": manifest_files})
        if args.sample and sample is not None:
            write_json(args.sample, sample)
    except OSError as error:
        parser.exit(1, f"ERROR: inspection or report I/O failed: {type(error).__name__}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.sample and sample is None:
        parser.exit(1, "ERROR: no scanned bundle contained both a Patient and an Observation for the sample\n")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
