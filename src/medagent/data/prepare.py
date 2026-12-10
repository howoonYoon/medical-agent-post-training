"""Prepare a local patient-level index and deterministic split from Synthea FHIR JSON."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from medagent.data.source import (
    DEFAULT_SOURCE_URL, discover_files, fhir_root, fields, load_document, project_data_root,
    resource_entries, write_json,
)
from medagent.data.split import DEFAULT_SEED, patient_assignments, split_patients
from medagent.fhir.index import INDEX_FILENAME, RECORDS_FILENAME, validate_index
from medagent.fhir.parser import (
    RESOURCE_TYPES, aliases_for, instant_sort_key, parse_resource, resolve_patient, resource_id,
)


SPLIT_FILENAME = "patient_split.json"


class ParsingReport:
    def __init__(self):
        self.counts = Counter()
        self.issues = []

    def add(self, kind, **details):
        self.counts[kind] += details.get("count", 1)
        self.issues.append({"kind": kind, **details})


def _read_source_manifest(path, selected_names, full):
    if path is None:
        return {}, None
    with path.open(encoding="utf-8-sig") as stream:
        source = json.load(stream)
    rows = source.get("files") if isinstance(source, dict) else None
    if not isinstance(rows, list) or any(not isinstance(row, dict) or not isinstance(row.get("path"), str) for row in rows):
        raise ValueError("invalid Step 1 source manifest")
    hashes = {row["path"]: row.get("sha256") for row in rows}
    if len(hashes) != len(rows) or not selected_names.issubset(hashes) or (full and selected_names != hashes.keys()):
        raise ValueError("input paths do not match the Step 1 source manifest")
    return source, hashes


def _scan_inputs(root, paths, expected_hashes, report):
    """Inventory IDs before accepting any record or assigning any split."""
    files = []
    seen = Counter()
    id_counts = Counter()
    patient_versions = {}
    absolute_aliases = defaultdict(list)
    for path in paths:
        name = path.relative_to(root).as_posix()
        row = {"path": name}
        files.append(row)
        try:
            contents = path.read_bytes()
        except OSError as error:
            if expected_hashes is not None:
                raise ValueError(f"cannot read source-manifest input {name}") from error
            row["error"] = type(error).__name__
            report.add("file_read_error", file=name, error=row["error"])
            continue
        row["sha256"] = hashlib.sha256(contents).hexdigest()
        if expected_hashes is not None and row["sha256"] != expected_hashes[name]:
            raise ValueError(f"SHA-256 mismatch with Step 1 source manifest for {name}")
        try:
            document = load_document(contents)
        except (ValueError, RecursionError) as error:
            row["error"] = type(error).__name__
            location = {"line": error.lineno, "column": error.colno} if isinstance(error, json.JSONDecodeError) else {}
            report.add("file_parse_error", file=name, error=row["error"], **location)
            continue
        issues = Counter()
        entries = list(resource_entries(document, issues))
        for kind, count in issues.items():
            report.add(kind, file=name, count=count)
        for alias, candidates in aliases_for(entries, absolute_only=True).items():
            absolute_aliases[alias].extend(candidates)
        for entry in entries:
            resource = entry["resource"]
            kind = resource["resourceType"]
            seen[kind] += 1
            if kind in RESOURCE_TYPES:
                identifier = resource_id(resource)
                if identifier is not None:
                    id_counts[kind, identifier] += 1
                    if kind == "Patient":
                        patient_versions[identifier] = fields(resource.get("meta")).get("versionId")
    patients = {key: version for key, version in patient_versions.items() if id_counts["Patient", key] == 1}
    return files, seen, id_counts, patients, absolute_aliases


def _write_records(records_path, root, files, report, id_counts, patients, absolute_aliases, assignments):
    index = {patient_id: {kind: [] for kind in RESOURCE_TYPES} for patient_id in patients}
    accepted = Counter()
    split_resources = {name: Counter() for name in ("train", "validation", "test")}
    as_of = None
    with records_path.open("xb") as output:
        for source in files:
            if "error" in source:
                continue
            name = source["path"]
            contents = (root / name).read_bytes()
            if hashlib.sha256(contents).hexdigest() != source["sha256"]:
                raise ValueError(f"input changed during preparation: {name}")
            entries = list(resource_entries(load_document(contents), Counter()))
            bundle_aliases = aliases_for(entries)
            for position, entry in enumerate(entries, start=1):
                resource = entry["resource"]
                kind = resource["resourceType"]
                if kind not in RESOURCE_TYPES:
                    continue
                identifier = resource_id(resource)

                def issue(code, **details):
                    report.add(code, file=name, resource_ordinal=position, resource_type=kind, resource_id=identifier, **details)

                if identifier is None:
                    issue("missing_or_invalid_resource_id")
                    continue
                if id_counts[kind, identifier] > 1:
                    issue("duplicate_resource_id")
                    continue
                patient_id = identifier
                if kind != "Patient":
                    ref = fields(resource.get("subject")).get("reference")
                    patient_id, reason = resolve_patient(ref, entry.get("fullUrl"), bundle_aliases, absolute_aliases, patients)
                    if reason is not None:
                        issue("unresolved_patient_reference", reason=reason, reference=ref if isinstance(ref, str) else None)
                        continue
                split = assignments[patient_id]
                record = parse_resource(entry, patient_id, split, issue)
                index[patient_id][kind].append(output.tell())
                output.write(json.dumps(record, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n")
                accepted[kind] += 1
                split_resources[split][kind] += 1
                for key, stamp in record["dates"].items():
                    if key != "birthDate" and stamp.endswith("Z") and (as_of is None or instant_sort_key(stamp) > instant_sort_key(as_of)):
                        as_of = stamp
    return index, accepted, split_resources, as_of


def prepare(root, output, *, limit=None, seed=DEFAULT_SEED, source_manifest=None):
    """Write a verified artifact set in a new output directory."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if not root.is_dir():
        raise ValueError(f"FHIR input directory not found: {root}")
    if output.exists() or output.is_relative_to(root):
        raise ValueError("output must be a new directory outside the FHIR input")
    paths, _ = discover_files(root)
    selected = paths[:limit]
    full = len(selected) == len(paths)
    source, hashes = _read_source_manifest(source_manifest, {path.relative_to(root).as_posix() for path in selected}, full)
    report = ParsingReport()
    files, seen, id_counts, patients, absolute_aliases = _scan_inputs(root, selected, hashes, report)
    if not patients:
        report.add("no_eligible_patients")
    manifest = split_patients(patients, seed)
    assignments = patient_assignments(manifest)
    unsupported = {kind: count for kind, count in seen.items() if kind not in RESOURCE_TYPES}
    data_sha256 = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".step2-", dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir(mode=0o700)
        records = stage / RECORDS_FILENAME
        index, accepted, split_resources, as_of = _write_records(
            records, root, files, report, id_counts, patients, absolute_aliases, assignments,
        )
        validation = validate_index(records, index, manifest)
        stats = {
            "status": "completed_with_issues" if report.counts else "ok",
            "scope": "full" if full else "limited",
            "json_files_found": len(paths),
            "files_attempted": len(selected),
            "files_parsed": sum("error" not in row for row in files),
            "resources_seen": seen,
            "parsed_resources_by_type": {kind: accepted[kind] for kind in RESOURCE_TYPES},
            "unsupported_resources_by_type": unsupported,
            "excluded_supported_by_type": {kind: seen[kind] - accepted[kind] for kind in RESOURCE_TYPES},
            "duplicate_resource_ids": sum(count > 1 for count in id_counts.values()),
            "duplicate_patient_ids": sum(kind == "Patient" and count > 1 for (kind, _), count in id_counts.items()),
            "issue_counts": report.counts,
            "split_counts": {name: len(patient_ids) for name, patient_ids in manifest["patients"].items()},
            "resources_by_split": split_resources,
            "seed": seed,
            "as_of": as_of,
            "input_manifest_sha256": data_sha256,
            "validation": validation,
        }
        write_json(stage / INDEX_FILENAME, {"schema_version": 1, "as_of": as_of, "records_file": RECORDS_FILENAME, "patients": index}, compact=True)
        write_json(stage / SPLIT_FILENAME, {**manifest, "as_of": as_of, "input_manifest_sha256": data_sha256})
        write_json(stage / "data_manifest.json", {
            "scope": stats["scope"], "source_url": source.get("source_url") or DEFAULT_SOURCE_URL, "acquired_on": source.get("acquired_on"),
            "verified_against_step1": hashes is not None, "input_manifest_sha256": data_sha256, "files": files, "resource_counts": seen,
        })
        write_json(stage / "parsing_errors.json", {"counts": report.counts, "issues": report.issues})
        write_json(stage / "resource_statistics.json", stats)
        if output.exists():
            raise ValueError("output directory appeared during preparation")
        stage.rename(output)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="FHIR input (default: SYNTHEA_FHIR_DIR or MEDAGENT_DATA_ROOT/synthea/fhir)")
    parser.add_argument("--output-dir", type=Path, help="New artifact directory (default: MEDAGENT_PREPARED_DIR or MEDAGENT_DATA_ROOT/medical-agent-post-training/processed/step2)")
    parser.add_argument("--source-manifest", type=Path, help="Optional private Step 1 manifest for checksum and provenance verification")
    parser.add_argument("--limit", type=int, help="Prepare only the first N files in sorted path order")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Deterministic patient split seed (default: {DEFAULT_SEED})")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    root = args.data_dir or fhir_root()
    output = args.output_dir or Path(os.environ.get("MEDAGENT_PREPARED_DIR") or project_data_root() / "medical-agent-post-training/processed/step2")
    try:
        stats = prepare(root, output, limit=args.limit, seed=args.seed, source_manifest=args.source_manifest)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    print(json.dumps({"output_dir": str(output.resolve()), **stats}, indent=2, sort_keys=True))
    return 0 if stats["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
