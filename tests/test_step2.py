import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from medagent.data.prepare import prepare
from medagent.data.split import patient_assignments, split_patients
from medagent.fhir.index import INDEX_FILENAME, RECORDS_FILENAME, ResourceIndex, validate_index
from medagent.fhir.parser import normalize_date


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def entry(kind, identifier, *, full_url=None, reference=None, **fields):
    resource = {"resourceType": kind, "id": identifier, **fields}
    item = {"request": {"method": "POST", "url": kind}, "resource": resource}
    if full_url is not None:
        item["fullUrl"] = full_url
    if reference is not None:
        resource["subject"] = {"reference": reference}
    return item


def bundle(*entries):
    return {"resourceType": "Bundle", "type": "transaction", "entry": entries}


class PrepareTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fhir = self.root / "fhir"
        self.fhir.mkdir()
        self.output = self.root / "prepared"

    def test_observed_synthea_structure_and_patient_isolation(self):
        urn = "urn:uuid:00000000-0000-0000-0000-000000000001"
        coding = {"system": "http://loinc.org", "code": "55284-4"}
        file = self.fhir / "transaction.json"
        write(file, bundle(
            entry("Observation", "o1", full_url="urn:uuid:observation", reference=urn, code={"coding": [coding]},
                  effectiveDateTime="2025-05-01T08:00:00-04:00", issued="2025-05-01T08:00:00.125-04:00",
                  component=[{"code": {"coding": [{"system": "http://loinc.org", "code": "8480-6"}]},
                              "valueQuantity": {"value": 0, "unit": "mmHg", "system": "http://unitsofmeasure.org", "code": "mm[Hg]"}}]),
            entry("Patient", "p1", full_url=urn, birthDate="1980-05"),
            entry("Condition", "c1", reference="Patient/p1", recordedDate="2024-05-01"),
            entry("MedicationRequest", "m1", reference=urn, status="active", medicationCodeableConcept={"coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "205923"}]}),
            entry("Encounter", "e1", reference=urn, period={"start": "2025-05-01T04:00:00-04:00"}, type=[{"coding": [{"system": "http://snomed.info/sct", "code": "185347001"}]}]),
            entry("AllergyIntolerance", "excluded"),
            entry("Patient", "p2"),
            entry("Observation", "o2", reference="Patient/p2", valueString=""),
        ))
        before = file.read_bytes()
        manifest = self.root / "step1_manifest.json"
        write(manifest, {"source_url": "https://example.test/source", "acquired_on": "2026-12-10", "files": [{"path": file.name, "sha256": hashlib.sha256(before).hexdigest()}]})
        stats = prepare(self.fhir, self.output, source_manifest=manifest)
        self.assertEqual(stats["status"], "ok")
        self.assertEqual(stats["validation"], {"validated": True, "patients": 2, "resources": 7, "patient_leakage": 0, "resource_leakage": 0})
        self.assertEqual(stats["unsupported_resources_by_type"], {"AllergyIntolerance": 1})
        self.assertEqual(stats["as_of"], "2025-05-01T12:00:00.125Z")
        self.assertEqual(before, file.read_bytes())
        data_manifest = read(self.output / "data_manifest.json")
        self.assertTrue(data_manifest["verified_against_step1"])
        self.assertEqual(data_manifest["source_url"], "https://example.test/source")
        self.assertEqual(data_manifest["acquired_on"], "2026-12-10")

        index = ResourceIndex(self.output / INDEX_FILENAME)
        observation, = index.get_resources("p1", "Observation")
        self.assertEqual(observation["id"], "o1")
        self.assertEqual(observation["codings"], [coding])
        self.assertIsNone(observation["value"])
        self.assertEqual(observation["effective"], {"type": "effectiveDateTime", "value": "2025-05-01T12:00:00Z"})
        self.assertEqual(observation["resource"]["effectiveDateTime"], "2025-05-01T08:00:00-04:00")
        self.assertEqual(observation["components"][0]["value"]["value"]["value"], 0)
        self.assertEqual(index.get_patient("p1")["dates"]["birthDate"], "1980-05")
        self.assertEqual(index.get_resources("p2", "Observation")[0]["value"]["value"], "")
        self.assertEqual(index.get_resources("p2", "Condition"), [])
        self.assertIsNone(index.get_patient("unknown"))
        for kind, expected in [("Condition", "c1"), ("MedicationRequest", "m1"), ("Encounter", "e1")]:
            record, = index.get_resources("p1", kind)
            self.assertEqual(record["id"], expected)
            self.assertEqual(record["split"], index.get_patient("p1")["split"])

    def test_absolute_and_relative_service_base_with_history(self):
        write(self.fhir / "patient.json", bundle(
            entry("Patient", "p1", full_url="https://one.test/fhir/Patient/p1", meta={"versionId": "2"}),
            entry("Patient", "p2", full_url="https://one.test/fhir/Patient/mismatched"),
        ))
        write(self.fhir / "records.json", bundle(
            entry("Observation", "relative", full_url="https://one.test/fhir/Observation/relative", reference="Patient/p1"),
            entry("Observation", "absolute", reference="https://one.test/fhir/Patient/p1", effectivePeriod={"start": "2026-01-01T01:00:00+01:00"},
                  valueCodeableConcept={"coding": [{"system": "http://snomed.info/sct", "code": "266919005"}]}),
            entry("Observation", "versioned", reference="https://one.test/fhir/Patient/p1/_history/2"),
            entry("Observation", "wrong-version", reference="https://one.test/fhir/Patient/p1/_history/3"),
            entry("Observation", "wrong-host", reference="https://two.test/fhir/Patient/p1"),
            entry("Observation", "wrong-base", full_url="https://two.test/fhir/Observation/wrong-base", reference="Patient/p1"),
            entry("Observation", "wrong-id", reference="https://one.test/fhir/Patient/mismatched"),
        ))
        stats = prepare(self.fhir, self.output)
        self.assertEqual(stats["issue_counts"], {"unresolved_patient_reference": 4})
        records = ResourceIndex(self.output / INDEX_FILENAME).get_resources("p1", "Observation")
        self.assertEqual([record["id"] for record in records], ["relative", "absolute", "versioned"])
        self.assertEqual(records[1]["effective"], {"type": "effectivePeriod", "value": {"start": "2026-01-01T00:00:00Z"}})
        self.assertEqual(records[1]["value"]["type"], "valueCodeableConcept")
        self.assertEqual(ResourceIndex(self.output / INDEX_FILENAME).get_resources("p2", "Observation"), [])

    def test_quarantines_duplicates_unresolved_and_ambiguous_aliases(self):
        write(self.fhir / "a.json", bundle(
            entry("Patient", "duplicate", full_url="urn:uuid:reused"),
            entry("Patient", "safe", full_url="urn:uuid:collision"),
            entry("Procedure", "extra", full_url="urn:uuid:collision"),
            entry("Procedure", "other", full_url="urn:uuid:nonpatient"),
            entry("Observation", "duplicate-record", reference="Patient/safe"),
            entry("Observation", "ambiguous", reference="urn:uuid:collision"),
            entry("Observation", "not-a-patient", reference="urn:uuid:nonpatient"),
            entry("Observation", "cannot-link-duplicate-patient", reference="urn:uuid:reused"),
            entry("Observation", "no-reference"),
            entry("Observation", None, reference="Patient/safe"),
        ))
        write(self.fhir / "b.json", bundle(
            entry("Patient", "duplicate", full_url="urn:uuid:other"),
            entry("Observation", "duplicate-record", reference="Patient/safe"),
            entry("Observation", "out-of-bundle-urn", reference="urn:uuid:collision"),
            entry("Observation", "safe", reference="Patient/safe", effectiveDateTime="2025-05-01T08:00:00"),
        ))
        stats = prepare(self.fhir, self.output)
        self.assertEqual(stats["status"], "completed_with_issues")
        self.assertEqual(stats["duplicate_resource_ids"], 2)
        self.assertEqual(stats["duplicate_patient_ids"], 1)
        self.assertEqual(stats["issue_counts"], {"duplicate_resource_id": 4, "unresolved_patient_reference": 5, "missing_or_invalid_resource_id": 1, "invalid_date": 1})
        report = read(self.output / "parsing_errors.json")
        reasons = {issue.get("reason") for issue in report["issues"] if issue["kind"] == "unresolved_patient_reference"}
        self.assertEqual(reasons, {"ambiguous_full_url", "target_is_not_patient", "patient_missing_or_duplicate_id", "missing_literal_reference", "target_not_found"})
        index = ResourceIndex(self.output / INDEX_FILENAME)
        self.assertIsNone(index.get_patient("duplicate"))
        record, = index.get_resources("safe", "Observation")
        self.assertEqual(record["id"], "safe")
        self.assertEqual(record["dates"], {})
        self.assertIsNone(record["effective"]["value"])

    def test_bad_json_partial_report_and_manifest_mismatch(self):
        source = self.fhir / "a.json"
        write(source, {"resourceType": "Patient", "id": "p1"})
        (self.fhir / "b.json").write_text("{", encoding="utf-8")
        stats = prepare(self.fhir, self.output)
        self.assertEqual(stats["status"], "completed_with_issues")
        self.assertEqual(stats["files_parsed"], 1)
        self.assertEqual(read(self.output / "parsing_errors.json")["issues"][0]["line"], 1)
        prior = self.root / "prior.json"
        write(prior, {"files": [{"path": source.name, "sha256": "0" * 64}]})
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            prepare(self.fhir, self.root / "other", limit=1, source_manifest=prior)
        self.assertFalse((self.root / "other").exists())
        with self.assertRaisesRegex(ValueError, "new directory"):
            prepare(self.fhir, self.output)

    def test_validation_rejects_index_and_split_contamination(self):
        write(self.fhir / "a.json", bundle(entry("Patient", "p1"), entry("Patient", "p2"), entry("Observation", "o1", reference="Patient/p1")))
        prepare(self.fhir, self.output)
        index_path = self.output / INDEX_FILENAME
        record_path = self.output / RECORDS_FILENAME
        manifest = read(self.output / "patient_split.json")
        index = read(index_path)
        index["patients"]["p2"]["Observation"] = index["patients"]["p1"]["Observation"]
        with self.assertRaisesRegex(ValueError, "offset without a record"):
            validate_index(record_path, index["patients"], manifest)
        write(index_path, index)
        with self.assertRaisesRegex(ValueError, "different patient"):
            ResourceIndex(index_path).get_resources("p2", "Observation")
        assignments = patient_assignments(manifest)
        rows = [json.loads(line) for line in record_path.read_bytes().splitlines()]
        rows[0]["split"] = next(name for name in manifest["patients"] if name != assignments[rows[0]["patient_id"]])
        record_path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "leaks across patients or splits"):
            validate_index(record_path, index["patients"], manifest)

    def test_cli_env_paths_and_twenty_patient_smoke(self):
        for number in range(21):
            write(self.fhir / f"{number:02d}.json", bundle(entry("Patient", f"p{number}")))
        result = subprocess.run(
            [sys.executable, "-m", "medagent.data.prepare", "--limit", "20"],
            env={**os.environ, "PYTHONPATH": str(REPO / "src"), "SYNTHEA_FHIR_DIR": str(self.fhir), "MEDAGENT_PREPARED_DIR": str(self.output)},
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        stats = json.loads(result.stdout)
        self.assertEqual(stats["scope"], "limited")
        self.assertEqual(stats["split_counts"], {"train": 14, "validation": 3, "test": 3})
        self.assertEqual(stats["files_attempted"], 20)
        self.assertEqual(stats["json_files_found"], 21)
        self.assertEqual(len(list(self.output.iterdir())), 6)


class SplitAndDateTests(unittest.TestCase):
    def test_split_reproducibility_and_patient_disjointness(self):
        patients = [f"p{i}" for i in range(1180)]
        manifest = split_patients(patients)
        self.assertEqual(manifest, split_patients(reversed(patients)))
        self.assertNotEqual(manifest["patients"], split_patients(patients, 43)["patients"])
        self.assertEqual([len(ids) for ids in manifest["patients"].values()], [826, 177, 177])
        self.assertEqual(set(patient_assignments(manifest)), set(patients))
        with self.assertRaisesRegex(ValueError, "duplicate patient ID"):
            split_patients(["p1", "p1"])
        manifest["patients"]["test"].append(manifest["patients"]["train"][0])
        with self.assertRaisesRegex(ValueError, "overlapping patient"):
            patient_assignments(manifest)

    def test_timestamp_normalization_preserves_precision(self):
        self.assertEqual(normalize_date("2025-01-01T00:00:00.123456789+01:00"), "2024-12-31T23:00:00.123456789Z")
        self.assertEqual(normalize_date("2025-01-01T23:59:59-03:00"), "2025-01-02T02:59:59Z")
        self.assertEqual(normalize_date("2025-01-01"), "2025-01-01")
        for invalid in ("2025-01-01T02:03:04", "2025-02-29", "2025-01-01T02:03:04+08:91"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize_date(invalid)


if __name__ == "__main__":
    unittest.main()
