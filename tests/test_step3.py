from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medagent.data.prepare import prepare
from medagent.fhir.index import ResourceIndex
from medagent.fhir.oracle import Oracle
from medagent.fhir.tools import FhirTools
from test_step2 import bundle, entry, write


class ToolTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        raw = root / "raw"
        raw.mkdir()
        common = {"code": {"coding": [{"system": "loinc", "code": "123"}]}, "valueQuantity": {"value": 0, "unit": "u"}}
        write(raw / "x.json", bundle(
            entry("Patient", "p1", name=[{"given": ["Alice"], "family": "Example"}]),
            entry("Patient", "p2", name=[{"text": "Alice Example"}]),
            entry("Observation", "b", reference="Patient/p1", effectiveDateTime="2025-01-02T00:00:00Z", **common),
            entry("Observation", "a", reference="Patient/p1", effectiveDateTime="2025-01-02T00:00:00Z", **common),
            entry("Observation", "future", reference="Patient/p1", effectiveDateTime="2025-01-04T00:00:00Z", **common),
            entry("Observation", "other", reference="Patient/p2", effectiveDateTime="2025-01-01T00:00:00Z", **common),
            entry("Condition", "cond", reference="Patient/p1", clinicalStatus={"coding": [{"code": "active"}]}),
            entry("MedicationRequest", "med", reference="Patient/p1", status="active"),
            entry("Encounter", "visit", reference="Patient/p1", period={"start": "2025-01-02T00:00:00Z"}),
        ))
        prepare(raw, root / "prepared")
        self.index = ResourceIndex(root / "prepared/patient_index.json")
        self.as_of = "2025-01-03T00:00:00Z"
        self.tools = FhirTools(self.index, as_of=self.as_of)
        self.query = {"patient_id": "p1", "system": "loinc", "code": "123", "start_date": "2025-01-02", "end_date": "2025-01-02", "count": 1}

    def test_filter_sort_pagination_and_cursor_binding(self):
        first = self.tools.call("search_observations", self.query)
        self.assertEqual(first["records"][0]["id"], "a")
        self.assertFalse(first["complete"])
        follow = {**self.query, "cursor": first["next_cursor"]}
        second = self.tools.call("search_observations", follow)
        self.assertTrue(second["complete"])
        self.assertEqual(second["records"][0]["id"], "b")
        for change in ({"patient_id": "p2"}, {"code": "other"}, {"cursor": "1.invalid"}):
            self.assertEqual(self.tools.call("search_observations", {**follow, **change})["error_code"], "INVALID_CURSOR")
        self.assertEqual(FhirTools(self.index, as_of=self.as_of).call("search_observations", follow)["error_code"], "INVALID_CURSOR")
        unrestricted_date = self.tools.call("search_observations", {"patient_id": "p1"})
        self.assertEqual([row["id"] for row in unrestricted_date["records"]], ["a", "b"])

    def test_empty_invalid_ambiguous_and_patient_scope(self):
        self.assertEqual(self.tools.call("search_patients", {"name": "alice example"})["error_code"], "AMBIGUOUS_PATIENT")
        scoped = FhirTools(self.index, patient_ids=("p1",))
        self.assertEqual(scoped.call("search_patients", {"name": "alice example"})["records"][0]["id"], "p1")
        self.assertEqual(scoped.call("search_observations", {"patient_id": "p2"})["error_code"], "PATIENT_NOT_FOUND")
        blank = scoped.call("search_observations", {"patient_id": "p1", "code": "missing"})
        self.assertEqual((blank["status"], blank["complete"], blank["records"]), ("ok", True, []))
        for args in ({}, {"patient_id": "p1", "count": True}, {"patient_id": "p1", "start_date": "yesterday"}, {"patient_id": "p1", "extra": 2}):
            self.assertEqual(scoped.call("search_observations", args)["error_code"], "INVALID_ARGUMENTS")

    def test_other_tools_and_independent_oracle_detects_wrong_evidence(self):
        oracle = Oracle(self.index)
        for tool, extra, expected in [("search_conditions", {"status": "active"}, "cond"),
                                      ("search_medication_requests", {"status": "active"}, "med"),
                                      ("search_encounters", {"end_date": "2025-01-02"}, "visit")]:
            args = {"patient_id": "p1", **extra}
            rows, _ = oracle.select(tool, args, as_of=self.as_of, patient_ids={"p1"})
            self.assertEqual([row["id"] for row in rows], [expected])
            oracle.verify_page(self.tools.call(tool, args)["records"], rows, 0)
        rows, _ = oracle.select("search_observations", self.query, as_of=self.as_of, patient_ids={"p1"})
        self.assertEqual([(row["id"], row["value"]["value"]["value"]) for row in rows], [("a", 0), ("b", 0)])
        corrupted = self.tools.call("search_observations", self.query)["records"]
        corrupted[0]["id"] = "other"
        with self.assertRaisesRegex(ValueError, "disagree"):
            oracle.verify_page(corrupted, rows, 0)
