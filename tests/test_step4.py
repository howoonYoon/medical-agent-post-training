from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medagent.data.prepare import prepare
from medagent.data.tasks import generate_tasks
from medagent.fhir.failures import Episode, scenarios
from medagent.fhir.index import ResourceIndex
from medagent.fhir.oracle import Oracle
from test_step2 import bundle, entry, read, write


def make_source(raw, patients=30):
    raw.mkdir()
    for i in range(patients):
        patient = f"p{i:02d}"
        urn = f"urn:uuid:00000000-0000-0000-0000-{i:012d}"
        code = {"coding": [{"system": "http://loinc.org", "code": f"{100 + i % 4}"}]}
        medication = {"coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": f"{500 + i % 4}"}]}
        entries = [entry("Patient", patient, full_url=urn, name=[{"text": f"Synthetic Patient {i:02d}"}])]
        for j in range(1, 4):
            entries.append(entry("Observation", f"{patient}-obs-{j}", reference=urn, code=code,
                                 effectiveDateTime=f"2025-01-0{j}T01:00:00+01:00", valueQuantity={"value": j, "unit": "mg/L"}))
        for j in range(1, 3):
            entries.append(entry("MedicationRequest", f"{patient}-med-{j}", reference=urn,
                                 medicationCodeableConcept=medication, status="active", authoredOn=f"2025-01-0{j}"))
        entries.append(entry("Condition", f"{patient}-condition", reference=urn, code={"coding": [{"system": "http://snomed.info/sct", "code": "900"}]}))
        entries.append(entry("Encounter", f"{patient}-encounter", reference=urn, period={"start": "2025-01-03T00:00:00Z"}, status="finished"))
        write(raw / f"{patient}.json", bundle(*entries))


class FailureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        make_source(root / "raw")
        prepare(root / "raw", root / "prepared")
        self.index = ResourceIndex(root / "prepared/patient_index.json")
        self.oracle = Oracle(self.index)
        self.patients = read(root / "prepared/patient_split.json")["patients"]["train"]
        self.tasks = generate_tasks(self.index, "train", self.patients, 24, 42)
        self.task = next(task for task in self.tasks if task.family == "T3" and not task.no_result)
        self.variants = {item.subtype: item for item in scenarios(self.task, self.oracle, 42)}

    def test_task_coverage_facts_and_reproducibility(self):
        self.assertEqual(len(self.tasks), 24)
        self.assertEqual({task.family for task in self.tasks}, {f"T{i}" for i in range(1, 7)})
        self.assertGreaterEqual(sum(task.no_result for task in self.tasks), 4)
        self.assertEqual(self.tasks, generate_tasks(self.index, "train", reversed(self.patients), 24, 42))
        self.assertEqual(set(self.variants), {"clean", "missing", "transient", "persistent", "pagination", "page_failure"})
        self.assertEqual(list(self.variants.values()), scenarios(self.task, self.oracle, 42))
        latest = next(task for task in self.tasks if task.family == "T2" and not task.no_result)
        self.assertNotIn("pagination", {variant.subtype for variant in scenarios(latest, self.oracle, 42)})

    def test_missing_is_complete_and_only_changes_episode_view(self):
        query, = self.task.queries
        clean = Episode(self.index, self.task, self.variants["clean"])
        missing = Episode(self.index, self.task, self.variants["missing"])
        first = clean.call(query.name, query.arguments)
        self.assertEqual(len(first["records"]), 3)
        result = missing.call(query.name, query.arguments)
        self.assertEqual((result["status"], result["complete"], result["records"]), ("ok", True, []))
        revised, _ = self.oracle.select(query.name, query.arguments, as_of=self.task.as_of, patient_ids={self.task.patient_id}, removed=self.variants["missing"].removed)
        self.assertEqual(revised, [])
        self.assertEqual(Episode(self.index, self.task, self.variants["clean"]).call(query.name, query.arguments), first)

    def test_retry_page_budget_and_episode_isolation(self):
        query, = self.task.queries
        transient = Episode(self.index, self.task, self.variants["transient"])
        first = transient.call(query.name, query.arguments)
        self.assertTrue(first["retryable"])
        self.assertEqual(transient.call(query.name, query.arguments)["status"], "ok")
        self.assertEqual(Episode(self.index, self.task, self.variants["transient"]).call(query.name, query.arguments), first)
        persistent = Episode(self.index, self.task, self.variants["persistent"])
        self.assertTrue(all(persistent.call(query.name, query.arguments)["status"] == "error" for _ in range(5)))
        self.assertEqual(persistent.call(query.name, query.arguments)["error_code"], "CALL_BUDGET_EXHAUSTED")
        paged = Episode(self.index, self.task, self.variants["pagination"])
        response = paged.call(query.name, query.arguments)
        follow = {**query.arguments, "cursor": response["next_cursor"]}
        self.assertFalse(response["complete"])
        self.assertEqual(Episode(self.index, self.task, self.variants["pagination"]).call(query.name, follow)["error_code"], "INVALID_CURSOR")
        records = response["records"][:]
        while response["next_cursor"]:
            response = paged.call(query.name, {**query.arguments, "cursor": response["next_cursor"]})
            records.extend(response["records"])
        self.assertTrue(response["complete"])
        self.assertEqual(len(records), 3)
        broken = Episode(self.index, self.task, self.variants["page_failure"])
        start = broken.call(query.name, query.arguments)
        self.assertFalse(broken.call(query.name, {**query.arguments, "cursor": start["next_cursor"]})["retryable"])
