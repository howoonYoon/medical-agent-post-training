import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medagent.data.build_sft import build_sft
from medagent.data.prepare import prepare
from medagent.data.tasks import generate_tasks
from medagent.data.trajectories import generate_trajectory, validate_conversation, verify_trace
from medagent.fhir.failures import scenarios
from medagent.fhir.index import ResourceIndex
from medagent.fhir.oracle import Oracle
from test_step2 import read
from test_step4 import make_source


def lines(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


class SftIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        make_source(cls.root / "raw", patients=44)
        cls.prepared = cls.root / "prepared"
        prepare(cls.root / "raw", cls.prepared)
        cls.output = cls.root / "sft"
        cls.config = {"train": 24, "validation": 8, "test": 8}
        cls.stats = build_sft(cls.prepared, cls.output, cls.config)
        cls.manifest = lines(cls.output / "scenario_manifest.jsonl")

    def test_matched_end_to_end_outputs_and_holdout(self):
        self.assertEqual(self.stats["status"], "ok", self.stats)
        self.assertEqual(self.stats["oracle_verification"]["fail_count"], 0)
        self.assertEqual(self.stats["datasets"]["e3_train"]["trajectories"], 24)
        self.assertEqual(self.stats["datasets"]["e4_train"]["trajectories"], 24)
        self.assertEqual(self.stats["failure_fraction_e4"], 11 / 24)
        self.assertTrue(self.stats["matched_base_tasks_and_families"])
        for field in ("base_task_leakage", "patient_leakage", "heldout_fault_leakage", "scenario_seed_overlap"):
            self.assertEqual(self.stats[field], 0)
        rows_by_dataset = {key: lines(self.output / f"{key}.jsonl") for key in self.stats["datasets"]}
        for item in self.manifest:
            row = rows_by_dataset[item["dataset"]][item["row"]]
            validate_conversation(row)
            serialized = json.dumps(row)
            for private in (item["base_task_id"], item["episode_id"], "oracle_view_hash", "fault_exposed", "expected_status", "recovery_policy"):
                self.assertNotIn(private, serialized)
            self.assertEqual(json.loads(row["messages"][-1]["content"])["status"], item["expected_status"])
        for dataset in ("validation", "internal_test"):
            grouped = {}
            for item in self.manifest:
                if item["dataset"] == dataset:
                    grouped.setdefault(item["base_task_id"], []).append(item)
            self.assertEqual(len(grouped), 8)
            for items in grouped.values():
                self.assertEqual(sum(row["subtype"] == "clean" for row in items), 1)
                self.assertGreater(len(items), 1)
                self.assertEqual(len({json.dumps(rows_by_dataset[dataset][row["row"]]["messages"][:2]) for row in items}), 1)
        holdout = [row for row in self.manifest if row["subtype"] == "transient_twice"]
        self.assertTrue(holdout and {row["dataset"] for row in holdout} == {"internal_test"})

    def test_each_training_behavior_and_manifest_checksums(self):
        rows = lines(self.output / "e4_train.jsonl")
        examples = {entry["subtype"]: rows[entry["row"]] for entry in self.manifest if entry["dataset"] == "e4_train"}
        for subtype, status in [("missing", "not_found"), ("transient", "ok"), ("persistent", "unavailable"),
                                ("pagination", "ok"), ("page_failure", "incomplete")]:
            row = examples[subtype]
            self.assertEqual(json.loads(row["messages"][-1]["content"])["status"], status)
        hashes = read(self.output / "dataset_manifest.json")["sha256"]
        for name, digest in hashes.items():
            self.assertEqual(hashlib.sha256((self.output / name).read_bytes()).hexdigest(), digest)
        with self.assertRaisesRegex(ValueError, "new directory"):
            build_sft(self.prepared, self.output, self.config)

    def test_verification_rejects_fabricated_answer_skipped_retry_and_hidden_metadata(self):
        index = ResourceIndex(self.prepared / "patient_index.json")
        oracle = Oracle(index)
        patients = read(self.prepared / "patient_split.json")["patients"]["train"]
        task = next(task for task in generate_tasks(index, "train", patients, 24, 42) if task.family == "T3" and not task.no_result)
        scenario = next(item for item in scenarios(task, oracle, 42) if item.subtype == "transient")
        row, answer, trace = generate_trajectory(index, oracle, task, scenario)
        with self.assertRaisesRegex(ValueError, "skipped"):
            verify_trace(oracle, task, scenario, trace[:1], answer)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            verify_trace(oracle, task, scenario, trace, {**answer, "evidence_ids": ["fabricated"]})
        with self.assertRaisesRegex(ValueError, "model-visible"):
            validate_conversation({**row, "expected_status": "ok"})
        row["messages"][2]["tool_calls"][0]["function"]["arguments"]["expected_status"] = "ok"
        with self.assertRaisesRegex(ValueError, "unexpected arguments"):
            validate_conversation(row)
