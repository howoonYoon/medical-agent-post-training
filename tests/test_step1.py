import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.download_model import DEFAULT_REVISION, MODEL_CONFIG, MODEL_ID, prepare_model


REPO = Path(__file__).resolve().parents[1]


def save_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def run(script, *args, **overrides):
    env = os.environ.copy()
    for key in ("SYNTHEA_FHIR_DIR", "MEDAGENT_DATA_ROOT", "QWEN_MODEL_DIR", "QWEN_MODEL_REVISION", "HF_HUB_CACHE", "HF_HOME"):
        env.pop(key, None)
    env.update(overrides)
    env["HF_HUB_OFFLINE"] = "1"
    return subprocess.run([sys.executable, str(REPO / "scripts" / script), *map(str, args)], capture_output=True, text=True, env=env)


class InspectDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fhir = self.root / "synthea" / "fhir"
        self.fhir.mkdir(parents=True)
        self.patient = {"resourceType": "Patient", "id": "private-patient-id", "name": [{"family": "FixtureName"}]}
        observation = {
            "resourceType": "Observation",
            "subject": {"reference": "urn:uuid:private-patient-id"},
            "code": {"coding": [{"system": "http://loinc.org", "code": "4548-4"}]},
            "effectiveDateTime": "2025-10-15T08:00:00.000+01:00",
            "valueQuantity": {"value": 6.8, "unit": "%"},
            "component": [{"valueString": "fixture-value"}],
        }
        period_observation = {**observation, "subject": {"reference": "https://example.test/fhir/Patient/private-patient-id"}}
        del period_observation["effectiveDateTime"]
        period_observation["effectivePeriod"] = {"start": "2025-01-01", "end": "2025-12-31T23:00:00Z"}
        self.bundle_path = self.fhir / "a_FixtureName.json"
        save_json(self.bundle_path, {"resourceType": "Bundle", "type": "transaction", "entry": [
            {"fullUrl": "urn:uuid:private-patient-id", "resource": self.patient, "request": {"method": "POST"}},
            {"fullUrl": "Observation/fake-observation-id", "resource": observation},
            {"resource": period_observation},
            {"resource": observation},
            {"resource": {"resourceType": "Condition", "subject": {"reference": "Patient/private-patient-id"}}},
        ]})
        save_json(self.fhir / "b.json", self.patient)

    def test_full_report_manifest_and_bounded_sample(self):
        output = self.root / "report.json"
        manifest = self.root / "manifest.json"
        sample = self.root / "sample.json"
        result = run("inspect_data.py", "--output", output, "--manifest", manifest, "--sample", sample, MEDAGENT_DATA_ROOT=str(self.root))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(output.read_text())
        self.assertEqual(report, json.loads(result.stdout))
        self.assertEqual(report["json_files_found"], 2)
        self.assertEqual(report["files_parsed"], 2)
        self.assertEqual(report["resource_counts"], {"Condition": 1, "Observation": 3, "Patient": 2})
        self.assertEqual(report["unique_patient_ids"], 1)
        self.assertEqual(report["duplicate_patient_id_occurrences"], 1)
        self.assertEqual(report["bundle_entry_field_counts"]["request"], 1)
        self.assertEqual(report["subject_reference_shapes"]["Observation"], {"absolute_patient": 1, "urn:uuid": 2})
        self.assertEqual(report["subject_reference_shapes"]["Condition"], {"relative_patient": 1})
        self.assertEqual(report["bundle_full_url_shapes"]["Patient"], {"urn:uuid": 1})
        self.assertEqual(report["coding_pairs"]["Observation.code"]["top_pairs"][0]["code"], "4548-4")
        self.assertEqual(report["observation_effective_and_issued_shapes"]["effectiveDateTime: datetime_offset_fractional"], 2)
        self.assertEqual(report["observation_effective_and_issued_shapes"]["effectivePeriod.start: date"], 1)
        self.assertEqual(report["observation_value_shapes"]["resource.valueQuantity.value: float"], 3)
        for value in ("private-patient-id", "FixtureName", "fixture-value", "example.test"):
            self.assertNotIn(value, result.stdout + result.stderr)
        files = json.loads(manifest.read_text())["files"]
        self.assertEqual(files[0]["sha256"], hashlib.sha256(self.bundle_path.read_bytes()).hexdigest())
        entries = json.loads(sample.read_text())["entry"]
        self.assertEqual(len(entries), 4)
        self.assertNotIn("request", entries[0])

    def test_partial_report_and_parse_diagnostics(self):
        (self.fhir / "c_private-name.json").write_text("{", encoding="utf-8")
        result = run("inspect_data.py", "--limit", 1, SYNTHEA_FHIR_DIR=str(self.fhir))
        self.assertEqual(result.returncode, 0, result.stderr)
        limited = json.loads(result.stdout)
        self.assertEqual(limited["scope"], "limited")
        self.assertEqual(limited["files_attempted"], 1)
        self.assertEqual(limited["json_files_found"], 3)
        result = run("inspect_data.py", "--data-dir", self.fhir)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["file_errors"], {"JSONDecodeError": 1})
        self.assertIn("line 1", result.stderr)
        self.assertNotIn("private-name", result.stderr)

    def test_output_must_be_new_and_outside_input(self):
        for output in (self.bundle_path, self.fhir / "new.json"):
            with self.subTest(output=output):
                result = run("inspect_data.py", "--data-dir", self.fhir, "--output", output)
                self.assertEqual(result.returncode, 2)
                self.assertIn("outside the FHIR input", result.stderr)


class DownloadModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cache = Path(self.temp.name)
        self.snapshot = self.cache / "models--Qwen--Qwen3-1.7B" / "snapshots" / DEFAULT_REVISION
        self.snapshot.mkdir(parents=True)
        save_json(self.snapshot / "config.json", MODEL_CONFIG)
        save_json(self.snapshot / "generation_config.json", {"eos_token_id": 1})
        save_json(self.snapshot / "tokenizer.json", {"model": {"type": "BPE"}})
        save_json(self.snapshot / "tokenizer_config.json", {"chat_template": "fixture"})
        self.weight_map = {}
        for index in (1, 2):
            name = f"tensor{index}"
            shard = f"model-{index:05d}-of-00002.safetensors"
            self.weight_map[name] = shard
            header = json.dumps({name: {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}).encode()
            (self.snapshot / shard).write_bytes(len(header).to_bytes(8, "little") + header + b"\x00\x01")
        save_json(self.snapshot / "model.safetensors.index.json", {"weight_map": self.weight_map})

    def test_explicit_snapshot_reuse(self):
        result = run("download_model.py", "--check-only", QWEN_MODEL_DIR=str(self.snapshot))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["action"], "reused")
        self.assertEqual(report["revision"], DEFAULT_REVISION)
        self.assertEqual(set(report["weight_files_bytes"]), set(self.weight_map.values()))

    def test_cached_snapshot_reuse_through_hub(self):
        result = run("download_model.py", "--cache-dir", self.cache, "--check-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(json.loads(result.stdout)["model_path"]), self.snapshot)

    def test_cache_miss_requests_pinned_snapshot(self):
        from huggingface_hub.errors import LocalEntryNotFoundError

        with patch("huggingface_hub.snapshot_download", side_effect=[LocalEntryNotFoundError("fixture cache miss"), str(self.snapshot)]) as download:
            path, action, _, _ = prepare_model(None, DEFAULT_REVISION, self.cache, check_only=False)
        self.assertEqual(path, self.snapshot)
        self.assertEqual(action, "downloaded")
        offline, online = (call.kwargs for call in download.call_args_list)
        self.assertTrue(offline["local_files_only"])
        self.assertNotIn("local_files_only", online)
        self.assertEqual(online["repo_id"], MODEL_ID)
        self.assertEqual(online["revision"], DEFAULT_REVISION)
        self.assertIn("*.safetensors", online["allow_patterns"])

    def test_check_only_fails_for_empty_cache(self):
        result = run("download_model.py", "--cache-dir", self.cache / "empty", "--check-only")
        self.assertEqual(result.returncode, 1)
        self.assertIn("LocalEntryNotFoundError", result.stderr)

    def test_missing_and_truncated_shards(self):
        shard = self.snapshot / self.weight_map["tensor2"]
        contents = shard.read_bytes()
        shard.unlink()
        result = run("download_model.py", "--model-dir", self.snapshot, "--check-only")
        self.assertEqual(result.returncode, 1)
        self.assertIn("FileNotFoundError", result.stderr)
        shard.write_bytes(contents[:-1])
        result = run("download_model.py", "--model-dir", self.snapshot, "--check-only")
        self.assertEqual(result.returncode, 1)
        self.assertIn("payload size mismatch", result.stderr)

    def test_declared_revision_mismatch(self):
        result = run("download_model.py", "--model-dir", self.snapshot, "--revision", "0" * 40, "--check-only")
        self.assertEqual(result.returncode, 1)
        self.assertIn("existing snapshot uses revision", result.stderr)


if __name__ == "__main__":
    unittest.main()
