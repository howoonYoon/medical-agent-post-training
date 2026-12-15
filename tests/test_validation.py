import importlib.util
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medagent.data.build_sft import build_sft
from medagent.data.prepare import prepare
from medagent.data.trajectories import generate_trajectory
from medagent.evaluation.cases import load_cases, smoke_cases
from medagent.evaluation.recovery_audit import recovery_audit
from medagent.evaluation.report import summary
from medagent.evaluation.rollout import Generation, matches_query, run_episode
from medagent.evaluation.validation import _baseline_rows, _check_baseline_settings, _existing_episodes, _generator, _grpo_adapters, _run
from medagent.fhir.index import INDEX_FILENAME, RECORDS_FILENAME
from medagent.data.tasks import stable_id
from medagent.training.dataset import sha256_file
from medagent.fhir.failures import Episode
from medagent.fhir.oracle import Oracle
from test_step4 import make_source


def generated_call(name, args):
    return Generation("<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>", 30, "eos")


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        make_source(cls.root / "raw", patients=44)
        cls.prepared = cls.root / "prepared"
        cls.data = cls.root / "sft"
        prepare(cls.root / "raw", cls.prepared)
        build_sft(cls.prepared, cls.data, {"train": 24, "validation": 8, "test": 8})
        (cls.data / "internal_test.jsonl").unlink()
        cls.index, cls.cases, _ = load_cases(cls.prepared, cls.data, expected_count=32)

    def replay(self, case, *, mutate_answer=None, calls_to_skip=0):
        row, answer, trace = generate_trajectory(self.index, Oracle(self.index), case.task, case.scenario)
        future = iter(trace[calls_to_skip:])
        seen = 0

        def generate(messages, tools, limit):
            nonlocal seen
            self.assertEqual(messages[:2], list(case.prompt))
            self.assertEqual(tools, case.tools)
            self.assertLessEqual(30, limit)
            self.assertEqual(len(messages), 2 + 2 * seen)
            if seen:
                self.assertEqual(json.loads(messages[-1]["content"]), trace[calls_to_skip + seen - 1]["response"])
            call = next(future, None)
            if call is None:
                value = mutate_answer(answer) if mutate_answer else answer
                return Generation(json.dumps(value), 30, "eos")
            seen += 1
            return generated_call(call["name"], call["arguments"])

        self.assertEqual(list(case.prompt), row["messages"][:2])
        return run_episode(self.index, case, generate)

    def test_all_fixture_episodes_use_live_tools_and_score_verified_trajectories(self):
        self.assertEqual({case.scenario.subtype for case in smoke_cases(self.cases)},
                         {"clean", "transient", "persistent", "missing", "pagination", "page_failure"})
        self.assertTrue(any(case.task.family == "T6" for case in smoke_cases(self.cases)))
        rows = [self.replay(case) for case in self.cases]
        self.assertTrue(all(row["strict_success"] for row in rows),
                        [(row["family"], row["subtype"]) for row in rows if not row["strict_success"]])
        report = summary({"e1": rows, "e3": rows, "e4": rows})
        metrics = report["methods"]["e4"]["scenarios"]
        self.assertEqual(metrics["clean"]["strict_success"]["denominator"], 8)
        self.assertEqual(metrics["perturbed"]["strict_success"]["denominator"], 24)
        self.assertEqual(metrics["perturbed"]["error_recovery"]["rate"], 1)
        self.assertEqual(report["methods"]["e4"]["robustness"]["perturbed"]["gap_pp"], 0)
        self.assertEqual(report["paired_method_comparisons"]["e4_vs_e3"]["clean"]["gains"], 0)

    def test_guessed_gold_and_early_abstention_have_distinct_failures(self):
        case = next(case for case in self.cases if case.scenario.subtype == "transient"
                    and case.metadata["expected_status"] == "ok")
        _, answer, trace = generate_trajectory(self.index, Oracle(self.index), case.task, case.scenario)
        guessed = self.replay(case, calls_to_skip=len(trace))
        self.assertTrue(guessed["final_answer_accuracy"])
        self.assertTrue(guessed["unsupported_answer"])
        self.assertFalse(guessed["strict_success"])
        early = self.replay(case, calls_to_skip=len(trace), mutate_answer=lambda _: {
            "status": "unavailable", "result": None, "evidence_ids": []})
        self.assertTrue(early["over_abstention"])
        self.assertFalse(early["unsupported_answer"])
        bad_evidence = self.replay(case, mutate_answer=lambda _: {**answer, "evidence_ids": ["unseen"]})
        self.assertTrue(bad_evidence["unsupported_answer"])

    def test_alternate_page_size_cannot_bypass_transient_and_persistent_faults(self):
        for subtype, status, attempts in (("transient", "ok", 2), ("persistent", "unavailable", 3)):
            case = next(case for case in self.cases if case.scenario.subtype == subtype
                        and case.task.family == "T2" and not case.task.no_result)
            _, answer, _ = generate_trajectory(self.index, Oracle(self.index), case.task, case.scenario)
            query, = case.task.queries
            outputs = iter([generated_call(query.name, {**query.arguments, "count": 2, "sort": "-date"})] * attempts
                           + [Generation(json.dumps(answer), 30, "eos")])
            result = run_episode(self.index, case, lambda *_: next(outputs))
            self.assertTrue(result["fault_exposed"])
            self.assertTrue(result["strict_success"])
            self.assertEqual(result["tool_calls"], attempts)

    def test_wrong_patient_and_unterminated_generation_cannot_pass(self):
        case = next(case for case in self.cases if case.scenario.subtype == "clean" and case.task.family == "T1")
        name = case.task.queries[0].name
        _, answer, _ = generate_trajectory(self.index, Oracle(self.index), case.task, case.scenario)
        outputs = iter([generated_call(name, {"patient_id": "wrong"}),
                        generated_call(name, {"patient_id": case.task.patient_id}),
                        Generation(json.dumps(answer), 30, "eos")])
        wrong = run_episode(self.index, case, lambda *_: next(outputs))
        self.assertTrue(wrong["wrong_patient"])
        self.assertFalse(wrong["strict_success"])
        cutoff = run_episode(self.index, case, lambda *_: Generation(json.dumps(answer), 256, "turn_limit"))
        self.assertEqual(cutoff["termination"], "turn_limit")
        self.assertIsNone(cutoff["answer"])

    def test_page_failure_requires_a_cursor_from_the_same_query(self):
        case = next(case for case in self.cases if case.scenario.subtype == "page_failure")
        query = case.task.queries[case.scenario.target]
        episode = Episode(self.index, case.task, case.scenario, matches_target=matches_query)
        first = episode.call(query.name, query.arguments)
        cursor = first["next_cursor"]
        self.assertIsInstance(cursor, str)
        changed = query.arguments["count"] - 1
        self.assertEqual(episode.call(query.name, {**query.arguments, "cursor": cursor, "count": changed})["error_code"],
                         "INVALID_CURSOR")
        self.assertEqual(episode.call(query.name, {**query.arguments, "cursor": cursor})["error_code"], "TIMEOUT")

    def test_resume_preserves_complete_prefix_and_discards_partial_last_write(self):
        path = self.root / "partial.jsonl"
        path.write_bytes(b'{"episode_id":"a"}\n{"episode_id":')
        self.assertEqual(_existing_episodes(path, ["a", "b"]), [{"episode_id": "a"}])
        self.assertEqual(path.read_bytes(), b'{"episode_id":"a"}\n')
        with self.assertRaisesRegex(ValueError, "cohort prefix"):
            _existing_episodes(path, ["b", "a"])

    def test_recovery_audit_replays_and_distinguishes_retrieval_from_abstention(self):
        case = next(case for case in self.cases if case.scenario.subtype == "transient"
                    and len(case.task.queries) == 1 and not case.task.no_result)
        query, = case.task.queries
        outputs = iter([generated_call(query.name, query.arguments),
                        Generation('{"status":"unavailable","result":null,"evidence_ids":[]}', 20, "eos")])
        early = run_episode(self.index, case, lambda *_: next(outputs))
        recovered = self.replay(case)
        audit = recovery_audit(self.index, [case], {"e3": [early], "e4": [recovered]})
        self.assertEqual(audit["teacher_controls_passed"], {"transient": 1})
        e3 = audit["methods"]["e3"]["by_subtype"]["transient"]
        self.assertEqual((e3["outcome/abstained_before_retry"], e3["fault_exposed"], e3["attempted_recovery"]), (1, 1, 0))
        self.assertEqual(audit["methods"]["e4"]["by_subtype"]["transient"]["retrieved_after_fault"], 1)
        comparison = summary({"e3": [early], "e4": [recovered]})["paired_method_comparisons"]["e4_vs_e3"]["perturbed"]
        self.assertEqual(comparison["error_recovery"]["delta_pp"], 100)
        self.assertEqual(comparison["over_abstention"]["delta_pp"], -100)
        early["trace"][0]["response"]["retryable"] = False
        with self.assertRaisesRegex(ValueError, "fresh tool execution"):
            recovery_audit(self.index, [case], {"e3": [early]})

    def test_paired_baseline_is_read_only_and_matches_cohort_and_gpu(self):
        directory = self.root / "baseline"
        directory.mkdir()
        case = self.cases[0]
        ids = [case.scenario.episode_id]
        manifest = {"mode": "full", "dataset_manifest_sha256": "dataset", "cohort_sha256": stable_id(ids),
                    "episodes_per_method": 1, "decoding": "greedy", "use_model_defaults": False,
                    "adapter_runs": {}, "code_sha256": "baseline-code", "gpu_name": "RTX 2080 Ti"}
        (directory / "evaluation_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        row = self.replay(case)
        for method in ("e1", "e3", "e4"):
            (directory / f"{method}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        saved, results, hashes = _baseline_rows(directory, ids, "dataset")
        self.assertEqual(list(results), ["e1", "e3", "e4"])
        self.assertIn("e4.jsonl", hashes)
        _check_baseline_settings(saved, {**manifest, "code_sha256": "extended-code"})
        with self.assertRaisesRegex(ValueError, "gpu_name"):
            _check_baseline_settings(saved, {**manifest, "gpu_name": "GTX 1080 Ti"})
        file = directory / "e4.jsonl"
        file.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            _baseline_rows(directory, ids, "dataset")
        self.assertEqual(file.read_text(), "")

    def test_grpo_adapters_require_matched_completed_training_and_split(self):
        directory = self.root / "grpo"
        directory.mkdir()
        source = {"run_id": "8030033", "training_manifest_sha256": "e4-run", "adapter_sha256": {"file": "hash"}}
        manifest = {"e4_run_id": "8030033", "e4_run_sha256": "e4-run", "e4_adapter_sha256": {"file": "hash"},
                    "model_revision": "qwen", "dataset_manifest_sha256": "dataset", "settings": {"steps": 25},
                    "episode_ids": ["train-episode"], "episode_count": 1, "rollout": {"use_model_defaults": False}}
        (directory / "comparison_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        for method in ("e5", "e6"):
            run = directory / method
            adapter = run / "adapter"
            adapter.mkdir(parents=True)
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (adapter / name).write_text("test", encoding="utf-8")
            finished = {"status": "completed", "experiment": method, "lora_weights_updated": True,
                        "groups_with_reward_variance": 1, "optimizer_steps": 25, "adapter": str(adapter)}
            (run / "run_manifest.json").write_text(json.dumps(finished), encoding="utf-8")
        adapters, provenance = _grpo_adapters(directory, source, "qwen", "dataset", ["validation-episode"])
        self.assertEqual(set(adapters), {"e5", "e6"})
        self.assertEqual(provenance["e5"]["comparison_manifest_sha256"], provenance["e6"]["comparison_manifest_sha256"])
        with self.assertRaisesRegex(ValueError, "intersects validation"):
            _grpo_adapters(directory, source, "qwen", "dataset", ["train-episode"])

    def test_cpu_audit_writes_report_without_loading_model(self):
        baseline, output = self.root / "audit-input", self.root / "audit-output"
        baseline.mkdir()
        rows = [self.replay(case) for case in self.cases]
        manifest = {"mode": "full", "dataset_manifest_sha256": sha256_file(self.data / "dataset_manifest.json"),
                    "cohort_sha256": stable_id([row["episode_id"] for row in rows]), "episodes_per_method": len(rows),
                    "decoding": "greedy", "use_model_defaults": False,
                    "prepared_sha256": {name: sha256_file(self.prepared / name) for name in (INDEX_FILENAME, RECORDS_FILENAME)}}
        (baseline / "evaluation_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        for method in ("e1", "e3", "e4"):
            (baseline / f"{method}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        args = SimpleNamespace(prepared_dir=self.prepared, data_dir=self.data, baseline_dir=baseline, output_dir=output,
                               expected_count=len(rows), mode="full", audit_only=True)
        with redirect_stdout(StringIO()):
            self.assertEqual(_run(args), 0)
        report = json.loads((output / "recovery_baseline.json").read_text(encoding="utf-8"))
        self.assertEqual(set(report["methods"]), {"e3", "e4"})
        for subtype, count in report["teacher_controls_passed"].items():
            self.assertEqual(report["methods"]["e4"]["by_subtype"][subtype]["strict_success"], count)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "requires torch and transformers")
    def test_greedy_validation_resists_qwen_sampling_defaults(self):
        import torch
        from transformers import BatchEncoding, GenerationConfig
        from transformers.generation.utils import GenerationMixin

        class Model(GenerationMixin):
            device = torch.device("cpu")
            generation_config = GenerationConfig(do_sample=True, temperature=0.6, top_k=20, top_p=0.95)
            generation_config.transformers_version = "4.57.6"

            def generate(self, input_ids, generation_config, **kwargs):
                self.use_model_defaults = kwargs.get("use_model_defaults")
                self.effective, _ = self._prepare_generation_config(generation_config, **kwargs)
                return torch.cat([input_ids, torch.tensor([[3, 2]])], dim=1)

        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 0

            def apply_chat_template(self, messages, **kwargs):
                return "prompt"

            def __call__(self, prompt, **kwargs):
                return BatchEncoding({"input_ids": torch.tensor([[1, 1]])})

            def decode(self, ids, **kwargs):
                return "answer"

        model = Model()
        output = _generator(model, Tokenizer())([], [], 10)
        self.assertEqual(output, Generation("answer", 2, "eos"))
        self.assertIs(model.use_model_defaults, False)
        self.assertFalse(model.effective.do_sample)


if __name__ == "__main__":
    unittest.main()
