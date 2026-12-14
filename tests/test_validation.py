import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medagent.data.build_sft import build_sft
from medagent.data.prepare import prepare
from medagent.data.trajectories import generate_trajectory
from medagent.evaluation.cases import load_cases, smoke_cases
from medagent.evaluation.report import summary
from medagent.evaluation.rollout import Generation, matches_query, run_episode
from medagent.evaluation.validation import _existing_episodes, _generator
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
