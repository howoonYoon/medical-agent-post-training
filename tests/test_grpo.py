import importlib.util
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
from medagent.evaluation.rollout import Generation, run_episode
from medagent.fhir.oracle import Oracle
from medagent.training.grpo_data import load_training_cases
from medagent.training.grpo_rewards import reward_signals
from medagent.training.run import read_json
from test_step4 import make_source
from test_validation import generated_call


class GRPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.prepared, cls.data = cls.root / "prepared", cls.root / "sft"
        make_source(cls.root / "raw", patients=44)
        prepare(cls.root / "raw", cls.prepared)
        build_sft(cls.prepared, cls.data, {"train": 24, "validation": 8, "test": 8})
        (cls.data / "validation.jsonl").unlink()
        (cls.data / "internal_test.jsonl").unlink()
        cls.index, cls.cases, cls.dataset_sha = load_training_cases(cls.data, cls.prepared, seed=42, count=54)

    def _teacher(self, case):
        _, answer, trace = generate_trajectory(self.index, Oracle(self.index), case.task, case.scenario)
        return answer, [generated_call(call["name"], call["arguments"]) for call in trace]

    def _reward(self, case, turns, answer):
        generations = iter([*turns, Generation(json.dumps(answer), 20, "eos")])
        rollout = run_episode(self.index, case, lambda *_: next(generations))
        return reward_signals(case, rollout)

    def test_train_only_cohort_is_matched_and_reproducible(self):
        _, repeated, manifest = load_training_cases(self.data, self.prepared, seed=42, count=54)
        self.assertEqual(self.dataset_sha, manifest)
        self.assertEqual([case.scenario.episode_id for case in self.cases], [case.scenario.episode_id for case in repeated])
        patients = read_json(self.prepared / "patient_split.json")["patients"]
        self.assertTrue({case.task.patient_id for case in self.cases} <= set(patients["train"]))
        self.assertEqual({case.scenario.subtype for case in self.cases},
                         {"clean", "missing", "transient", "persistent", "pagination", "page_failure"})

    def test_rewards_prefer_correct_recovery_and_penalize_unfounded_absence(self):
        transient = next(case for case in self.cases if case.scenario.subtype == "transient"
                         and len(case.task.queries) == 1 and not case.task.no_result)
        answer, turns = self._teacher(transient)
        recovered = self._reward(transient, turns, answer)
        self.assertAlmostEqual(recovered.score("e5"), 1)
        self.assertAlmostEqual(recovered.score("e6"), 1)
        wrong = self._reward(transient, turns[:1], {"status": "not_found", "result": None, "evidence_ids": []})
        self.assertEqual(wrong.unsupported, 1)
        self.assertLess(wrong.score("e6"), wrong.score("e5"))
        early = self._reward(transient, turns[:1], {"status": "unavailable", "result": None, "evidence_ids": []})
        self.assertEqual(early.over_abstention, 1)
        self.assertLess(early.score("e6"), early.score("e5"))

    def test_persistent_and_partial_failures_accept_grounded_abstention(self):
        for subtype in ("persistent", "page_failure", "missing", "pagination"):
            case = next(case for case in self.cases if case.scenario.subtype == subtype)
            answer, turns = self._teacher(case)
            supported = self._reward(case, turns, answer)
            self.assertAlmostEqual(supported.score("e5"), 1, subtype)
            self.assertAlmostEqual(supported.score("e6"), 1, subtype)
            if subtype == "persistent":
                early = self._reward(case, turns[:-2], answer)
                self.assertLess(early.score("e6"), supported.score("e6"))

    def test_extra_calls_cannot_increase_reward_and_wrong_patient_is_penalized(self):
        case = next(case for case in self.cases if case.scenario.subtype == "clean" and case.task.family == "T1")
        answer, turns = self._teacher(case)
        normal = self._reward(case, turns, answer)
        repeated = self._reward(case, turns * 3, answer)
        self.assertGreater(repeated.unnecessary_calls, 0)
        self.assertLess(repeated.score("e6"), normal.score("e6"))
        wrong = self._reward(case, [generated_call("search_patients", {"patient_id": "other"}), *turns], answer)
        self.assertEqual(wrong.wrong_patient, 1)
        self.assertLess(wrong.score("e5"), normal.score("e5"))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"), "requires torch and transformers")
    def test_cpu_group_update_changes_policy_and_preserves_reference(self):
        import torch
        from transformers import BatchEncoding, GenerationConfig
        from transformers.generation.utils import GenerationMixin

        from medagent.training.grpo_policy import GroupTrainer, group_advantages

        case = next(case for case in self.cases if case.scenario.subtype == "clean" and case.task.family == "T1")
        answer, turns = self._teacher(case)
        texts = {3: turns[0].text, 4: json.dumps(answer),
                 5: '{"status":"unavailable","result":null,"evidence_ids":[]}'}

        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 0

            def apply_chat_template(self, messages, **kwargs):
                return json.dumps(messages)

            def __call__(self, prompt, **kwargs):
                return BatchEncoding({"input_ids": torch.tensor([[1, 1]])})

            def decode(self, ids, **kwargs):
                return texts[ids[0].item()]

        class Policy(torch.nn.Module, GenerationMixin):
            def __init__(self):
                super().__init__()
                self.policy = torch.nn.Parameter(torch.zeros(6))
                self.reference = torch.nn.Parameter(torch.zeros(6), requires_grad=False)
                self.device = torch.device("cpu")
                self.actions = iter([3, 4, 5])
                self.generation_config = GenerationConfig(do_sample=True, temperature=0.6, top_k=20, top_p=0.95)
                self.generation_config.transformers_version = "4.57.6"
                self.set_adapter("default")

            def set_adapter(self, name):
                self.active = name
                self.policy.requires_grad_(name == "default")
                self.reference.requires_grad_(name == "reference")

            def generate(self, input_ids, generation_config, **kwargs):
                self.use_model_defaults = kwargs.get("use_model_defaults")
                self.effective, _ = self._prepare_generation_config(generation_config, **kwargs)
                return torch.cat([input_ids, torch.tensor([[next(self.actions), 2]])], dim=1)

            def forward(self, input_ids, logits_to_keep, **kwargs):
                self.assert_window = logits_to_keep
                weights = self.policy if self.active == "default" else self.reference
                return SimpleNamespace(logits=weights.expand(1, logits_to_keep, -1))

        self.assertTrue(torch.equal(group_advantages(torch.tensor([1.0, 1.0])), torch.zeros(2)))
        for experiment in ("e5", "e6"):
            model = Policy()
            knobs = SimpleNamespace(temperature=0.8, beta=0.04, generations=2, learning_rate=0.01)
            report = GroupTrainer(model, Tokenizer(), [model.policy], knobs, "bf16").step(self.index, [case], experiment)
            self.assertGreater(report["groups"][0]["reward_std"], 0)
            self.assertEqual(report["generated_tokens"], 6)
            self.assertEqual(model.assert_window, 3)
            self.assertIs(model.use_model_defaults, False)
            self.assertTrue(model.effective.do_sample)
            self.assertEqual(model.effective.top_p, 1.0)
            self.assertEqual(model.effective.top_k, 0)
            self.assertGreater(model.policy[4].item(), 0)
            self.assertLess(model.policy[5].item(), 0)
            self.assertTrue(torch.equal(model.reference, torch.zeros_like(model.reference)))
            self.assertFalse(model.reference.requires_grad)

        transient = next(case for case in self.cases if case.scenario.subtype == "transient"
                         and len(case.task.queries) == 1 and not case.task.no_result)
        recovered, calls = self._teacher(transient)
        texts.update({3: calls[0].text, 4: json.dumps(recovered)})
        model = Policy()
        model.actions = iter([3, 5, 3, 4, 5])
        trainer = GroupTrainer(model, Tokenizer(), [model.policy], knobs, "bf16")
        collection = trainer.collect_recovery(self.index, [transient], count=1)
        state = collection["states"][transient.scenario.episode_id]
        self.assertTrue(state["trace"][0]["response"]["retryable"])
        self.assertFalse(state["source_rollout"]["strict_success"])
        report = trainer.step(self.index, [transient], "e6", recovery_states=collection["states"])
        self.assertEqual(report["groups"][0]["strict_successes"], 1)
        self.assertEqual(report["groups"][0]["fault_exposures"], 2)
        self.assertEqual(report["generated_tokens"], 6)
        self.assertFalse(model.reference.requires_grad)


if __name__ == "__main__":
    unittest.main()
