import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from medagent.data.build_sft import build_sft
from medagent.data.prepare import prepare
from medagent.training.collator import EMPTY_THINK, EOS, IGNORE, START, pad_examples, tokenize_trajectory
from medagent.training.config import load_config, validate_config
from medagent.training.dataset import MASK_CASES, TRAIN_FILES, load_dataset, prepare_tokens
from medagent.training.run import CHECKPOINT_FILES, atomic_json, find_checkpoint, mark_checkpoint, preserve_newer_checkpoints, read_json, run_path
from test_step4 import make_source


class FixtureTokenizer:
    """Minimal offline token stream with the pinned template's turn boundaries."""

    eos_token_id = 2
    pad_token_id = 1

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, enable_thinking):
        if enable_thinking:
            raise ValueError("expected thinking disabled")
        text = ""
        for i, message in enumerate(messages):
            role = message["role"]
            content = message.get("content", "")
            if role == "system":
                content += "\n" + json.dumps(tools)
            elif role == "tool":
                role = "user"
                content = f"\n<tool_response>\n{content}\n</tool_response>"
                text += START + role + content + EOS + "\n"
                continue
            elif role == "assistant":
                if i == len(messages) - 1:
                    content = EMPTY_THINK + content
                for call in message.get("tool_calls", []):
                    content += f"<tool_call>\n{json.dumps(call['function'])}\n</tool_call>"
            text += START + role + "\n" + content + EOS + "\n"
        if add_generation_prompt:
            text += START + "assistant\n" + EMPTY_THINK
        return self(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)["input_ids"] if tokenize else text

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping, truncation):
        if add_special_tokens or not return_offsets_mapping or truncation:
            raise ValueError("expected unchanged token stream")
        tokens, offsets = [], []
        i = 0
        while i < len(text):
            width = len(EOS) if text.startswith(EOS, i) else 1
            tokens.append(self.eos_token_id if width > 1 else ord(text[i]) + 100)
            offsets.append((i, i + width))
            i += width
        return {"input_ids": tokens, "offset_mapping": offsets}


class TokenAndDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        make_source(cls.root / "raw", patients=44)
        prepare(cls.root / "raw", cls.root / "prepared")
        cls.output = cls.root / "dataset"
        stats = build_sft(cls.root / "prepared", cls.output, {"train": 24, "validation": 8, "test": 8})
        if stats["status"] != "ok":
            raise RuntimeError("fixture SFT dataset generation failed")
        # Loading/hyperparameter selection must not read the internal test content.
        (cls.output / "internal_test.jsonl").unlink()
        cls.bundle = load_dataset(cls.output)
        cls.tokenizer = FixtureTokenizer()

    def test_masks_actual_step5_format_for_all_behavior_types(self):
        encoded_rows = []
        for case, (experiment, selector) in MASK_CASES.items():
            key = TRAIN_FILES[experiment]
            index = next(i for i, row in enumerate(self.bundle.metadata[key]) if selector(row))
            row = self.bundle.rows[key][index]
            with self.subTest(case=case):
                encoded = tokenize_trajectory(self.tokenizer, row, debug=True)
                encoded_rows.append(encoded)
                visible = "".join(encoded["text"][a:b] for (a, b), label in zip(encoded["offsets"], encoded["labels"], strict=True) if label != IGNORE)
                self.assertEqual(visible.count("<tool_call>"), (len(row["messages"]) - 3) // 2)
                self.assertIn(row["messages"][-1]["content"], visible)
                self.assertNotIn("<think>", visible)
                self.assertNotIn("<tool_response>", visible)
                self.assertNotIn(row["messages"][1]["content"], visible)
                self.assertEqual(sum(label == self.tokenizer.eos_token_id for label in encoded["labels"]), len(encoded["assistant_spans"]))
        padded = pad_examples(encoded_rows, self.tokenizer.pad_token_id)
        self.assertTrue(any(0 in mask for mask in padded["attention_mask"]))
        for ids, mask, labels in zip(padded["input_ids"], padded["attention_mask"], padded["labels"], strict=True):
            for token, attends, label in zip(ids, mask, labels, strict=True):
                if not attends:
                    self.assertEqual((token, label), (self.tokenizer.pad_token_id, IGNORE))

    def test_context_filter_keeps_same_pairs_and_complete_final_answer(self):
        selected, indexes, report = prepare_tokens(self.bundle, self.tokenizer, validate_config({"max_length": 16000}))
        largest = [max(len(a["input_ids"]), len(b["input_ids"])) for a, b in zip(selected["e3_train"], selected["e4_train"], strict=True)]
        limit = sorted(largest)[len(largest) // 2]
        filtered, indexes, report = prepare_tokens(self.bundle, self.tokenizer, validate_config({"max_length": limit}))
        self.assertEqual(indexes["e3_train"], indexes["e4_train"])
        self.assertGreater(report["matched_pairs_excluded"], 0)
        self.assertTrue(all(len(row["input_ids"]) <= limit for row in filtered["e4_train"]))
        for row in filtered["e4_train"]:
            self.assertEqual(row["labels"][-2], self.tokenizer.eos_token_id)

    def test_mask_coverage_reports_required_matched_pair_length(self):
        _, _, report = prepare_tokens(self.bundle, self.tokenizer, validate_config({"max_length": 16000}))
        multi = report["mask_case_coverage"]["multi_step"]
        self.assertGreater(multi["candidate_pairs"], 0)
        minimum = multi["minimum_pair_tokens"]
        _, _, tight = prepare_tokens(self.bundle, self.tokenizer, validate_config({"max_length": minimum - 1}))
        excluded = tight["mask_case_coverage"]["multi_step"]
        self.assertEqual(excluded["minimum_pair_tokens"], minimum)
        self.assertEqual(excluded["within_context_pairs"], 0)
        self.assertEqual(excluded["selected_pairs"], 0)
        _, _, fitting = prepare_tokens(self.bundle, self.tokenizer, validate_config({"max_length": minimum}))
        self.assertGreater(fitting["mask_case_coverage"]["multi_step"]["selected_pairs"], 0)

    def test_hidden_fields_and_checksums_fail_validation(self):
        path = self.output / "e3_train.jsonl"
        original = path.read_bytes()
        try:
            with path.open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_dataset(self.output)
        finally:
            path.write_bytes(original)


class RunAndConfigurationTests(unittest.TestCase):
    def test_matched_configuration(self):
        clean, e3 = load_config(REPO / "configs/clean_sft.yaml")
        failure, e4 = load_config(REPO / "configs/failure_sft.yaml")
        self.assertEqual((clean, failure), ("e3", "e4"))
        self.assertEqual(e3, e4)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            load_config(REPO / "configs/clean_sft.yaml", "e4")
        with self.assertRaises(ValueError):
            validate_config({"microbatch": True})

    def test_checkpoint_fallback_resume_and_isolation(self):
        with TemporaryDirectory() as temporary:
            e3 = run_path(temporary, "e3", "run-1", smoke=True)
            e4 = run_path(temporary, "e4", "run-1", smoke=True)
            self.assertNotEqual(e3, e4)
            self.assertNotEqual(e3, run_path(temporary, "e3", "run-1", smoke=False))
            with self.assertRaises(ValueError):
                run_path(temporary, "e3", "../run-1", smoke=True)
            for step in (3, 6, 9):
                path = e3 / "checkpoints" / f"checkpoint-{step}"
                path.mkdir(parents=True, exist_ok=False)
                for name in CHECKPOINT_FILES:
                    (path / name).write_text("state", encoding="utf-8")
                atomic_json(path / "trainer_state.json", {"global_step": step})
                if step != 9:
                    mark_checkpoint(path, "run-identity", {"optimizer_steps": step, "precision": "bf16"})
            found, state = find_checkpoint(e3, "auto", "run-identity")
            self.assertEqual((found.name, state["optimizer_steps"]), ("checkpoint-6", 6))
            (found / "optimizer.pt").write_bytes(b"truncated-or-corrupt")
            self.assertEqual(find_checkpoint(e3, "auto", "run-identity")[0].name, "checkpoint-3")
            with self.assertRaisesRegex(ValueError, "must belong"):
                find_checkpoint(e4, str(found), "run-identity")
            with self.assertRaisesRegex(ValueError, "incompatible"):
                find_checkpoint(e3, str(found), "run-identity")
            preserve_newer_checkpoints(e3, 3)
            self.assertFalse(found.exists())
            self.assertEqual(read_json(e3 / "checkpoints/checkpoint-3/complete.json")["identity"], "run-identity")
