"""Inspect real Qwen token IDs, offsets and assistant loss labels on CPU."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medagent.training.collator import IGNORE, pad_examples, tokenize_trajectory
from medagent.training.config import load_config
from medagent.training.dataset import MASK_CASES, TRAIN_FILES, load_dataset, prepare_tokens
from medagent.training.model import load_tokenizer, model_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--experiment", choices=("e3", "e4"))
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--model-report", type=Path)
    parser.add_argument("--details", type=Path, help="Write private rendered text, IDs and labels to a new SAN file")
    args = parser.parse_args()
    _, config = load_config(args.config, args.experiment)
    tokenizer = load_tokenizer(model_directory(args.model_dir, config, args.model_report))
    bundle = load_dataset(args.data_dir)
    _, selected, report = prepare_tokens(bundle, tokenizer, config)
    missing = [name for name, coverage in report["mask_case_coverage"].items() if not coverage["selected_pairs"]]
    if missing:
        print(json.dumps({"status": "missing_mask_cases", "missing_cases": missing, "token_report": report}, indent=2))
        return 1
    details = {}
    for name, (experiment, predicate) in MASK_CASES.items():
        key = TRAIN_FILES[experiment]
        index = next(index for index in selected[key] if predicate(bundle.metadata[key][index]))
        details[name] = tokenize_trajectory(tokenizer, bundle.rows[key][index], debug=True)
    padded = pad_examples(list(details.values()), tokenizer.pad_token_id)
    if any(mask == 0 and label != IGNORE for masks, labels in zip(padded["attention_mask"], padded["labels"], strict=True)
           for mask, label in zip(masks, labels, strict=True)):
        raise ValueError("padding mask check failed")
    if args.details:
        with args.details.open("x", encoding="utf-8") as stream:
            json.dump(details, stream, ensure_ascii=True)
    print(json.dumps({"status": "ok", "cases": {name: {"tokens": len(item["input_ids"]), "supervised": sum(label != IGNORE for label in item["labels"]),
                                                        "assistant_turns": len(item["assistant_spans"])} for name, item in details.items()},
                      "pad_id": tokenizer.pad_token_id, "eos_id": tokenizer.eos_token_id, "token_report": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
