"""Offset-based assistant supervision and dynamic right padding."""

import json
import re


START = "<|im_start|>"
EOS = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"
TOOL_CALL = re.compile(r"^<tool_call>\s*(.*?)\s*</tool_call>$", re.DOTALL)
IGNORE = -100


def render(tokenizer, messages, tools, *, generation=False):
    return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                         add_generation_prompt=generation, enable_thinking=False)


def parse_tool_call(text):
    match = TOOL_CALL.fullmatch(text.strip())
    if not match:
        raise ValueError("expected one Qwen <tool_call> block")
    result = json.loads(match[1])
    if not isinstance(result, dict) or set(result) != {"name", "arguments"} or not isinstance(result["arguments"], dict):
        raise ValueError("invalid Qwen tool call JSON")
    return result


def tokenize_trajectory(tokenizer, row, *, debug=False):
    """Use the model's unmodified template and supervise only verified assistant spans."""
    messages, tools = row["messages"], row["tools"]
    for message in messages:
        value = json.dumps(message, ensure_ascii=True)
        if any(marker in value for marker in (START, EOS, "<|endoftext|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>")):
            raise ValueError("conversation payload contains a reserved Qwen control marker")
    text = render(tokenizer, messages, tools)
    spans = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = render(tokenizer, messages[:index], tools) + START + "assistant\n"
        if not text.startswith(prefix):
            raise ValueError("Qwen template role boundaries changed for this trajectory")
        start = len(prefix)
        if text.startswith(EMPTY_THINK, start):
            start += len(EMPTY_THINK)
        end = text.find(EOS, start)
        if end < 0 or end == start:
            raise ValueError("missing complete assistant message and EOS")
        payload = text[start:end]
        if "tool_calls" in message:
            call, = message["tool_calls"]
            if parse_tool_call(payload) != call["function"]:
                raise ValueError("Qwen tool arguments changed during serialization")
        elif payload != message["content"]:
            raise ValueError("Qwen template altered the final answer")
        spans.append((start, end, end + len(EOS)))
    if not spans or text[spans[-1][2]:] != "\n":
        raise ValueError("final assistant message is not the final rendered turn")
    for message in messages:
        if message["role"] == "tool" and f"<tool_response>\n{message['content']}\n</tool_response>" not in text:
            raise ValueError("Qwen template did not preserve a tool observation")

    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    labels = [IGNORE] * len(ids)
    payload_counts = [0] * len(spans)
    end_counts = [0] * len(spans)
    for position, (token_id, (left, right)) in enumerate(zip(ids, offsets, strict=True)):
        for span_number, (start, end, stop) in enumerate(spans):
            if left >= stop or right <= start or left == right:
                continue
            if left < start or right > stop:
                raise ValueError("token crosses an assistant loss boundary")
            labels[position] = token_id
            if left < end:
                payload_counts[span_number] += 1
            elif (left, right) == (end, stop) and token_id == tokenizer.eos_token_id:
                end_counts[span_number] += 1
    if not all(payload_counts) or any(count != 1 for count in end_counts):
        raise ValueError("assistant content or EOS is missing from the loss mask")
    result = {"input_ids": ids, "labels": labels}
    if debug:
        templated = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=False, enable_thinking=False)
        if ids != templated:
            raise ValueError("direct tokenization differs from Qwen apply_chat_template")
        result.update(text=text, offsets=offsets, assistant_spans=spans)
    return result


def pad_examples(examples, pad_id):
    if not examples or pad_id is None:
        raise ValueError("padding requires examples and a pad token")
    width = max(len(row["input_ids"]) for row in examples)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in examples:
        n = len(row["input_ids"])
        if not n or len(row["labels"]) != n:
            raise ValueError("malformed tokenized example")
        extra = width - n
        batch["input_ids"].append(row["input_ids"] + [pad_id] * extra)
        batch["attention_mask"].append([1] * n + [0] * extra)
        batch["labels"].append(row["labels"] + [IGNORE] * extra)
    return batch


class AssistantCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, examples):
        import torch

        return {key: torch.tensor(values, dtype=torch.long) for key, values in pad_examples(examples, self.pad_id).items()}
