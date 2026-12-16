"""One on-policy GRPO update per group of sampled FHIR rollouts."""

from dataclasses import dataclass
import hashlib
import math

import torch

from medagent.evaluation.rollout import CONTEXT_TOKENS, TOTAL_TOKENS, Generation, run_episode
from medagent.fhir.failures import MAX_CALLS
from medagent.training.collator import render
from medagent.training.grpo_rewards import reward_signals
from medagent.training.model import load_base


@dataclass(frozen=True)
class TurnTokens:
    ids: torch.Tensor
    generated: int


def group_advantages(rewards):
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)


def grpo_terms(log_probs, reference, advantage, beta):
    log_ratio = reference - log_probs
    kl = torch.expm1(log_ratio) - log_ratio
    # One optimizer update per sampled group. The policy is still the sampling policy.
    ratio = (log_probs - log_probs.detach()).exp()
    return beta * kl - ratio * advantage, kl


def parameter_sha256(parameters):
    digest = hashlib.sha256()
    for parameter in parameters:
        digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_policy(model_path, config, dtype, initial, reference):
    from peft import PeftModel, prepare_model_for_kbit_training

    base = prepare_model_for_kbit_training(load_base(model_path, config, dtype),
                                          use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, initial, is_trainable=True, local_files_only=True)
    model.load_adapter(reference, adapter_name="reference", is_trainable=False, local_files_only=True)
    model.set_adapter("default")
    policy = [parameter for name, parameter in model.named_parameters() if ".lora_" in name and ".default." in name]
    enabled = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if not policy or enabled != {id(parameter) for parameter in policy}:
        raise RuntimeError("expected exactly the policy LoRA parameters to be trainable")
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0  # identical sampling and training policy, including LoRA dropout
    return model, policy


class GroupTrainer:
    def __init__(self, model, tokenizer, policy, args, precision):
        from transformers import GenerationConfig

        self.model = model
        self.tokenizer = tokenizer
        self.policy = policy
        self.temperature = args.temperature
        self.beta = args.beta
        self.group_size = args.generations
        self.device_type = torch.device(model.device).type
        self.compute_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        self.optimizer = torch.optim.AdamW(policy, lr=args.learning_rate, weight_decay=0)
        self.scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16", init_scale=256.0)
        self.generation = GenerationConfig(do_sample=True, temperature=args.temperature, top_k=0, top_p=1.0,
                                           use_cache=True, eos_token_id=tokenizer.eos_token_id,
                                           pad_token_id=tokenizer.pad_token_id)

    def _sample(self, index, case, *, prefix=(), observed=None):
        turns = []
        replay = iter(prefix)

        @torch.no_grad()
        def generate(messages, tools, max_new_tokens):
            saved = next(replay, None)
            if saved is not None:
                turn = Generation(**saved)
                if turn.stop != "eos" or not 0 < turn.tokens <= max_new_tokens:
                    raise ValueError("recovery prefix exceeds the original generation budget")
                return turn
            prompt = render(self.tokenizer, messages, tools, generation=True)
            inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
            length = inputs["input_ids"].shape[1]
            available = CONTEXT_TOKENS - length
            if available <= 0:
                return Generation("", 0, "context_limit")
            with torch.autocast(self.device_type, dtype=self.compute_dtype, enabled=self.device_type == "cuda"):
                output = self.model.generate(**inputs.to(self.model.device), generation_config=self.generation,
                                             use_model_defaults=False, max_new_tokens=min(available, max_new_tokens))
            tokens = output[0, length:]
            turns.append(TurnTokens(output.detach().cpu(), len(tokens)))
            ended = bool(len(tokens) and tokens[-1].item() == self.tokenizer.eos_token_id)
            decoded = self.tokenizer.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
            stop = "eos" if ended else "context_limit" if available < max_new_tokens else "turn_limit"
            turn = Generation(decoded, len(tokens), stop)
            if observed is not None:
                observed.append({"text": turn.text, "tokens": turn.tokens, "stop": turn.stop})
            return turn

        return run_episode(index, case, generate), turns

    def collect_recovery(self, index, cases, count):
        self.model.eval()
        states = {}
        attempts = generated_tokens = 0
        for case in cases:
            if case.task.split != "train":
                raise ValueError("recovery collection requires train cases")
            if case.metadata["recoverable"] is not True:
                continue
            observed = []
            rollout, _ = self._sample(index, case, observed=observed)
            attempts += 1
            generated_tokens += rollout["generated_tokens"]
            if rollout["strict_success"]:
                continue
            for i, call in enumerate(rollout["trace"], start=1):
                response = call["response"]
                if not (call["fault_exposed"] and (response["retryable"] or response["next_cursor"])):
                    continue
                if i < MAX_CALLS and sum(turn["tokens"] for turn in observed[:i]) < TOTAL_TOKENS:
                    states[case.scenario.episode_id] = {
                        "prefix": observed[:i], "trace": rollout["trace"][:i],
                        "subtype": case.scenario.subtype, "source_termination": rollout["termination"],
                        "source_rollout": rollout,
                    }
                break
            if len(states) == count:
                break
        if len(states) < count:
            raise ValueError(f"E4 yielded {len(states)} usable failure states from {attempts} train rollouts, expected {count}")
        return {"states": states, "attempts": attempts, "generated_tokens": generated_tokens}

    def _log_probs(self, turn):
        ids = turn.ids.to(self.model.device)
        # Tool outputs appear in the prompt, but only sampled assistant tokens have labels.
        with torch.autocast(self.device_type, dtype=self.compute_dtype, enabled=self.device_type == "cuda"):
            logits = self.model(input_ids=ids, use_cache=False, logits_to_keep=turn.generated + 1).logits[:, :-1]
        logits = logits.float() / self.temperature
        targets = ids[:, -turn.generated:]
        return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(dim=-1)

    def step(self, index, cases, experiment, recovery_states=None):
        self.model.eval()
        groups = []
        turns = []
        for case in cases:
            if recovery_states is None:
                samples = [self._sample(index, case) for _ in range(self.group_size)]
            else:
                state = recovery_states[case.scenario.episode_id]
                samples = [self._sample(index, case, prefix=state["prefix"]) for _ in range(self.group_size)]
                if any(rollout["trace"][:len(state["trace"])] != state["trace"] for rollout, _ in samples):
                    raise ValueError("recovery prefix did not restore the recorded FHIR state")
            signals = [reward_signals(case, rollout) for rollout, _ in samples]
            rewards = torch.tensor([signal.score(experiment) for signal in signals], device=self.model.device)
            advantages = group_advantages(rewards)
            turns.extend((turn, advantage) for (_, sample_turns), advantage in zip(samples, advantages, strict=True)
                         for turn in sample_turns if turn.generated)
            groups.append({
                "episode_id": case.scenario.episode_id, "subtype": case.scenario.subtype,
                "rewards": rewards.tolist(), "reward_std": rewards.std(unbiased=False).item(),
                "strict_successes": sum(rollout["strict_success"] for rollout, _ in samples),
                "fault_exposures": sum(rollout["fault_exposed"] for rollout, _ in samples),
                "terminations": [rollout["termination"] for rollout, _ in samples],
                "signals": {name: sum(getattr(signal, name) for signal in signals) / self.group_size
                            for name in signals[0].__dataclass_fields__},
            })
        n_tokens = sum(turn.generated for turn, _ in turns)
        if not n_tokens:
            raise RuntimeError("every rollout exceeded context before any assistant tokens were generated")

        self.model.set_adapter("reference")
        # PEFT set_adapter makes the active adapter trainable by default.
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        with torch.no_grad():
            references = [self._log_probs(turn) for turn, _ in turns] if self.beta else [None] * len(turns)
        self.model.set_adapter("default")
        self.model.train()

        for _ in range(4):
            self.optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            total_kl = 0.0
            for (turn, advantage), reference in zip(turns, references, strict=True):
                log_probs = self._log_probs(turn)
                if reference is None:
                    reference = log_probs.detach()
                loss, kl = grpo_terms(log_probs, reference, advantage, self.beta)
                piece = loss.sum() / n_tokens
                total_loss += piece.detach().item()
                total_kl += kl.detach().sum().item()
                self.scaler.scale(piece).backward()
            if not math.isfinite(total_loss) or not math.isfinite(total_kl):
                raise RuntimeError("non-finite GRPO loss or KL estimate")
            self.scaler.unscale_(self.optimizer)
            norm = torch.nn.utils.clip_grad_norm_(self.policy, 1.0)
            if not torch.isfinite(norm):
                if not self.scaler.is_enabled():
                    raise RuntimeError("non-finite GRPO gradient")
                self.scaler.update(new_scale=self.scaler.get_scale() / 2)
                continue
            self.scaler.step(self.optimizer)
            self.scaler.update()
            break
        else:
            raise RuntimeError("four GRPO gradient attempts overflowed")
        self.optimizer.zero_grad(set_to_none=True)
        return {"loss": total_loss, "kl": total_kl / n_tokens, "grad_norm": norm.item(),
                "generated_tokens": n_tokens, "groups": groups}
