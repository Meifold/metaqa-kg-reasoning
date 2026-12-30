"""Single-GPU Multi-Turn GRPO trainer & evaluator for MetaQA Agentic RL.

Key engineering features:
  1. Multi-turn `<search>` rollout loop: pauses on `</search>`, queries the
     in-memory `MetaQAKGEnv`, injects `<observation>...</observation>`, and
     resumes generation up to `--max-turns`.
  2. Exact Observation Loss Masking: `<observation>` tokens and prompt tokens
     have `loss_mask = 0`; ONLY model-generated `<think>`, `<search>`, and
     `<answer>` tokens receive policy gradients.
  3. Memory-efficient KL reference via PEFT `model.disable_adapter()`: no second
     copy of the base model in VRAM, allowing `Qwen2.5-1.5B/3B` + LoRA + GRPO
     on a single 24GB GPU (RTX 4090 / L4 / A10 / A100).
  4. Built-in Budget-Aware RL toggle (`--length-penalty` & `--token-budget`) so
     you can directly compare Standard GRPO vs Budget-Aware GRPO.

Usage:
  # 1) Baseline evaluation (before training)
  python train_grpo_metaqa.py --mode eval --kb data/kb.txt --qa data/qa_test.txt \
      --model Qwen/Qwen2.5-1.5B-Instruct --max-eval 60 --out runs/base_eval

  # 2) Standard Multi-Turn GRPO training
  python train_grpo_metaqa.py --mode train --kb data/kb.txt --qa data/qa_train.txt \
      --model Qwen/Qwen2.5-1.5B-Instruct --steps 200 --group-size 4 --out runs/grpo_std

  # 3) Budget-Aware Multi-Turn GRPO training
  python train_grpo_metaqa.py --mode train --kb data/kb.txt --qa data/qa_train.txt \
      --model Qwen/Qwen2.5-1.5B-Instruct --steps 200 --group-size 4 \
      --token-budget 512 --length-penalty 0.15 --out runs/grpo_budget
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from kg_env import (
    ANSWER_TAG_RE,
    SEARCH_TAG_RE,
    MetaQAExample,
    MetaQAKGEnv,
    build_initial_messages,
    load_metaqa_questions,
)
from verifier import RewardBreakdown, score_trajectory


@dataclass
class MultiTurnTrajectory:
    full_input_ids: list[int]
    loss_mask: list[int]  # 1 for model-generated tokens, 0 for prompt & observation tokens
    trajectory_text: str
    generated_tokens: int
    turns_used: int
    n_invalid_searches: int
    n_redundant_searches: int
    reached_cap: bool
    retrieved_facts: set[tuple[str, str, str]]
    reward: RewardBreakdown | None = None


def rollout_single_trajectory(
    model: Any,
    tokenizer: Any,
    env: MetaQAKGEnv,
    example: MetaQAExample,
    *,
    max_turns: int = 3,
    max_new_tokens_per_turn: int = 256,
    do_sample: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    token_budget: int | None = None,
    length_penalty_weight: float = 0.0,
    grounding_weight: float = 0.15,
) -> MultiTurnTrajectory:
    """Run one multi-turn `<search>` <-> `<observation>` rollout and build exact token masks."""
    device = next(model.parameters()).device
    messages = build_initial_messages(example.question, token_budget=token_budget)
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_ids: list[int] = tokenizer.encode(prompt_text, add_special_tokens=False)
    loss_mask: list[int] = [0] * len(full_ids)

    seen_queries: set[tuple[str, str | None]] = set()
    retrieved_facts: set[tuple[str, str, str]] = set()
    transcript_parts: list[str] = []
    total_gen_tokens = 0
    n_invalid = 0
    n_redundant = 0
    reached_cap = False
    turns_used = 0

    stop_strings = ["</search>", "</answer>"]

    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    model.eval()
    try:
        with torch.inference_mode():
            for turn in range(max_turns):
                turns_used = turn + 1
                input_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
                attn_mask = torch.ones_like(input_tensor)

                gen_kwargs: dict[str, Any] = dict(
                    input_ids=input_tensor,
                    attention_mask=attn_mask,
                    max_new_tokens=max_new_tokens_per_turn,
                    do_sample=do_sample,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    stop_strings=stop_strings,
                    tokenizer=tokenizer,
                )
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = top_p

                out = model.generate(**gen_kwargs)
                new_ids = out[0][len(full_ids) :].tolist()
                if not new_ids:
                    break

                full_ids.extend(new_ids)
                loss_mask.extend([1] * len(new_ids))
                total_gen_tokens += len(new_ids)

                chunk_text = tokenizer.decode(new_ids, skip_special_tokens=True)
                transcript_parts.append(chunk_text)

                # Case 1: model emitted final answer -> done
                if ANSWER_TAG_RE.search(chunk_text):
                    break

                # Case 2: model emitted a <search>...</search> call -> query local KG
                searches = SEARCH_TAG_RE.findall(chunk_text)
                if searches and turn < max_turns - 1:
                    step_res = env.search(searches[-1], seen_queries=seen_queries)
                    if not step_res.valid_query:
                        n_invalid += 1
                    if step_res.is_redundant:
                        n_redundant += 1
                    retrieved_facts.update(step_res.facts)

                    obs_str = f"\n{step_res.observation_text}\n"
                    obs_ids = tokenizer.encode(obs_str, add_special_tokens=False)
                    full_ids.extend(obs_ids)
                    # CRITICAL: Mask out environment observations so they never receive policy gradients
                    loss_mask.extend([0] * len(obs_ids))
                    transcript_parts.append(obs_str)
                    continue

                # Case 3: hit generation cap without emitting </answer> or </search>
                if len(new_ids) >= max_new_tokens_per_turn:
                    reached_cap = True
                break
    finally:
        model.config.use_cache = prev_use_cache

    traj_text = "".join(transcript_parts)
    reward = score_trajectory(
        traj_text,
        example.gold,
        retrieved_facts,
        topic=example.topic,
        role=example.role,
        n_invalid_searches=n_invalid,
        n_redundant_searches=n_redundant,
        generated_tokens=total_gen_tokens,
        token_budget=token_budget,
        reached_cap=reached_cap,
        grounding_weight=grounding_weight,
        length_penalty_weight=length_penalty_weight,
    )

    return MultiTurnTrajectory(
        full_input_ids=full_ids,
        loss_mask=loss_mask,
        trajectory_text=traj_text,
        generated_tokens=total_gen_tokens,
        turns_used=turns_used,
        n_invalid_searches=n_invalid,
        n_redundant_searches=n_redundant,
        reached_cap=reached_cap,
        retrieved_facts=retrieved_facts,
        reward=reward,
    )


def compute_token_logprobs(
    model: Any,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token log-probabilities for shifted next-token prediction."""
    logits = model(input_ids=input_ids).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)


def grpo_update_step(
    model: PeftModel,
    optimizer: torch.optim.Optimizer,
    trajectories: list[MultiTurnTrajectory],
    *,
    kl_coef: float = 0.04,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Single-step GRPO policy update with observation loss masking & adapter-off KL."""
    device = next(model.parameters()).device
    rewards = torch.tensor([t.reward.total_reward for t in trajectories], dtype=torch.float32)
    mean_r = rewards.mean()
    std_r = rewards.std(unbiased=False)
    advantages = (rewards - mean_r) / (std_r + 1e-6)

    # Skip zero-variance groups (all trajectories got identical reward -> zero GRPO signal)
    if float(std_r) < 1e-6:
        return {
            "loss": 0.0,
            "kl": 0.0,
            "mean_reward": float(mean_r),
            "std_reward": float(std_r),
            "skipped": 1.0,
        }

    model.config.use_cache = False
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss_val = 0.0
    total_kl_val = 0.0
    valid_trajs = 0

    for traj, adv in zip(trajectories, advantages.tolist()):
        if sum(traj.loss_mask[1:]) == 0:
            continue
        ids = torch.tensor([traj.full_input_ids], dtype=torch.long, device=device)
        mask = torch.tensor([traj.loss_mask[1:]], dtype=torch.float32, device=device)
        denom = mask.sum().clamp(min=1.0)

        # Reference log-probs with LoRA temporarily disabled (saves a full model copy in VRAM!)
        with torch.no_grad():
            with model.disable_adapter():
                ref_lp = compute_token_logprobs(model, ids)

        pol_lp = compute_token_logprobs(model, ids)
        # Schulman unbiased KL estimator: exp(ref - pol) - (ref - pol) - 1
        log_ratio = ref_lp - pol_lp
        per_tok_kl = torch.exp(log_ratio.clamp(-20.0, 20.0)) - log_ratio - 1.0

        # Online on-policy GRPO objective (1 inner step => ratio == 1 at update point)
        pg_loss = -(adv * pol_lp * mask).sum() / denom
        kl_loss = (per_tok_kl * mask).sum() / denom
        loss = (pg_loss + kl_coef * kl_loss) / len(trajectories)
        loss.backward()

        total_loss_val += float(loss.detach().item())
        total_kl_val += float(kl_loss.detach().item())
        valid_trajs += 1

    if valid_trajs > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    return {
        "loss": total_loss_val,
        "kl": total_kl_val / max(1, valid_trajs),
        "mean_reward": float(mean_r),
        "std_reward": float(std_r),
        "skipped": 0.0,
    }


def load_model_and_tokenizer(model_id: str, adapter_path: str | None = None, for_training: bool = True):
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if not torch.cuda.is_available():
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    if adapter_path:
        if for_training:
            base.gradient_checkpointing_enable()
            base.enable_input_require_grads()
            base.config.use_cache = False
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=for_training)
        if for_training:
            model.print_trainable_parameters()
    elif for_training:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        base.config.use_cache = False
        model = get_peft_model(base, lora_cfg)
        model.print_trainable_parameters()
    else:
        model = base

    return model, tok


def run_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = MetaQAKGEnv(args.kb)
    examples = load_metaqa_questions(
        args.qa,
        only_same_role_2hop=args.only_same_role_2hop,
        max_samples=args.max_eval,
        seed=args.seed,
    )
    model, tok = load_model_and_tokenizer(args.model, adapter_path=args.adapter, for_training=False)

    records_path = out_dir / "eval_predictions.jsonl"
    f1s, ems, tokens, turns, supports = [], [], [], [], []
    with records_path.open("w", encoding="utf-8") as fout:
        for i, ex in enumerate(examples, 1):
            t0 = time.time()
            traj = rollout_single_trajectory(
                model,
                tok,
                env,
                ex,
                max_turns=args.max_turns,
                max_new_tokens_per_turn=args.max_new_tokens,
                do_sample=False,
                token_budget=args.token_budget,
                length_penalty_weight=args.length_penalty,
                grounding_weight=args.grounding_weight,
            )
            dt = round(time.time() - t0, 2)
            assert traj.reward is not None
            f1s.append(traj.reward.f1)
            ems.append(float(traj.reward.exact))
            tokens.append(traj.generated_tokens)
            turns.append(traj.turns_used)
            if traj.reward.support_recall is not None:
                supports.append(traj.reward.support_recall)

            row = {
                "qid": ex.qid,
                "question": ex.question,
                "gold": ex.gold,
                "turns_used": traj.turns_used,
                "generated_tokens": traj.generated_tokens,
                "reached_cap": traj.reached_cap,
                "elapsed_s": dt,
                "reward": traj.reward.to_dict(),
                "trajectory_text": traj.trajectory_text,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 10 == 0 or i == len(examples):
                sup_avg = sum(supports) / max(1, len(supports))
                print(
                    f"[Eval {i}/{len(examples)}] mean_F1={sum(f1s)/len(f1s):.4f} "
                    f"EM={sum(ems)/len(ems):.4f} sup={sup_avg:.4f} avg_tok={sum(tokens)/len(tokens):.1f}"
                )

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "token_budget": args.token_budget,
        "grounding_weight": args.grounding_weight,
        "n_examples": len(examples),
        "mean_f1": round(sum(f1s) / max(1, len(f1s)), 6),
        "exact_match": round(sum(ems) / max(1, len(ems)), 6),
        "avg_support_recall": round(sum(supports) / max(1, len(supports)), 6) if supports else None,
        "avg_generated_tokens": round(sum(tokens) / max(1, len(tokens)), 2),
        "avg_turns": round(sum(turns) / max(1, len(turns)), 2),
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Eval summary:", json.dumps(summary, ensure_ascii=False))


def run_train(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = MetaQAKGEnv(args.kb)
    examples = load_metaqa_questions(
        args.qa,
        only_same_role_2hop=args.only_same_role_2hop,
        max_samples=args.max_train,
        seed=args.seed,
    )
    rng = random.Random(args.seed)
    model, tok = load_model_and_tokenizer(args.model, adapter_path=args.adapter, for_training=True)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    budget_pool: list[int] | None = None
    if args.budget_choices:
        budget_pool = [int(x.strip()) for x in args.budget_choices.split(",") if x.strip()]

    log_path = out_dir / "train_log.jsonl"
    with log_path.open("a", encoding="utf-8") as flog:
        for step in range(1, args.steps + 1):
            max_attempts = args.max_resample if args.dynamic_sampling else 1
            attempts_used = 0
            ex = rng.choice(examples)
            step_budget = rng.choice(budget_pool) if budget_pool else args.token_budget
            trajs: list[MultiTurnTrajectory] = []

            # DAPO-style Dynamic Sampling: resample until group reward std > 0
            for attempt in range(1, max_attempts + 1):
                attempts_used = attempt
                ex = rng.choice(examples)
                step_budget = rng.choice(budget_pool) if budget_pool else args.token_budget
                trajs = [
                    rollout_single_trajectory(
                        model,
                        tok,
                        env,
                        ex,
                        max_turns=args.max_turns,
                        max_new_tokens_per_turn=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temperature,
                        token_budget=step_budget,
                        length_penalty_weight=args.length_penalty,
                        grounding_weight=args.grounding_weight,
                    )
                    for _ in range(args.group_size)
                ]
                r_std = float(
                    torch.tensor([t.reward.total_reward for t in trajs], dtype=torch.float32).std(unbiased=False)
                )
                if r_std >= 1e-4:
                    break

            stats = grpo_update_step(model, optimizer, trajs, kl_coef=args.kl_coef)
            sup_vals = [t.reward.support_recall for t in trajs if t.reward and t.reward.support_recall is not None]
            stats.update(
                {
                    "step": step,
                    "qid": ex.qid,
                    "target_budget": step_budget,
                    "resample_attempts": attempts_used,
                    "mean_f1": round(sum(t.reward.f1 for t in trajs) / len(trajs), 4),
                    "avg_support_recall": round(sum(sup_vals) / len(sup_vals), 4) if sup_vals else None,
                    "avg_tokens": round(sum(t.generated_tokens for t in trajs) / len(trajs), 1),
                    "avg_turns": round(sum(t.turns_used for t in trajs) / len(trajs), 2),
                }
            )
            flog.write(json.dumps(stats, ensure_ascii=False) + "\n")
            flog.flush()
            print(
                f"[Step {step}/{args.steps}] try={attempts_used} B={step_budget} "
                f"R={stats['mean_reward']:.3f}±{stats['std_reward']:.3f} "
                f"F1={stats['mean_f1']:.3f} sup={stats['avg_support_recall']} tok={stats['avg_tokens']:.0f} "
                f"kl={stats['kl']:.4f} loss={stats['loss']:.4f}"
            )
            if step % args.save_every == 0 or step == args.steps:
                ckpt_dir = out_dir / f"ckpt_step_{step}"
                model.save_pretrained(ckpt_dir)
                tok.save_pretrained(ckpt_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Turn MetaQA Agentic RL (GRPO)")
    p.add_argument("--mode", choices=["train", "eval"], required=True)
    p.add_argument("--kb", required=True, help="Path to MetaQA kb.txt")
    p.add_argument("--qa", required=True, help="Path to MetaQA qa_train.txt or qa_test.txt")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", default=None, help="Optional LoRA checkpoint directory")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--only-same-role-2hop", action="store_true")
    p.add_argument("--max-train", type=int, default=2000)
    p.add_argument("--max-eval", type=int, default=60)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--kl-coef", type=float, default=0.04)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--token-budget", type=int, default=None, help="Fixed target token budget")
    p.add_argument("--budget-choices", default=None, help="Comma-separated dynamic budgets, e.g. 256,512,1024")
    p.add_argument("--length-penalty", type=float, default=0.0, help="Length overshoot penalty weight (e.g. 0.15)")
    p.add_argument("--grounding-weight", type=float, default=0.15, help="Process support-chain reward weight (0.0 for ablation)")
    p.add_argument("--dynamic-sampling", action="store_true", help="Enable DAPO-style dynamic resampling when std(R)==0")
    p.add_argument("--max-resample", type=int, default=6, help="Max resample attempts per step when --dynamic-sampling is on")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "eval":
        run_eval(args)
    else:
        run_train(args)
