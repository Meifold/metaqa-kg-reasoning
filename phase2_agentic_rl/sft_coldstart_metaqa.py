"""Fast Cold-Start SFT on synthetic multi-turn MetaQA trajectories (DeepSeek-R1 style).

Generates clean, exact multi-turn `<think> -> <search> -> <observation> -> <answer>`
demonstrations directly from `kb.txt` and `qa_dev.txt` (zero test-set leakage),
applies exact Observation Loss Masking (`labels = -100` on prompt & `<observation>`),
and trains a LoRA adapter in ~2–3 minutes on a single 12GB GPU so GRPO starts with
rich positive-reward trajectories instead of collapsing on format-reward hacking.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from kg_env import MetaQAExample, MetaQAKGEnv, build_initial_messages, load_metaqa_questions, norm
from verifier import ROLE_TO_REL


def synthesize_demo_segments(
    env: MetaQAKGEnv,
    ex: MetaQAExample,
    *,
    max_mid_searches: int = 2,
) -> list[tuple[str, bool]] | None:
    """Return list of (text_chunk, is_model_generated) for a clean 2-hop trajectory."""
    if ex.role not in ROLE_TO_REL or not ex.topic:
        return None
    rel = ROLE_TO_REL[ex.role]
    seen: set[tuple[str, str | None]] = set()

    # Hop 1: find directors/actors of the topic movie
    q1 = f"{ex.topic} | {rel}"
    s1 = env.search(q1, seen_queries=seen, max_facts=40)
    if not s1.valid_query or not s1.facts:
        return None

    mids = sorted({o for s, r, o in s1.facts if norm(s) == norm(ex.topic) and r == rel})
    if not mids:
        return None

    # Keep up to `max_mid_searches` intermediate entities so we stay within max_turns=3
    chosen_mids = mids[:max_mid_searches]
    segments: list[tuple[str, bool]] = [
        (f"<think>First, find the {ex.role}(s) of [{ex.topic}].</think><search>{q1}</search>", True),
        (f"\n{s1.observation_text}\n", False),
    ]

    found_movies: dict[str, str] = {}
    for mid in chosen_mids:
        q_mid = f"{mid} | {rel}"
        s_mid = env.search(q_mid, seen_queries=seen, max_facts=40)
        if not s_mid.valid_query:
            continue
        segments.append(
            (f"<think>Next, find all films linked to {mid} via {rel}.</think><search>{q_mid}</search>", True)
        )
        segments.append((f"\n{s_mid.observation_text}\n", False))
        for s, r, o in s_mid.facts:
            if r == rel and norm(o) == norm(mid) and norm(s) != norm(ex.topic):
                found_movies.setdefault(norm(s), s)

    if not found_movies:
        return None

    answers = sorted(found_movies.values())
    ans_json = json.dumps(answers, ensure_ascii=False)
    segments.append(
        (
            f"<think>Combine all retrieved films and exclude [{ex.topic}]. Total: {len(answers)}.</think>"
            f"<answer>{ans_json}</answer>",
            True,
        )
    )
    return segments


def encode_sft_example(
    tokenizer,
    ex: MetaQAExample,
    segments: list[tuple[str, bool]],
    token_budget: int | None = None,
    max_seq_len: int = 1536,
) -> tuple[list[int], list[int]] | None:
    messages = build_initial_messages(ex.question, token_budget=token_budget)
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    labels = [-100] * len(input_ids)

    for text, is_model in segments:
        ids = tokenizer.encode(text, add_special_tokens=False)
        input_ids.extend(ids)
        labels.extend(ids if is_model else [-100] * len(ids))

    if tokenizer.eos_token_id is not None:
        input_ids.append(tokenizer.eos_token_id)
        labels.append(tokenizer.eos_token_id)

    if len(input_ids) > max_seq_len or all(y == -100 for y in labels):
        return None
    return input_ids, labels


def main() -> None:
    p = argparse.ArgumentParser(description="Cold-Start Multi-Turn SFT for MetaQA")
    p.add_argument("--kb", required=True)
    p.add_argument("--qa", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-demos", type=int, default=120)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    env = MetaQAKGEnv(args.kb)
    all_exs = load_metaqa_questions(args.qa, only_same_role_2hop=True)
    rng.shuffle(all_exs)

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if not torch.cuda.is_available():
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    budget_options: list[int | None] = [None, 256, 512, 1024]
    dataset: list[tuple[list[int], list[int]]] = []
    for ex in all_exs:
        if len(dataset) >= args.num_demos:
            break
        segs = synthesize_demo_segments(env, ex, max_mid_searches=2)
        if not segs:
            continue
        b = rng.choice(budget_options)
        encoded = encode_sft_example(tok, ex, segs, token_budget=b)
        if encoded is not None:
            dataset.append(encoded)

    print(f"Synthesized {len(dataset)} clean multi-turn SFT demonstrations.")

    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    base.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    model.train()
    global_step = 0
    for ep in range(1, args.epochs + 1):
        rng.shuffle(dataset)
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for idx, (ids, labels) in enumerate(dataset, 1):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            y = torch.tensor([labels], dtype=torch.long, device=device)
            loss = model(input_ids=x, labels=y).loss / args.grad_accum
            loss.backward()
            running_loss += float(loss.detach().item()) * args.grad_accum

            if idx % args.grad_accum == 0 or idx == len(dataset):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            if idx % 30 == 0 or idx == len(dataset):
                print(f"[SFT Epoch {ep}/{args.epochs} | {idx}/{len(dataset)}] avg_loss={running_loss/idx:.4f}")

    ckpt = out_dir / "ckpt_final"
    model.save_pretrained(ckpt)
    tok.save_pretrained(ckpt)
    print(f"Saved Cold-Start SFT LoRA checkpoint to {ckpt}")


if __name__ == "__main__":
    main()
