"""Verifiable reward & evaluation engine for Multi-Turn MetaQA Agentic RL.

Reuses the exact JSON parsing and Precision/Recall/F1/EM definitions from
`metaqa_formal.py`, adding:
  - Format reward (`<think>` + `<answer>[...]</answer>`)
  - Grounding / Process reward via `support_paths_2hop()` (prevents blind guessing)
  - Search-efficiency penalty (invalid or redundant `<search>` calls)
  - Optional Budget-Aware length penalty (directly addresses thinking-token
    overthinking/truncation discovered in the FDUROP experiments)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Iterable

from kg_env import ANSWER_TAG_RE, norm, support_paths_2hop

ROLE_TO_REL = {"director": "directed_by", "actor": "starred_actors"}


@dataclass
class RewardBreakdown:
    total_reward: float
    f1: float
    precision: float
    recall: float
    exact: bool
    json_valid: bool
    format_reward: float
    grounding_reward: float
    efficiency_penalty: float
    length_penalty: float
    predicted: list[str]
    n_correct: int
    n_extra: int
    n_missing: int
    support_recall: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def extract_answer_json(trajectory_text: str) -> tuple[list[str], bool]:
    """Extract and strictly parse the final `<answer>...</answer>` JSON array.

    Falls back to the last JSON array after the final `</think>` if `<answer>`
    tags were omitted, while tracking whether strict format succeeded.
    """
    matches = ANSWER_TAG_RE.findall(trajectory_text)
    candidate = matches[-1].strip() if matches else ""
    if not candidate:
        # Fallback: check text after last </think>
        tail = trajectory_text.rsplit("</think>", 1)[-1].strip()
        m_arr = re.search(r"\[.*\]", tail, re.DOTALL)
        candidate = m_arr.group(0).strip() if m_arr else ""

    if not candidate:
        return [], False

    try:
        parsed = json.loads(candidate)
    except Exception:
        return [], False

    if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
        return [], False

    # Deduplicate while preserving readable order via normalized keys
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in parsed:
        key = norm(item)
        if key and key not in seen:
            seen.add(key)
            cleaned.append(item.strip())
    return cleaned, True


def compute_f1_em(predicted: Iterable[str], gold: Iterable[str], json_valid: bool) -> dict:
    """Exact metric parity with `metaqa_formal.py` & `重建两份合并结果.py`."""
    pred_set = {norm(x) for x in predicted if x.strip()}
    gold_set = {norm(x) for x in gold if x.strip()}
    tp = len(pred_set & gold_set)
    precision = (tp / len(pred_set)) if pred_set else 0.0
    recall = (tp / len(gold_set)) if gold_set else 0.0
    denom = len(pred_set) + len(gold_set)
    f1 = (2.0 * tp / denom) if denom > 0 else 0.0
    exact = bool(json_valid and pred_set == gold_set)
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "exact": exact,
        "n_correct": tp,
        "n_extra": len(pred_set - gold_set),
        "n_missing": len(gold_set - pred_set),
    }


def score_trajectory(
    trajectory_text: str,
    gold: list[str],
    retrieved_facts: set[tuple[str, str, str]],
    *,
    topic: str = "",
    role: str | None = None,
    n_invalid_searches: int = 0,
    n_redundant_searches: int = 0,
    generated_tokens: int = 0,
    token_budget: int | None = None,
    reached_cap: bool = False,
    em_weight: float = 0.25,
    format_bonus: float = 0.10,
    grounding_weight: float = 0.25,
    invalid_search_cost: float = 0.02,
    redundant_search_cost: float = 0.03,
    length_penalty_weight: float = 0.0,
    gate_format_reward: bool = True,
) -> RewardBreakdown:
    """Compute composite verifiable reward for a completed multi-turn trajectory.

    Reward design (with Gated Format Reward to prevent Format-Reward Hacking):
      R = (1 - em_weight) * F1 + em_weight * EM
          + format_bonus * I[valid format AND (F1 > 0 or support_recall > 0)]
          + grounding_weight * support_chain_recall (when 2-hop role is known)
          - invalid_search_cost * n_invalid_searches
          - redundant_search_cost * n_redundant_searches
          - length_penalty (if `length_penalty_weight > 0` and over `token_budget`)
    """
    predicted, json_valid = extract_answer_json(trajectory_text)
    metrics = compute_f1_em(predicted, gold, json_valid)

    # Process / Grounding reward using verified 2-hop support chains
    support_recall: float | None = None
    grounding_r = 0.0
    if role in ROLE_TO_REL and topic and gold:
        paths = support_paths_2hop(retrieved_facts, topic, ROLE_TO_REL[role], gold)
        gold_norm = {norm(g) for g in gold if g.strip()}
        support_recall = len(paths) / max(1, len(gold_norm))
        grounding_r = grounding_weight * support_recall

    has_think = "<think>" in trajectory_text.lower() and "</think>" in trajectory_text.lower()
    has_answer_tag = bool(ANSWER_TAG_RE.search(trajectory_text))
    raw_fmt = format_bonus if (json_valid and has_answer_tag and has_think) else (
        0.5 * format_bonus if (json_valid and has_answer_tag) else 0.0
    )
    earned_progress = (metrics["f1"] > 0.0) or (support_recall is not None and support_recall > 0.0)
    fmt_r = raw_fmt if (not gate_format_reward or earned_progress) else 0.0

    eff_pen = invalid_search_cost * n_invalid_searches + redundant_search_cost * n_redundant_searches

    # Optional Budget-Aware Length Penalty (only penalize overshoot; avoid hurting accuracy)
    len_pen = 0.0
    if length_penalty_weight > 0.0 and token_budget and token_budget > 0:
        if reached_cap:
            len_pen = length_penalty_weight
        elif generated_tokens > token_budget:
            overshoot_ratio = min(1.0, (generated_tokens - token_budget) / token_budget)
            len_pen = length_penalty_weight * overshoot_ratio

    outcome = (1.0 - em_weight) * metrics["f1"] + em_weight * float(metrics["exact"])
    total = outcome + fmt_r + grounding_r - eff_pen - len_pen

    return RewardBreakdown(
        total_reward=round(total, 6),
        f1=round(metrics["f1"], 6),
        precision=round(metrics["precision"], 6),
        recall=round(metrics["recall"], 6),
        exact=metrics["exact"],
        json_valid=json_valid,
        format_reward=round(fmt_r, 6),
        grounding_reward=round(grounding_r, 6),
        efficiency_penalty=round(eff_pen, 6),
        length_penalty=round(len_pen, 6),
        predicted=predicted,
        n_correct=metrics["n_correct"],
        n_extra=metrics["n_extra"],
        n_missing=metrics["n_missing"],
        support_recall=round(support_recall, 6) if support_recall is not None else None,
    )
