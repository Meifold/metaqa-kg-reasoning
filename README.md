# From Static GraphRAG to Multi-Turn Agentic RL (DAPO-GRPO) on MetaQA

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)

A two-phase empirical research codebase investigating **budget-constrained knowledge graph reasoning** with small open-weight LLMs (`1.5B–3B`):

- **Phase 1 (`phase1_static_selection/`)**: Controlled ablation of static offline graph-evidence selection on MetaQA (`780+` formal generation records with `LiquidAI/LFM3-1.7B`, `782`-question expansion, and uncapped reruns). Uncovers two structural bottlenecks: (1) chain-level vs. scoped fact-level selection are complementary with no single heuristic dominating; (2) increasing input evidence budget under an output cap (`7,000` tokens) triggers severe thinking-token inflation and truncation, *lowering* F1.
- **Phase 2 (`phase2_agentic_rl/`)**: Reformulates the task as a **multi-turn `<search>`–`<observation>` Agentic RL** problem using `Qwen2.5-1.5B/3B-Instruct` + LoRA + **DAPO-style Dynamic Sampling GRPO** on single consumer GPUs (`12GB RTX 3080 Ti` & `32GB RTX 5090`). Offloading retrieval to a millisecond-latency local KG tool compresses output tokens by **~97%** (`~5,200 → ~130–172 tokens`), lifts `1.5B` F1 from `0.1286 → 0.7349`, and achieves **`0.7967` F1 / `65.0%` EM / `86.5%` support-chain recall** on `3B` via zero-extra-training **Test-Time Turn Scaling** (`max_turns: 3 → 5`).

---

## Architecture Overview

```text
Phase 1: Static Offline GraphRAG (LFM3-1.7B)
  MetaQA KB ──▶ 5 Heuristic Selectors (128/256/512 tok) ──▶ Single-Shot Thinking Model
                ↳ Finding: Complementarity + Thinking-Token Truncation Trap (~3.8k–5.2k out tok)

Phase 2: Multi-Turn Agentic RL (Qwen2.5-1.5B / 3B + LoRA)
  Question ──▶ <think> ──▶ <search>Entity | rel</search> ──▶ Local MetaQA KG Sandbox
                  ▲                                                   │
                  └──────────── <observation>triples</observation> ◀──┘ (masked from loss)
                  ▼
               <answer>["Film 1", "Film 2"]</answer>
                  ▼
         Verifiable Reward: (F1 + EM) + Gated Format + Support-Chain Process Reward - Penalties
                  ▼
         1-Epoch Light Cold-Start SFT ──▶ DAPO Dynamic-Sampling GRPO (zero-extra-VRAM KL)
```

---

## Main Experimental Results

### 1. Phase 1: Static Graph-Evidence Selection (`LFM3-1.7B`, MetaQA 2-Hop)
| Setting | Support-Chain Recall | Mean F1 | Exact Match | Avg Output Tokens | Truncations (`7k` cap) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Connected-Fact (`256` tok, `7k` cap) | `53.2%` | `0.7010` | `41.7%` | `3,726` | `8 / 60` |
| Connected-Fact (`512` tok, `7k` cap) | `83.7%` | **`0.5548`** *(drops!)* | `46.7%` | `5,074` | **`26 / 60`** |
| Chain-Level (`512` tok, `7k` cap) | `89.7%` | `0.6324` | `58.3%` | `3,853` | `20 / 60` |
| Chain-Level (`512` tok, uncapped rerun) | `89.7%` | `0.8377` | `63.3%` | `5,219` | `0 / 60` |
| Grouped Format (`512` tok, uncapped) | `89.7%` | `0.7436` | `58.3%` | `3,267` (**-37.4%**) | `0 / 60` |

> Also diagnosed prompt ambiguity on multi-actor aggregation (`D625`), raising F1 from `0.1176 → 0.9333` after fixing singular wording.

### 2. Phase 2A: `Qwen2.5-1.5B-Instruct` Ablation Chain (`RTX 3080 Ti 12GB`, 60 Held-Out Test Questions)
| Method | Mean F1 | Exact Match | Support-Chain Recall | Avg Gen Tokens | Effective GRPO Update Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot Base | `0.1286` | `3.3%` | `20.3%` | `145.6` | — |
| Zero-Shot GRPO *(unconditional format bonus)* | **`0.0542`** | `0.0%` | **`0.0%`** | `74.2` | *(Reward Hacking collapse)* |
| 2-Epoch SFT *(over-sharp, loss `0.0196`)* | `0.5447` | `45.0%` | `72.8%` | `131.1` | Vanilla GRPO: **`5.9%`** (`6/101`) |
| 1-Epoch Light SFT *(preserves entropy)* | `0.6096` | `50.0%` | `72.8%` | `134.4` | — |
| **1-ep SFT + DAPO-GRPO (`T=1.15, G=6`)** | **`0.7349`** (**+12.5%**) | **`53.3%`** | **`73.1%`** | **`144.2`** | **`93.3%`** (`56/60`) |
| **1-ep SFT + Dynamic Multi-Budget DAPO (`B∈{256,512,1024}`)** | **`0.7349 / 0.7346 / 0.7346`** | `53.3% / 51.7%` | `73.1%` | `143.8–144.0` | **`100.0%`** (`60/60`) |

### 3. Phase 2B: `Qwen2.5-3B-Instruct` Scaling & Generalization (`RTX 5090 32GB`, 60 Held-Out Test Questions)
| Method / Evaluation Setting | Mean F1 | Exact Match | Support-Chain Recall | Avg Turns | Avg Gen Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 3B Zero-Shot Base | `0.0000` | `0.0%` | `1.7%` | `2.87` | `93.7` |
| 3B 1-Epoch Light SFT | `0.5993` | `51.7%` | `74.5%` | `3.00` | `129.2` |
| **3B SFT + DAPO-GRPO (`max_turns=3`, eff `63.3%`)** | `0.6167` | **`61.7%`** (**+10.0%**) | `74.8%` | `3.00` | `130.8` |
| **3B DAPO-GRPO · Test-Time Turn Scaling (`max_turns=5`)** | **`0.7967`** (**+18.0%**) | **`65.0%`** | **`86.5%`** (**+11.7%**) | **`3.37`** | **`172.4`** |
| **3B DAPO-GRPO · Cross-Relation OOD (60 mixed 2-hop)** | **`0.2504`** *(Base: `0.0`)* | **`20.0%`** | — | `3.73` | `134.5` |

---

## Key Empirical Findings

1. **Thinking-Token Truncation in Static GraphRAG**: Expanding input context from 256 to 512 tokens improves support-chain retention (`53% → 84%`) yet induces reasoning-length explosion under a 7k cap, degrading F1 (`0.701 → 0.555`).
2. **Format-Reward Hacking in Zero-Shot Multi-Turn RL**: An unconditional `+0.10` format bonus combined with `-0.05` invalid-search penalty causes zero-shot GRPO to abandon 2nd-hop retrieval (`support_recall: 20.3% → 0.0%`, `F1: 0.1286 → 0.0542`). Gating format reward on actual retrieval/answer progress eliminates this collapse.
3. **Cold-Start SFT Entropy Collapse**: Over-training SFT to 2 epochs (`loss=0.0196`) lowers test F1 (`0.5447` vs `0.6096` for 1-epoch SFT) and collapses exploration diversity so `94.1%` (`95/101`) of vanilla GRPO steps suffer zero group reward variance (`std(R)=0`).
4. **DAPO Dynamic Sampling Unlocks GRPO**: Pairing 1-epoch light SFT with `T=1.15`, `G=6`, and DAPO-style dynamic resampling lifts effective gradient update rate from **`5.9% → 93.3%–100%`**, yielding a `+12.5%` F1 jump on `1.5B` in 60 effective steps.
5. **~97% Output Token Compression via Tool-Offloaded Reasoning**: Replacing noisy single-shot context dumps with targeted `<search>` calls reduces output tokens from `~3,853–5,219` to `~130–172` tokens while achieving `0.7349–0.7967` F1.
6. **Zero-Training Test-Time Turn Scaling & OOD Transfer**: Trained strictly at `max_turns=3`, `3B DAPO-GRPO` autonomously uses extra turns when allowed `max_turns=5` (`avg_turns=3.37`), boosting F1 by `+18.0%` (`0.6167 → 0.7967`) and support recall to `86.5%`, while transferring to unseen 2-hop relations at `20.0%` zero-shot EM.

### Limitations
- `3B` reused the `1.5B` learning rate (`1e-5`) and 1-epoch SFT schedule, leading to slightly higher KL (`~1.5–2.1`) and lower effective update rate (`63.3%` vs `93.3%`); tuning smaller LR / entropy regularization for larger scales is left for future work.
- Single-GPU prototype scale (`60`-question held-out test set, single seed); scaling to full `902`-question test splits, `3-hop`, and open-domain KGs (WebQSP/CWQ) is straightforward with the same pipeline.

---

## Quickstart

### 1. 5-Second Local CPU Smoke Test (No GPU / No Downloads Needed)
```bash
cd phase2_agentic_rl
python smoke_test_local.py
```

### 2. Full MetaQA Training & Evaluation (Single 12GB–32GB GPU)
1. Download the official [MetaQA dataset](https://github.com/yuyuz/MetaQA) (`kb.txt`, `2-hop/vanilla/qa_dev.txt`, `qa_test.txt`) into `phase2_agentic_rl/data/`.
2. Install dependencies (keeping your pre-installed PyTorch/CUDA):
```bash
pip install "transformers>=4.45.0,<5.0" "peft>=0.12.0,<0.16" "accelerate>=0.33.0,<1.6" modelscope --upgrade-strategy only-if-needed
```
3. Run the full `1.5B` ablation & dynamic-budget suite or `3B` scaling suite:
```bash
bash phase2_agentic_rl/scripts/run_plan_d.sh   # 1.5B on 12GB+ GPU
bash phase2_agentic_rl/scripts/run_3b_5090.sh  # 3B on 24GB+ GPU
```
