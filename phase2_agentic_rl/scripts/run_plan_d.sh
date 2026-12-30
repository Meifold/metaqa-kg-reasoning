#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/metaqa_agentic_rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODEL="/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct"
KB="data/kb.txt"
DEV="data/qa_dev.txt"
TEST="data/qa_test.txt"

mkdir -p runs

echo "=== [1/6] Light Cold-Start SFT (120 demos, 1 epoch to preserve exploration entropy) ==="
python sft_coldstart_metaqa.py \
  --kb "$KB" --qa "$DEV" --model "$MODEL" \
  --num-demos 120 --epochs 1 --lr 1.5e-4 --out runs/sft_1ep

echo "=== [2/6] Eval: 1-Epoch Light SFT (60 test questions) ==="
python train_grpo_metaqa.py --mode eval \
  --kb "$KB" --qa "$TEST" --only-same-role-2hop --max-eval 60 \
  --model "$MODEL" --adapter runs/sft_1ep/ckpt_final \
  --max-new-tokens 192 --grounding-weight 0.25 --out runs/sft_1ep_eval

echo "=== [3/6] 1-ep SFT + DAPO Dynamic-Sampling GRPO (60 effective steps, T=1.15, G=6) ==="
python train_grpo_metaqa.py --mode train \
  --kb "$KB" --qa "$DEV" --only-same-role-2hop \
  --model "$MODEL" --adapter runs/sft_1ep/ckpt_final \
  --steps 60 --group-size 6 --max-new-tokens 192 --lr 1e-5 \
  --temperature 1.15 --grounding-weight 0.25 \
  --dynamic-sampling --max-resample 6 \
  --save-every 30 --out runs/dapo_grpo

echo "=== [4/6] Eval: 1-ep SFT + DAPO Dynamic-Sampling GRPO ==="
python train_grpo_metaqa.py --mode eval \
  --kb "$KB" --qa "$TEST" --only-same-role-2hop --max-eval 60 \
  --model "$MODEL" --adapter runs/dapo_grpo/ckpt_step_60 \
  --max-new-tokens 192 --grounding-weight 0.25 --out runs/dapo_grpo_eval

echo "=== [5/6] 1-ep SFT + Dynamic Multi-Budget DAPO-GRPO (B in {256,512,1024}, 60 steps) ==="
python train_grpo_metaqa.py --mode train \
  --kb "$KB" --qa "$DEV" --only-same-role-2hop \
  --model "$MODEL" --adapter runs/sft_1ep/ckpt_final \
  --steps 60 --group-size 6 --max-new-tokens 192 --lr 1e-5 \
  --temperature 1.15 --grounding-weight 0.25 \
  --budget-choices 256,512,1024 --length-penalty 0.15 \
  --dynamic-sampling --max-resample 6 \
  --save-every 30 --out runs/dapo_budget

echo "=== [6/6] Pareto Eval: Dynamic Multi-Budget DAPO-GRPO @ B=256, 512, 1024 ==="
for B in 256 512 1024; do
  echo "--- Evaluating Dynamic Budget DAPO-GRPO at B=${B} ---"
  python train_grpo_metaqa.py --mode eval \
    --kb "$KB" --qa "$TEST" --only-same-role-2hop --max-eval 60 \
    --model "$MODEL" --adapter runs/dapo_budget/ckpt_step_60 \
    --max-new-tokens 192 --token-budget "$B" --length-penalty 0.15 \
    --grounding-weight 0.25 --out "runs/dapo_budget_eval_${B}"
done

echo "=== ALL PLAN D (1-EP SFT + DAPO DYNAMIC SAMPLING GRPO) EXPERIMENTS COMPLETED! ==="
