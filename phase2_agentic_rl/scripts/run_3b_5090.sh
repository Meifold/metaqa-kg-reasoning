#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/metaqa_agentic_rl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset HF_ENDPOINT || true

MODEL="/root/autodl-tmp/models/Qwen2.5-3B-Instruct"
KB="data/kb.txt"
DEV="data/qa_dev.txt"
TEST="data/qa_test.txt"

mkdir -p runs_3b /root/autodl-tmp/models

if [ ! -f "$MODEL/config.json" ]; then
  echo "=== [0/5] Downloading Qwen/Qwen2.5-3B-Instruct via ModelScope ==="
  python -c "from modelscope import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-3B-Instruct', local_dir='$MODEL'))"
fi

echo "=== [1/5] 3B Base Model Multi-Turn Eval (60 test questions) ==="
python train_grpo_metaqa.py --mode eval \
  --kb "$KB" --qa "$TEST" --only-same-role-2hop --max-eval 60 \
  --model "$MODEL" --max-new-tokens 192 --grounding-weight 0.25 --out runs_3b/base_eval

echo "=== [2/5] 3B Light Cold-Start SFT (120 demos, 1 epoch) ==="
python sft_coldstart_metaqa.py \
  --kb "$KB" --qa "$DEV" --model "$MODEL" \
  --num-demos 120 --epochs 1 --lr 1.5e-4 --out runs_3b/sft_1ep

echo "=== [3/5] 3B Eval: 1-Epoch Light SFT ==="
python train_grpo_metaqa.py --mode eval \
  --kb "$KB" --qa "$TEST" --only-same-role-2hop --max-eval 60 \
  --model "$MODEL" --adapter runs_3b/sft_1ep/ckpt_final \
  --max-new-tokens 192 --grounding-weight 0.25 --out runs_3b/sft_1ep_eval

echo "=== [4/5] 3B SFT + DAPO Dynamic-Sampling GRPO (60 effective steps, T=1.15, G=6) ==="
python train_grpo_metaqa.py --mode train \
  --kb "$KB" --qa "$DEV" --only-same-role-2hop \
  --model "$MODEL" --adapter runs_3b/sft_1ep/ckpt_final \
  --steps 60 --group-size 6 --max-new-tokens 192 --lr 1e-5 \
  --temperature 1.15 --grounding-weight 0.25 \
  --dynamic-sampling --max-resample 6 \
  --save-every 30 --out runs_3b/dapo_grpo

echo "=== [5/5] 3B Eval: SFT + DAPO Dynamic-Sampling GRPO ==="
python train_grpo_metaqa.py --mode eval \
  --kb "$KB" --qa "$TEST" --only-same-role-2hop --max-eval 60 \
  --model "$MODEL" --adapter runs_3b/dapo_grpo/ckpt_step_60 \
  --max-new-tokens 192 --grounding-weight 0.25 --out runs_3b/dapo_grpo_eval

echo "=== ALL QWEN2.5-3B SCALING EXPERIMENTS ON RTX 5090 COMPLETED! ==="
