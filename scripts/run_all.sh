#!/usr/bin/env bash
# ============================================================
# Track A — Full Pipeline (single command)
# Usage: bash scripts/run_all.sh [config path]
# ============================================================
set -e

CONFIG=${1:-configs/config.yaml}
echo "============================================"
echo " Track A: Offline Contextual Bandit"
echo " Config : $CONFIG"
echo "============================================"

# 1. Train REINFORCE policy
echo ""
echo "[1/4] Training REINFORCE policy..."
python src/train_trackA.py --config "$CONFIG"

# 2. Train logistic regression baseline
echo ""
echo "[2/4] Training LR baseline..."
python src/baseline.py --config "$CONFIG"

# 3. Generate comparison plots
echo ""
echo "[3/4] Generating plots..."
python src/plot_results.py --config "$CONFIG"

# 4. Run ablation study
echo ""
echo "[4/4] Running ablation study..."
python src/ablation.py --config "$CONFIG"

echo ""
echo "============================================"
echo " Done! Outputs:"
echo "   best_model.pt        — trained policy"
echo "   plots/               — all figures"
echo "============================================"
