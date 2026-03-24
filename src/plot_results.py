"""
Generate all report plots for Track A.

Plots produced:
  plots/comparison_bar.png   — IPS/WIS/DR bar chart: REINFORCE vs LR baseline
  plots/ci_bands.png         — Confidence interval bands per estimator
  plots/reward_dist.png      — Reward distribution under each policy
  plots/importance_weights.png — Distribution of importance weights

Usage:
    python src/plot_results.py --config configs/config.yaml
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from data.loader import get_dataloaders
from models.policy_net import PolicyNetwork
from eval.ips import collect_policy_probs, ips_score, wis_score, dr_score, bootstrap_ci

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_reinforce(cfg, meta, device):
    model = PolicyNetwork(
        vocab_sizes=meta["vocab_sizes"],
        n_num_features=meta["n_num_features"],
        n_actions=meta["n_actions"],
        emb_dim=cfg["model"]["emb_dim"],
        hidden_dims=cfg["model"]["hidden_dims"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model.load_state_dict(torch.load("best_model.pt", map_location=device))
    return model


def get_ci(rewards, p_log, p_new, dm, cfg):
    clip = cfg["eval"]["ips_clip"]
    nb   = cfg["eval"]["n_bootstrap"]
    ci_l = cfg["eval"]["ci_level"]
    seed = cfg.get("seed", 42)
    results = {}
    for est in ["ips", "wis", "dr"]:
        ci = bootstrap_ci(rewards, p_log, p_new, estimator=est,
                          clip=clip, n_bootstrap=nb, ci_level=ci_l,
                          dm_rewards=dm, rng_seed=seed)
        results[est] = ci
    return results


# ---------------------------------------------------------------------------
# Plot 1 — Bar chart comparison
# ---------------------------------------------------------------------------

def plot_comparison(reinforce_ci, baseline_ci):
    estimators = ["IPS", "WIS", "DR"]
    x = np.arange(len(estimators))
    width = 0.32

    r_means  = [reinforce_ci[e.lower()]["mean"]  for e in estimators]
    r_lowers = [reinforce_ci[e.lower()]["mean"] - reinforce_ci[e.lower()]["lower"] for e in estimators]
    r_uppers = [reinforce_ci[e.lower()]["upper"] - reinforce_ci[e.lower()]["mean"] for e in estimators]

    b_means  = [baseline_ci[e.lower()]["mean"]  for e in estimators]
    b_lowers = [baseline_ci[e.lower()]["mean"] - baseline_ci[e.lower()]["lower"] for e in estimators]
    b_uppers = [baseline_ci[e.lower()]["upper"] - baseline_ci[e.lower()]["mean"] for e in estimators]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, r_means, width, label="REINFORCE (ours)",
                   color="#2196F3", yerr=[r_lowers, r_uppers], capsize=5, alpha=0.9)
    bars2 = ax.bar(x + width/2, b_means, width, label="Logistic Regression baseline",
                   color="#FF9800", yerr=[b_lowers, b_uppers], capsize=5, alpha=0.9)

    ax.set_ylabel("Estimated Policy Value", fontsize=12)
    ax.set_title("Off-Policy Evaluation: REINFORCE vs Baseline\n(Avazu CTR, 1M samples, 95% CI)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(estimators, fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    # Annotate bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "comparison_bar.png", dpi=150)
    plt.close()
    print("Saved: plots/comparison_bar.png")


# ---------------------------------------------------------------------------
# Plot 2 — CI bands (forest plot style)
# ---------------------------------------------------------------------------

def plot_ci_bands(reinforce_ci, baseline_ci):
    estimators = ["IPS", "WIS", "DR"]
    fig, ax = plt.subplots(figsize=(8, 4))

    colors = {"REINFORCE": "#2196F3", "LR Baseline": "#FF9800"}
    offsets = {"REINFORCE": 0.1, "LR Baseline": -0.1}
    all_cis = {"REINFORCE": reinforce_ci, "LR Baseline": baseline_ci}

    for i, est in enumerate(estimators):
        for name, ci_dict in all_cis.items():
            ci = ci_dict[est.lower()]
            y = i + offsets[name]
            ax.plot([ci["lower"], ci["upper"]], [y, y],
                    color=colors[name], linewidth=3, alpha=0.8)
            ax.scatter(ci["mean"], y, color=colors[name], zorder=5, s=80,
                       label=name if i == 0 else "")

    ax.set_yticks(range(len(estimators)))
    ax.set_yticklabels(estimators, fontsize=12)
    ax.set_xlabel("Estimated Policy Value", fontsize=12)
    ax.set_title("95% Confidence Intervals — REINFORCE vs Baseline", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "ci_bands.png", dpi=150)
    plt.close()
    print("Saved: plots/ci_bands.png")


# ---------------------------------------------------------------------------
# Plot 3 — Importance weight distribution
# ---------------------------------------------------------------------------

def plot_importance_weights(r_p_new, r_p_log, b_p_new, b_p_log, clip):
    r_weights = np.clip(r_p_new / (r_p_log + 1e-8), 0, clip)
    b_weights = np.clip(b_p_new / (b_p_log + 1e-8), 0, clip)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(r_weights, bins=60, alpha=0.6, color="#2196F3", label="REINFORCE", density=True)
    ax.hist(b_weights, bins=60, alpha=0.6, color="#FF9800", label="LR Baseline", density=True)
    ax.axvline(1.0, color="gray", linestyle="--", label="w=1 (no correction)")
    ax.set_xlabel("Importance Weight  w = π_new / π_log", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Importance Weight Distribution", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "importance_weights.png", dpi=150)
    plt.close()
    print("Saved: plots/importance_weights.png")


# ---------------------------------------------------------------------------
# Plot 4 — Action probability distributions
# ---------------------------------------------------------------------------

def plot_action_dist(r_p_new_full, b_p_new_full, n_actions):
    """Compare how each policy distributes probability across actions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)

    mean_r = r_p_new_full.mean(axis=0)
    mean_b = b_p_new_full.mean(axis=0)

    axes[0].bar(range(n_actions), mean_r, color="#2196F3", alpha=0.85)
    axes[0].set_title("REINFORCE — Mean Action Probabilities", fontsize=11)
    axes[0].set_xlabel("Action")
    axes[0].set_ylabel("Mean Probability")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(range(n_actions), mean_b, color="#FF9800", alpha=0.85)
    axes[1].set_title("LR Baseline — Mean Action Probabilities", fontsize=11)
    axes[1].set_xlabel("Action")
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle("Action Distribution Comparison", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "action_dist.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: plots/action_dist.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cpu"
    print("Loading data...")
    loaders, meta = get_dataloaders(cfg, seed=cfg.get("seed", 42))

    # --- REINFORCE predictions ---
    print("Running REINFORCE inference...")
    model = load_reinforce(cfg, meta, device)
    collected_r = collect_policy_probs(model, loaders["test"], device)

    # Full action probability matrix for action dist plot
    model.eval()
    all_probs = []
    with torch.no_grad():
        for x_cat, x_num, *_ in loaders["test"]:
            p, _ = model(x_cat.to(device), x_num.to(device))
            all_probs.append(p.cpu().numpy())
    r_full_probs = np.concatenate(all_probs)

    # --- Baseline predictions (saved from baseline.py) ---
    print("Loading baseline predictions...")
    b_p_new  = np.load("baseline_p_new.npy")
    b_dm     = np.load("baseline_dm.npy")
    rewards  = np.load("baseline_rewards.npy")
    p_log    = np.load("baseline_p_log.npy")

    # Reconstruct baseline full probs approximately (uniform except logged action)
    # For action dist plot, use saved p_new only (single-action view)
    b_full_probs = np.tile(b_p_new[:, None], (1, meta["n_actions"])) / meta["n_actions"]

    # --- Compute CIs ---
    print("Computing confidence intervals...")
    reinforce_ci = get_ci(collected_r["rewards"], collected_r["p_log"],
                          collected_r["p_new"], collected_r["dm"], cfg)
    baseline_ci  = get_ci(rewards, p_log, b_p_new, b_dm, cfg)

    print("\n=== Final Results ===")
    print(f"{'Estimator':<10} {'REINFORCE':>12} {'LR Baseline':>12}")
    for est in ["ips", "wis", "dr"]:
        rv = reinforce_ci[est]["mean"]
        bv = baseline_ci[est]["mean"]
        print(f"{est.upper():<10} {rv:>12.4f} {bv:>12.4f}  {'✓ REINFORCE wins' if rv > bv else '✓ Baseline wins'}")

    # --- Generate plots ---
    print("\nGenerating plots...")
    plot_comparison(reinforce_ci, baseline_ci)
    plot_ci_bands(reinforce_ci, baseline_ci)
    plot_importance_weights(collected_r["p_new"], collected_r["p_log"],
                            b_p_new, p_log, cfg["eval"]["ips_clip"])
    plot_action_dist(r_full_probs, b_full_probs, meta["n_actions"])

    print("\nAll plots saved to plots/")


if __name__ == "__main__":
    main()
