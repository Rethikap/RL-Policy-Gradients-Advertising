"""
Ablation study for Track A — REINFORCE components.

Since the policy converges to a near-deterministic strategy (common in
offline bandits with sparse rewards), WIS is not sensitive enough to
differentiate ablation conditions. Instead, we compare training dynamics:
  - Policy entropy over epochs   (does ent bonus keep the policy exploratory?)
  - Gradient norms               (does clipping prevent instability?)
  - PG loss convergence          (does the baseline reduce variance / speed up?)

Conditions:
  1. Full model          (all components)
  2. No entropy bonus    (ent_coef = 0)
  3. No value baseline   (val_coef = 0, advantage = reward directly)
  4. No gradient clipping (max_grad_norm = 1e9)

Usage:
    python src/ablation.py --config configs/config.yaml
"""

import argparse
import copy
import random
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from data.loader import get_dataloaders
from models.policy_net import PolicyNetwork
from eval.ips import collect_policy_probs, wis_score, bootstrap_ci


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_and_track(cfg, meta, loaders, condition_overrides, seed, device):
    """Train REINFORCE, recording per-epoch metrics."""
    set_seed(seed)

    model = PolicyNetwork(
        vocab_sizes=meta["vocab_sizes"],
        n_num_features=meta["n_num_features"],
        n_actions=meta["n_actions"],
        emb_dim=cfg["model"]["emb_dim"],
        hidden_dims=cfg["model"]["hidden_dims"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])

    ent_coef      = condition_overrides.get("ent_coef",      cfg["train"]["ent_coef"])
    val_coef      = condition_overrides.get("val_coef",      cfg["train"]["val_coef"])
    max_grad_norm = condition_overrides.get("max_grad_norm", cfg["train"]["max_grad_norm"])

    history = {"pg_loss": [], "entropy": [], "grad_norm": [], "val_wis": []}

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        epoch_pg, epoch_ent, epoch_gnorm = [], [], []

        for x_cat, x_num, actions, rewards, p_log in loaders["train"]:
            x_cat   = x_cat.to(device)
            x_num   = x_num.to(device)
            actions = actions.to(device)
            rewards = rewards.to(device)

            log_probs, value = model.get_log_probs(x_cat, x_num)
            rewards_n = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

            # Ablation: no baseline means advantage = raw reward
            if val_coef > 0:
                advantage = rewards_n - value.detach()
                vl = F.mse_loss(value, rewards_n)
            else:
                advantage = rewards_n
                vl = torch.tensor(0.0)

            lp  = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
            pg  = -(lp * advantage).mean()
            ent = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
            loss = pg + val_coef * vl - ent_coef * ent

            optimizer.zero_grad()
            loss.backward()

            # Measure grad norm BEFORE clipping
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5
            epoch_gnorm.append(total_norm)

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            epoch_pg.append(pg.item())
            epoch_ent.append(ent.item())

        # Val WIS
        collected = collect_policy_probs(model, loaders["val"], device)
        wis = wis_score(collected["rewards"], collected["p_log"], collected["p_new"],
                        clip=cfg["eval"]["ips_clip"])

        history["pg_loss"].append(np.mean(epoch_pg))
        history["entropy"].append(np.mean(epoch_ent))
        history["grad_norm"].append(np.mean(epoch_gnorm))
        history["val_wis"].append(wis)

    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed   = cfg.get("seed", 42)
    device = "cpu"

    abl_cfg = copy.deepcopy(cfg)
    abl_cfg["data"]["n_samples"] = 200_000
    abl_cfg["train"]["epochs"]   = 8

    print("Loading data (200k rows, 8 epochs per condition)...")
    loaders, meta = get_dataloaders(abl_cfg, seed=seed)

    conditions = [
        ("Full model",           {}),
        ("No entropy (ent=0)",   {"ent_coef": 0.0}),
        ("No baseline (val=0)",  {"val_coef": 0.0}),
        ("No grad clip",         {"max_grad_norm": 1e9}),
    ]

    all_histories = {}
    for name, overrides in conditions:
        print(f"\nTraining: {name} ...")
        h = train_and_track(abl_cfg, meta, loaders, overrides, seed, device)
        all_histories[name] = h
        print(f"  Final entropy: {h['entropy'][-1]:.4f} | "
              f"Final WIS: {h['val_wis'][-1]:.4f} | "
              f"Mean grad norm: {np.mean(h['grad_norm']):.2f}")

    # -----------------------------------------------------------------------
    # Plot: 2x2 grid of training dynamics
    # -----------------------------------------------------------------------
    epochs = list(range(1, abl_cfg["train"]["epochs"] + 1))
    colors = {"Full model": "#2196F3", "No entropy (ent=0)": "#F44336",
              "No baseline (val=0)": "#FF9800", "No grad clip": "#9C27B0"}
    linestyles = {"Full model": "-", "No entropy (ent=0)": "--",
                  "No baseline (val=0)": "-.", "No grad clip": ":"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = [
        ("entropy",   "Policy Entropy",      axes[0, 0]),
        ("pg_loss",   "Policy Gradient Loss",axes[0, 1]),
        ("grad_norm", "Gradient Norm (pre-clip)", axes[1, 0]),
        ("val_wis",   "Validation WIS",      axes[1, 1]),
    ]

    for metric, title, ax in metrics:
        for name, h in all_histories.items():
            ax.plot(epochs, h[metric], label=name,
                    color=colors[name], linestyle=linestyles[name], linewidth=2)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        if metric == "entropy":
            ax.legend(fontsize=8)

    fig.suptitle("Ablation Study — Training Dynamics\n(Avazu 200k, 8 epochs)", fontsize=12)
    plt.tight_layout()
    plt.savefig("plots/ablation.png", dpi=150)
    plt.close()
    print("\nSaved: plots/ablation.png")

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    print("\n=== Ablation Summary (Final Epoch) ===")
    print(f"{'Condition':<28} {'Entropy':>9} {'Grad Norm':>11} {'Val WIS':>9}")
    full_wis = all_histories["Full model"]["val_wis"][-1]
    for name, h in all_histories.items():
        diff = h["val_wis"][-1] - full_wis
        sign = "+" if diff >= 0 else ""
        print(f"{name:<28} {h['entropy'][-1]:>9.4f} {np.mean(h['grad_norm']):>11.2f} "
              f"{h['val_wis'][-1]:>9.4f} ({sign}{diff:.4f})")


if __name__ == "__main__":
    main()
