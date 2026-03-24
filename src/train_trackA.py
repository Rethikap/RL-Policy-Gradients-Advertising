"""
Track A — REINFORCE with learned baseline (value head) + entropy bonus.

Usage:
    python src/train_trackA.py --config configs/config.yaml
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from data.loader import get_dataloaders
from models.policy_net import PolicyNetwork
from eval.ips import collect_policy_probs, ips_score, wis_score, dr_score, bootstrap_ci


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# One training epoch
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, cfg, device):
    model.train()
    train_cfg = cfg["train"]
    ent_coef = train_cfg["ent_coef"]
    val_coef = train_cfg["val_coef"]
    max_grad_norm = train_cfg["max_grad_norm"]
    reward_normalize = train_cfg.get("reward_normalize", True)

    total_loss = 0.0
    total_pg_loss = 0.0
    total_val_loss = 0.0
    total_ent = 0.0
    n_batches = 0

    for x_cat, x_num, actions, rewards, p_log in loader:
        x_cat    = x_cat.to(device)
        x_num    = x_num.to(device)
        actions  = actions.to(device)
        rewards  = rewards.to(device)

        # ---------------------------------------------------------------
        # Forward pass
        # ---------------------------------------------------------------
        log_probs, state_value = model.get_log_probs(x_cat, x_num)
        # log_probs : [B, K], state_value : [B]

        # ---------------------------------------------------------------
        # Advantage = reward - baseline
        # ---------------------------------------------------------------
        if reward_normalize:
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        advantage = (rewards - state_value.detach())   # stop-gradient on baseline

        # ---------------------------------------------------------------
        # Policy-gradient loss (REINFORCE)
        # log_prob of the action actually taken, weighted by advantage
        # ---------------------------------------------------------------
        log_prob_taken = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)  # [B]
        pg_loss = -(log_prob_taken * advantage).mean()

        # ---------------------------------------------------------------
        # Value loss — MSE between predicted value and actual reward
        # ---------------------------------------------------------------
        val_loss = F.mse_loss(state_value, rewards)

        # ---------------------------------------------------------------
        # Entropy bonus — encourages exploration
        # H = -sum(pi * log_pi)
        # ---------------------------------------------------------------
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1).mean()

        # ---------------------------------------------------------------
        # Total loss
        # ---------------------------------------------------------------
        loss = pg_loss + val_coef * val_loss - ent_coef * entropy

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss    += loss.item()
        total_pg_loss += pg_loss.item()
        total_val_loss += val_loss.item()
        total_ent     += entropy.item()
        n_batches     += 1

    return {
        "loss":     total_loss     / n_batches,
        "pg_loss":  total_pg_loss  / n_batches,
        "val_loss": total_val_loss / n_batches,
        "entropy":  total_ent      / n_batches,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, cfg, device):
    collected = collect_policy_probs(model, loader, device)
    clip = cfg["eval"]["ips_clip"]

    ips = ips_score(collected["rewards"], collected["p_log"], collected["p_new"], clip)
    wis = wis_score(collected["rewards"], collected["p_log"], collected["p_new"], clip)
    dr  = dr_score( collected["rewards"], collected["p_log"], collected["p_new"],
                    collected["dm"], clip)
    return {"ips": ips, "wis": wis, "dr": dr}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", 42)
    set_seed(seed)

    # Device
    device_cfg = cfg.get("device", "auto")
    if device_cfg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_cfg
    print(f"Using device: {device}")

    # Data
    print("Loading data...")
    loaders, meta = get_dataloaders(cfg, seed)
    print(f"  n_cat_features : {meta['n_cat_features']}")
    print(f"  n_num_features : {meta['n_num_features']}")
    print(f"  n_actions      : {meta['n_actions']}")
    print(f"  train batches  : {len(loaders['train'])}")

    # Model
    model_cfg = cfg["model"]
    model = PolicyNetwork(
        vocab_sizes=meta["vocab_sizes"],
        n_num_features=meta["n_num_features"],
        n_actions=meta["n_actions"],
        emb_dim=model_cfg["emb_dim"],
        hidden_dims=model_cfg["hidden_dims"],
        dropout=model_cfg["dropout"],
    ).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])

    # Training loop
    best_wis = -float("inf")
    history = []

    print("\nEpoch | Train Loss | PG Loss | Val Loss | Entropy | Val IPS | Val WIS | Val DR")
    print("-" * 85)

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        t0 = time.time()
        train_stats = train_epoch(model, loaders["train"], optimizer, cfg, device)
        val_stats   = evaluate(model, loaders["val"], cfg, device)
        elapsed = time.time() - t0

        row = {**train_stats, **{f"val_{k}": v for k, v in val_stats.items()}, "epoch": epoch}
        history.append(row)

        print(
            f"  {epoch:3d}  | {train_stats['loss']:9.4f} | {train_stats['pg_loss']:7.4f} "
            f"| {train_stats['val_loss']:8.4f} | {train_stats['entropy']:7.4f} "
            f"| {val_stats['ips']:7.4f} | {val_stats['wis']:7.4f} | {val_stats['dr']:6.4f}"
            f"  ({elapsed:.0f}s)"
        )

        # Save best model
        if val_stats["wis"] > best_wis:
            best_wis = val_stats["wis"]
            torch.save(model.state_dict(), "best_model.pt")

    # Final test evaluation with confidence intervals
    print("\n--- Test Set Evaluation ---")
    model.load_state_dict(torch.load("best_model.pt", map_location=device))
    collected = collect_policy_probs(model, loaders["test"], device)

    for est in ["ips", "wis", "dr"]:
        ci = bootstrap_ci(
            collected["rewards"], collected["p_log"], collected["p_new"],
            estimator=est,
            clip=cfg["eval"]["ips_clip"],
            n_bootstrap=cfg["eval"]["n_bootstrap"],
            ci_level=cfg["eval"]["ci_level"],
            dm_rewards=collected["dm"],
        )
        print(f"  {est.upper():3s}: {ci['mean']:.4f}  95% CI [{ci['lower']:.4f}, {ci['upper']:.4f}]")

    print("\nDone. Best model saved to best_model.pt")


if __name__ == "__main__":
    main()
