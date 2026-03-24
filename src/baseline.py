"""
Logistic Regression softmax baseline for Track A comparison.

Trains a multinomial logistic regression on the same bandit data,
then evaluates with IPS / WIS / DR so results are directly comparable
to the REINFORCE policy.

Usage:
    python src/baseline.py --config configs/config.yaml
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).parent))

from data.loader import get_dataloaders
from eval.ips import ips_score, wis_score, dr_score, bootstrap_ci


def collect_arrays(loader):
    """Flatten a DataLoader into numpy arrays."""
    x_cat_list, x_num_list, actions_list, rewards_list, p_log_list = [], [], [], [], []
    for x_cat, x_num, actions, rewards, p_log in loader:
        x_cat_list.append(x_cat.numpy())
        x_num_list.append(x_num.numpy())
        actions_list.append(actions.numpy())
        rewards_list.append(rewards.numpy())
        p_log_list.append(p_log.numpy())
    return (
        np.concatenate(x_cat_list),
        np.concatenate(x_num_list),
        np.concatenate(actions_list),
        np.concatenate(rewards_list),
        np.concatenate(p_log_list),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print("Loading data...")
    loaders, meta = get_dataloaders(cfg, seed=cfg.get("seed", 42))

    print("Collecting arrays...")
    x_cat_tr, x_num_tr, a_tr, r_tr, p_tr = collect_arrays(loaders["train"])
    x_cat_te, x_num_te, a_te, r_te, p_te = collect_arrays(loaders["test"])

    # Combine cat + num features into one matrix
    X_train = np.hstack([x_cat_tr, x_num_tr])
    X_test  = np.hstack([x_cat_te, x_num_te])

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Logistic Regression (multinomial = softmax over K actions)
    print("Training Logistic Regression baseline...")
    lr = LogisticRegression(
        multi_class="multinomial",
        solver="lbfgs",
        max_iter=200,
        C=1.0,
        random_state=cfg.get("seed", 42),
    )
    lr.fit(X_train, a_tr)

    # Get probability of each action for test set
    probs = lr.predict_proba(X_test)          # [N, K]
    n_actions = cfg["data"]["n_actions"]

    # Make sure columns match action indices
    classes = lr.classes_
    full_probs = np.zeros((len(X_test), n_actions), dtype=np.float32)
    for i, c in enumerate(classes):
        full_probs[:, c] = probs[:, i]

    # p_new = prob assigned to logged action
    p_new = full_probs[np.arange(len(a_te)), a_te]
    dm    = (full_probs * r_te[:, None]).sum(axis=1)  # direct model estimate

    clip = cfg["eval"]["ips_clip"]

    print("\n--- Baseline (Logistic Regression) Test Evaluation ---")
    for est in ["ips", "wis", "dr"]:
        ci = bootstrap_ci(
            r_te, p_te, p_new,
            estimator=est,
            clip=clip,
            n_bootstrap=cfg["eval"]["n_bootstrap"],
            ci_level=cfg["eval"]["ci_level"],
            dm_rewards=dm,
            rng_seed=cfg.get("seed", 42),
        )
        print(f"  {est.upper():3s}: {ci['mean']:.4f}  95% CI [{ci['lower']:.4f}, {ci['upper']:.4f}]")

    # Save for plotting
    np.save("baseline_p_new.npy", p_new)
    np.save("baseline_rewards.npy", r_te)
    np.save("baseline_p_log.npy", p_te)
    np.save("baseline_dm.npy", dm)
    print("\nBaseline arrays saved for plotting.")


if __name__ == "__main__":
    main()
