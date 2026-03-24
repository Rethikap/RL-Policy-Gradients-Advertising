"""
Off-policy evaluation estimators.

IPS  (Inverse Propensity Scoring) — unbiased but high variance
WIS  (Weighted IPS)               — biased but lower variance
DR   (Doubly Robust)              — combines IPS with a direct model

All estimators take:
  rewards    : FloatTensor [N]   — observed rewards
  p_log      : FloatTensor [N]   — propensity of logged action under behavior policy
  p_new      : FloatTensor [N]   — probability of logged action under new policy
  dm_rewards : FloatTensor [N]   — direct model reward estimate (for DR only)
"""

import numpy as np
import torch


def _importance_weights(p_new: np.ndarray, p_log: np.ndarray, clip: float) -> np.ndarray:
    """Compute clipped importance weights w = p_new / p_log."""
    w = p_new / (p_log + 1e-8)
    return np.clip(w, 0.0, clip)


def ips_score(
    rewards: np.ndarray,
    p_log: np.ndarray,
    p_new: np.ndarray,
    clip: float = 50.0,
) -> float:
    """Standard IPS estimator: mean(w * r)."""
    w = _importance_weights(p_new, p_log, clip)
    return float(np.mean(w * rewards))


def wis_score(
    rewards: np.ndarray,
    p_log: np.ndarray,
    p_new: np.ndarray,
    clip: float = 50.0,
) -> float:
    """Weighted IPS: mean(w * r) / mean(w)  — self-normalised."""
    w = _importance_weights(p_new, p_log, clip)
    denom = np.mean(w)
    if denom < 1e-8:
        return 0.0
    return float(np.mean(w * rewards) / denom)


def dr_score(
    rewards: np.ndarray,
    p_log: np.ndarray,
    p_new: np.ndarray,
    dm_rewards: np.ndarray,
    clip: float = 50.0,
) -> float:
    """
    Doubly-Robust estimator:
      DR = mean(dm_rewards) + mean(w * (r - dm_rewards))
    Unbiased if either the importance weights OR the direct model is correct.
    """
    w = _importance_weights(p_new, p_log, clip)
    return float(np.mean(dm_rewards) + np.mean(w * (rewards - dm_rewards)))


def bootstrap_ci(
    rewards: np.ndarray,
    p_log: np.ndarray,
    p_new: np.ndarray,
    estimator: str = "wis",
    clip: float = 50.0,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    dm_rewards: np.ndarray = None,
    rng_seed: int = 42,
) -> dict:
    """
    Bootstrap confidence interval for IPS / WIS / DR.

    Returns dict with keys: mean, lower, upper, std
    """
    rng = np.random.default_rng(rng_seed)
    N = len(rewards)
    scores = []

    fn = {"ips": ips_score, "wis": wis_score}.get(estimator)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, N, size=N)
        if estimator == "dr" and dm_rewards is not None:
            s = dr_score(rewards[idx], p_log[idx], p_new[idx], dm_rewards[idx], clip)
        elif fn is not None:
            s = fn(rewards[idx], p_log[idx], p_new[idx], clip)
        else:
            raise ValueError(f"Unknown estimator: {estimator}")
        scores.append(s)

    scores = np.array(scores)
    alpha = 1.0 - ci_level
    lower = float(np.percentile(scores, 100 * alpha / 2))
    upper = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return {"mean": float(np.mean(scores)), "lower": lower, "upper": upper, "std": float(np.std(scores))}


# ---------------------------------------------------------------------------
# Batch helper — collect p_new for logged actions from a policy on a loader
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_policy_probs(model, loader, device: str = "cpu") -> dict:
    """
    Run the policy over a DataLoader and collect:
      - p_new    : probability assigned to the *logged* action
      - rewards  : logged rewards
      - p_log    : logged propensities
      - dm_pred  : direct model reward = sum_a pi(a|x) * r  (expected reward)

    Returns a dict of numpy arrays.
    """
    model.eval()
    all_p_new, all_rewards, all_p_log, all_dm = [], [], [], []

    for x_cat, x_num, actions, rewards, p_log in loader:
        x_cat = x_cat.to(device)
        x_num = x_num.to(device)
        probs, _ = model(x_cat, x_num)           # [B, K]
        probs = probs.cpu().numpy()

        a = actions.numpy()
        p_new = probs[np.arange(len(a)), a]       # prob of logged action
        r = rewards.numpy()
        # Direct model: expected reward assuming r is action-specific
        # (approximation: use the click label for the logged action only)
        dm = (probs * r[:, None]).sum(axis=1)     # [B]

        all_p_new.append(p_new)
        all_rewards.append(r)
        all_p_log.append(p_log.numpy())
        all_dm.append(dm)

    return {
        "p_new":   np.concatenate(all_p_new),
        "rewards": np.concatenate(all_rewards),
        "p_log":   np.concatenate(all_p_log),
        "dm":      np.concatenate(all_dm),
    }
