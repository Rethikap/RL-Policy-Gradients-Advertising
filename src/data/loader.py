"""
Data loading and preprocessing for Avazu CTR and Criteo Display Ads.

Bandit framing:
  - Context x  : user/ad features
  - Action a   : discretized ad variant / bid bin (0 .. K-1)
  - Reward r   : click label (0 or 1)
  - Propensity p_log: probability of the logged action under behavior policy
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Avazu column specs
# ---------------------------------------------------------------------------

AVAZU_LABEL = "click"
AVAZU_CAT_COLS = [
    "C1", "banner_pos", "site_id", "site_domain", "site_category",
    "app_id", "app_domain", "app_category", "device_id", "device_ip",
    "device_model", "device_type", "device_conn_type",
    "C14", "C15", "C16", "C17", "C18", "C19", "C20", "C21",
]
AVAZU_NUM_COLS = []  # Avazu has no raw numerical features besides the hour

# ---------------------------------------------------------------------------
# Criteo column specs
# ---------------------------------------------------------------------------

CRITEO_LABEL = "label"
CRITEO_NUM_COLS = [f"I{i}" for i in range(1, 14)]
CRITEO_CAT_COLS = [f"C{i}" for i in range(1, 27)]


# ---------------------------------------------------------------------------
# Vocabulary builder
# ---------------------------------------------------------------------------

def build_vocab(series: pd.Series, max_size: int = 50_000) -> dict:
    """Map categorical values to integer indices (0=unknown/pad)."""
    counts = series.value_counts()
    top = counts.iloc[:max_size].index.tolist()
    return {v: i + 1 for i, v in enumerate(top)}  # 0 reserved for OOV


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class BanditDataset(Dataset):
    """
    Contextual bandit dataset.

    Each sample:
      x_cat  : LongTensor [n_cat]   categorical feature indices
      x_num  : FloatTensor [n_num]  normalized numerical features
      action : LongTensor []        logged action (ad/bid bin)
      reward : FloatTensor []       click label
      p_log  : FloatTensor []       behavior policy propensity
    """

    def __init__(
        self,
        x_cat: np.ndarray,
        x_num: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        p_log: np.ndarray,
    ):
        self.x_cat = torch.from_numpy(x_cat).long()
        self.x_num = torch.from_numpy(x_num).float()
        self.actions = torch.from_numpy(actions).long()
        self.rewards = torch.from_numpy(rewards).float()
        self.p_log = torch.from_numpy(p_log).float()

    def __len__(self):
        return len(self.rewards)

    def __getitem__(self, idx):
        return (
            self.x_cat[idx],
            self.x_num[idx],
            self.actions[idx],
            self.rewards[idx],
            self.p_log[idx],
        )


# ---------------------------------------------------------------------------
# Behavior policy simulation
# ---------------------------------------------------------------------------

def simulate_behavior_policy(
    labels: np.ndarray, n_actions: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate a logging (behavior) policy when true propensities are unavailable.

    Strategy: epsilon-greedy over the true label.
    Action 1 = 'show ad' (aligned with click=1), action 0 = 'no ad'.
    For K > 2 actions we spread uniformly across {0,..,K-1}.

    Returns
    -------
    actions  : int array [N]  logged actions
    p_log    : float array [N] propensity of the logged action
    """
    eps = 0.2  # exploration probability
    N = len(labels)
    actions = np.zeros(N, dtype=np.int64)
    p_log = np.zeros(N, dtype=np.float32)

    greedy_action = np.clip(labels, 0, n_actions - 1).astype(np.int64)
    random_actions = rng.integers(0, n_actions, size=N).astype(np.int64)
    use_random = rng.random(N) < eps

    actions = np.where(use_random, random_actions, greedy_action)
    # propensity: eps/K for random, (1-eps) + eps/K for greedy
    p_greedy = (1.0 - eps) + eps / n_actions
    p_random = eps / n_actions
    p_log = np.where(actions == greedy_action, p_greedy, p_random).astype(np.float32)

    return actions, p_log


# ---------------------------------------------------------------------------
# Avazu loader
# ---------------------------------------------------------------------------

def load_avazu(
    path: str,
    n_samples: int,
    n_actions: int,
    seed: int,
) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    p = Path(path)

    # Support .csv or directory with train.csv
    if p.is_dir():
        p = p / "train.csv"
    if not p.exists():
        p = Path(path)  # try as-is

    print(f"Loading Avazu from {p} ...")
    df = pd.read_csv(
        p,
        nrows=int(n_samples * 1.1),  # read slightly more, then subsample
        dtype=str,
    )
    df[AVAZU_LABEL] = df[AVAZU_LABEL].astype(int)

    # Subsample
    if len(df) > n_samples:
        df = df.sample(n=n_samples, random_state=seed).reset_index(drop=True)

    # Build vocabs
    vocabs = {}
    for col in AVAZU_CAT_COLS:
        if col in df.columns:
            vocabs[col] = build_vocab(df[col])
        else:
            vocabs[col] = {}

    return vocabs, df


def preprocess_avazu(
    df: pd.DataFrame,
    vocabs: dict,
    n_actions: int,
    seed: int,
) -> BanditDataset:
    rng = np.random.default_rng(seed)

    cat_cols = [c for c in AVAZU_CAT_COLS if c in df.columns]
    x_cat = np.zeros((len(df), len(cat_cols)), dtype=np.int64)
    for i, col in enumerate(cat_cols):
        vocab = vocabs[col]
        x_cat[:, i] = df[col].map(lambda v, v2=vocab: v2.get(v, 0)).to_numpy()

    x_num = np.zeros((len(df), 1), dtype=np.float32)  # placeholder (no raw nums)

    labels = df[AVAZU_LABEL].to_numpy()
    actions, p_log = simulate_behavior_policy(labels, n_actions, rng)
    rewards = labels.astype(np.float32)

    return BanditDataset(x_cat, x_num, actions, rewards, p_log)


# ---------------------------------------------------------------------------
# Criteo loader
# ---------------------------------------------------------------------------

def load_criteo(
    path: str,
    n_samples: int,
    n_actions: int,
    seed: int,
) -> tuple[dict, dict, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    p = Path(path)
    if p.is_dir():
        candidates = list(p.glob("*.tsv")) + list(p.glob("*.txt")) + list(p.glob("train.*"))
        p = candidates[0] if candidates else p / "train.txt"

    print(f"Loading Criteo from {p} ...")
    all_cols = [CRITEO_LABEL] + CRITEO_NUM_COLS + CRITEO_CAT_COLS
    df = pd.read_csv(
        p,
        sep="\t",
        header=None,
        names=all_cols,
        nrows=int(n_samples * 1.1),
        dtype=str,
    )
    df[CRITEO_LABEL] = df[CRITEO_LABEL].astype(float).astype(int)
    for col in CRITEO_NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if len(df) > n_samples:
        df = df.sample(n=n_samples, random_state=seed).reset_index(drop=True)

    vocabs = {}
    for col in CRITEO_CAT_COLS:
        vocabs[col] = build_vocab(df[col].fillna("__nan__"))

    # Fit num stats for normalization
    num_stats = {}
    for col in CRITEO_NUM_COLS:
        mu = df[col].mean()
        sigma = df[col].std() + 1e-8
        num_stats[col] = (mu, sigma)

    return vocabs, num_stats, df


def preprocess_criteo(
    df: pd.DataFrame,
    vocabs: dict,
    num_stats: dict,
    n_actions: int,
    seed: int,
) -> BanditDataset:
    rng = np.random.default_rng(seed)

    x_cat = np.zeros((len(df), len(CRITEO_CAT_COLS)), dtype=np.int64)
    for i, col in enumerate(CRITEO_CAT_COLS):
        vocab = vocabs[col]
        x_cat[:, i] = df[col].fillna("__nan__").map(lambda v, v2=vocab: v2.get(v, 0)).to_numpy()

    x_num = np.zeros((len(df), len(CRITEO_NUM_COLS)), dtype=np.float32)
    for i, col in enumerate(CRITEO_NUM_COLS):
        mu, sigma = num_stats[col]
        x_num[:, i] = ((df[col].to_numpy() - mu) / sigma).astype(np.float32)

    labels = df[CRITEO_LABEL].to_numpy()
    actions, p_log = simulate_behavior_policy(labels, n_actions, rng)
    rewards = labels.astype(np.float32)

    return BanditDataset(x_cat, x_num, actions, rewards, p_log)


# ---------------------------------------------------------------------------
# Train / val / test split
# ---------------------------------------------------------------------------

def split_dataset(
    dataset: BanditDataset,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> tuple[BanditDataset, BanditDataset, BanditDataset]:
    N = len(dataset)
    idx = np.arange(N)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    n_test = int(N * test_frac)
    n_val = int(N * val_frac)
    test_idx = idx[:n_test]
    val_idx = idx[n_test: n_test + n_val]
    train_idx = idx[n_test + n_val:]

    def subset(indices):
        return BanditDataset(
            dataset.x_cat[indices].numpy(),
            dataset.x_num[indices].numpy(),
            dataset.actions[indices].numpy(),
            dataset.rewards[indices].numpy(),
            dataset.p_log[indices].numpy(),
        )

    return subset(train_idx), subset(val_idx), subset(test_idx)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_dataloaders(cfg: dict, seed: int):
    """
    Build train/val/test DataLoaders from config dict.

    Returns
    -------
    loaders : dict with keys 'train', 'val', 'test'
    meta    : dict with 'n_cat_features', 'vocab_sizes', 'n_num_features', 'n_actions'
    """
    dataset_name = cfg["data"]["dataset"].lower()
    n_actions = cfg["data"]["n_actions"]
    path = cfg["data"]["data_path"]
    n_samples = cfg["data"]["n_samples"]
    val_frac = cfg["data"]["val_fraction"]
    test_frac = cfg["data"]["test_fraction"]
    batch_size = cfg["train"]["batch_size"]

    if dataset_name == "avazu":
        vocabs, df = load_avazu(path, n_samples, n_actions, seed)
        full_ds = preprocess_avazu(df, vocabs, n_actions, seed)
        cat_cols = [c for c in AVAZU_CAT_COLS if c in df.columns]
        vocab_sizes = [max(vocabs[c].values(), default=0) + 2 for c in cat_cols]
        n_num = 1

    elif dataset_name == "criteo":
        vocabs, num_stats, df = load_criteo(path, n_samples, n_actions, seed)
        full_ds = preprocess_criteo(df, vocabs, num_stats, n_actions, seed)
        vocab_sizes = [max(vocabs[c].values(), default=0) + 2 for c in CRITEO_CAT_COLS]
        n_num = len(CRITEO_NUM_COLS)

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_ds, val_ds, test_ds = split_dataset(full_ds, val_frac, test_frac, seed)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=0, pin_memory=True),
        "val":   DataLoader(val_ds, batch_size=batch_size * 4, shuffle=False,
                            num_workers=0, pin_memory=True),
        "test":  DataLoader(test_ds, batch_size=batch_size * 4, shuffle=False,
                            num_workers=0, pin_memory=True),
    }
    meta = {
        "n_cat_features": len(vocab_sizes),
        "vocab_sizes": vocab_sizes,
        "n_num_features": n_num,
        "n_actions": n_actions,
    }
    return loaders, meta
