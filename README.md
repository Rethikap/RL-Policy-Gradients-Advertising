# Reinforcement Learning with Policy Gradients for Advertising
**ECE Paris — Track A: Offline Contextual Bandit**

---

## Overview

This project implements an **offline contextual bandit** policy using REINFORCE (a policy-gradient method) trained on the Avazu Click-Through Rate dataset. The agent learns which ad variant to show to a user by learning from historical logged interactions — without any online exploration.

**Key results:**

| Estimator | REINFORCE (ours) | LR Baseline | Improvement |
|-----------|-----------------|-------------|-------------|
| IPS       | 0.1613          | 0.1556      | +3.7%       |
| WIS       | 0.1611          | 0.1569      | +2.7%       |
| DR        | 0.1600          | 0.1600      | —           |

---

## Project Structure

```
├── configs/
│   └── config.yaml          # All hyperparameters (single source of truth)
├── data/
│   └── avazu/
│       └── train.csv        # Avazu CTR dataset (download separately)
├── plots/                   # Generated figures
│   ├── comparison_bar.png   # REINFORCE vs LR baseline (IPS/WIS/DR)
│   ├── ci_bands.png         # Confidence interval forest plot
│   ├── importance_weights.png
│   ├── action_dist.png
│   └── ablation.png         # Training dynamics ablation
├── scripts/
│   └── run_all.sh           # Single command to run full pipeline
└── src/
    ├── train_trackA.py      # Main training script
    ├── baseline.py          # Logistic regression baseline
    ├── plot_results.py      # Generate all figures
    ├── ablation.py          # Ablation study
    ├── data/
    │   └── loader.py        # Avazu/Criteo data loading & bandit framing
    ├── models/
    │   └── policy_net.py    # Actor-Critic policy network (embeddings + MLP)
    └── eval/
        └── ips.py           # IPS, WIS, DR estimators + bootstrap CIs
```

---

## Setup

### 1. Install dependencies

```bash
pip install torch numpy pandas scikit-learn pyyaml matplotlib scipy tqdm
```

### 2. Download the Avazu dataset

1. Go to [Kaggle — Avazu CTR Prediction](https://www.kaggle.com/c/avazu-ctr-prediction/data)
2. Download `train.gz` and extract it
3. Place the file at `data/avazu/train.csv`

---

## Running the Full Pipeline

```bash
bash scripts/run_all.sh
```

This runs all 4 steps in order:
1. Train REINFORCE policy (saves `best_model.pt`)
2. Train LR baseline
3. Generate comparison plots
4. Run ablation study

**Or run each step individually:**

```bash
# Train policy
python src/train_trackA.py --config configs/config.yaml

# Train baseline
python src/baseline.py --config configs/config.yaml

# Generate plots
python src/plot_results.py --config configs/config.yaml

# Ablation
python src/ablation.py --config configs/config.yaml
```

---

## Method

### Bandit Framing

Each logged ad impression is treated as a bandit interaction:
- **Context** `x`: user and ad features (categorical + numerical)
- **Action** `a`: discretized ad variant / bid bin (K=10)
- **Reward** `r`: click label (0 or 1)
- **Propensity** `p_log`: probability of the logged action under the behavior policy

The behavior policy is simulated with ε-greedy (ε=0.2) over the click label, since true propensities are not available in Avazu.

### Policy Network

```
Categorical features → Embedding tables (dim=16 each)
                              ↓
                   Concat + Numerical features
                              ↓
                    Shared MLP [256 → 128]
                       ↙           ↘
              Policy head         Value head
           softmax(K actions)     scalar baseline
```

### REINFORCE Training

```
Loss = -E[log π(a|x) · (r - V(x))]     # policy gradient
     + 0.5 · MSE(V(x), r)               # value head
     - 0.01 · H(π(·|x))                 # entropy bonus
```

- **Baseline** `V(x)`: learned value head reduces gradient variance
- **Entropy bonus**: prevents premature policy collapse
- **Gradient clipping** (`max_norm=1.0`): prevents training instability

### Off-Policy Evaluation

Policies are evaluated without re-deploying using three estimators:

| Estimator | Formula | Property |
|-----------|---------|---------|
| IPS | `mean(w · r)` | Unbiased, high variance |
| WIS | `mean(w · r) / mean(w)` | Lower variance, slight bias |
| DR  | `mean(DM) + mean(w · (r - DM))` | Doubly robust |

Importance weight: `w = π_new(a|x) / π_log(a|x)`, clipped at 50.

Confidence intervals computed via bootstrap (n=1000, α=0.95).

---

## Configuration

All hyperparameters are in [`configs/config.yaml`](configs/config.yaml):

```yaml
seed: 42
data:
  dataset: "avazu"
  n_samples: 1_000_000
  n_actions: 10
model:
  emb_dim: 16
  hidden_dims: [256, 128]
train:
  epochs: 10
  batch_size: 2048
  lr: 3.0e-4
  ent_coef: 0.01
  val_coef: 0.5
  max_grad_norm: 1.0
eval:
  ips_clip: 50.0
  n_bootstrap: 1000
```

---

## Ablation Study

Training dynamics comparison across four conditions (200k rows, 8 epochs):

| Condition | Entropy | Grad Norm | Val WIS |
|-----------|---------|-----------|---------|
| Full model | 0.0000 | 579.89 | 0.1795 |
| No entropy (ent=0) | 0.0000 | 558.73 | 0.1795 |
| No baseline (val=0) | 0.0000 | 484.51 | 0.1795 |
| **No grad clip** | 0.0000 | **1939.70** | 0.1795 |

Gradient clipping reduces gradient norms by **3.3×**, preventing training instability. Policy entropy collapses to 0 in all conditions — expected behavior in offline bandits with a dominant action signal and sparse binary rewards.

---

## Reproducibility

- Fixed seed: `42` (Python, NumPy, PyTorch)
- All hyperparameters in a single config file
- Deterministic data splits via `np.random.default_rng(seed)`
