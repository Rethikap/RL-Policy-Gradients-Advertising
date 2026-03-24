"""
Policy network for offline contextual bandit (Track A).

Architecture:
  1. Embedding layer  : one embedding table per categorical feature
  2. Shared MLP trunk : processes concat(embeddings, numerical features)
  3. Policy head      : softmax over K actions  -> action probabilities
  4. Value head       : scalar                  -> state-value estimate (baseline)

The value head is used as the REINFORCE baseline to reduce gradient variance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyNetwork(nn.Module):
    """
    Actor-Critic style network for contextual bandit.

    Parameters
    ----------
    vocab_sizes   : list[int]  — number of unique values for each categorical feature
    n_num_features: int        — number of numerical (float) features
    n_actions     : int        — number of discrete actions (K)
    emb_dim       : int        — embedding dimension for each categorical
    hidden_dims   : list[int]  — sizes of hidden layers in the shared MLP
    dropout       : float      — dropout rate applied after each hidden layer
    """

    def __init__(
        self,
        vocab_sizes: list,
        n_num_features: int,
        n_actions: int,
        emb_dim: int = 16,
        hidden_dims: list = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]

        # ------------------------------------------------------------------
        # 1. Embedding tables — one per categorical column
        # ------------------------------------------------------------------
        # Each categorical feature (e.g. site_id) has thousands of unique
        # values. Instead of one-hot encoding (huge & sparse), we learn a
        # dense vector of size emb_dim for each value.
        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            for vocab_size in vocab_sizes
        ])

        # ------------------------------------------------------------------
        # 2. Shared MLP trunk
        # ------------------------------------------------------------------
        # Input size = all embeddings concatenated + numerical features
        input_dim = len(vocab_sizes) * emb_dim + n_num_features

        layers = []
        in_dim = input_dim
        for out_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = out_dim
        self.trunk = nn.Sequential(*layers)

        # ------------------------------------------------------------------
        # 3. Policy head — outputs logits over K actions
        # ------------------------------------------------------------------
        self.policy_head = nn.Linear(in_dim, n_actions)

        # ------------------------------------------------------------------
        # 4. Value head — outputs a single scalar (baseline)
        # ------------------------------------------------------------------
        self.value_head = nn.Linear(in_dim, 1)

        # Weight initialisation
        self._init_weights()

    def _init_weights(self):
        """Xavier init for linear layers, small uniform for embeddings."""
        for emb in self.embeddings:
            nn.init.uniform_(emb.weight, -0.05, 0.05)
            with torch.no_grad():
                emb.weight[0].zero_()  # padding_idx stays zero

        for module in self.trunk.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        nn.init.xavier_uniform_(self.policy_head.weight)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.xavier_uniform_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor):
        """
        Parameters
        ----------
        x_cat : LongTensor  [batch, n_cat]   — categorical feature indices
        x_num : FloatTensor [batch, n_num]   — normalised numerical features

        Returns
        -------
        action_probs : FloatTensor [batch, n_actions]  — softmax probabilities
        state_value  : FloatTensor [batch]             — value estimate
        """
        # Embed each categorical column and concatenate
        emb_list = [
            self.embeddings[i](x_cat[:, i])   # [batch, emb_dim]
            for i in range(x_cat.shape[1])
        ]
        x = torch.cat(emb_list + [x_num], dim=1)  # [batch, input_dim]

        # Shared trunk
        features = self.trunk(x)               # [batch, hidden_dims[-1]]

        # Policy head
        logits = self.policy_head(features)    # [batch, n_actions]
        action_probs = F.softmax(logits, dim=-1)

        # Value head
        state_value = self.value_head(features).squeeze(-1)  # [batch]

        return action_probs, state_value

    def get_log_probs(self, x_cat: torch.Tensor, x_num: torch.Tensor):
        """Convenience: returns log-probabilities (used during training)."""
        emb_list = [self.embeddings[i](x_cat[:, i]) for i in range(x_cat.shape[1])]
        x = torch.cat(emb_list + [x_num], dim=1)
        features = self.trunk(x)
        logits = self.policy_head(features)
        return F.log_softmax(logits, dim=-1), self.value_head(features).squeeze(-1)
