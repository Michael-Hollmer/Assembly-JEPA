import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaLNTransformerBlock(nn.Module):
    """Transformer block conditioned on an action embedding via Adaptive Layer Normalization (AdaLN-Zero)."""

    def __init__(
        self,
        feature_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.feature_dim = feature_dim

        # Layer normalizations without learnable affine parameters (modulated via AdaLN)
        self.norm1 = nn.LayerNorm(feature_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(feature_dim, elementwise_affine=False)

        # Predicts (scale, shift, residual_gate) for both attention and FFN sub-layers (6 * feature_dim)
        self.ada_ln_proj = nn.Linear(feature_dim, feature_dim * 6)

        self.attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout,
        )

        hidden_dim = int(feature_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
            nn.Dropout(dropout),
        )

        # Zero-initialize modulation projection so each block starts as an identity mapping
        nn.init.zeros_(self.ada_ln_proj.weight)
        nn.init.zeros_(self.ada_ln_proj.bias)

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        """Apply action-conditioned self-attention and feed-forward layers.

        Args:
            x: Token sequence of shape (B, T, feature_dim).
            cond_emb: Action conditioning vector of shape (B, feature_dim).

        Returns:
            Updated token sequence of shape (B, T, feature_dim).
        """
        # Broadcast modulation parameters across the token dimension: (B, 1, 6 * feature_dim)
        ada_params = self.ada_ln_proj(cond_emb).unsqueeze(1)
        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = ada_params.chunk(6, dim=-1)

        # Sub-layer 1: AdaLN-modulated multi-head self-attention
        x_modulated1 = self.norm1(x) * (1 + gamma1) + beta1
        attn_out, _ = self.attn(x_modulated1, x_modulated1, x_modulated1)
        x = x + alpha1 * attn_out

        # Sub-layer 2: AdaLN-modulated feed-forward network
        x_modulated2 = self.norm2(x) * (1 + gamma2) + beta2
        mlp_out = self.mlp(x_modulated2)
        x = x + alpha2 * mlp_out

        return x


class TransformerPredictorAdaLN(nn.Module):
    """Action-conditioned Transformer predictor over ROI patch tokens (Section VI-A.2 & VI-A.5).

    Processes the cropped pre-action ROI patch tokens together with a single
    appended learnable query token. Using relative local positional embeddings
    within the ROI window (rather than global image coordinates) enables
    generalization to unseen control cabinets and assembly positions. The output
    corresponding to the query token predicts the max-pooled post-action ROI
    representation p_{t+1}.
    """

    def __init__(
        self,
        feature_dim: int = 64,
        num_heads: int = 16,
        num_blocks: int = 8,
        window_tokens: int = 25,
        num_actions: int = 7,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.window_tokens = window_tokens

        # Discrete assembly action embedding for AdaLN conditioning
        self.action_embedder = nn.Embedding(
            num_embeddings=num_actions, embedding_dim=self.feature_dim
        )

        # Shared learnable query token appended to predict the pooled post-action embedding
        self.mask_token = nn.Parameter(torch.zeros(1, 1, feature_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Relative positional embeddings restricted to the local ROI window (e.g., 5x5 = 25 tokens)
        self.local_pos = nn.Parameter(torch.zeros(1, window_tokens, feature_dim))
        nn.init.trunc_normal_(self.local_pos, std=0.02)

        self.blocks = nn.ModuleList([
            AdaLNTransformerBlock(feature_dim=self.feature_dim, num_heads=num_heads)
            for _ in range(num_blocks)
        ])

        self.final_norm = nn.LayerNorm(self.feature_dim)
        self.head = nn.Linear(self.feature_dim, self.feature_dim)
        self.head_final = nn.Linear(self.feature_dim, self.feature_dim)

    def forward(self, isolated_before: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict the max-pooled post-action ROI embedding given pre-action ROI tokens and an action.

        Args:
            isolated_before: Cropped pre-action ROI patch tokens of shape (B, N_roi, feature_dim).
            action: Discrete assembly action indices of shape (B,).

        Returns:
            Predicted pooled post-action representation of shape (B, feature_dim).
        """
        B, num_roi_tokens, _ = isolated_before.size()
        local_pos = self.local_pos[:, :num_roi_tokens]

        context = isolated_before + local_pos
        query = self.mask_token.expand(B, 1, -1)
        cond_emb = self.action_embedder(action)

        x = torch.cat([context, query], dim=1)

        for block in self.blocks:
            x = block(x, cond_emb)

        # Extract the appended query token output and project to target latent space
        pred = x[:, num_roi_tokens:, :].squeeze(1)
        pred = self.final_norm(pred)
        pred = self.head_final(F.gelu(self.head(pred)))

        return pred
