"""
baseline.py
===========

Re-implementation of **LeWorldModel (LeWM)**
(Maes, Le Lidec, Scieur, LeCun, Balestriero, arXiv:2603.19312),
mirroring the official reference code at https://github.com/lucas-maes/le-wm
(files ``module.py`` and ``jepa.py``), adapted to the assembly verification
dataset for a 1:1 comparison against Assembly-JEPA in ``train.py``.

Architecture and hyperparameters (following ``config/train/model/lewm.yaml``
and ``config/train/lewm.yaml`` in the reference repository):

  encoder    : ViT-Tiny (patch16@224 via timm, ImageNet-initialized)
               -> global latent = projector(CLS token)
  predictor  : ARPredictor  input=hidden=output=192, depth=6, heads=16,
               dim_head=64, mlp_dim=2048, dropout=0.1, num_frames=3
  projector  : MLP  192 -> 2048 (BatchNorm1d) -> GELU -> 192
  pred_proj  : MLP  192 -> 2048 (BatchNorm1d) -> GELU -> 192
  SIGReg     : knots=17, num_proj=1024, loss weight lambda = 0.09
  optimizer  : AdamW, lr=5e-5, weight_decay=1e-3, grad clip 1.0, bf16

Predictor parameter breakdown (~10.8M parameters)
-------------------------------------------------
Although ``hidden_dim=192``, the attention uses ``heads=16`` and ``dim_head=64``,
so the inner attention dimension is ``16 * 64 = 1024``. Per ConditionalBlock:
  - Attention  (to_qkv: 192->3*1024, to_out: 1024->192)  ~= 0.79M
  - FeedForward(192->2048->192)                          ~= 0.79M
  - AdaLN-zero modulation (192->6*192)                   ~= 0.22M
  ~1.8M * 6 layers = ~10.8M.

Adaptations for single-step assembly verification transitions
-------------------------------------------------------------
  * Actions are discrete assembly action indices, so the continuous action
    embedder of the reference repository is replaced by ``nn.Embedding``
    (injected as the AdaLN condition ``c`` at every predictor block).
  * Each sample is a single transition ``(before, after, action)`` (context
    length 1): the predictor rolls one step from ``z_before`` to ``z_after``.
  * The 512x512 images from ``MontageDataset`` are resized inside the encoder
    to 224x224 so the exact same dataset/dataloader split as ``train.py`` is used.

Key architectural contrast to Assembly-JEPA (``train.py``):
  Assembly-JEPA operates on localized patch-level embeddings with inverse action
  prediction and max-pooled ROI targets, whereas LeWM encodes each image into a
  single global 192-d CLS latent and predicts ``z_after`` from ``(z_before, action)``.
"""

import argparse
import random

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from data import DATASET_CHOICES, load_dataset_split
from evaluate import run_eval


def set_seed(seed: int) -> torch.Generator:
    """Seed Python, NumPy, and PyTorch RNGs and return a seeded DataLoader generator.

    Identical to `train.py:set_seed` so baseline and Assembly-JEPA share the
    exact same reproducibility setup.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------
EMBED_DIM = 192            # ViT-Tiny hidden dimension == global latent dimension
ENCODER_IMG_SIZE = 224     # LeWM native input resolution
NUM_FRAMES = 3             # Reference predictor history buffer size (1 frame used here)
PRETRAINED_ENCODER = True  # Initialize ViT-Tiny encoder with ImageNet weights


# ===========================================================================
# Reference LeWM building blocks (mirroring module.py from lucas-maes/le-wm)
# ===========================================================================
def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN-zero affine modulation."""
    return x * (1 + scale) + shift


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularizer (single-GPU)."""

    def __init__(self, knots: int = 17, num_proj: int = 1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """proj: (T, B, D)"""
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    """Scaled dot-product attention with causal masking."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        """x: (B, T, D)"""
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning."""

    def __init__(
        self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float = 0.0
    ):
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class Block(nn.Module):
    """Standard unconditional Transformer block."""

    def __init__(
        self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float = 0.0
    ):
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        block_class=Block,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])
        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )
        self.cond_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )
        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if hidden_dim != output_dim
            else nn.Identity()
        )
        for _ in range(depth):
            self.layers.append(
                block_class(hidden_dim, heads, dim_head, mlp_dim, dropout)
            )

    def forward(
        self, x: torch.Tensor, c: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.input_proj(x)
        if c is not None:
            c = self.cond_proj(c)
        for block in self.layers:
            x = block(x) if isinstance(block, Block) else block(x, c)
        x = self.norm(x)
        return self.output_proj(x)


class ARPredictor(nn.Module):
    """Autoregressive predictor for next-step latent embedding prediction."""

    def __init__(
        self,
        *,
        num_frames: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        input_dim: int,
        hidden_dim: int,
        output_dim: int | None = None,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            input_dim,
            hidden_dim,
            output_dim or input_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            block_class=ConditionalBlock,
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D), c: (B, T, D)"""
        T = x.size(1)
        x = x + self.pos_embedding[:, :T]
        x = self.dropout(x)
        return self.transformer(x, c)


class MLP(nn.Module):
    """Projector MLP with BatchNorm1d."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int | None = None,
        norm_fn=nn.BatchNorm1d,
        act_fn=nn.GELU,
    ):
        super().__init__()
        norm = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ===========================================================================
# Encoder: ViT-Tiny -> global CLS token
# ===========================================================================
class LeWMEncoder(nn.Module):
    def __init__(
        self,
        img_size: int = ENCODER_IMG_SIZE,
        pretrained: bool = PRETRAINED_ENCODER,
    ):
        super().__init__()
        self.base_model = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=pretrained,
            img_size=img_size,
        )
        if hasattr(self.base_model, "set_grad_checkpointing"):
            self.base_model.set_grad_checkpointing(True)
        self.base_model.head = nn.Identity()
        self.img_size = img_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Resize 512x512 dataset frames to the encoder's native 224x224 resolution
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(
                x,
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )
        tokens = self.base_model.forward_features(x)  # (B, 1 + N, 192)
        return tokens[:, 0]                           # CLS token -> (B, 192)


# ===========================================================================
# LeWorldModel (single-step transition variant)
# ===========================================================================
class LeWorldModel(nn.Module):
    def __init__(self, num_actions: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.encoder = LeWMEncoder()
        self.projector = MLP(embed_dim, 2048, embed_dim, norm_fn=nn.BatchNorm1d)
        self.predictor = ARPredictor(
            num_frames=NUM_FRAMES,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
            depth=6,
            heads=16,
            mlp_dim=2048,
            dim_head=64,
            dropout=0.1,
            emb_dropout=0.0,
        )
        self.pred_proj = MLP(embed_dim, 2048, embed_dim, norm_fn=nn.BatchNorm1d)
        # Discrete assembly action embedding for AdaLN conditioning
        self.action_encoder = nn.Embedding(num_actions, embed_dim)

    def embed(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: (B, 3, H, W) -> global latent (B, D)"""
        cls = self.encoder(pixels)
        return self.projector(cls)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """emb, act_emb: (B, T, D) -> predicted next embedding (B, T, D)"""
        B = emb.size(0)
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        return rearrange(preds, "(b t) d -> b t d", b=B)

    def predict_next(
        self, z_before: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """z_before: (B, D), action: (B,) -> predicted z_after (B, D)"""
        emb = z_before.unsqueeze(1)                         # (B, 1, D)
        act_emb = self.action_encoder(action).unsqueeze(1)  # (B, 1, D)
        return self.predict(emb, act_emb).squeeze(1)        # (B, D)


# ---------------------------------------------------------------------------
# Training (LeWM objective: L = ||pred - target||^2 + lambda * SIGReg)
# ---------------------------------------------------------------------------
def training_stage(
    data_root: str,
    dataset_name: str = "control_cabinets",
    seed: int = 0,
    checkpoint_path: str | None = None,
) -> LeWorldModel:
    """Train the LeWorldModel baseline and evaluate on the held-out test split."""
    if checkpoint_path is None:
        prefix = "lewm" if dataset_name == "control_cabinets" else "lewm_clevr"
        checkpoint_path = f"{prefix}_seed_{seed}.pt"

    # Seed all RNGs before creating the model and DataLoader
    generator = set_seed(seed)

    batch_size = 64
    epochs = 50
    lambd = 0.09
    grad_clip = 1.0

    # Identical split to train.py (no test leakage)
    train_set = load_dataset_split(dataset_name, data_root, split="train", verbose=True)
    val_set = load_dataset_split(dataset_name, data_root, split="val", verbose=True)
    test_set = load_dataset_split(dataset_name, data_root, split="test", verbose=True)

    num_actions = len(train_set.action_names)
    model = LeWorldModel(num_actions=num_actions).cuda()

    train_loader = torch.utils.data.DataLoader(
        dataset=train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True,
        generator=generator,
        persistent_workers=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
    sigreg = SIGReg(knots=17, num_proj=1024).cuda()

    ema_loss = None
    ema_prediction_error = None
    ema_sigreg = None
    momentum = 0.95

    best_auroc = 0.0

    for epoch in range(epochs):
        batch_counter = 0

        if epoch != 0 and epoch % 2 == 0:
            result = test_stage(model, val_set, epoch)

            if result["auroc"] > best_auroc:
                best_auroc = result["auroc"]
                checkpoint = {
                    "epoch": epoch,
                    "seed": seed,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                }
                torch.save(checkpoint, checkpoint_path)
                print(f"New best model! Checkpoint saved to {checkpoint_path}")

        for before_assembly, after_assembly, action in train_loader:
            before_assembly = before_assembly.cuda()
            after_assembly = after_assembly.cuda()
            action = action.cuda()

            optimizer.zero_grad()

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z_before = model.embed(before_assembly)        # (B, D)
                z_after = model.embed(after_assembly)          # (B, D)
                z_pred = model.predict_next(z_before, action)  # (B, D)

                prediction_loss = (z_pred - z_after).pow(2).mean()

                # Apply SIGReg across encoded frames shaped (T=2, B, D)
                emb = torch.stack([z_before, z_after], dim=1)  # (B, 2, D)
                sigreg_loss_value = sigreg(emb.transpose(0, 1))

                complete_loss = prediction_loss + lambd * sigreg_loss_value

            complete_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            current_loss_val = complete_loss.item()
            current_pred_val = prediction_loss.item()
            current_sigreg_val = sigreg_loss_value.item()

            if ema_loss is None:
                ema_loss = current_loss_val
                ema_prediction_error = current_pred_val
                ema_sigreg = current_sigreg_val
            else:
                ema_loss = momentum * ema_loss + (1 - momentum) * current_loss_val
                ema_prediction_error = (
                    momentum * ema_prediction_error + (1 - momentum) * current_pred_val
                )
                ema_sigreg = (
                    momentum * ema_sigreg + (1 - momentum) * current_sigreg_val
                )

            batch_counter += 1
            progress = round(batch_counter * 100 / len(train_loader), 2)
            print(
                f"[LeWM] Epoch: {epoch} ({progress}%) "
                f"EMA Loss: {round(ema_loss, 4)} | "
                f"Pred Error: {round(ema_prediction_error, 4)} | "
                f"SIGReg: {round(ema_sigreg, 4)}",
                end="\r",
            )

    # Reload best validation checkpoint for final test evaluation
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_stage(model, test_set, epoch)
    return model


# ---------------------------------------------------------------------------
# Evaluation (shared protocol via evaluate.run_eval)
# ---------------------------------------------------------------------------
def test_stage(model: LeWorldModel, test_set, epoch: int | str) -> dict:
    """Evaluate the global-latent LeWorldModel baseline using `run_eval`."""
    model.eval()

    def score_fn(kind, before, after, action, wrong_action):
        z_before = model.embed(before.cuda())

        if kind == "wrong_state":
            # Compare action-conditioned prediction against the unchanged pre-action latent
            z_pred = model.predict_next(z_before, action.cuda())
            target = z_before
        elif kind == "wrong_action":
            z_pred = model.predict_next(z_before, wrong_action.cuda())
            target = model.embed(after.cuda())
        else:  # correct
            z_pred = model.predict_next(z_before, action.cuda())
            target = model.embed(after.cuda())

        return F.cosine_similarity(z_pred, target, dim=-1).cpu()

    result = run_eval(
        score_fn, test_set, epoch, tag="baseline", score_name="Cosine similarity"
    )
    model.train()
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the LeWorldModel baseline on Control Cabinets or Modified CLEVR-Change."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Path to the root directory of the dataset.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=DATASET_CHOICES,
        default="control_cabinets",
        help="Dataset to train on (default: control_cabinets).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Output path for the best baseline checkpoint.",
    )
    args = parser.parse_args()
    training_stage(
        data_root=args.data_root,
        dataset_name=args.dataset,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
