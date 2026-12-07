import argparse
import random

import numpy as np
import torch

from data import DATASET_CHOICES, load_dataset_split
from evaluate import test_stage
from models.assembly_jepa import EncoderPredictor
from models.roi import extract_max_diff_patch_window
from models.sigreg import SIGReg


def set_seed(seed: int) -> torch.Generator:
    """Seed Python, NumPy, and PyTorch RNGs and return a seeded DataLoader generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.Generator().manual_seed(seed)


def training_stage(
    data_root: str,
    dataset_name: str = "control_cabinets",
    seed: int = 0,
    checkpoint_path: str | None = None,
) -> EncoderPredictor:
    """Train Assembly-JEPA, select the best checkpoint on validation AUROC, and evaluate on the test split."""
    if checkpoint_path is None:
        prefix = (
            "montage_jepa" if dataset_name == "control_cabinets" else "clevr_jepa"
        )
        checkpoint_path = f"{prefix}_seed_{seed}.pt"

    train_set = load_dataset_split(dataset_name, data_root, split="train", verbose=True)
    val_set = load_dataset_split(dataset_name, data_root, split="val", verbose=True)
    test_set = load_dataset_split(dataset_name, data_root, split="test", verbose=True)

    num_actions = len(train_set.action_names)

    # Seed all RNGs immediately before model weight initialization and DataLoader creation
    generator = set_seed(seed)

    # Training hyperparameters (Section VII-A)
    batch_size = 64
    epochs = 50
    lambd = 0.01

    model = EncoderPredictor(num_actions=num_actions).cuda()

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

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    mse_loss = torch.nn.MSELoss()
    cross_entropy = torch.nn.CrossEntropyLoss()

    sigreg_loss_fn = SIGReg(knots=17, num_proj=512, t_max=5.0).cuda()

    ema_loss = None
    ema_prediction_error = None
    ema_sigreg = None
    momentum = 0.95

    best_auroc = 0.0

    for epoch in range(epochs):
        batch_counter = 0

        if epoch != 0:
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
                before_tokens = model.encoder(before_assembly)
                after_tokens = model.encoder(after_assembly)

                _, _, C = before_tokens.size()

                selected_before_tokens, selected_after_tokens = (
                    extract_max_diff_patch_window(before_tokens, after_tokens)
                )

                # Latent state prediction loss L_pred (MSE against max-pooled target ROI)
                pred_correct = model.predictor(selected_before_tokens, action)
                prediction_loss = mse_loss(
                    pred_correct, selected_after_tokens.max(dim=1).values
                )

                # Sketched Isotropic Gaussian Regularization loss L_sigreg
                sigreg_loss_value = (
                    sigreg_loss_fn(before_tokens.reshape(-1, C))
                    + sigreg_loss_fn(after_tokens.reshape(-1, C))
                ) / 2

                # Inverse action prediction loss L_iap (Eq. 6)
                action_prediction = model.delta_jepa(
                    selected_before_tokens.max(dim=1).values,
                    selected_after_tokens.max(dim=1).values,
                )
                cross_entropy_loss = cross_entropy(action_prediction, action)

                # Combined objective L_total (Eq. 7)
                complete_loss = (
                    (1 - lambd) * prediction_loss
                    + lambd * sigreg_loss_value
                    + cross_entropy_loss
                )

            complete_loss.backward()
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
                f"Epoch: {epoch} ({progress}%) "
                f"EMA Loss: {ema_loss:.4f} | "
                f"Pred Error: {ema_prediction_error:.4f} | "
                f"SIGReg: {ema_sigreg:.4f} | ",
                end="\r",
            )
            
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate Assembly-JEPA on Control Cabinets or Modified CLEVR-Change."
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
        default=1,
        help="Random seed for reproducibility (default: 1).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Output path for the best model checkpoint.",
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
