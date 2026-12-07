import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset

from data import DATASET_CHOICES, load_dataset_split
from models.assembly_jepa import EncoderPredictor
from models.roi import extract_max_diff_patch_window


def bootstrap_curves_and_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    sample_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Compute percentile bootstrap 95% CIs for AUROC and 95% CI bands for ROC and PR curves.

    Uses cluster bootstrap resampling over `sample_ids` to account for the
    statistical dependency of positive and negative evaluation rows derived
    from the same underlying dataset pair.
    """
    rng = np.random.default_rng(seed)
    unique_ids = np.unique(sample_ids)
    n_samples = len(unique_ids)

    id_to_indices = defaultdict(list)
    for idx, sid in enumerate(sample_ids):
        id_to_indices[sid].append(idx)

    grid_fpr = np.linspace(0, 1, 100)
    grid_recall = np.linspace(0, 1, 100)

    auroc_vals = []
    tpr_list = []
    precision_list = []

    for _ in range(n_boot):
        boot_ids = rng.choice(unique_ids, size=n_samples, replace=True)

        boot_indices = []
        for sid in boot_ids:
            boot_indices.extend(id_to_indices[sid])
        boot_indices = np.array(boot_indices)

        b_labels = labels[boot_indices]
        b_scores = scores[boot_indices]

        # Skip degenerate resamples containing only a single class
        if len(np.unique(b_labels)) < 2:
            continue

        auroc_vals.append(roc_auc_score(b_labels, b_scores))

        fpr_b, tpr_b, _ = roc_curve(b_labels, b_scores)
        tpr_interp = np.interp(grid_fpr, fpr_b, tpr_b)
        tpr_list.append(tpr_interp)

        p_b, r_b, _ = precision_recall_curve(b_labels, b_scores)
        precision_interp = np.interp(grid_recall, r_b[::-1], p_b[::-1])
        precision_list.append(precision_interp)

    lo, hi = np.percentile(auroc_vals, [2.5, 97.5])
    tpr_lo, tpr_hi = np.percentile(tpr_list, [2.5, 97.5], axis=0)
    precision_lo, precision_hi = np.percentile(precision_list, [2.5, 97.5], axis=0)

    return {
        "auroc_ci": (lo, hi),
        "grid_fpr": grid_fpr,
        "tpr_ci": (tpr_lo, tpr_hi),
        "grid_recall": grid_recall,
        "precision_ci": (precision_lo, precision_hi),
    }


def run_eval(
    score_fn,
    test_set: Dataset,
    epoch: int | str,
    tag: str = "model",
    score_name: str = "Cosine similarity",
) -> dict:
    """Shared evaluation protocol for Assembly-JEPA and the LeWorldModel baseline (Section VII).

    Every sample in `test_set` is evaluated under all three transition conditions
    (1/3 `correct`, 1/3 `wrong_state`, 1/3 `wrong_action`):
      - `wrong_state` (label 0): post-action image replaced with pre-action image
        while keeping the true action label (missing assembly step).
      - `wrong_action` (label 0): true post-action image paired with a randomly
        sampled different action label (action-state mismatch).
      - `correct` (label 1): true pre-action image, true post-action image, and
        true executed action label.

    `score_fn(kind, before, after, action, wrong_action)` returns a 1D tensor of
    verification scores for a batch, where `wrong_action` is populated only when
    `kind == "wrong_action"`.
    """
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=0)
    num_actions = len(test_set.action_names)

    scores = []
    labels = []
    groups = []
    sample_ids = []

    with torch.no_grad():
        # 1. Wrong post-assembly state negatives (label 0) across all samples
        current_id = 0
        for before, after, action in test_loader:
            batch_size = before.shape[0]
            batch_scores = score_fn("wrong_state", before, after, action, None)
            scores.extend(batch_scores.tolist())
            labels.extend([0] * batch_size)
            groups.extend(["wrong_state"] * batch_size)
            sample_ids.extend(range(current_id, current_id + batch_size))
            current_id += batch_size

        # 2. Wrong action conditioning negatives (label 0) across all samples
        rng = torch.Generator().manual_seed(0)
        current_id = 0
        for before, after, action in test_loader:
            batch_size = before.shape[0]
            wrong_action = (
                action
                + torch.randint(
                    low=1, high=num_actions, size=(batch_size,), generator=rng
                )
            ) % num_actions
            batch_scores = score_fn("wrong_action", before, after, action, wrong_action)
            scores.extend(batch_scores.tolist())
            labels.extend([0] * batch_size)
            groups.extend(["wrong_action"] * batch_size)
            sample_ids.extend(range(current_id, current_id + batch_size))
            current_id += batch_size

        # 3. Valid assembly transitions (label 1) across all samples
        current_id = 0
        for before, after, action in test_loader:
            batch_size = before.shape[0]
            batch_scores = score_fn("correct", before, after, action, None)
            scores.extend(batch_scores.tolist())
            labels.extend([1] * batch_size)
            groups.extend(["correct"] * batch_size)
            sample_ids.extend(range(current_id, current_id + batch_size))
            current_id += batch_size

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    sample_ids = np.asarray(sample_ids, dtype=np.int64)

    # ------------------------------------------------------------------
    # Threshold-free verification metrics (AUROC & Average Precision)
    # ------------------------------------------------------------------
    auroc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)

    boot_results = bootstrap_curves_and_ci(labels, scores, sample_ids)
    ci_lo, ci_hi = boot_results["auroc_ci"]
    pos_rate = labels.mean()

    print(f"\n=== [{tag}] Threshold-free metrics ===")
    print(f"AUROC : {auroc:.4f}   (95% CI [{ci_lo:.4f}, {ci_hi:.4f}])")
    print(f"AP    : {ap:.4f}   (PR chance level = {pos_rate:.3f})")

    # ------------------------------------------------------------------
    # Stratified AUROC: positives vs. each negative failure mode separately
    # ------------------------------------------------------------------
    pos_mask = labels == 1
    print(f"\n=== [{tag}] AUROC by negative type ===")
    for neg in ["wrong_state", "wrong_action"]:
        neg_mask = groups == neg
        sub = pos_mask | neg_mask
        auroc_sub = roc_auc_score(labels[sub], scores[sub])
        print(f"correct vs {neg:<12}: AUROC = {auroc_sub:.4f}")

    # ------------------------------------------------------------------
    # Diagnostic figures: ROC curve | PR curve | score distributions
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

    ax[0].plot(fpr, tpr, color="#534AB7", lw=2, label=f"AUROC = {auroc:.3f}")
    ax[0].fill_between(
        boot_results["grid_fpr"],
        boot_results["tpr_ci"][0],
        boot_results["tpr_ci"][1],
        color="#534AB7",
        alpha=0.15,
        label="95% CI Corridor",
    )
    ax[0].plot([0, 1], [0, 1], "--", color="#888780", lw=1, label="chance (0.50)")
    ax[0].set_xlabel("False positive rate")
    ax[0].set_ylabel("True positive rate (recall)")
    ax[0].set_title("ROC curve")
    ax[0].legend(loc="lower right")
    ax[0].set_xlim(0, 1)
    ax[0].set_ylim(0, 1.02)

    ax[1].plot(recall, precision, color="#1D9E75", lw=2, label=f"AP = {ap:.3f}")
    ax[1].fill_between(
        boot_results["grid_recall"],
        boot_results["precision_ci"][0],
        boot_results["precision_ci"][1],
        color="#1D9E75",
        alpha=0.15,
        label="95% CI Corridor",
    )
    ax[1].axhline(
        pos_rate, ls="--", color="#888780", lw=1, label=f"chance ({pos_rate:.2f})"
    )
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    ax[1].set_title("Precision-Recall curve")
    ax[1].legend(loc="lower left")
    ax[1].set_xlim(0, 1)
    ax[1].set_ylim(0, 1.02)

    bins = np.linspace(scores.min(), scores.max(), 40)

    correct_mask = groups == "correct"
    wrong_state_mask = groups == "wrong_state"
    wrong_action_mask = groups == "wrong_action"

    ax[2].hist(
        scores[correct_mask],
        bins=bins,
        alpha=0.6,
        color="#1D9E75",
        label=f"correct ({correct_mask.sum()})",
    )
    ax[2].hist(
        scores[wrong_state_mask],
        bins=bins,
        alpha=0.6,
        color="#D85A30",
        label=f"wrong state ({wrong_state_mask.sum()})",
    )
    ax[2].hist(
        scores[wrong_action_mask],
        bins=bins,
        alpha=0.6,
        color="#3E6FD8",
        label=f"wrong action ({wrong_action_mask.sum()})",
    )
    ax[2].set_xlabel(score_name)
    ax[2].set_ylabel("Count")
    ax[2].set_title("Score distributions")
    ax[2].legend()

    fig.tight_layout()
    fig.savefig(f"eval_curves_{tag}_epoch_{epoch}.png", dpi=150)
    plt.close(fig)

    return {
        "auroc": auroc,
        "auroc_ci": (ci_lo, ci_hi),
        "ap": ap
    }


def test_stage(
    model: EncoderPredictor, test_set: Dataset, epoch: int | str
) -> dict:
    """Evaluate Assembly-JEPA using the shared `run_eval` protocol.

    Extracts the 5x5 ROI patch window around the peak latent difference between
    the pre- and post-assembly images, predicts the post-action representation
    conditioned on the action, and computes cosine similarity against the
    max-pooled target ROI representation.
    """
    model.eval()

    def score_fn(kind, before, after, action, wrong_action):
        before_tokens = model.encoder(before.cuda())
        after_tokens = model.encoder(after.cuda())

        if kind == "wrong_state":
            # Non-executed assembly step: post-action image equals pre-action image
            selected_before_tokens, _ = extract_max_diff_patch_window(
                before_tokens, before_tokens
            )
            target = selected_before_tokens
            a = action.cuda()
        elif kind == "wrong_action":
            selected_before_tokens, target = extract_max_diff_patch_window(
                before_tokens, after_tokens
            )
            a = wrong_action.cuda()
        else:  # correct
            selected_before_tokens, target = extract_max_diff_patch_window(
                before_tokens, after_tokens
            )
            a = action.cuda()

        pred = model.predictor(selected_before_tokens, a)
        token_sim = F.cosine_similarity(pred, target.max(dim=1).values, dim=-1)
        return token_sim.cpu()

    result = run_eval(
        score_fn, test_set, epoch, tag="model", score_name="Cosine similarity"
    )
    model.train()
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Assembly-JEPA or LeWorldModel baseline checkpoint."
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
        help="Dataset to evaluate on (default: control_cabinets).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the saved .pt model checkpoint.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["assembly_jepa", "baseline"],
        default="assembly_jepa",
        help="Architecture to evaluate (default: assembly_jepa).",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["val", "test"],
        default="test",
        help="Dataset split to evaluate on (default: test).",
    )
    args = parser.parse_args()

    eval_set = load_dataset_split(
        args.dataset, args.data_root, split=args.split, verbose=True
    )
    num_actions = len(eval_set.action_names)

    checkpoint = torch.load(args.checkpoint, map_location="cuda")
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    epoch_label = (
        checkpoint.get("epoch", "eval") if isinstance(checkpoint, dict) else "eval"
    )

    if args.model_type == "assembly_jepa":
        model = EncoderPredictor(num_actions=num_actions).cuda()
        model.load_state_dict(state_dict)
        test_stage(model, eval_set, epoch=epoch_label)
    else:
        from baseline import LeWorldModel, test_stage as baseline_test_stage

        model = LeWorldModel(num_actions=num_actions).cuda()
        model.load_state_dict(state_dict)
        baseline_test_stage(model, eval_set, epoch=epoch_label)


if __name__ == "__main__":
    main()
