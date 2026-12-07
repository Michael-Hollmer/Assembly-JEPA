import numpy as np
import torch


def extract_max_diff_patch_window(
    before_tokens: torch.Tensor,
    after_tokens: torch.Tensor,
    window_size: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Localize the region of maximum latent change and extract an ROI token window (Section VI-A.3, Eq. 5).

    Computes the spatial L2 difference map between pre-action and post-action
    patch embeddings, locates the spatial coordinate with the largest change,
    and crops an unpadded `window_size x window_size` token window centered around
    that peak (clamped to the grid boundaries).

    Args:
        before_tokens: Pre-action patch embeddings of shape (B, P*P, D) or (B, P, P, D).
        after_tokens: Post-action patch embeddings of shape (B, P*P, D) or (B, P, P, D).
        window_size: Side length of the square ROI window (default: 5 -> 25 tokens).

    Returns:
        Tuple `(isolated_before, isolated_after)`, each of shape `(B, window_size**2, D)`.
    """
    B = before_tokens.shape[0]
    dim = after_tokens.shape[-1]
    device = before_tokens.device

    # 1. Reshape flattened token sequences into a 2D spatial patch grid (e.g., 32x32)
    if len(before_tokens.shape) in (2, 3):
        P_sq = before_tokens.shape[1]
        P = int(np.sqrt(P_sq))
        before_tokens = before_tokens.view(B, P, P, -1)
        after_tokens = after_tokens.view(B, P, P, -1)
    else:
        P = before_tokens.shape[1]
        P_sq = P * P

    # 2. Compute per-patch L2 difference map across the feature dimension
    diff_grid = torch.linalg.vector_norm(after_tokens - before_tokens, ord=2, dim=-1)

    # Grid of flattened 1D patch indices [0, P*P - 1]
    flat_indices = torch.arange(P_sq, device=device).view(P, P)
    pad_size = window_size // 2

    batch_indices = []
    batch_tokens = []

    # 3. Crop a clamped window centered on the peak difference location per batch item
    for b in range(B):
        max_idx = torch.argmax(diff_grid[b])
        peak_y = int(max_idx // P)
        peak_x = int(max_idx % P)

        # Clamp start coordinates so the full window lies inside the patch grid without padding
        y_start = max(0, min(peak_y - pad_size, P - window_size))
        x_start = max(0, min(peak_x - pad_size, P - window_size))
        y_end = y_start + window_size
        x_end = x_start + window_size

        token_window = after_tokens[b, y_start:y_end, x_start:x_end, :]
        index_window = flat_indices[y_start:y_end, x_start:x_end]

        batch_tokens.append(token_window.reshape(-1, dim))
        batch_indices.append(index_window.flatten())

    flat_window_indices = torch.stack(batch_indices)  # (B, window_size**2)
    isolated_after = torch.stack(batch_tokens)        # (B, window_size**2, D)

    gather_indices = flat_window_indices.unsqueeze(-1).expand(-1, -1, dim)
    isolated_before = torch.gather(
        before_tokens.view(B, P * P, dim), dim=1, index=gather_indices
    )

    return isolated_before, isolated_after
