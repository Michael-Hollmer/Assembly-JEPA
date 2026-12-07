import torch
import torch.nn as nn


class DeltaJepaPredictor(nn.Module):
    """Linear inverse action prediction head (Section VI-A.4, Eq. 6).

    Predicts the executed discrete assembly action from the difference between
    max-pooled post-action and pre-action ROI patch representations:
        delta_s = p_{t+1} - p_t
        a_hat_t = W * delta_s + b

    Restricting this head to a single linear layer encourages the encoder to
    learn linearly separable action-sensitive state representations.
    """

    def __init__(self, feature_dim: int = 64, num_actions: int = 7):
        super().__init__()
        self.linear = nn.Linear(feature_dim, num_actions)

    def forward(
        self,
        selected_before_pooled: torch.Tensor,
        selected_after_pooled: torch.Tensor,
    ) -> torch.Tensor:
        return self.linear(selected_after_pooled - selected_before_pooled)
