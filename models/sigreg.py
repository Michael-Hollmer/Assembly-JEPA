import torch
import torch.nn as nn


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularizer (SIGReg) via the Sliced Epps-Pulley test.

    Projects latent embeddings onto `num_proj` random unit directions on the
    hypersphere and evaluates the weighted L2 distance between their empirical
    characteristic function and the standard normal characteristic function
    exp(-t^2 / 2) using symmetric trapezoidal quadrature over [-t_max, t_max].
    """

    def __init__(
        self,
        knots: int = 17,
        num_proj: int = 512,
        t_max: float = 5.0,
    ):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0.0, t_max, knots, dtype=torch.float32)
        dt = t_max / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """Compute the SIGReg loss for embeddings of shape (N, D) or (T, B, D)."""
        with torch.amp.autocast(device_type=proj.device.type, enabled=False):
            proj = proj.float()
            A = torch.randn(
                proj.size(-1),
                self.num_proj,
                device=proj.device,
                dtype=torch.float32,
            )
            A = A.div_(A.norm(p=2, dim=0))
            x_t = (proj @ A).unsqueeze(-1) * self.t
            err = (
                (x_t.cos().mean(-3) - self.phi).square()
                + x_t.sin().mean(-3).square()
            )
            statistic = (err @ self.weights) * proj.size(-2)
            return statistic.mean()
