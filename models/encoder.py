import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class EncoderCNN(nn.Module):
    """Patch-based ResNet-18 visual encoder (Section VI-A.1).

    Adapts an ImageNet-pretrained ResNet-18 by setting the spatial stride of
    `layer4` to (1, 1) so that a 512x512 RGB input produces a 32x32 feature map
    (1,024 spatial patch locations). Each 512-d spatial feature vector is then
    projected via a two-layer MLP into a 64-d patch embedding.
    """

    def __init__(self):
        super().__init__()

        base = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        )

        # Preserve 32x32 spatial resolution in the final stage instead of downsampling to 16x16
        base.layer4[0].conv1.stride = (1, 1)
        if base.layer4[0].downsample is not None:
            base.layer4[0].downsample[0].stride = (1, 1)

        self.backbone = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
        )

        self.proj = nn.Linear(512, 128)
        self.proj_final = nn.Linear(128, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of RGB images into flattened spatial patch embeddings.

        Args:
            x: Normalized RGB image batch of shape (B, 3, 512, 512).

        Returns:
            Patch embeddings of shape (B, H * W, 64), where H = W = 32 (1,024 tokens).
        """
        features = self.backbone(x)  # (B, 512, 32, 32)
        B, C, H, W = features.shape

        # Convert from channels-first (B, C, H, W) to sequence of spatial tokens (B, H*W, C)
        tokens = features.permute(0, 2, 3, 1).reshape(B, H * W, C)

        patch_tokens = F.gelu(self.proj(tokens))
        patch_tokens = self.proj_final(patch_tokens)

        return patch_tokens
