"""Neural-network building blocks (PyTorch ``nn.Module``s).

Two backbones share one small contract: ``phases`` lists the training phases in
order and ``set_phase`` selects which parameters learn in each.

* :class:`SmallConvNet` -- trained from scratch, used for the synthetic data.
* :class:`PretrainedResNet` -- ResNet-18 with ImageNet weights and a new head.
  The head is trained first, then the last residual block with it, following
  https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .dataset import NUM_ITEMS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SmallConvNet(nn.Module):
    """A small convolution stack with a multi-label classification head.

    The head emits raw ``logits`` (one per clothing item): apply
    ``torch.sigmoid`` for independent presence probabilities and train with
    ``torch.nn.BCEWithLogitsLoss``.

    Shape: input ``(B, in_channels, H, W)`` -> output ``(B, num_classes)``.
    """

    phases: tuple[str, ...] = ("all",)

    def __init__(
        self,
        num_classes: int = NUM_ITEMS,
        in_channels: int = 3,
        base_channels: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        channels = int(base_channels)
        self.features = nn.Sequential(
            self._block(in_channels, channels),
            self._block(channels, channels * 2),
            self._block(channels * 2, channels * 4),
        )
        # Adaptive pooling keeps the linear head independent of the image size.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels * 4, int(num_classes)),
        )

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def set_phase(self, name: str) -> None:
        """Every parameter learns in the single phase of this network."""
        if name not in self.phases:
            raise ValueError(f"unknown phase {name!r}; available: {self.phases}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


class PretrainedResNet(nn.Module):
    """ImageNet ResNet-18 with a new multi-label head.

    Takes RGB tensors in ``[0, 1]``; the ImageNet normalisation is part of the
    network so callers cannot forget it. Batch-norm layers always use their
    pretrained statistics because the batches here are small.
    """

    phases: tuple[str, ...] = ("head", "last_block")

    def __init__(
        self,
        num_classes: int = NUM_ITEMS,
        *,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, int(num_classes)))
        self.register_buffer("_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.set_phase("head")

    def set_phase(self, name: str) -> None:
        """``"head"`` trains the new layer; ``"last_block"`` adds ``layer4``."""
        if name not in self.phases:
            raise ValueError(f"unknown phase {name!r}; available: {self.phases}")
        self.backbone.requires_grad_(False)
        self.backbone.layer4.requires_grad_(name == "last_block")

    def train(self, mode: bool = True) -> "PretrainedResNet":
        super().train(mode)
        self.backbone.eval()  # keep the pretrained batch-norm statistics
        return self

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 512)`` image features before the head."""
        return self.backbone((x - self._mean) / self._std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


_BACKBONES = {"small_cnn": SmallConvNet, "resnet18": PretrainedResNet}


def build_model(name: str = "small_cnn", *, num_classes: int = NUM_ITEMS, **kwargs) -> nn.Module:
    """Instantiate a backbone by name."""
    if name not in _BACKBONES:
        raise ValueError(f"unknown backbone: {name!r} (available: {sorted(_BACKBONES)})")
    return _BACKBONES[name](num_classes=num_classes, **kwargs)
