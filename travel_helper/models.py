"""Neural-network building blocks (PyTorch ``nn.Module``s).

The backbone is a compact convolutional feature extractor followed by adaptive
pooling (so the network accepts any input resolution) and a small linear
multi-label head. This mirrors the structure of the PyTorch "Transfer learning
for computer vision" tutorial
(https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html),
scaled down to train on CPU in seconds for the smoke dataset.
"""

from __future__ import annotations

import torch
from torch import nn

from .dataset import NUM_ITEMS


class SmallConvNet(nn.Module):
    """A small convolution stack with a multi-label classification head.

    The head emits raw ``logits`` (one per clothing item): apply
    ``torch.sigmoid`` for independent presence probabilities and train with
    ``torch.nn.BCEWithLogitsLoss``.

    Parameters
    ----------
    num_classes:
        Number of clothing items (default 8).
    in_channels:
        Number of input image channels (3 for RGB).
    base_channels:
        Width multiplier for the convolutional filters.
    dropout:
        Dropout probability applied just before the linear head.

    Shape
    -----
    input  ``(B, in_channels, H, W)`` -> output ``(B, num_classes)`` logits.
    """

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map an image batch ``(B, 3, H, W)`` to logits ``(B, num_classes)``."""
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(name: str = "small_cnn", *, num_classes: int = NUM_ITEMS, **kwargs) -> nn.Module:
    """Instantiate a backbone by name.

    Only ``"small_cnn"`` is registered today; the factory keeps architecture
    choices out of the detector so new backbones can be dropped in without
    touching the training loop.
    """
    if name == "small_cnn":
        return SmallConvNet(num_classes=num_classes, **kwargs)
    raise ValueError(f"unknown backbone: {name!r} (available: ['small_cnn'])")
