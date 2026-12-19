"""Detector abstraction and its two interchangeable implementations.

:class:`ClothingDetector` fixes the interface every detector must expose
(``fit`` / ``predict_proba`` / ``predict``) and owns the two shared, protected
attributes ``_num_classes`` and ``_thresholds``. Two concrete subclasses are
provided:

* :class:`ColorHistogramDetector` -- classic baseline: RGB+HSV histogram
  features with one logistic-regression classifier per item.
* :class:`PackedClothesCNN` -- PyTorch CNN trained as a multi-label model with
  ``BCEWithLogitsLoss``, per-epoch validation tracking and best-checkpoint
  saving.

Both consume photos as ``(N, H, W, 3)`` uint8 RGB arrays and return presence
probabilities ``(N, num_classes)``, so they are drop-in interchangeable.

References
----------
* scikit-learn ``LogisticRegression``:
  https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
* PyTorch multi-label loss:
  https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import NUM_ITEMS
from .models import build_model
from .utils import set_seed


class ClothingDetector(ABC):
    """Abstract base class for clothing-presence detectors.

    A detector maps a batch of photos to per-item presence probabilities. The
    decision rule that turns probabilities into a *missing* prediction is shared:
    an item is predicted missing when its probability falls below the item's
    threshold.

    Attributes
    ----------
    _num_classes:
        Protected; number of clothing items.
    _thresholds:
        Protected; ``(num_classes,)`` decision thresholds. Always accessed
        through :attr:`thresholds`, which returns a defensive copy so callers
        cannot mutate the detector's internal state.
    """

    def __init__(
        self,
        num_classes: int = NUM_ITEMS,
        thresholds: Sequence[float] | None = None,
    ) -> None:
        self._num_classes = int(num_classes)
        self._thresholds = self._coerce_thresholds(thresholds)

    # -- protected helpers ----------------------------------------------------
    def _coerce_thresholds(self, thresholds: Sequence[float] | None) -> np.ndarray:
        if thresholds is None:
            return np.full(self._num_classes, 0.5, dtype=np.float64)
        values = np.asarray(thresholds, dtype=np.float64).reshape(-1)
        if values.size != self._num_classes:
            raise ValueError(
                f"expected {self._num_classes} thresholds, got {values.size}"
            )
        return values.copy()

    # -- public accessors (return safe copies) --------------------------------
    @property
    def num_classes(self) -> int:
        """Number of clothing items the detector predicts."""
        return self._num_classes

    @property
    def thresholds(self) -> np.ndarray:
        """Copy of the per-item decision thresholds."""
        return self._thresholds.copy()

    def set_thresholds(self, thresholds: Sequence[float]) -> None:
        """Replace the decision thresholds (used after validation tuning)."""
        self._thresholds = self._coerce_thresholds(thresholds)

    # -- core interface -------------------------------------------------------
    @abstractmethod
    def fit(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        *,
        val_images: np.ndarray | None = None,
        val_labels: np.ndarray | None = None,
    ) -> "ClothingDetector":
        """Train the detector and return ``self``.

        ``images`` are ``(N, H, W, 3)`` uint8 RGB arrays and ``labels`` is an
        ``(N, num_classes)`` 0/1 matrix. The optional validation pair drives
        early stopping / threshold tuning and must never be the test split.
        """

    @abstractmethod
    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        """Return presence probabilities ``(N, num_classes)`` in ``[0, 1]``."""

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Return 0/1 presence predictions ``(N, num_classes)`` using ``thresholds``."""
        probabilities = self.predict_proba(images)
        return (probabilities >= self._thresholds).astype(np.int64)


class ColorHistogramDetector(ClothingDetector):
    """Histogram baseline: one logistic regression per clothing item.

    Features per photo are a normalised RGB histogram concatenated with a
    normalised HSV histogram (colour histograms are a classic, cheap,
    illumination-tolerant descriptor; HSV separates chromatic content from
    brightness). Each item is predicted by its own binary classifier.

    Parameters
    ----------
    bins / hsv_bins:
        Number of bins per channel for the RGB and HSV histograms.
    C:
        Inverse regularisation strength passed to ``LogisticRegression``.
    class_weight:
        Passed to ``LogisticRegression``; ``"balanced"`` helps when items are
        rare in the (small) training set.
    """

    def __init__(
        self,
        num_classes: int = NUM_ITEMS,
        *,
        bins: int = 8,
        hsv_bins: int = 8,
        C: float = 1.0,
        class_weight: str | dict | None = "balanced",
        thresholds: Sequence[float] | None = None,
    ) -> None:
        super().__init__(num_classes, thresholds)
        self._bins = int(bins)
        self._hsv_bins = int(hsv_bins)
        self._C = float(C)
        self._class_weight = class_weight
        # Each entry is either a fitted LogisticRegression or a float constant
        # (used when a column has a single class and cannot be trained).
        self._models: list[object] | None = None

    @property
    def feature_dim(self) -> int:
        """Length of the concatenated RGB+HSV histogram feature vector."""
        return 3 * self._bins + 3 * self._hsv_bins

    # -- feature extraction ---------------------------------------------------
    @staticmethod
    def _channel_histogram(channel: np.ndarray, bins: int) -> np.ndarray:
        counts, _ = np.histogram(channel, bins=bins, range=(0, 256))
        counts = counts.astype(np.float64)
        total = counts.sum()
        return counts / total if total else counts

    def _extract_features(self, images: np.ndarray) -> np.ndarray:
        """Convert ``(N, H, W, 3)`` images into ``(N, feature_dim)`` float32."""
        array = np.asarray(images)
        if array.ndim == 3:
            array = array[None]
        if array.ndim != 4 or array.shape[-1] != 3:
            raise ValueError("images must have shape (N, H, W, 3)")

        features = np.empty((array.shape[0], self.feature_dim), dtype=np.float32)
        for index, image in enumerate(array):
            if image.dtype != np.uint8:
                scaled = image * 255.0 if image.size and image.max() <= 1.0 else image
                image = np.clip(scaled, 0, 255).astype(np.uint8)
            hsv = np.asarray(Image.fromarray(image).convert("HSV"), dtype=np.uint8)
            parts = [self._channel_histogram(image[..., c], self._bins) for c in range(3)]
            parts += [
                self._channel_histogram(hsv[..., c], self._hsv_bins) for c in range(3)
            ]
            features[index] = np.concatenate(parts)
        return features

    # -- ClothingDetector API -------------------------------------------------
    def fit(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        *,
        val_images: np.ndarray | None = None,
        val_labels: np.ndarray | None = None,
    ) -> "ColorHistogramDetector":
        # Imported lazily so the module can be imported even in histogram-free
        # environments (e.g. inspecting the interface).
        from sklearn.linear_model import LogisticRegression

        features = self._extract_features(images)
        targets = np.asarray(labels, dtype=np.int64)
        if targets.ndim == 1:
            targets = targets[:, None]
        if targets.shape[1] != self._num_classes:
            raise ValueError(
                f"labels must have {self._num_classes} columns, got {targets.shape[1]}"
            )

        self._models = []
        for item in range(self._num_classes):
            column = targets[:, item]
            if np.unique(column).size < 2:  # single-class column: constant predictor
                self._models.append(float(column.mean()))
                continue
            classifier = LogisticRegression(
                C=self._C, class_weight=self._class_weight, max_iter=1000
            )
            classifier.fit(features, column)
            self._models.append(classifier)
        return self

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        if self._models is None:
            raise RuntimeError("fit() must be called before predict_proba()")

        features = self._extract_features(images)
        probabilities = np.empty((features.shape[0], self._num_classes), dtype=np.float64)
        for item, model in enumerate(self._models):
            if isinstance(model, float):
                probabilities[:, item] = model
            else:
                probabilities[:, item] = model.predict_proba(features)[:, 1]
        return probabilities


class PackedClothesCNN(ClothingDetector):
    """PyTorch CNN detector trained as a multi-label classifier.

    Training uses ``BCEWithLogitsLoss`` (one independent sigmoid per item). After
    every epoch the validation loss (when a validation split is supplied) is
    recorded, and the parameters of the best epoch are kept and -- if a
    ``checkpoint_path`` is configured -- written to disk.

    Parameters
    ----------
    backbone:
        Name of the architecture in :func:`travel_helper.models.build_model`.
    image_size:
        Side length of the (square) input photos.
    epochs / lr / weight_decay / batch_size:
        Standard training hyper-parameters.
    device:
        ``"cpu"``/``"cuda"``; defaults to CUDA when available.
    seed:
        Seed applied before training for reproducibility.
    checkpoint_path:
        Destination of the best checkpoint (parent directories are created).
    backbone_kwargs:
        Extra keyword arguments forwarded to the backbone constructor.
    """

    def __init__(
        self,
        num_classes: int = NUM_ITEMS,
        *,
        backbone: str = "small_cnn",
        image_size: int = 64,
        epochs: int = 5,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        batch_size: int = 16,
        device: str | None = None,
        seed: int = 0,
        thresholds: Sequence[float] | None = None,
        checkpoint_path: str | Path | None = None,
        backbone_kwargs: dict | None = None,
    ) -> None:
        super().__init__(num_classes, thresholds)
        self._backbone_name = backbone
        self._image_size = int(image_size)
        self._epochs = int(epochs)
        self._lr = float(lr)
        self._weight_decay = float(weight_decay)
        self._batch_size = int(batch_size)
        self._seed = int(seed)
        self._device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._net: nn.Module = build_model(
            backbone, num_classes=num_classes, **(backbone_kwargs or {})
        )
        self._history: list[dict[str, float]] = []
        self._best_state: dict[str, torch.Tensor] | None = None
        self._best_val_loss: float = math.inf

    # -- accessors ------------------------------------------------------------
    @property
    def net(self) -> nn.Module:
        """The live ``nn.Module`` (returned by reference; it is the model itself)."""
        return self._net

    @property
    def history(self) -> list[dict[str, float]]:
        """Copy of the per-epoch training log."""
        return [dict(entry) for entry in self._history]

    @property
    def device(self) -> torch.device:
        """Device the network lives on."""
        return self._device

    @property
    def image_size(self) -> int:
        """Side length of the expected input photos."""
        return self._image_size

    # -- tensor conversion ----------------------------------------------------
    def _to_image_tensor(self, images: np.ndarray) -> torch.Tensor:
        array = np.asarray(images)
        if array.ndim == 3:
            array = array[None]
        if array.ndim != 4 or array.shape[-1] != 3:
            raise ValueError("images must have shape (N, H, W, 3)")

        array = array.astype(np.float32)
        if array.size and array.max() > 1.0:
            array = array / 255.0
        array = np.ascontiguousarray(array.transpose(0, 3, 1, 2))
        return torch.from_numpy(array)

    @staticmethod
    def _to_label_tensor(labels: np.ndarray) -> torch.Tensor:
        array = np.asarray(labels, dtype=np.float32)
        if array.ndim == 1:
            array = array[None]
        return torch.from_numpy(np.ascontiguousarray(array))

    # -- training helpers -----------------------------------------------------
    def _run_epoch(self, loader, criterion, optimiser=None) -> float:
        training = optimiser is not None
        self._net.train(training)
        total_loss, count = 0.0, 0
        with torch.set_grad_enabled(training):
            for batch_images, batch_labels in loader:
                batch_images = batch_images.to(self._device)
                batch_labels = batch_labels.to(self._device)
                logits = self._net(batch_images)
                loss = criterion(logits, batch_labels)
                if training:
                    optimiser.zero_grad()
                    loss.backward()
                    optimiser.step()
                total_loss += loss.item() * batch_images.size(0)
                count += batch_images.size(0)
        return total_loss / max(count, 1)

    # -- ClothingDetector API -------------------------------------------------
    def fit(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        *,
        val_images: np.ndarray | None = None,
        val_labels: np.ndarray | None = None,
    ) -> "PackedClothesCNN":
        set_seed(self._seed)
        train_tensor = self._to_image_tensor(images)
        train_labels = self._to_label_tensor(labels)
        generator = torch.Generator().manual_seed(self._seed)
        train_loader = DataLoader(
            TensorDataset(train_tensor, train_labels),
            batch_size=self._batch_size,
            shuffle=True,
            generator=generator,
        )

        val_loader = None
        if val_images is not None and val_labels is not None:
            val_loader = DataLoader(
                TensorDataset(
                    self._to_image_tensor(val_images), self._to_label_tensor(val_labels)
                ),
                batch_size=self._batch_size,
                shuffle=False,
            )

        self._net.to(self._device)
        criterion = nn.BCEWithLogitsLoss()
        optimiser = torch.optim.Adam(
            self._net.parameters(), lr=self._lr, weight_decay=self._weight_decay
        )

        self._history = []
        self._best_state = None
        self._best_val_loss = math.inf

        for epoch in range(1, self._epochs + 1):
            train_loss = self._run_epoch(train_loader, criterion, optimiser)
            val_loss = (
                self._run_epoch(val_loader, criterion) if val_loader else float("nan")
            )
            self._history.append(
                {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
            )

            monitored = val_loss if val_loader else train_loss
            if monitored < self._best_val_loss:
                self._best_val_loss = monitored
                self._best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self._net.state_dict().items()
                }
                if self._checkpoint_path is not None:
                    self.save(self._checkpoint_path)

        if self._best_state is not None:
            self._net.load_state_dict(self._best_state)
        self._net.eval()
        return self

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        self._net.to(self._device)
        self._net.eval()
        tensor = self._to_image_tensor(images)
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, tensor.shape[0], self._batch_size):
                batch = tensor[start : start + self._batch_size].to(self._device)
                probabilities = torch.sigmoid(self._net(batch))
                outputs.append(probabilities.cpu().numpy())
        if not outputs:
            return np.empty((0, self._num_classes), dtype=np.float64)
        return np.concatenate(outputs, axis=0).astype(np.float64)

    # -- persistence ----------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Write the model, its hyper-parameters and history to ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backbone": self._backbone_name,
            "num_classes": self._num_classes,
            "image_size": self._image_size,
            "thresholds": self._thresholds.tolist(),
            "history": self._history,
            "state_dict": self._net.state_dict(),
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> "PackedClothesCNN":
        """Rebuild a detector from a checkpoint written by :meth:`save`."""
        # weights_only=False is safe here: the file is produced by this project
        # and contains only tensors plus plain Python containers.
        payload = torch.load(path, map_location="cpu", weights_only=False)
        detector = cls(
            num_classes=int(payload["num_classes"]),
            backbone=payload.get("backbone", "small_cnn"),
            image_size=int(payload.get("image_size", 64)),
            device=device or "cpu",
            thresholds=payload.get("thresholds"),
        )
        detector._net.load_state_dict(payload["state_dict"])
        detector._net.to(detector._device)
        detector._net.eval()
        detector._history = list(payload.get("history", []))
        return detector
