"""Detector abstraction and its interchangeable implementations.

:class:`ClothingDetector` fixes the interface (``fit`` / ``predict_proba`` /
``predict`` / ``save`` / ``load``) and owns the decision thresholds:

* :class:`ColorHistogramDetector` -- colour histograms + logistic regression.
* :class:`FrozenFeatureDetector` -- frozen ResNet-18 features + logistic
  regression. This is the baseline for the real photos.
* :class:`PackedClothesCNN` -- a network trained as a multi-label model with
  ``BCEWithLogitsLoss`` and best-epoch selection.

All consume ``(N, H, W, 3)`` uint8 RGB arrays and return presence probabilities
``(N, num_classes)``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import v2

from .dataset import NUM_ITEMS
from .models import PretrainedResNet, build_model
from .utils import set_seed


def _as_batch(images: np.ndarray) -> np.ndarray:
    array = np.asarray(images)
    if array.ndim == 3:
        array = array[None]
    if array.ndim != 4 or array.shape[-1] != 3 or array.dtype != np.uint8:
        raise ValueError("images must be uint8 with shape (N, H, W, 3)")
    return array


def _to_image_tensor(images: np.ndarray) -> torch.Tensor:
    """``(N, H, W, 3)`` uint8 -> ``(N, 3, H, W)`` float32 in ``[0, 1]``."""
    array = np.ascontiguousarray(_as_batch(images).transpose(0, 3, 1, 2))
    return torch.from_numpy(array).float() / 255.0


def _pick_device(device: str | None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


class ClothingDetector(ABC):
    """Abstract base class for clothing-presence detectors.

    An item is predicted present when its probability reaches the item's
    threshold, and missing otherwise. Thresholds are read through
    :attr:`thresholds`, which returns a copy, and are stored by :meth:`save`:
    save a detector *after* tuning them.
    """

    #: Name written to checkpoints so that :meth:`load` finds the right class.
    KIND: str = ""

    def __init__(
        self,
        num_classes: int = NUM_ITEMS,
        *,
        image_size: int = 64,
        thresholds: Sequence[float] | None = None,
    ) -> None:
        self._num_classes = int(num_classes)
        self._image_size = int(image_size)
        self._thresholds = self._coerce_thresholds(thresholds)

    def _coerce_thresholds(self, thresholds: Sequence[float] | None) -> np.ndarray:
        if thresholds is None:
            return np.full(self._num_classes, 0.5, dtype=np.float64)
        values = np.asarray(thresholds, dtype=np.float64).reshape(-1)
        if values.size != self._num_classes:
            raise ValueError(f"expected {self._num_classes} thresholds, got {values.size}")
        return values.copy()

    # -- accessors ------------------------------------------------------------
    @property
    def num_classes(self) -> int:
        """Number of clothing items the detector predicts."""
        return self._num_classes

    @property
    def image_size(self) -> int:
        """Side length of the expected input photos."""
        return self._image_size

    @property
    def thresholds(self) -> np.ndarray:
        """Copy of the per-item decision thresholds."""
        return self._thresholds.copy()

    @property
    def history(self) -> list[dict]:
        """Copy of the per-epoch training log (empty if there are no epochs)."""
        return []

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

        The optional validation pair drives early stopping and must never be
        the test split.
        """

    @abstractmethod
    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        """Return presence probabilities ``(N, num_classes)`` in ``[0, 1]``."""

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Return 0/1 presence predictions ``(N, num_classes)``."""
        return (self.predict_proba(images) >= self._thresholds).astype(np.int64)

    # -- persistence ----------------------------------------------------------
    @abstractmethod
    def _state(self) -> dict:
        """What the subclass needs to be rebuilt, as tensors and plain values."""

    @classmethod
    @abstractmethod
    def _from_state(cls, state: dict, *, device: str | None, **shared) -> "ClothingDetector":
        """Rebuild a detector from :meth:`_state` and the shared arguments."""

    def save(self, path: str | Path) -> Path:
        """Write the detector, including its current thresholds, to ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "kind": self.KIND,
                "num_classes": self._num_classes,
                "image_size": self._image_size,
                "thresholds": self._thresholds.tolist(),
                "state": self._state(),
            },
            path,
        )
        return path

    @staticmethod
    def load(path: str | Path, *, device: str | None = None) -> "ClothingDetector":
        """Rebuild any detector written by :meth:`save`."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        kinds = {cls.KIND: cls for cls in ClothingDetector.__subclasses__()}
        if payload.get("kind") not in kinds:
            raise ValueError(f"{path} is not a Travel Helper checkpoint; train it again")
        return kinds[payload["kind"]]._from_state(
            payload["state"],
            device=device,
            num_classes=payload["num_classes"],
            image_size=payload["image_size"],
            thresholds=payload["thresholds"],
        )


class _ItemClassifiers:
    """One logistic regression per item on raw or standardised features."""

    def __init__(self, C: float, class_weight: str | None, standardise: bool) -> None:
        self._C = float(C)
        self._class_weight = class_weight
        self._standardise = bool(standardise)
        self._parameters: dict[str, torch.Tensor] | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> None:
        features = np.asarray(features, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        mean, scale = np.zeros(features.shape[1]), np.ones(features.shape[1])
        if self._standardise:
            mean, scale = features.mean(axis=0), features.std(axis=0)
            scale[scale == 0] = 1.0
        scaled = (features - mean) / scale

        weights = np.zeros((labels.shape[1], features.shape[1]))
        biases = np.zeros(labels.shape[1])
        for item, column in enumerate(labels.T):
            if np.unique(column).size < 2:  # always present or always absent
                biases[item] = 20.0 if column[0] else -20.0
                continue
            # scikit-learn 1.10 replaces C by alpha = 1 / C.
            model = LogisticRegression(
                alpha=1.0 / self._C, class_weight=self._class_weight, max_iter=2000
            ).fit(scaled, column)
            weights[item], biases[item] = model.coef_[0], model.intercept_[0]
        self._parameters = {
            "mean": torch.from_numpy(mean),
            "scale": torch.from_numpy(scale),
            "weights": torch.from_numpy(weights),
            "biases": torch.from_numpy(biases),
        }

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self._parameters is None:
            raise RuntimeError("fit() must be called before predict_proba()")
        p = self._parameters
        x = (torch.from_numpy(np.asarray(features, dtype=np.float64)) - p["mean"]) / p["scale"]
        return torch.sigmoid(x @ p["weights"].T + p["biases"]).numpy()

    def state(self) -> dict:
        if self._parameters is None:
            raise RuntimeError("fit() must be called before save()")
        return dict(self._parameters)

    def restore(self, parameters: dict) -> None:
        self._parameters = dict(parameters)


class ColorHistogramDetector(ClothingDetector):
    """RGB + HSV colour histograms with one logistic regression per item."""

    KIND = "color_histogram"

    def __init__(
        self,
        num_classes: int = NUM_ITEMS,
        *,
        bins: int = 8,
        hsv_bins: int = 8,
        C: float = 1.0,
        class_weight: str | None = "balanced",
        seed: int = 0,  # unused: fitting is deterministic
        image_size: int = 64,
        thresholds: Sequence[float] | None = None,
    ) -> None:
        super().__init__(num_classes, image_size=image_size, thresholds=thresholds)
        self._bins = int(bins)
        self._hsv_bins = int(hsv_bins)
        self._classifiers = _ItemClassifiers(C, class_weight, standardise=False)

    @staticmethod
    def _histogram(channel: np.ndarray, bins: int) -> np.ndarray:
        counts, _ = np.histogram(channel, bins=bins, range=(0, 256))
        return counts / counts.sum()

    def _extract_features(self, images: np.ndarray) -> np.ndarray:
        rows = []
        for image in _as_batch(images):
            hsv = np.asarray(Image.fromarray(image).convert("HSV"))
            rows.append(
                np.concatenate(
                    [self._histogram(image[..., c], self._bins) for c in range(3)]
                    + [self._histogram(hsv[..., c], self._hsv_bins) for c in range(3)]
                )
            )
        return np.stack(rows)

    def fit(self, images, labels, *, val_images=None, val_labels=None):
        self._classifiers.fit(self._extract_features(images), labels)
        return self

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self._classifiers.predict_proba(self._extract_features(images))

    def _state(self) -> dict:
        return {
            "bins": self._bins,
            "hsv_bins": self._hsv_bins,
            "classifiers": self._classifiers.state(),
        }

    @classmethod
    def _from_state(cls, state, *, device, **shared):
        detector = cls(bins=state["bins"], hsv_bins=state["hsv_bins"], **shared)
        detector._classifiers.restore(state["classifiers"])
        return detector


class FrozenFeatureDetector(ClothingDetector):
    """Baseline: frozen ImageNet ResNet-18 features + logistic regression.

    Only the logistic regressions learn, so the result does not depend on the
    training seed. When ``C`` is a list, the value with the lowest validation
    loss is kept, as the network keeps its best epoch.
    """

    KIND = "frozen_features"

    def __init__(
        self,
        num_classes: int = NUM_ITEMS,
        *,
        C: float | Sequence[float] = 1.0,
        class_weight: str | None = "balanced",
        seed: int = 0,  # unused: fitting is deterministic
        image_size: int = 224,
        batch_size: int = 16,
        device: str | None = None,
        thresholds: Sequence[float] | None = None,
        pretrained: bool = True,
    ) -> None:
        super().__init__(num_classes, image_size=image_size, thresholds=thresholds)
        self._batch_size = int(batch_size)
        self._device = _pick_device(device)
        self._net = PretrainedResNet(num_classes, pretrained=pretrained).to(self._device).eval()
        self._candidates = [
            _ItemClassifiers(value, class_weight, standardise=True) for value in np.atleast_1d(C)
        ]
        self._classifiers = self._candidates[0]

    def _extract_features(self, images: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            parts = [
                self._net.features(batch.to(self._device)).cpu()
                for batch in _to_image_tensor(images).split(self._batch_size)
            ]
        return torch.cat(parts).numpy()

    def fit(self, images, labels, *, val_images=None, val_labels=None):
        features = self._extract_features(images)
        for candidate in self._candidates:
            candidate.fit(features, labels)
        if len(self._candidates) > 1:
            if val_images is None or val_labels is None:
                raise ValueError("choosing C needs validation photos")
            val_features = self._extract_features(val_images)
            truth = torch.from_numpy(np.asarray(val_labels, dtype=np.float64))
            losses = [
                nn.functional.binary_cross_entropy(
                    torch.from_numpy(candidate.predict_proba(val_features)), truth
                ).item()
                for candidate in self._candidates
            ]
            self._classifiers = self._candidates[int(np.argmin(losses))]
        return self

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self._classifiers.predict_proba(self._extract_features(images))

    def _state(self) -> dict:
        return {
            "backbone": {k: v.cpu() for k, v in self._net.backbone.state_dict().items()},
            "classifiers": self._classifiers.state(),
        }

    @classmethod
    def _from_state(cls, state, *, device, **shared):
        detector = cls(device=device, pretrained=False, **shared)
        detector._net.backbone.load_state_dict(state["backbone"])
        detector._classifiers.restore(state["classifiers"])
        return detector


class PackedClothesCNN(ClothingDetector):
    """Convolutional network trained as a multi-label classifier.

    Training runs through the backbone's phases. After every epoch the
    validation loss is logged; the weights of the epoch with the lowest
    validation loss are kept, and each phase starts from the best weights so far.

    Parameters
    ----------
    backbone / backbone_kwargs:
        Architecture name for :func:`travel_helper.models.build_model` and its
        extra arguments.
    phases:
        ``[{"name", "epochs", "lr"}, ...]``. When omitted, the backbone's phases
        all use ``epochs`` and ``lr``.
    patience:
        End a phase after this many epochs without improvement (``None``: never).
    augment:
        Apply random mirroring, small tilts and colour changes to training
        photos.
    quarter_turns:
        Also augment with vertical flips and 90 degree turns, for photos taken
        from above, which have no "up".
    """

    KIND = "packed_cnn"

    def __init__(
        self,
        num_classes: int = NUM_ITEMS,
        *,
        backbone: str = "small_cnn",
        backbone_kwargs: dict | None = None,
        image_size: int = 64,
        epochs: int = 5,
        lr: float = 1e-3,
        phases: Sequence[dict] | None = None,
        patience: int | None = None,
        augment: bool = False,
        quarter_turns: bool = False,
        weight_decay: float = 0.0,
        batch_size: int = 16,
        device: str | None = None,
        seed: int = 0,
        thresholds: Sequence[float] | None = None,
    ) -> None:
        super().__init__(num_classes, image_size=image_size, thresholds=thresholds)
        self._backbone_name = backbone
        self._backbone_kwargs = dict(backbone_kwargs or {})
        self._patience = patience
        self._weight_decay = float(weight_decay)
        self._batch_size = int(batch_size)
        self._seed = int(seed)
        self._device = _pick_device(device)
        self._augment = (
            v2.Compose(
                [
                    v2.RandomHorizontalFlip(),
                    *(
                        [
                            v2.RandomVerticalFlip(),
                            v2.RandomApply([v2.RandomRotation((90, 90))], p=0.5),
                        ]
                        if quarter_turns
                        else []
                    ),
                    v2.RandomRotation(15),
                    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
                ]
            )
            if augment
            else None
        )
        set_seed(self._seed)  # the new layers are initialised here
        self._net = build_model(backbone, num_classes=num_classes, **self._backbone_kwargs)
        self._net.to(self._device)
        self._phases = [
            dict(phase)
            for phase in phases
            or [{"name": name, "epochs": epochs, "lr": lr} for name in self._net.phases]
        ]
        self._history: list[dict] = []

    @property
    def history(self) -> list[dict]:
        return [dict(entry) for entry in self._history]

    # -- training -------------------------------------------------------------
    def _loader(self, images, labels, *, shuffle: bool) -> DataLoader:
        targets = torch.from_numpy(np.asarray(labels, dtype=np.float32))
        return DataLoader(
            TensorDataset(_to_image_tensor(images), targets),
            batch_size=self._batch_size,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(self._seed) if shuffle else None,
        )

    def _run_epoch(self, loader: DataLoader, criterion, optimiser=None) -> float:
        training = optimiser is not None
        self._net.train(training)
        total_loss, count = 0.0, 0
        with torch.set_grad_enabled(training):
            for images, labels in loader:
                if training and self._augment is not None:
                    images = torch.stack([self._augment(image) for image in images])
                images, labels = images.to(self._device), labels.to(self._device)
                loss = criterion(self._net(images), labels)
                if training:
                    optimiser.zero_grad()
                    loss.backward()
                    optimiser.step()
                total_loss += loss.item() * len(images)
                count += len(images)
        return total_loss / count

    def fit(self, images, labels, *, val_images=None, val_labels=None):
        set_seed(self._seed)
        train_loader = self._loader(images, labels, shuffle=True)
        val_loader = (
            self._loader(val_images, val_labels, shuffle=False)
            if val_images is not None and val_labels is not None
            else None
        )
        criterion = nn.BCEWithLogitsLoss()
        self._history = []
        best_loss, best_state = math.inf, None

        for phase in self._phases:
            if best_state is not None:
                self._net.load_state_dict(best_state)
            self._net.set_phase(phase["name"])
            optimiser = torch.optim.Adam(
                [p for p in self._net.parameters() if p.requires_grad],
                lr=float(phase["lr"]),
                weight_decay=self._weight_decay,
            )
            stale = 0
            for _ in range(int(phase["epochs"])):
                train_loss = self._run_epoch(train_loader, criterion, optimiser)
                val_loss = self._run_epoch(val_loader, criterion) if val_loader else None
                monitored = train_loss if val_loss is None else val_loss
                improved = monitored < best_loss
                self._history.append(
                    {
                        "epoch": len(self._history) + 1,
                        "phase": phase["name"],
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "best": improved,
                    }
                )
                if improved:
                    best_loss, stale = monitored, 0
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self._net.state_dict().items()
                    }
                else:
                    stale += 1
                    if self._patience is not None and stale >= self._patience:
                        break

        if best_state is not None:
            self._net.load_state_dict(best_state)
        self._net.eval()
        return self

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        self._net.eval()
        with torch.no_grad():
            parts = [
                torch.sigmoid(self._net(batch.to(self._device))).cpu()
                for batch in _to_image_tensor(images).split(self._batch_size)
            ]
        return torch.cat(parts).numpy().astype(np.float64)

    # -- persistence ----------------------------------------------------------
    def _state(self) -> dict:
        return {
            "backbone": self._backbone_name,
            "backbone_kwargs": self._backbone_kwargs,
            "history": self.history,
            "weights": {k: v.detach().cpu() for k, v in self._net.state_dict().items()},
        }

    @classmethod
    def _from_state(cls, state, *, device, **shared):
        kwargs = dict(state["backbone_kwargs"])
        if state["backbone"] == "resnet18":
            kwargs["pretrained"] = False  # the saved weights replace them
        detector = cls(
            backbone=state["backbone"], backbone_kwargs=kwargs, device=device, **shared
        )
        detector._net.load_state_dict(state["weights"])
        detector._net.eval()
        detector._history = [dict(entry) for entry in state["history"]]
        return detector
