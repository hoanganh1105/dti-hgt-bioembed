"""Train-only class balancing for the drug-protein ``binds`` link-prediction task.

Design contract:
    * Balancing touches the TRAIN edge set only. ``TrainEdgeBalancer`` is built
      from train labels alone and re-checks on every call that the tensors it
      receives are exactly that train set, so validation/test edges cannot be
      resampled by accident.
    * Resampling is done with replacement and re-drawn every epoch. No negative
      edge is permanently discarded (unlike undersampling); negatives are simply
      seen less often within a single epoch.
    * Cost-sensitive learning (``compute_pos_weight``) and balanced sampling are
      two alternative arms of the same experiment. Do not stack both at full
      strength: after 50/50 resampling the effective ratio is already ~1:1, so
      also applying ``pos_weight`` ~ 6.5 would over-correct.

Run standalone (same pattern as dataset.py / graph_stats.py):
    python -m src.data.sampling
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch.utils.data import WeightedRandomSampler

__all__ = [
    "SamplingError",
    "InvalidInputError",
    "SingleClassError",
    "SplitLeakageError",
    "ClassBalance",
    "EdgeSplit",
    "BalancedSamplingConfig",
    "TrainEdgeBalancer",
    "validate_binary_labels",
    "compute_class_balance",
    "compute_pos_weight",
    "stratified_edge_split",
    "run_sampling_report",
]

logger = logging.getLogger(__name__)

_SEED_STRIDE: int = 1_000_003  # prime stride so (seed, epoch) pairs of adjacent seeds never collide


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class SamplingError(Exception):
    """Base class for all errors raised by this module."""


class InvalidInputError(SamplingError):
    """Raised when labels, tensor shapes, or configuration values are malformed."""


class SingleClassError(SamplingError):
    """Raised when a label set lacks positives or negatives, making balancing undefined."""


class SplitLeakageError(SamplingError):
    """Raised when train/val/test index sets overlap or contain duplicates."""


# ---------------------------------------------------------------------------
# Label validation and class statistics
# ---------------------------------------------------------------------------
def validate_binary_labels(labels: torch.Tensor, *, name: str = "labels") -> torch.Tensor:
    """Validates a 1-D binary label tensor and returns it as ``torch.long``.

    Args:
        labels: Tensor of shape ``[N]`` with values in {0, 1}. Float labels such
            as the graph's ``edge_label`` (float32) are accepted.
        name: Identifier used in error messages.

    Returns:
        The labels cast to ``torch.long``.

    Raises:
        InvalidInputError: If ``labels`` is not a non-empty 1-D tensor, or holds
            any value outside {0, 1} (NaN included).
    """
    if not isinstance(labels, torch.Tensor):
        raise InvalidInputError(f"{name} must be a torch.Tensor, got {type(labels).__name__}.")
    if labels.ndim != 1 or labels.numel() == 0:
        raise InvalidInputError(
            f"{name} must be a non-empty 1-D tensor, got shape {tuple(labels.shape)}."
        )
    if not bool(((labels == 0) | (labels == 1)).all()):
        raise InvalidInputError(f"{name} must contain only 0/1 values (NaN is not allowed).")
    return labels.long()


@dataclass(frozen=True)
class ClassBalance:
    """Positive/negative counts of a binary label set.

    Attributes:
        num_neg: Number of label-0 samples.
        num_pos: Number of label-1 samples.
    """

    num_neg: int
    num_pos: int

    @property
    def total(self) -> int:
        return self.num_neg + self.num_pos

    @property
    def pos_fraction(self) -> float:
        return self.num_pos / self.total

    @property
    def pos_weight(self) -> float:
        """Negative-to-positive ratio, the usual ``BCEWithLogitsLoss(pos_weight=...)`` value."""
        return self.num_neg / self.num_pos


def compute_class_balance(labels: torch.Tensor) -> ClassBalance:
    """Counts positives and negatives in a binary label tensor.

    Args:
        labels: Tensor of shape ``[N]`` with values in {0, 1}.

    Returns:
        The class counts.

    Raises:
        InvalidInputError: If ``labels`` is malformed (see ``validate_binary_labels``).
        SingleClassError: If either class has zero samples.
    """
    flat = validate_binary_labels(labels)
    num_pos = int((flat == 1).sum())
    num_neg = flat.numel() - num_pos
    if num_pos == 0 or num_neg == 0:
        raise SingleClassError(f"Both classes are required, got num_pos={num_pos}, num_neg={num_neg}.")
    return ClassBalance(num_neg=num_neg, num_pos=num_pos)


def compute_pos_weight(train_labels: torch.Tensor) -> float:
    """Computes the cost-sensitive positive-class weight from TRAIN labels.

    Args:
        train_labels: Binary labels of the train split only. Passing labels of
            the full edge set would leak val/test class statistics into training.

    Returns:
        ``num_neg / num_pos`` of the given labels.

    Raises:
        InvalidInputError: If ``train_labels`` is malformed.
        SingleClassError: If either class is absent.
    """
    return compute_class_balance(train_labels).pos_weight


# ---------------------------------------------------------------------------
# Warm-start (S1) stratified split
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EdgeSplit:
    """Disjoint train/val/test edge indices into the ``binds`` edge list.

    Attributes:
        train: Indices of training edges.
        val: Indices of validation edges.
        test: Indices of test edges.

    Raises:
        InvalidInputError: If any index tensor is not 1-D.
        SplitLeakageError: If the three index sets overlap or contain duplicates.
    """

    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor

    def __post_init__(self) -> None:
        for split_name in ("train", "val", "test"):
            indices = getattr(self, split_name)
            if not isinstance(indices, torch.Tensor) or indices.ndim != 1:
                raise InvalidInputError(f"EdgeSplit.{split_name} must be a 1-D tensor.")
        all_indices = torch.cat([self.train, self.val, self.test])
        if torch.unique(all_indices).numel() != all_indices.numel():
            raise SplitLeakageError("train/val/test indices overlap or contain duplicates.")


def _validate_fractions(val_fraction: float, test_fraction: float) -> None:
    for fraction_name, fraction in (("val_fraction", val_fraction), ("test_fraction", test_fraction)):
        if not 0.0 < fraction < 1.0:
            raise InvalidInputError(f"{fraction_name} must be in (0, 1), got {fraction}.")
    if val_fraction + test_fraction >= 1.0:
        raise InvalidInputError("val_fraction + test_fraction must be < 1.")


def _sorted_concat(parts: List[torch.Tensor]) -> torch.Tensor:
    return torch.sort(torch.cat(parts)).values


def stratified_edge_split(
    labels: torch.Tensor,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 42,
) -> EdgeSplit:
    """Splits edges at random, stratified by label (scenario S1, warm-start).

    Each class is shuffled and cut independently so that train, val and test all
    keep the natural class ratio. This does NOT implement the cold-start
    scenarios S2/S3, which require grouping by drug or protein.

    Args:
        labels: Binary labels of shape ``[N]``.
        val_fraction: Fraction of each class assigned to validation.
        test_fraction: Fraction of each class assigned to test.
        seed: Seed of the shuffling generator; the same seed yields the same split.

    Returns:
        A leakage-checked ``EdgeSplit`` with ascending indices per split.

    Raises:
        InvalidInputError: On malformed labels/fractions, or if a class is too
            small to populate every split.
        SingleClassError: If either class is absent.
    """
    flat = validate_binary_labels(labels)
    _validate_fractions(val_fraction, test_fraction)
    generator = torch.Generator().manual_seed(seed)

    train_parts: List[torch.Tensor] = []
    val_parts: List[torch.Tensor] = []
    test_parts: List[torch.Tensor] = []
    for class_value in (0, 1):
        class_indices = torch.nonzero(flat == class_value, as_tuple=True)[0]
        count = class_indices.numel()
        if count == 0:
            raise SingleClassError(f"No samples with label {class_value}.")
        n_val = int(round(count * val_fraction))
        n_test = int(round(count * test_fraction))
        if n_val < 1 or n_test < 1 or n_val + n_test >= count:
            raise InvalidInputError(
                f"Class {class_value} has {count} samples: too few for val/test fractions "
                f"({val_fraction}, {test_fraction})."
            )
        shuffled = class_indices[torch.randperm(count, generator=generator)]
        val_parts.append(shuffled[:n_val])
        test_parts.append(shuffled[n_val : n_val + n_test])
        train_parts.append(shuffled[n_val + n_test :])

    return EdgeSplit(
        train=_sorted_concat(train_parts),
        val=_sorted_concat(val_parts),
        test=_sorted_concat(test_parts),
    )


# ---------------------------------------------------------------------------
# Train-only balanced resampling
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BalancedSamplingConfig:
    """Settings for ``TrainEdgeBalancer``.

    Attributes:
        target_pos_ratio: Expected positive share of each resampled epoch, in (0, 1).
        epoch_size: Samples drawn per epoch; ``None`` keeps the train-set size.
        seed: Base seed; epoch ``e`` uses a generator derived from ``(seed, e)``.
    """

    target_pos_ratio: float = 0.5
    epoch_size: Optional[int] = None
    seed: int = 42

    def __post_init__(self) -> None:
        if not 0.0 < self.target_pos_ratio < 1.0:
            raise InvalidInputError(f"target_pos_ratio must be in (0, 1), got {self.target_pos_ratio}.")
        if self.epoch_size is not None and self.epoch_size <= 0:
            raise InvalidInputError(f"epoch_size must be positive, got {self.epoch_size}.")


class TrainEdgeBalancer:
    """Draws class-balanced epochs from the TRAIN edges of the ``binds`` relation.

    Sampling is weighted and with replacement: every positive and every negative
    gets a per-sample weight such that the expected positive share of a draw
    equals ``target_pos_ratio``. Draws are deterministic given ``(seed, epoch)``.

    Typical use with any loader that takes explicit edge tensors::

        balancer = TrainEdgeBalancer(train_labels)
        for epoch in range(num_epochs):
            index, label = balancer.resample(train_index, train_label, epoch)
            ...  # build the loader from (index, label) with shuffle=True
    """

    def __init__(
        self,
        train_labels: torch.Tensor,
        config: Optional[BalancedSamplingConfig] = None,
    ) -> None:
        """Builds per-sample weights from train labels.

        Args:
            train_labels: Binary labels of the TRAIN split only, shape ``[N]``.
            config: Sampling settings; defaults to 50/50 draws of size ``N``.

        Raises:
            InvalidInputError: If ``train_labels`` is malformed.
            SingleClassError: If train lacks positives or negatives.
        """
        self._config = config or BalancedSamplingConfig()
        self._labels = validate_binary_labels(train_labels, name="train_labels")
        balance = compute_class_balance(self._labels)

        target = self._config.target_pos_ratio
        weight_pos = target / balance.num_pos
        weight_neg = (1.0 - target) / balance.num_neg
        # float64 because torch.multinomial/WeightedRandomSampler operate on doubles.
        weights = torch.full((balance.total,), weight_neg, dtype=torch.float64)
        weights[self._labels == 1] = weight_pos
        self._weights = weights
        self._epoch_size = self._config.epoch_size or balance.total

        logger.info(
            "balancer_ready n_pos=%d n_neg=%d natural_pos_fraction=%.4f target_pos_ratio=%.2f "
            "epoch_size=%d weight_pos=%.3e weight_neg=%.3e",
            balance.num_pos, balance.num_neg, balance.pos_fraction, target,
            self._epoch_size, weight_pos, weight_neg,
        )

    @property
    def epoch_size(self) -> int:
        """Number of samples drawn per epoch."""
        return self._epoch_size

    def _epoch_generator(self, epoch: int) -> torch.Generator:
        if epoch < 0:
            raise InvalidInputError(f"epoch must be >= 0, got {epoch}.")
        return torch.Generator().manual_seed(self._config.seed * _SEED_STRIDE + epoch)

    def sample_epoch(self, epoch: int = 0) -> torch.Tensor:
        """Draws the train-local indices for one epoch.

        Args:
            epoch: Epoch number; the same ``(seed, epoch)`` always returns the same draw.

        Returns:
            Long tensor of shape ``[epoch_size]`` indexing into the train labels.

        Raises:
            InvalidInputError: If ``epoch`` is negative.
        """
        # replacement=True is required: positives are oversampled, so a draw
        # can exceed the number of distinct positives.
        return torch.multinomial(
            self._weights, self._epoch_size, replacement=True, generator=self._epoch_generator(epoch)
        )

    def sampler(self, epoch: int = 0) -> WeightedRandomSampler:
        """Builds a ``WeightedRandomSampler`` over the train edges.

        For a ``DataLoader`` that iterates an index dataset of the train edges.
        Reusing one sampler across epochs is fine (its generator state advances);
        rebuild it with an explicit ``epoch`` when a run must resume reproducibly.

        Args:
            epoch: Epoch used to derive the generator seed.

        Returns:
            A sampler yielding ``epoch_size`` train-local indices per iteration.

        Raises:
            InvalidInputError: If ``epoch`` is negative.
        """
        return WeightedRandomSampler(
            weights=self._weights.tolist(),
            num_samples=self._epoch_size,
            replacement=True,
            generator=self._epoch_generator(epoch),
        )

    def resample(
        self,
        edge_label_index: torch.Tensor,
        edge_label: torch.Tensor,
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns a balanced epoch of the train edges and their labels.

        Args:
            edge_label_index: Train supervision edges, shape ``[2, N]``.
            edge_label: Train labels, shape ``[N]``; must equal the labels this
                balancer was built from, element for element.
            epoch: Epoch number controlling the draw.

        Returns:
            ``(edge_label_index, edge_label)`` resampled to ``epoch_size`` columns.

        Raises:
            InvalidInputError: If shapes are wrong, or the labels differ from the
                train labels used at construction (e.g. val/test edges or a
                misaligned tensor were passed).
        """
        if edge_label_index.ndim != 2 or edge_label_index.size(0) != 2:
            raise InvalidInputError(
                f"edge_label_index must have shape [2, N], got {tuple(edge_label_index.shape)}."
            )
        labels = validate_binary_labels(edge_label, name="edge_label")
        if edge_label_index.size(1) != labels.numel() or labels.numel() != self._labels.numel():
            raise InvalidInputError(
                "Input size does not match the train set this balancer was built from "
                f"(expected N={self._labels.numel()})."
            )
        if not torch.equal(labels, self._labels):
            raise InvalidInputError(
                "edge_label differs from the train labels used at construction; "
                "refusing to resample a different edge set."
            )
        drawn = self.sample_epoch(epoch)
        return edge_label_index[:, drawn], edge_label[drawn]


# ---------------------------------------------------------------------------
# CLI report
# ---------------------------------------------------------------------------
def _log_split(name: str, labels: torch.Tensor) -> None:
    balance = compute_class_balance(labels)
    logger.info(
        "split=%s n=%d pos=%d neg=%d pos_fraction=%.4f",
        name, balance.total, balance.num_pos, balance.num_neg, balance.pos_fraction,
    )


def run_sampling_report(seed: int = 42) -> None:
    """Applies the S1 split to the saved graph and reports the train-only balancing effect.

    Reads the graph written by ``python -m src.data.dataset``; nothing is
    written to disk.

    Args:
        seed: Seed for the split and the balancer.

    Raises:
        FileNotFoundError: If the processed graph does not exist yet.
        SamplingError: If the graph's ``binds`` labels are unusable.
    """
    from src.data.dataset import DatasetConfig  # deferred: importing it pulls in RDKit/transformers

    graph_path = DatasetConfig().output_graph_path
    if not graph_path.exists():
        raise FileNotFoundError(f"No saved graph at {graph_path}; run `python -m src.data.dataset` first.")
    graph = torch.load(graph_path, weights_only=False)

    labels = validate_binary_labels(graph["drug", "binds", "protein"].edge_label, name="binds edge_label")
    split = stratified_edge_split(labels, seed=seed)
    for split_name, indices in (("train", split.train), ("val", split.val), ("test", split.test)):
        _log_split(split_name, labels[indices])

    train_labels = labels[split.train]
    logger.info("cost_sensitive pos_weight=%.4f (computed from train only)", compute_pos_weight(train_labels))

    balancer = TrainEdgeBalancer(train_labels, BalancedSamplingConfig(seed=seed))
    drawn = balancer.sample_epoch(epoch=0)
    balance = compute_class_balance(train_labels)
    unique_seen = train_labels[torch.unique(drawn)]
    logger.info(
        "balanced_epoch epoch=0 drawn=%d pos_fraction=%.4f unique_pos_coverage=%.3f unique_neg_coverage=%.3f",
        drawn.numel(),
        float(train_labels[drawn].float().mean()),
        int((unique_seen == 1).sum()) / balance.num_pos,
        int((unique_seen == 0).sum()) / balance.num_neg,
    )
    logger.info("val/test were not resampled; they keep the natural class ratio logged above.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")
    run_sampling_report()
