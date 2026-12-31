"""PFA and matched interventions. Each coordinate corresponds to a feature gain."""

from dataclasses import dataclass

import torch
from torch import Tensor


def energy(activation: Tensor, counts: Tensor, valid: Tensor | None = None) -> Tensor:
    """Sum over valid input positions, divided by the squared number of loss terms."""
    a = activation.float()
    if valid is not None:
        a = a * valid.unsqueeze(-1)
    return a.square().sum(-2) / counts.float().reshape(-1, 1).square()


def gain_statistics(
    activation: Tensor, error: Tensor, counts: Tensor, valid: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Per-example energies and squared gain gradients for one layer.

    Inputs have shape [batch, position, feature]. Error differentiates the
    SUM of loss terms. Count is the number of predictions in each example.
    """
    a = activation.float()
    if valid is not None:
        a = a * valid.unsqueeze(-1)
    diagonal = (a * error.float()).sum(-2).square() / counts.float().reshape(
        -1, 1
    ).square()
    return energy(a, counts), diagonal


@dataclass(frozen=True)
class Atlas:
    """Fixed coefficients and floor, with two task-independent controls."""

    coefficient: Tensor
    floor: Tensor
    generic_ef: Tensor
    generic_product: Tensor

    @classmethod
    def fit(cls, energies: Tensor, squared_gradients: Tensor):
        """Fit on generic examples [sample, layer, feature] using the mean of ratios."""
        if energies.shape != squared_gradients.shape or not len(energies):
            raise ValueError("Provide aligned, nonempty calibration samples")
        for value in (energies, squared_gradients):
            if not torch.isfinite(value).all() or (value < 0).any():
                raise ValueError(
                    "Calibration statistics must be finite and nonnegative"
                )
        mean = energies.mean(0)
        floor = (mean * 0.001).clamp_min(1e-20)
        coefficient = (squared_gradients / (energies + floor)).mean(0)
        return cls(
            coefficient,
            floor,
            squared_gradients.mean(0),
            coefficient.double() * (mean.double() + floor),
        )

    def estimate(self, transferred: Tensor) -> Tensor:
        """Estimate the target diagonal from donor-derived, unfloored energies."""
        if not len(transferred) or transferred.shape[1:] != self.floor.shape:
            raise ValueError("Expected one or more samples with the calibrated shape")
        return (transferred.mean(0) + self.floor) * self.coefficient


def select(score: Tensor, fraction: float, *, largest: bool) -> Tensor:
    """One budget over all layers, with ties broken by flattened feature index."""
    if not 0 <= fraction <= 1 or not torch.isfinite(score).all():
        raise ValueError("Invalid budget or scores")
    order = score.flatten().argsort(descending=largest, stable=True)
    mask = torch.zeros_like(order, dtype=torch.bool)
    mask[order[: round(score.numel() * fraction)]] = True
    return mask.reshape_as(score)


def merge(values: Tensor, scores: Tensor) -> Tensor:
    """Merge a stack of task gains (or updates), averaging zero-weight coordinates."""
    if (
        scores.shape != values.shape
        or (scores < 0).any()
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Expected matching shapes and nonnegative finite scores")
    weights = scores.double()
    total = weights.sum(0)
    out = (weights * values.double()).sum(0) / total.masked_fill(total == 0, 1)
    return torch.where(total > 0, out, values.double().mean(0)).to(values.dtype)


def fidelity(predicted: Tensor, reference: Tensor) -> Tensor:
    """TV, relative L1 and mass ratio for each sample of diagonals."""
    p, q = (x.double().flatten(1) for x in (predicted, reference))
    m, n = p.sum(1, True), q.sum(1, True)
    if (m <= 0).any() or (n <= 0).any():
        raise ValueError("Zero total sensitivity")
    return torch.cat(
        [
            0.5 * (p / m - q / n).abs().sum(1, True),
            (p - q).abs().sum(1, True) / n,
            m / n,
        ],
        dim=1,
    )
