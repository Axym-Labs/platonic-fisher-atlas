"""Evaluation-only calculations for the development splits. Uses target gradients."""

import json

import torch

from .core import Atlas, fidelity


def sampling(f, a, n):
    """Mean of products, product of means, and equalized total mass per example."""

    def avg(x):
        return x.reshape(-1, n, x.shape[-1]).mean(1)

    totals = f.sum(1, keepdim=True).clamp_min(1e-30)
    return {
        "direct": avg(f),
        "product": avg(a) * avg(f / a),
        "equal": avg(f / totals) * avg(totals),
    }


def decompose(f, a, b, prediction):
    """Rows are per example, columns are gains. Energies already include the floor."""
    target = f.mean(0)
    avg = a.mean(0)
    product = avg * (f / a).mean(0)
    vectors = torch.stack([target - product, product - avg * b, avg * b - prediction])
    torch.testing.assert_close(vectors.sum(0), target - prediction)
    return torch.stack([vectors.sum(1), vectors.abs().sum(1)], dim=1) / target.sum()


def fixed_error(target, energy):
    """Best relative L1 under one shared coefficient per gain via weighted medians."""
    scale = target.sum(1, keepdim=True)
    values, index = (target / energy).sort(dim=0)
    weight = (energy / scale).gather(0, index)
    rank = (weight.cumsum(0) < weight.sum(0, True) * 0.5).sum(0, True)
    b = values.gather(0, rank)
    return float(((target - b * energy).abs() / scale).sum(1).mean())


def factorization(folder, A, F):
    """First four sets are gain-training examples, last two are the scored examples."""
    a = A.reshape(6, 10, 64, -1)
    f = F.reshape(6, 10, 64, -1)
    del A, F
    params = Atlas(
        **torch.load(folder / "calibration.pt", weights_only=True, map_location="cpu")
    )
    pfa = torch.load(
        folder / "score.pt", weights_only=True, map_location="cpu"
    ).reshape(2, 10, -1)
    floor = params.floor.double().flatten()
    b = params.coefficient.double().flatten()
    reference = f[4:].mean(2).reshape(20, -1).double()
    report = {
        "fixed_error": fixed_error(
            reference, a[4:].mean(2).reshape(20, -1).double() + floor
        ),
        "sampling": [],
        "decomposition": [],
        "extra": [],
    }
    for task in range(10):
        ef = f[:, task].double()
        energy = a[:, task].double() + floor
        train = ef[:4].flatten(0, 1)
        act = energy[:4].flatten(0, 1)
        target = ef[4:].mean(1)
        extra = train.view(4, 64, -1).mean(1)
        report["extra"].append(
            [fidelity(extra, t.expand_as(extra)).mean(0).tolist() for t in target]
        )
        report["decomposition"].append(
            [
                decompose(ef[4 + i], energy[4 + i], b, pfa[i, task].double()).tolist()
                for i in range(2)
            ]
        )
        example = {}
        for n in (2, 4, 8, 16, 32, 64, 128, 256):
            example[n] = {
                k: fidelity(v, target.mean(0).expand_as(v)).mean(0).tolist()
                for k, v in sampling(train, act, n).items()
            }
        report["sampling"].append(example)
    (folder / "factorization.json").write_text(json.dumps(report, allow_nan=False))
    print("extra EF", torch.tensor(report["extra"]).mean((0, 1)))
    print("fixed error", report["fixed_error"])
    print("decomposition", torch.tensor(report["decomposition"]).mean((0, 1)))


def coverage_by_task(score, ref):
    # Within ties, each task has equal probability of occupying each tied rank.
    weights = torch.where(score.sum(1, True) > 0, score / score.sum(1, True), 0.1)
    ordered, ix = weights.sort(dim=1, descending=True, stable=True)
    mass = ref.gather(1, ix)
    starts = torch.ones_like(ordered, dtype=torch.long)
    starts[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    rank = starts.cumsum(1) - 1
    total = torch.zeros_like(mass).scatter_add_(1, rank, mass)
    count = torch.zeros_like(mass).scatter_add_(1, rank, torch.ones_like(mass))
    fractional = total.gather(1, rank) / count.gather(1, rank)
    return fractional.sum(2).cumsum(1) / ref.sum((1, 2))[:, None]


def curves(scores):
    """Independent EF mass at the cutoffs used in the paper."""
    ref = scores["direct"].roll(10, 0).flatten(1).double()
    result = {}
    for name in ("pfa", "product", "direct"):
        v = scores[name].double().flatten(1)
        curve = {}
        for key, bins, mult in [("prune", 50, 100), ("sparse", 100, 1000)]:
            order = v.argsort(dim=1, descending=key == "sparse", stable=True)
            cuts = [round(v.size(1) * i / mult) - 1 for i in range(1, bins + 1)]
            mass = ref.gather(1, order).cumsum(1)[:, cuts] / ref.sum(1, True)
            curve[key] = mass.mean(0).tolist()
        coverage = coverage_by_task(v.reshape(2, 10, -1), ref.reshape(2, 10, -1))
        curve["merge"] = coverage.mean(0).tolist()
        result[name] = curve
    return result
