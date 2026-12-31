"""Small CPU checks with analytically known behavior and automatic differentiation."""

import pytest
import torch

from platonic_fisher_atlas import Atlas, gain_statistics, merge, select
from platonic_fisher_atlas.core import fidelity


def test_gain_gradient_matches_autograd():
    # The same gain is applied at all positions, including unscored context tokens.
    rng = torch.Generator().manual_seed(7)
    a = torch.randn(3, 5, 7, generator=rng)
    valid = torch.arange(5) < torch.tensor([5, 4, 3])[:, None]
    counts = valid.sum(1) - 1
    gain = torch.ones(3, 7, requires_grad=True)
    u = a * gain[:, None, :]
    prediction = (u @ torch.randn(7, 4, generator=rng)).cumsum(1)
    loss = (prediction[:, 1:].sin().sum(-1) * valid[:, 1:]).sum(-1)
    error = torch.autograd.grad(loss.sum(), u, retain_graph=True)[0]
    grad = torch.autograd.grad((loss / counts).sum(), gain)[0]
    A, f = gain_statistics(a, error, counts, valid)
    torch.testing.assert_close(f, grad.square(), rtol=3e-5, atol=1e-6)
    torch.testing.assert_close(
        A, (a.square() * valid[:, :, None]).sum(1) / counts[:, None].square()
    )


def test_position_cancellation():
    a = torch.tensor([[[1.0, 2.0], [1.0, 2.0]]])
    A, f = gain_statistics(a, torch.tensor([[[1.0, 1.0], [-1.0, 1.0]]]), torch.ones(1))
    torch.testing.assert_close(A, torch.tensor([[2.0, 8.0]]))
    torch.testing.assert_close(f, torch.tensor([[0.0, 16.0]]))


def test_mean_of_ratios_and_floor():
    a = torch.tensor([[[1.0, 0.0]], [[9.0, 0.0]]])
    f = torch.tensor([[[2.0, 0.0]], [[3.0, 0.0]]])
    atlas = Atlas.fit(a, f)
    b = 0.5 * (2 / 1.005 + 3 / 9.005)
    torch.testing.assert_close(atlas.coefficient, torch.tensor([[b, 0.0]]))
    torch.testing.assert_close(atlas.estimate(a), torch.tensor([[b * 5.005, 0.0]]))
    assert atlas.floor[0, 1] > 0
    assert atlas.generic_ef[0, 0] != atlas.generic_product[0, 0]


def test_budget_global_and_stable():
    scores = torch.tensor([[3.0, 1.0, 1.0], [2.0, 4.0, 5.0]])
    assert select(scores, 1 / 6, largest=False).flatten().tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert select(scores, 0.5, largest=True).sum() == 3
    with pytest.raises(ValueError):
        select(scores, 1.1, largest=False)


def test_merge_and_zero_weight_fallback():
    gains = torch.tensor([[1.0, 2.0], [3.0, 8.0]])
    scores = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
    torch.testing.assert_close(merge(gains, scores), torch.tensor([2.5, 5.0]))
    torch.testing.assert_close(merge(gains, scores), merge(gains, 100 * scores))


def test_fidelity_scale_and_allocation():
    p = torch.tensor([[1.0, 0.0], [2.0, 2.0]])
    q = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    torch.testing.assert_close(
        fidelity(p, q),
        torch.tensor([[1.0, 2.0, 1.0], [0.0, 1.0, 2.0]], dtype=torch.double),
    )


def test_bad_statistics():
    a = torch.ones(4, 2, 7)
    with pytest.raises(ValueError):
        Atlas.fit(a, -a)
    with pytest.raises(ValueError):
        Atlas.fit(a, a[:3])
    with pytest.raises(ValueError):
        Atlas.fit(a, a).estimate(a[:0])


def test_fixed_calibration_and_sampling():
    from platonic_fisher_atlas.diagnostics import decompose, fixed_error, sampling

    a = torch.tensor(
        [[1.0, 2.0], [3.0, 1.0], [5.0, 0.5], [1.0, 1.0]], dtype=torch.double
    )
    f = torch.tensor(
        [[2.0, 2.0], [4.0, 5.0], [3.0, 1.0], [2.0, 4.0]], dtype=torch.double
    )
    values = f / a
    brute = torch.stack([((f - a * b).abs() / f.sum(1, True)).mean(0) for b in values])
    assert abs(fixed_error(f, a) - brute.min(0).values.sum()) < 1.0e-12
    b = values.mean(0)
    prod = sampling(f, a, 4)["product"]
    torch.testing.assert_close(prod[0], a.mean(0) * b)
    torch.testing.assert_close(sampling(f, a, 1)["product"], f)
    parts = decompose(f, a, b, prod[0])
    assert parts[1:].abs().max() == 0


def test_ties_in_merging():
    from platonic_fisher_atlas.diagnostics import coverage_by_task

    ref = torch.arange(80).double().view(2, 10, 4)
    expected = torch.arange(1, 11, dtype=torch.double) / 10
    torch.testing.assert_close(
        coverage_by_task(torch.ones_like(ref), ref), expected.expand(2, -1)
    )
