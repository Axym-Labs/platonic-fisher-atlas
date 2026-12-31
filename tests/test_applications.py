"""Exercise all scoring rules, disjoint evaluation and checkpoint reuse on CPU."""

import numpy as np
import torch

from platonic_fisher_atlas.applications import checkpoint, evaluate


class TinyModel:
    def __init__(self):
        self.calls = 0

    def evaluate(self, i, value=None, prune=False, fresh=False):
        assert fresh
        self.calls += 1
        if value is None:
            return [0.0]
        if prune:
            assert value.dtype == torch.bool and value.sum() == 7
        return [float(value.double().mean())]


def test_evaluate_all_methods(tmp_path):
    for i in range(10):
        for key in ("dense", "pfa", "product", "generic", "direct"):
            torch.save(torch.full((1, 10), float(i)), checkpoint(tmp_path, 0, key, i))
    x = torch.arange(10).expand(20, 1, -1).float()
    scores = {"pfa": x, "product": x, "generic": x, "direct": x}
    scores["pfa"] = x * torch.arange(20).reshape(-1, 1, 1)
    model = TinyModel()
    res = evaluate(model, tmp_path, scores, [0], True)
    assert np.mean(res["merge/product/0"]) == 4.5
    assert np.mean(res["merge/pfa/0"]) > 4.5
    assert res["merge/product/0"] == res["merge/generic/0"]
    assert res["sparse/pfa/0"] == [[float(i)] for i in range(10)]
    assert len(res["prune/pfa/1"]) == 10
    model.calls = 0
    assert res == evaluate(model, tmp_path, scores, [0], True)
    assert model.calls == 0
