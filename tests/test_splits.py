import json
from pathlib import Path

import numpy as np

from platonic_fisher_atlas.vision import split


def test_vision_confirmation_is_disjoint():
    y = np.tile(np.arange(100), 600)
    x = np.arange(len(y))
    fit, val, cal, tasks = split(y, x)
    old = np.concatenate([fit, val, cal] + [s for t in tasks for s in t[:4]])
    fresh = np.concatenate([s for t in tasks for s in t[4:]])
    assert len(set(fresh)) == 11280
    assert not set(fresh).intersection(old)
    # A pixel-identical image with a new index must be skipped.
    x[fresh[0]] = x[fit[0]]
    t = split(y, x)[3][0]
    assert fresh[0] not in t[4]
    assert [len(g) for g in t] == [64, 64, 256, 1000, 1000, 64, 64]


def test_manifest():
    data = json.loads(
        (Path(__file__).parents[1] / "platonic_fisher_atlas/manifest.json").read_text()
    )
    assert len(data.pop("maps")) == 5120
    assert len(data.pop("generic")) == 640
    assert len(data) == 10
    for v in data.values():
        assert len(v) == 800
        assert len({str(i) for i in v}) == 800
