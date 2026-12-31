"""Check task weighting, precision and the distinction between reference sets."""

import json
from pathlib import Path

import numpy as np
import pytest

from summarize import ARMS, contrast, load, measurements_for_split, tasks

RESULTS = Path(__file__).parents[1] / "results"


@pytest.mark.parametrize("fresh", [True, False])
def test_local_summary(tmp_path, fresh):
    folder = tmp_path / "vision"
    folder.mkdir()
    raw = {"original": [[1, 0.9]] * 10}
    for seed in range(3):
        raw[f"dense/{seed}"] = [[1, 0.95]] * 10
        for arm in ARMS:
            for app in ("prune", "sparse", "merge"):
                raw[f"{app}/{arm}/{seed}"] = [[1, 0.7 + seed * 0.1]] * 10
    scores = {a: [[0.1, 1, 1]] * 20 for a in (*ARMS, "other_set")}
    if fresh:
        (folder / "confirmation.json").write_text(json.dumps(raw))
        (folder / "fidelity-fresh.json").write_text(json.dumps(scores))
    else:
        (folder / "development.json").write_text(json.dumps(raw))
        (folder / "fidelity.json").write_text(json.dumps(scores))
        (folder / "factorization.json").write_text(
            json.dumps({"extra": [[[0.2, 1, 1], [0.4, 1, 1]]] * 10})
        )
    data = measurements_for_split(folder, fresh)
    np.testing.assert_allclose(
        tasks(data, "direct", "fidelity")[:, 0], 0.1 if fresh else 0.3
    )
    np.testing.assert_allclose(tasks(data, "pfa", "prune")[:, 1], 75)
    np.testing.assert_allclose(tasks(data, "product", "prune")[:, 1], 70)
    np.testing.assert_allclose(tasks(data, "pfa", "merge")[:, 1], 80 if fresh else 70)


def test_published_comparisons():
    data = load(RESULTS / "language-development.json")
    for app, value in [("prune", 0.240), ("sparse", 0.079), ("merge", 0.059)]:
        avg, _, _ = contrast(data, app, "product", 0, -1)
        assert round(avg, 3) == value
    data = load(RESULTS / "vision-development.json")
    avg, _, wins = contrast(data, "prune", "product", 1, 1)
    assert wins == 0 and round(avg, 2) == -45.72
