"""Average task-level measurements in results/, or summarize a local run."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

ARMS = ("generic", "product", "pfa", "direct")
APPS = ("prune", "sparse", "merge")


def load(path):
    return json.loads(path.read_text())


def measurements_for_split(folder, fresh):
    """Pruning varies by score set, sparse and merged models by training seed."""
    raw = load(folder / ("confirmation.json" if fresh else "development.json"))
    estimates = load(folder / ("fidelity-fresh.json" if fresh else "fidelity.json"))
    if not fresh:
        # The development baseline averages four independent EFs per reference set.
        extra = np.asarray(load(folder / "factorization.json")["extra"])
        estimates["other_set"] = extra.transpose(1, 0, 2).reshape(20, 3)
    seeds = 3 if fresh else 1

    def measurements(names):
        block = np.array([raw[name] for name in names])
        if (
            block.shape != (len(names), 10, 2 if folder.name == "vision" else 1)
            or not np.isfinite(block).all()
        ):
            raise ValueError(f"Incomplete measurements in {names}")
        if folder.name == "vision":
            # Restore integer counts before converting the 1,000-image tasks to percent.
            correct = block[:, :, 1] * 1000
            if (np.abs(correct - np.rint(correct)) > 1e-4).any():
                raise ValueError("Vision accuracy must be based on 1,000 images")
            block[:, :, 1] = np.rint(correct) / 10
        return block.tolist()

    out = {
        "baseline": {
            "original": measurements(["original"])[0],
            "dense": measurements([f"dense/{i}" for i in range(seeds)]),
        }
    }
    for arm in ARMS:
        key = arm if arm != "direct" else "other_set"
        out[arm] = {
            "fidelity": np.asarray(estimates[key]).reshape(2, 10, 3).mean(0).tolist()
        }
        for app in APPS:
            n = (2 if arm in ("pfa", "direct") else 1) if app == "prune" else seeds
            out[arm][app] = measurements([f"{app}/{arm}/{i}" for i in range(n)])
    if not fresh:
        out["baseline"]["dense"] = out["baseline"]["dense"][0]
        for key in ARMS:
            for app in APPS:
                out[key][app] = np.mean(out[key][app], axis=0).tolist()
    return out


def tasks(data, key, metric):
    values = np.asarray(data[key][metric])
    return values.mean(0) if values.ndim == 3 else values


def contrast(data, metric, control, index, scale):
    """Condition on the seeds and resample tasks in pairs, keeping all arms aligned."""
    a = tasks(data, "pfa", metric)[:, index]
    b = tasks(data, control, metric)[:, index]
    delta = scale * (a - b)
    draws = np.random.default_rng(411).integers(10, size=(20000, 10))
    bounds = np.quantile(delta[draws].mean(1), [0.025, 0.975])
    return delta.mean(), bounds, int((delta > 0).sum())


def report(data, mode):
    print(mode, "   TV, relative L1, mass ratio | pruning | sparse | merging")
    for key in ARMS:
        means = [tasks(data, key, m).mean(0) for m in ("fidelity", *APPS)]
        print(
            f"{key:8}",
            " | ".join(" ".join(f"{n:.5f}" for n in values) for values in means),
        )
    for label in ("original", "dense"):
        print(
            label, " ".join(f"{n:.5f}" for n in tasks(data, "baseline", label).mean(0))
        )
    for app in APPS:
        for control in ("product", "direct"):
            mean, bounds, wins = contrast(
                data, app, control, -1, 1 if mode == "vision" else -1
            )
            print(
                f"{app} PFA improvement over {control}: {mean:.5f} "
                f"[{bounds[0]:.5f}, {bounds[1]:.5f}], {wins}/10 favorable"
            )
        if app != "prune" and np.asarray(data["pfa"][app]).ndim == 3:
            for key in ARMS:
                means = np.asarray(data[key][app]).mean(1)
                print(
                    app,
                    key,
                    "means by seed",
                    means.round(5).tolist(),
                    "SD",
                    means.std(0, ddof=1).round(5),
                )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        help="A local PFA_DATA folder",
    )
    parser.add_argument("--split", choices=("development", "confirmation"))
    parser.add_argument("--mode", choices=("language", "vision", "olmicro"))
    args = parser.parse_args()
    if args.mode == "olmicro" and (not args.run or args.split == "confirmation"):
        parser.error("Use --run with a local Olmicro development run.")
    for mode in [args.mode] if args.mode else ("language", "vision"):
        default = (
            ("development",) if mode == "olmicro" else ("development", "confirmation")
        )
        for split in [args.split] if args.split else default:
            print(split)
            if args.run:
                data = measurements_for_split(args.run / mode, split == "confirmation")
            else:
                data = load(Path(__file__).parent / "results" / f"{mode}-{split}.json")
            report(data, mode)
