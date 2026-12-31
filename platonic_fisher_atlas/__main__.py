"""Run one stage in its own process to release GPU memory between stages."""

import argparse

import torch

from .core import Atlas, fidelity
from .settings import DATA, VISION, download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("language", "vision"))
    parser.add_argument(
        "stage",
        choices=(
            "download",
            "prepare",
            "fit",
            "calibrate",
            "energy",
            "refine",
            "score",
            "direct",
            "fidelity",
            "train",
            "evaluate",
        ),
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="New evaluation or fidelity examples, with frozen training masks",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--wiki", help="Path to Wikipedia 20231101.en shard 0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    stage = args.stage
    if args.fresh and stage not in ("score", "direct", "fidelity", "evaluate"):
        parser.error("--fresh applies only to evaluation and fidelity")
    lang = args.mode == "language"
    folder = DATA if lang else VISION
    folder.mkdir(parents=True, exist_ok=True)
    suffix = "-fresh" if args.fresh else ""
    if stage == "download":
        download(args.mode)
        return
    if lang:
        from . import language as impl
    else:
        from . import vision as impl
    if stage == "prepare":
        if lang:
            from .texts import prepare

            prepare(args.wiki)
        else:
            impl.readout()
    elif stage == "fit":
        if lang:
            from .ridge import fit

            fit()
        else:
            impl.fit()
    elif stage == "calibrate":
        impl.calibrate()
    elif stage in ("energy", "refine"):
        if not lang:
            parser.error("DINOv3 uses ridge maps directly")
        from .refine import refine

        refine(profile=stage == "refine")
    elif stage in ("score", "direct"):
        result = impl.score(args.fresh) if stage == "score" else impl.direct(args.fresh)
        torch.save(result.cpu(), folder / (stage + suffix + ".pt"))
    else:

        def load(name):
            return torch.load(
                folder / (name + ".pt"), weights_only=True, map_location="cpu"
            )

        atlas = Atlas(**load("calibration"))
        # Confirmation interventions retain the original masks, training sets and weights.
        tag = suffix if stage == "fidelity" else ""
        pfa = load("score" + tag)
        direct = load("direct" + tag)
        scores = {
            "pfa": pfa,
            "product": atlas.generic_product.expand_as(pfa),
            "generic": atlas.generic_ef.expand_as(pfa),
            "direct": direct,
        }
        if stage == "fidelity":
            import json

            from .diagnostics import curves

            ranks = curves(scores)
            (folder / ("curves" + suffix + ".json")).write_text(
                json.dumps(ranks, allow_nan=False)
            )
            scores["other_set"] = scores.pop("direct").roll(10, 0)
            report = {}
            for name, val in scores.items():
                values = fidelity(val, direct)
                print(name, values.mean(0).tolist())
                report[name] = values.tolist()
            (folder / ("fidelity" + suffix + ".json")).write_text(
                json.dumps(report, allow_nan=False)
            )
        else:
            from .applications import Language, Vision, evaluate, train

            model = Language() if lang else Vision()
            if stage == "train":
                train(model, folder, scores, args.seeds)
            else:
                evaluate(model, folder, scores, args.seeds, args.fresh)


if __name__ == "__main__":
    main()
