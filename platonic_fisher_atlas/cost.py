"""Model FLOPs for the PFA experiment. Read matrix sizes from frozen checkpoint headers."""

import json
from math import prod
from pathlib import Path

import numpy as np
from safetensors import safe_open

from . import ridge as maps
from . import texts
from .language import generic
from .settings import CROSS, DATA, MODEL, SMALL, snapshot

if CROSS:
    raise ValueError("This accounting assumes the Qwen donor.")


def header(path):
    sizes = {}
    for p in Path(path).glob("*.safetensors"):
        with safe_open(p, framework="pt") as f:
            sizes.update(
                {
                    k: v
                    for k in f.keys()
                    if k.endswith(".weight")
                    and len(v := f.get_slice(k).get_shape()) >= 2
                }
            )
    assert sizes
    return sizes


def qwen(model):
    q = json.loads((Path(model) / "config.json").read_text())["text_config"]
    d = q["hidden_size"]
    L = q["num_hidden_layers"]
    h = q["intermediate_size"]
    prefix = "model.language_model.layers."
    weights = {
        k[len(prefix) :]: prod(v)
        for k, v in header(model).items()
        if k.startswith(prefix)
    }
    w = sum(weights.values())
    first = sum(v for k, v in weights.items() if k.startswith("0."))
    assert weights["0.mlp.down_proj.weight"] == d * h
    na = q["layer_types"].count("full_attention")
    nr = L - na
    assert q["layer_types"][0] == "linear_attention"
    # Two attention products per causal pair. Gated delta: read, rank-one update, read.
    a = 4 * na * q["head_dim"] * q["num_attention_heads"]
    r = (
        6
        * q["linear_num_value_heads"]
        * q["linear_value_head_dim"]
        * q["linear_key_head_dim"]
    )

    def cost(t):
        links = t * (t + 1) / 2
        body = 2 * w * t
        mix = a * links + r * nr * t
        head = 2 * d * q["vocab_size"] * (t - 4)
        bwd = 2 * (w - first + d * h) * t + 2 * (mix - r * t) + head
        return body + mix, body + mix + head + bwd

    print("decoder", L, d, h, w, first)
    return cost


def vision(size, d, L):
    path = snapshot("vit_s" if size == "small" else "vit_l")
    weights = header(path)
    w = sum(prod(v) for k, v in weights.items() if k.startswith("blocks."))
    assert w == L * 12 * d * d
    t = 201
    patch = 2 * 196 * prod(weights["patch_embed.proj.weight"])
    body = 2 * w * t
    mix = 4 * d * t * t * L
    head = 2 * d * 100
    bwd = 2 * (w - 8 * d * d) * t + 2 * mix * (L - 1) // L + head
    return patch + body + mix, patch + body + mix + head + bwd


def report(tag, example, first, train, parts, generic):
    # First scoring set for training/merging, both sets equally for pruning.
    example = np.array(example)
    first = np.array(first)
    tasks = np.stack([64 * example, 64 * first + train, 10 * (64 * first + train)])
    fit = sum(parts.values())
    print(
        tag,
        "example GF",
        example / 1e9,
        "first GF",
        first / 1e9,
        "train TF",
        train / 1e12,
    )
    print(tag, "intervention TF", tasks / 1e12)
    print(
        "savings %",
        100 * (1 - tasks[:, 1] / tasks[:, 0]),
        "ratio",
        tasks[:, 0] / tasks[:, 1],
    )
    print(
        "fit TF",
        {k: round(v / 1e12, 2) for k, v in parts.items()},
        fit / 1e12,
        "generic",
        generic / 1e12,
    )
    print(
        "break even examples",
        fit / (example[0] - example[1]),
        "64-example tasks",
        fit / 64 / (example[0] - example[1]),
    )
    return dict(
        example=example.tolist(),
        first=first.tolist(),
        train=float(train),
        tasks=tasks.tolist(),
        fit=parts,
        generic=generic,
    )


target, donor = qwen(MODEL), qwen(SMALL)
seq = generic() + texts.score_rows()
base = np.array(list(map(len, seq[:640])), dtype=float)
task = np.array(list(map(len, seq[640:])), dtype=float)
tr = np.array(
    [len(row) for task in texts.tasks() for row in task[320:576]], dtype=float
)
assert (task.size, tr.size, task.sum()) == (1280, 2560, 75234)

print("lengths", task.mean(), task[:640].mean(), tr.mean(), base[:512].mean())
p = 1024 * 6 + 1
d = 2560
L = 32
h = 9216
proj = 2 * L * 2 * d * h
mapping = 2 * L * p * d
pred = mapping + proj


def lang(t):
    return [target(t)[1].mean(), (donor(t)[0] + pred * t).mean()]


print(
    "PFA GF breakdown",
    donor(task)[0].mean() / 1e9,
    mapping * task.mean() / 1e9,
    proj * task.mean() / 1e9,
)
raw = np.array(
    list(map(len, json.loads((DATA / "maps.json").read_text()))), dtype=float
)
assert len(raw) == 5120
rng = np.random.default_rng(20261231)
extra = raw[
    np.r_[
        rng.choice(4800, 1024, replace=False),
        rng.choice(np.arange(4800, 5120), 128, replace=False),
    ]
]


def pair(t):
    return float(sum(donor(t)[0] + target(t)[0]))


fit = dict(
    ridge_forward=pair(raw),
    grams=2 * raw.sum() * (24 * p * p + L * p * d),
    cholesky_solve_validate=len(maps.ALPHAS) * (24 * p**3 / 3 + 4 * L * p * p * d),
    recollect=pair(extra),
    refinement1=32 * ((1024 + 128) * proj + (2 * 2 * 1024 + 3 * 128) * pred),
    calibration_validation=target(base)[1].sum(),
    donor_calibration=donor(base)[0].sum(),
    refinement2=(2 * 2 * base[:512].sum() + 3 * base[512:].sum()) * pred,
)
print("split lengths", raw.sum(), extra.sum(), base.sum())
out = {
    "language": report(
        "language",
        lang(task),
        lang(task[:640]),
        3 * target(tr)[1].sum() / 10,
        fit,
        target(base[:512])[1].sum(),
    )
}
td, direct = vision("large", 1024, 24)
sd, _ = vision("small", 384, 12)
P = np.array(
    [384 * (2 if round(i * 11 / 23) in (0, 11) else 3) + 1 for i in range(24)],
    dtype=float,
)
d = 1024
vmap = 2 * 201 * d * P.sum()
vproj = 2 * 201 * 24 * d * 4096
print("PFA image GF breakdown", sd / 1e9, vmap / 1e9, vproj / 1e9)
ex = [direct, sd + vmap + vproj]
vfit = dict(
    ridge_forward=1024 * (sd + td),
    grams=2 * 1024 * 201 * sum(P**2 + d * P),
    lu_solve=sum(2 * P**3 / 3 + 2 * P**2 * d),
    calibration=direct * 512,
)
out["vision"] = report("vision", ex, ex, 768 * direct, vfit, direct * 512)
(DATA / "cost.json").write_text(json.dumps(out, indent=2))
