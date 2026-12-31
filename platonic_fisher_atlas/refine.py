"""Two stages of map refinement with fixed target projections and generic examples only."""

import json

import numpy as np
import torch
import torch.nn.functional as F

from . import language as maps
from .language import batches, generic, inputs, large_gate_up, load, model
from .settings import DATA, DEPTH, MODEL, WIDTH


@torch.no_grad()
def energy_data():
    N, V, S = 1024, 128, 32
    sm = maps.donor_model()
    big = model(MODEL)
    raw = json.loads((DATA / "maps.json").read_text())
    rng = np.random.default_rng(20261231)
    seq = [
        raw[i]
        for i in [
            *rng.choice(4800, N, replace=False),
            *rng.choice(np.arange(4800, len(raw)), V, replace=False),
        ]
    ]
    xstore = {}
    ystore = {}
    maps.hook_small(sm, xstore)
    for i, layer in enumerate(big.model.layers):
        layer.mlp.gate_proj.register_forward_pre_hook(
            lambda m, a, i=i: ystore.__setitem__(i, a[0])
        )

    def empty(d):
        return torch.empty(N + V, S, d, device="cuda", dtype=torch.bfloat16)

    X = {(s, i): empty(WIDTH) for s in ("xa", "xm") for i in range(DEPTH)}
    Y = [empty(2560) for i in range(32)]
    for start in range(0, N + V, 12):
        ix = list(range(start, start + 12))
        ids, _ = inputs(seq, ix)
        rows = torch.tensor(
            np.array([rng.choice(len(seq[j]), S, replace=len(seq[j]) < S) for j in ix]),
            device="cuda",
        )
        sel = (torch.arange(len(ix), device="cuda")[:, None], rows)
        maps.forward_donor(sm, xstore, seq, ix, ids)
        big.model(input_ids=ids, use_cache=False)
        for k, t in xstore.items():
            X[k][start : start + 12] = t[sel]
        for k, t in ystore.items():
            Y[k][start : start + 12] = t[sel]
        xstore.clear()
        ystore.clear()
    return X, Y


@torch.no_grad()
def profile_data():
    N, V = 512, 128
    seq = generic()
    donor = maps.donor_model()
    store = {}
    maps.hook_small(donor, store)
    X = {
        (s, i): torch.zeros(N + V, 128, WIDTH, device="cuda", dtype=torch.bfloat16)
        for s in ("xa", "xm")
        for i in range(DEPTH)
    }
    mask = torch.zeros(N + V, 128, device="cuda", dtype=torch.bool)
    for ix in batches(seq, 24):
        ids, m = inputs(seq, ix)
        maps.forward_donor(donor, store, seq, ix, ids)
        mask[ix, : m.size(1)] = m
        for k, t in store.items():
            X[k][ix, : m.size(1)] = t
        store.clear()
    return X, mask


def refine(profile=False):
    """Select the best of 0, 1 or 2 epochs separately for every layer."""
    if profile:
        N, V = 512, 128
        X, mask = profile_data()
        params = load(DATA / "energy.pt")
        stats = load(DATA / "calibration.pt")
        target = load(DATA / "refinement-targets.pt").cuda()
        lengths = (mask.sum(1) - 4).float().square()[:, None]
    else:
        N, V = 1024, 128
        X, Y = energy_data()
        params = load(DATA / "maps.pt")
    torch.cuda.empty_cache()
    weights = large_gate_up(torch.bfloat16)
    g = torch.Generator(device="cuda").manual_seed(8501)
    result = []
    history = []
    for i, c in enumerate(params["lmap"]):
        vals = maps.small_inputs(X, c, DEPTH, params["offsets"])
        x = torch.cat(vals + [torch.ones_like(vals[0][:, :, :1])], 2)
        w0 = params["W"][i].cuda().float()

        def squared(t):
            a = F.silu(F.linear(t, weights[i, "gate"])) * F.linear(t, weights[i, "up"])
            return a.float().square()

        if profile:
            b = stats["coefficient"][i].cuda()
            e = stats["floor"][i].cuda()
        else:
            a = torch.cat([squared(t).mean(1) for t in Y[i].split(32)])
            floor = (0.01 * a[:N].mean(0)).clamp_min(1e-12)
            gold = (a + floor).log()

        w = w0.detach().clone().requires_grad_()

        def objective(j):
            sq = squared(x[j] @ w.bfloat16())
            if not profile:
                return ((sq.mean(1) + floor).log() - gold[j]).square().mean()
            u = ((sq * mask[j, :, None]).sum(1) / lengths[j] + e) * b
            v = target[j, i]
            return (
                (
                    F.normalize((u + 1e-25).sqrt(), dim=1)
                    - F.normalize((v + 1e-25).sqrt(), dim=1)
                )
                .square()
                .sum(1)
                .mean()
            )

        @torch.no_grad()
        def validation():
            return float(
                torch.stack(
                    [objective(slice(j, j + 16)) for j in range(N, N + V, 16)]
                ).mean()
            )

        rate = (0.002 if profile else 0.006) * float(w0[:-1].square().mean().sqrt())
        opt = torch.optim.Adam([w], lr=rate, fused=True)
        best_w = w0
        losses = [validation()]
        for _ in range(2):
            for ix in torch.randperm(N, device="cuda", generator=g).split(16):
                opt.zero_grad(set_to_none=True)
                objective(ix).backward()
                opt.step()
            value = validation()
            if value < min(losses):
                best_w = w.detach().clone()
            losses.append(value)
        result.append(best_w.cpu().bfloat16())
        history.append(losses)
        print(i, losses, flush=True)
    torch.save(
        dict(
            W=result, lmap=params["lmap"], offsets=params["offsets"], validation=history
        ),
        DATA / ("refined.pt" if profile else "energy.pt"),
    )
