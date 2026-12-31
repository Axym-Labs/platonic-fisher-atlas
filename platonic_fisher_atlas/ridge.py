"""Three-depth ridge regression with layerwise selection on generic validation text."""

import json
import time

import torch
from transformers import AutoModelForCausalLM

from .language import donor_model, forward_donor, hook_small, small_inputs
from .settings import DATA, MODEL

MAP_TRAIN, MAP_HELD, MAP_OFFSETS = 4800, 320, (-1, 0, 1)
ALPHAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


@torch.no_grad()
def fit():
    start = time.monotonic()

    def report(*args):
        torch.cuda.synchronize()
        print(
            round(time.monotonic() - start, 1),
            *args,
            torch.cuda.max_memory_allocated() // 2**20,
            flush=True,
        )

    big = (
        AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    )
    sm = donor_model()
    L, C = len(big.model.layers), len(sm.model.layers)
    lmap = [round(layer_id * (C - 1) / (L - 1)) for layer_id in range(L)]
    xs, ys = {}, {}
    hook_small(sm, xs)
    for layer_id, layer in enumerate(big.model.layers):
        layer.mlp.gate_proj.register_forward_pre_hook(
            lambda m, a, layer_id=layer_id: ys.__setitem__(layer_id, a[0])
        )
    seq = json.loads((DATA / "maps.json").read_text())
    assert len(seq) == MAP_TRAIN + MAP_HELD

    def accum(i, j):
        G, B, Y = {}, {}, {}
        nt = 0
        order = sorted(range(i, j), key=lambda k: len(seq[k]))
        for off in range(0, len(order), 16):
            rows = [seq[k] for k in order[off : off + 16]]
            T = max(map(len, rows))
            ids = torch.tensor([r + [0] * (T - len(r)) for r in rows], device="cuda")
            valid = torch.nonzero(
                (
                    torch.arange(T, device="cuda")[None, :]
                    < torch.tensor(list(map(len, rows)), device="cuda")[:, None]
                ).flatten()
            ).flatten()
            nt += len(valid)
            one = torch.ones(len(valid), 1, dtype=torch.bfloat16, device="cuda")
            forward_donor(sm, xs, rows, range(len(rows)), ids)
            big.model(input_ids=ids, use_cache=False)

            def sel(t):
                return t.flatten(0, 1).index_select(0, valid)

            for c in range(C):
                X = torch.cat(
                    [sel(t) for t in small_inputs(xs, c, C, MAP_OFFSETS)] + [one], 1
                )
                if c not in G:
                    G[c] = torch.zeros(X.size(1), X.size(1), device="cuda")
                G[c].add_(torch.mm(X.T, X, out_dtype=torch.float32))
                for layer_id in range(L):
                    if lmap[layer_id] != c:
                        continue
                    y = sel(ys[layer_id])
                    if layer_id not in B:
                        B[layer_id] = torch.zeros(X.size(1), y.size(1), device="cuda")
                        Y[layer_id] = 0.0
                    B[layer_id].add_(torch.mm(X.T, y, out_dtype=torch.float32))
                    Y[layer_id] += y.float().square().sum().double()
            xs.clear()
            ys.clear()
            if off % 480 == 0:
                report(i + off, nt)
        return G, B, Y, nt

    G, B, _, nt = accum(0, MAP_TRAIN)
    H, D, Y, _ = accum(MAP_TRAIN, len(seq))
    sm = big = None
    torch.cuda.empty_cache()
    report("solve")
    result = dict(
        lmap=lmap, offsets=list(MAP_OFFSETS), W=[], alpha=[], explained=[], n_train=nt
    )
    for c in range(C):
        ids = [layer_id for layer_id in range(L) if lmap[layer_id] == c]
        A = G.pop(c).double()
        V = H.pop(c).double()
        Q = torch.cat([B.pop(layer_id) for layer_id in ids], 1).double()
        R = torch.cat([D.pop(layer_id) for layer_id in ids], 1).double()
        mean = A.diagonal().mean()
        best = {}
        for alpha in ALPHAS:
            reg = A.clone()
            reg.diagonal().add_(mean * alpha)
            W = torch.cholesky_solve(Q, torch.linalg.cholesky(reg))
            errors = ((V @ W - 2 * R) * W).sum(0).chunk(len(ids))
            for layer_id, w, e in zip(ids, W.chunk(len(ids), dim=1), errors):
                err = float(1 + e.sum() / Y[layer_id])
                if layer_id not in best or err < best[layer_id][0]:
                    best[layer_id] = (err, alpha, w.float().contiguous())
        for layer_id in ids:
            err, alpha, w = best[layer_id]
            result["W"].append(w.cpu())
            result["alpha"].append(alpha)
            result["explained"].append(1 - err)
        if c % 4 == 0:
            report(c, result["explained"][-1])
    torch.save(result, DATA / "maps.pt")
    report("done", sum(result["explained"]) / L)
