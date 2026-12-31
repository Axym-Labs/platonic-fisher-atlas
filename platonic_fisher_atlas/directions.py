"""Held-out transfer of normalized error directions. This diagnostic uses both models' gradients."""

import json

import torch
import torch.nn.functional as F

from . import language as maps
from .language import batches, inputs, large_gate_up, load, model
from .settings import CROSS, DATA, MODEL


def cosine(pred, true):
    return (pred * true).sum(-1) / (pred.norm(dim=-1) * true.norm(dim=-1)).clamp_min(
        1e-30
    )


def splits():
    rows = json.loads((DATA / "prefixes.json").read_text())
    pairs = []
    for group in [rows[:2000], rows[2000:2250], rows[2250:]]:
        if not CROSS:
            pairs.append([(r, r) for r in group])
        else:
            from .aligned import align, piece

            matched = []
            for row in group:
                ids, ix, _ = align(tuple(row))
                if len(ids) > 1 and piece(True, row[-1]) == piece(False, ids[-1]):
                    assert ix[-2] == len(ids) - 2
                    matched.append((row, ids))
            pairs.append(matched)
    nt, nv, ne = map(len, pairs)
    big, small = zip(*sum(pairs, []))
    return big, small, nt, nv, ne


def collect(seq, donor, r):
    net = maps.donor_model() if donor else model(MODEL)
    L = len(net.model.layers)
    store = {}
    if donor:
        maps.hook_small(net, store)
        W = [w.cuda().bfloat16() for w in r["W"]]
    states = []
    for layer in net.model.layers:

        def hook(m, args, out):
            states.append((args[0].detach(), out))
            out.retain_grad()

        layer.mlp.register_forward_hook(hook)
    X = torch.empty(len(seq), 32, 2560, dtype=torch.bfloat16)
    D = torch.empty(
        len(seq), L, net.model.layers[0].mlp.gate_proj.in_features, dtype=torch.bfloat16
    )
    for b, ix in enumerate(batches(seq, 10)):
        ids, mask = inputs(seq, ix)
        index = torch.arange(len(ix), device="cuda"), mask.sum(1) - 2
        y = ids[index[0], index[1] + 1]
        h = net.model(
            inputs_embeds=net.get_input_embeddings()(ids[:, :-1])
            .detach()
            .requires_grad_(),
            use_cache=False,
        ).last_hidden_state[index]
        h.retain_grad()
        loss = F.cross_entropy(net.lm_head(h).float(), y, reduction="sum")
        loss.backward()
        with torch.no_grad():
            scale = h.grad.float().norm(dim=-1).clamp_min(1e-12)
            D[ix] = (
                (
                    torch.stack([z.grad[index] for _, z in states], 1).float()
                    / scale[:, None, None]
                )
                .cpu()
                .bfloat16()
            )
            if donor:
                one = torch.ones(len(ix), 1, dtype=torch.bfloat16, device="cuda")
                states_at = {k: v[index] for k, v in store.items()}
                xhat = [
                    torch.cat(
                        maps.small_inputs(states_at, c, L, r["offsets"]) + [one], 1
                    )
                    @ W[i]
                    for i, c in enumerate(r["lmap"])
                ]
                X[ix] = torch.stack(xhat, 1).cpu()
                store.clear()
            else:
                X[ix] = torch.stack([x[index] for x, _ in states], 1).cpu()
            states.clear()
            del loss, h
        if b % 50 == 0:
            print(
                "donor" if donor else "target",
                b,
                torch.cuda.max_memory_allocated() // 2**20,
            )
    assert X.isfinite().all() and D.isfinite().all()
    return {"x": X, "d": D}


def run():
    r = load(DATA / "maps.pt")
    seq, donorseq, nt, nv, ne = splits()
    print("fit, validation, evaluation", nt, nv, ne)
    small = collect(donorseq, True, r)
    big = collect(seq, False, r)

    def kernel(a):
        a = F.normalize(a - a[:nt].mean(0))
        return a @ a[:nt].T

    def fit(G, y):
        G = G - G[:nt].mean(0)
        G -= G.mean(1, keepdim=True)
        t = y[:nt]
        m = t.mean(0)
        best = None
        for lamb in (0.001, 0.01, 0.1, 1, 10, 100):
            A = G[:nt].clone()
            A.diagonal().add_(lamb)
            pred = G[nt:] @ torch.cholesky_solve(t - m, torch.linalg.cholesky(A)) + m
            c = cosine(pred, y[nt:])
            if best is None or c[:nv].mean() > best[0]:
                best = (float(c[:nv].mean()), lamb, c[nv:].cpu())
        return best

    weights = large_gate_up(torch.bfloat16)
    res = []

    for i, c in enumerate(r["lmap"]):
        x = small["x"][:, i].float().cuda()
        y = F.normalize(big["d"][:, i].float().cuda())
        kd = kernel(small["d"][:, c].float().cuda())
        tests = {"linear": fit(kd, y)}

        def features(h):
            return (
                F.silu(F.linear(h.bfloat16(), weights[i, "gate"]))
                * F.linear(h.bfloat16(), weights[i, "up"])
            ).float()

        a = features(x)
        ka = kernel(a)
        for scale in [0.1, 1, 10]:
            tests["a" + str(scale)] = fit(kd * (1 + scale * ka), y)
        choice = max(["linear", "a0.1", "a1", "a10"], key=lambda k: tests[k][0])
        per = {k: t[-1] for k, t in tests.items()}
        per["gain_conditioned"] = per[choice]
        per["gain_activation"] = cosine(
            a[nt + nv :], features(big["x"][nt + nv :, i].cuda())
        ).cpu()
        per["hidden"] = cosine(
            x[nt + nv :], big["x"][nt + nv :, i].float().cuda()
        ).cpu()

        vals = {k: float(v.mean()) for k, v in per.items()}
        res.append(
            dict(
                source=c,
                gain_choice=choice,
                test=vals,
                dev={k: v[:2] for k, v in tests.items()},
            )
        )
        print(i, c, choice, *[round(j, 4) for j in vals.values()])
    (DATA / "directions.json").write_text(json.dumps(res, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
