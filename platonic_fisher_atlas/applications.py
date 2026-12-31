"""Fixed-budget pruning, sparse gain training and weighted merging."""

import json

import numpy as np
import torch
import torch.nn.functional as F

from .core import merge, select


class Language:
    """Qwen uses additive changes to unit gains to preserve small updates in BF16."""

    def __init__(self):
        from . import language as lm

        self.lm = lm
        self.net = lm.model(lm.MODEL)
        self.data = lm.texts.tasks()
        self.one = torch.ones(32, 9216, device="cuda")
        self.delta = None
        self.mask = None
        for i, layer in enumerate(self.net.model.layers):
            layer.mlp.down_proj.register_forward_pre_hook(self.hook(i))

    def hook(self, i):
        def pre(module, args):
            a = args[0]
            if self.mask is not None:
                return (a * self.mask[i].to(a.dtype),)
            if self.delta is not None:
                return (a + a * self.delta[i].to(a.dtype),)

        return pre

    def batch(self, seq, ix):
        ids, valid = self.lm.inputs(seq, ix)
        h = self.net.model(input_ids=ids, use_cache=False).last_hidden_state[:, 3:-1]
        rows = valid[:, 4:].flatten().nonzero().flatten()
        z = self.net.lm_head(h.flatten(0, 1).index_select(0, rows)).float()
        y = ids[:, 4:].flatten().index_select(0, rows)
        return F.cross_entropy(z, y, reduction="none")

    def train(self, i, seed, mask):
        seq = self.data[i][320:576]
        delta = torch.zeros_like(self.one, requires_grad=True)
        self.delta = delta
        opt = torch.optim.Adam([delta], lr=0.005)
        rng = torch.Generator().manual_seed(seed)
        for _ in range(3):
            order = torch.randperm(256, generator=rng).tolist()
            for j in range(0, 256, 8):
                loss = self.batch(seq, order[j : j + 8]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                delta.grad.mul_(mask)
                opt.step()
        self.delta = None
        return delta.detach().cpu()

    @torch.no_grad()
    def evaluate(self, i, value=None, prune=False, fresh=False):
        seq = self.data[i][576:672] if fresh else self.data[i][128:224]
        if prune:
            self.mask = value.cuda()
        elif value is not None:
            self.delta = value.cuda()
        means = []
        for ix in self.lm.batches(seq, 24):
            losses = self.batch(seq, ix)
            means.extend(t.mean() for t in losses.split([len(seq[k]) - 4 for k in ix]))
        self.mask = self.delta = None
        return [float(torch.stack(means).mean())]


class Vision:
    """DINOv3 uses multiplicative gains."""

    def __init__(self):
        from . import vision as v

        self.v = v
        self.net = v.encoder()
        self.head = torch.load(v.VISION / "head.pt", weights_only=True).cuda()
        self.x, self.y, (_, _, _, self.tasks) = v.dataset()
        self.one = torch.ones(24, 4096, device="cuda")
        self.gain = self.one
        for i, b in enumerate(self.net.blocks):
            b.mlp.fc2.register_forward_pre_hook(self.hook(i))

    def hook(self, i):
        def pre(module, args):
            return (args[0] * self.gain[i].to(args[0].dtype),)

        return pre

    def predict(self, ids):
        return self.v.representation(self.net, self.x[ids]) @ self.head

    def train(self, i, seed, mask):
        delta = torch.zeros_like(self.one, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.005)
        rng = np.random.default_rng(seed)
        for _ in range(3):
            for ix in np.split(rng.permutation(self.tasks[i][2]), 32):
                self.gain = self.one + delta * mask
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(self.predict(ix), self.y[ix]).backward()
                opt.step()
        self.gain = self.one
        return (self.one + delta.detach() * mask).cpu()

    @torch.no_grad()
    def evaluate(self, i, value=None, prune=False, fresh=False):
        self.gain = self.one if value is None else value.cuda()
        ids = self.tasks[i][4 if fresh else 3]
        values = []
        for j in range(0, len(ids), 96):
            ix = ids[j : j + 96]
            pred = self.predict(ix)
            y = self.y[ix]
            values.append(
                torch.stack(
                    [
                        F.cross_entropy(pred, y, reduction="none"),
                        (pred.argmax(1) == y).float(),
                    ],
                    1,
                )
            )
        self.gain = self.one
        return torch.cat(values).cpu().mean(0).tolist()


def checkpoint(folder, seed, key, i):
    return folder / f"{folder.name}-{seed}-{key}-{i}.pt"


def train(model, folder, scores, seeds):
    for seed in seeds:
        for key in ["dense", *scores]:
            for i in range(10):
                out = checkpoint(folder, seed, key, i)
                if out.exists():
                    continue
                mask = (
                    model.one
                    if key == "dense"
                    else select(scores[key][i], 0.02, largest=True).float().cuda()
                )
                result = model.train(i, seed, mask)
                assert (
                    result.isfinite().all()
                    and (
                        result[mask.cpu() == 0] == int(isinstance(model, Vision))
                    ).all()
                )
                tmp = out.with_suffix(".tmp")
                torch.save(result, tmp)
                tmp.replace(out)
                print("trained", out.name, flush=True)


def evaluate(model, folder, scores, seeds, fresh):
    file = folder / ("confirmation.json" if fresh else "development.json")
    report = json.loads(file.read_text()) if file.exists() else {}

    def run(name, fn):
        records = report.setdefault(name, [])
        for i in range(len(records), 10):
            records.append(model.evaluate(i, *fn(i), fresh=fresh))
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=1, allow_nan=False))
            tmp.replace(file)
        print(name, np.mean(records, axis=0), flush=True)

    run("original", lambda i: ())
    for key, score in scores.items():
        for half in range(1 if key in ("product", "generic") else 2):
            run(
                f"prune/{key}/{half}",
                lambda i: (~select(score[10 * half + i], 0.30, largest=False), True),
            )
    for seed in seeds:

        def read(key, i):
            return torch.load(
                checkpoint(folder, seed, key, i), weights_only=True, map_location="cpu"
            )

        dense = torch.stack([read("dense", i) for i in range(10)])
        run(f"dense/{seed}", lambda i: (dense[i],))
        for key, score in scores.items():
            run(f"sparse/{key}/{seed}", lambda i: (read(key, i),))
            if key == "generic" and f"merge/product/{seed}" in report:
                report[f"merge/generic/{seed}"] = report[f"merge/product/{seed}"]
                continue
            merged = merge(dense, score[:10])
            run(f"merge/{key}/{seed}", lambda i: (merged,))
    file.write_text(json.dumps(report, indent=1, allow_nan=False))
    return report
