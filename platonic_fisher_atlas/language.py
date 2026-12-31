"""Language transfer, calibration and reference measurements for Qwen3.5 Base."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from . import texts
from .core import Atlas, energy, gain_statistics
from .settings import CROSS, DATA, DEPTH, MODEL, SMALL


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def generic():
    return json.loads((DATA / "generic.json").read_text())


def inputs(seq, ix):
    T = max(len(seq[i]) for i in ix)
    tok = torch.tensor([seq[i] + [0] * (T - len(seq[i])) for i in ix], device="cuda")
    m = (
        torch.arange(T, device="cuda")[None, :]
        < torch.tensor([len(seq[i]) for i in ix], device="cuda")[:, None]
    )
    return tok, m


def loss(model, ids, mask):
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state
    logits = model.lm_head(h[:, 3:-1]).float()
    return (
        F.cross_entropy(logits.transpose(1, 2), ids[:, 4:], reduction="none")
        * mask[:, 4:]
    ).sum(1)


def batches(seq, bs):
    order = sorted(range(len(seq)), key=lambda i: len(seq[i]))
    return [order[k : k + bs] for k in range(0, len(order), bs)]


def model(name):
    return (
        AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16, local_files_only=True
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )


def donor_model():
    if CROSS:
        from . import aligned

        return aligned.model()
    return model(SMALL)


def forward_donor(net, store, seq, ix, ids):
    if CROSS:
        from . import aligned

        aligned.forward(net, store, seq, ix, ids.size(1))
    else:
        net.model(input_ids=ids, use_cache=False)


def small_inputs(store, c, n_layers, offsets):
    """The states of the small model that the map of matched layer c reads, in the order of the map's input."""
    return [
        store[(k, min(max(c + o, 0), n_layers - 1))]
        for o in offsets
        for k in ("xa", "xm")
    ]


def hook_small(model, store):
    for c, layer in enumerate(model.model.layers):
        # Hybrid blocks have no q_proj. Capture the normalized input to either token mixer.
        layer.input_layernorm.register_forward_hook(
            lambda m, a, out, c=c: store.__setitem__(("xa", c), out.detach())
        )
        layer.mlp.gate_proj.register_forward_pre_hook(
            lambda m, a, c=c: store.__setitem__(("xm", c), a[0].detach())
        )


def large_gate_up(dtype=torch.float32):
    """The gate and up projections of every MLP of the large model, read from its weight files."""
    snap = MODEL
    found = {}
    for file in Path(snap).glob("*.safetensors"):
        with safe_open(file, "pt") as f:
            for key in f.keys():
                if not key.startswith(
                    ("model.layers.", "model.language_model.layers.")
                ):
                    continue  # Exclude auxiliary multi-token prediction and vision branches.
                for mat in ("gate", "up"):
                    if f".mlp.{mat}_proj.weight" in key and ".layers." in key:
                        found[(int(key.split(".layers.")[1].split(".")[0]), mat)] = (
                            f.get_tensor(key).to(dtype).cuda()
                        )
    return found


def reference(seq):
    """Call only for fitting on generic data or evaluating direct EF."""
    net = model(MODEL)
    acts = []

    def hook(module, args):
        a = args[0].requires_grad_()
        a.retain_grad()
        acts.append(a)

    for layer in net.model.layers:
        layer.mlp.down_proj.register_forward_pre_hook(hook)
    A = torch.empty(len(seq), 32, 9216)
    E = torch.empty_like(A)
    for ix in batches(seq, 6):
        ids, mask = inputs(seq, ix)
        loss(net, ids, mask).sum().backward()
        with torch.no_grad():
            counts = mask.sum(1) - 4
            if len(acts) != 32:
                raise RuntimeError("Unexpected number of target layers")
            for layer_id, a in enumerate(acts):
                av, ef = gain_statistics(a, a.grad, counts, mask)
                A[ix, layer_id] = av.cpu()
                E[ix, layer_id] = ef.cpu()
            acts.clear()
    return A, E


def calibrate():
    a, f = reference(generic())
    atlas = Atlas.fit(a[:512], f[:512])
    torch.save(vars(atlas), DATA / "calibration.pt")
    torch.save(f, DATA / "refinement-targets.pt")


@torch.no_grad()
def transfer(seq, path=None):
    """Donor pass plus the target's gate/up projections, without a target forward pass."""
    donor = donor_model()
    store = {}
    hook_small(donor, store)
    weights = large_gate_up(torch.bfloat16)
    params = load(path or DATA / "refined.pt")
    W = [v.cuda().bfloat16() for v in params["W"]]
    result = torch.empty(len(seq), 32, 9216)
    for ix in batches(seq, 18):
        ids, mask = inputs(seq, ix)
        forward_donor(donor, store, seq, ix, ids)
        one = torch.ones_like(store["xa", 0][:, :, :1])
        for layer_id, c in enumerate(params["lmap"]):
            x = torch.cat(small_inputs(store, c, DEPTH, params["offsets"]) + [one], 2)
            y = x @ W[layer_id]
            a = F.silu(F.linear(y, weights[layer_id, "gate"])) * F.linear(
                y, weights[layer_id, "up"]
            )
            result[ix, layer_id] = energy(a, mask.sum(1) - 4, mask).cpu()
        store.clear()
    return result


def score(fresh=False):
    # Reproduce the original length bucketing for development scoring.
    atlas = Atlas(**load(DATA / "calibration.pt"))
    q = (
        transfer(texts.score_rows(fresh))
        if fresh or CROSS
        else transfer(generic()[512:] + texts.score_rows())[128:]
    )
    return torch.stack([atlas.estimate(row) for row in q.split(64)])


def direct(fresh=False):
    if fresh:
        _, f = reference(texts.score_rows(True))
    else:
        from .diagnostics import factorization

        pool = texts.tasks()
        extra = [
            s for k in range(4) for t in pool for s in t[320 + 64 * k : 384 + 64 * k]
        ]
        a, f = reference(extra + texts.score_rows())
        factorization(DATA, a, f)
        f = f[2560:]
    return f.reshape(20, 64, 32, 9216).mean(1)
