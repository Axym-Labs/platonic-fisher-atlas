"""DINOv3 ViT-S to ViT-L transfer and CIFAR-100 protocol."""

import numpy as np
import torch
import torch.nn.functional as F

from .core import Atlas, gain_statistics
from .settings import MODELS, ROOT, VISION, snapshot


def encoder(key="vit_l"):
    import timm
    from safetensors.torch import load_file

    model = timm.create_model(MODELS[key][0].split("/")[1], pretrained=False)
    model.load_state_dict(
        load_file(str(snapshot(key) / "model.safetensors")), strict=True
    )
    return model.cuda().bfloat16().eval().requires_grad_(False)


def inputs(x):
    x = x.permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(
        x, (224, 224), mode="bicubic", align_corners=False, antialias=True
    ).clamp(0, 1)
    return (
        (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None])
        / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    ).bfloat16()


def split(labels, images):
    """Match the original index split and exclude pixel duplicates from confirmation."""
    rng = np.random.default_rng(0)
    group = np.stack(
        [rng.permutation(np.flatnonzero(labels[:50000] == i)) for i in range(100)]
    )
    fit = group[:, :300].ravel()
    val = group[:, 300:320].ravel()
    cal = rng.choice(group[:, 320:340].ravel(), 512, replace=False)
    tasks = []
    reserve = []
    for k in range(10):
        ids = rng.permutation(group[k * 10 : k * 10 + 10, 340:].ravel())
        test = np.flatnonzero(labels[50000:] // 10 == k) + 50000
        tasks.append([ids[:64], ids[64:128], ids[128:384], test])
        reserve.append(ids[384:])
    used = np.concatenate([fit, val, cal] + [j for t in tasks for j in t])
    assert len(set(used)) == len(used)
    seen = {images[i].tobytes() for i in used}
    for task, ids in zip(tasks, reserve):
        fresh = []
        for i in ids:
            pixels = images[i].tobytes()
            if pixels in seen:
                continue
            seen.add(pixels)
            fresh.append(i)
            if len(fresh) == 1128:
                break
        if len(fresh) != 1128:
            raise ValueError("Insufficient independent images")
        task.extend(np.split(np.array(fresh), [1000, 1064]))
    return fit, val, cal, tasks


def dataset():
    from torchvision.datasets import CIFAR100

    sets = [CIFAR100(ROOT / "cifar-100", train=t, download=True) for t in (True, False)]
    x = np.concatenate([s.data for s in sets])
    y = np.concatenate([s.targets for s in sets])
    pools = split(y, x)
    return torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda(), pools


def representation(model, x):
    return F.normalize(model.forward_features(inputs(x))[:, 0].float(), dim=1)


@torch.no_grad()
def readout():
    from scipy.optimize import minimize_scalar

    x, y, (fit, val, _, _) = dataset()
    net = encoder()
    ids = torch.tensor(np.r_[fit, val], device="cuda")
    # The original extraction used full batches for every validation image.
    # Pad the last batch with training IDs to keep the same BF16 kernels.
    padded = torch.cat([ids, ids[: (-len(ids)) % 96]])
    features = torch.cat([representation(net, x[b]) for b in padded.split(96)])[
        : len(ids)
    ].double()
    a = features[: len(fit)]
    w = torch.linalg.solve(
        a.T @ a + torch.eye(a.size(1), device="cuda"),
        a.T @ F.one_hot(y[fit], 100).double(),
    )
    logits = features[len(fit) :] @ w
    scale = minimize_scalar(
        lambda s: F.cross_entropy(s * logits, y[val]).item(),
        bounds=(1e-4, 1e4),
        method="bounded",
    )
    if not scale.success:
        raise RuntimeError("Readout calibration failed")
    torch.save((w * scale.x).float().cpu(), VISION / "head.pt")


def capture(model):
    store = {}
    for i, block in enumerate(model.blocks):
        block.mlp.fc1.register_forward_pre_hook(
            lambda module, args, i=i: store.__setitem__(i, args[0].detach())
        )
    return store


def design(store, i):
    c = round(i * 11 / 23)
    return torch.cat(
        [store[j] for j in range(max(0, c - 1), min(c + 2, 12))]
        + [torch.ones_like(store[0][:, :, :1])],
        2,
    )


@torch.no_grad()
def fit():
    x, _, (fit, _, _, _) = dataset()
    ids = np.random.default_rng(42).permutation(fit)[:1024]
    donor, target = encoder("vit_s"), encoder()
    xs, ys = capture(donor), capture(target)
    G, B = {}, {}
    for ix in np.array_split(ids, 32):
        xx = inputs(x[ix])
        donor.forward_features(xx)
        target.forward_features(xx)
        for i in range(24):
            X = design(xs, i).flatten(0, 1)
            Y = ys[i].flatten(0, 1)
            G[i] = G.get(i, 0) + torch.mm(X.T, X, out_dtype=torch.float32)
            B[i] = B.get(i, 0) + torch.mm(X.T, Y, out_dtype=torch.float32)
    weights = []
    for i in range(24):
        A = G.pop(i).double()
        A.diagonal().add_(0.001 * A.diagonal().mean())
        weights.append(torch.linalg.solve(A, B.pop(i).double()).float().cpu())
    torch.save(weights, VISION / "maps.pt")


def rows(tasks, fresh):
    return np.concatenate([t[k] for k in ((5, 6) if fresh else (0, 1)) for t in tasks])


@torch.no_grad()
def score(fresh=False):
    x, _, (_, _, _, tasks) = dataset()
    atlas = Atlas(
        **torch.load(VISION / "calibration.pt", weights_only=True, map_location="cpu")
    )
    W = [
        w.cuda().bfloat16()
        for w in torch.load(VISION / "maps.pt", weights_only=True, map_location="cpu")
    ]
    donor = encoder("vit_s")
    store = capture(donor)
    # Retain only the target's first MLP projections and activation functions.
    projections = [(b.mlp.fc1, b.mlp.act) for b in encoder().blocks]
    estimates = []
    for group in np.split(rows(tasks, fresh), 20):
        examples = []
        for ix in np.split(group, 2):
            donor.forward_features(inputs(x[ix]))
            a = [
                act(fc(design(store, i) @ W[i]))
                for i, (fc, act) in enumerate(projections)
            ]
            examples.append(
                torch.stack([t.float().square().sum(1) for t in a], 1).cpu()
            )
        estimates.append(atlas.estimate(torch.cat(examples)))
    return torch.stack(estimates)


def reference(calibration=False, fresh=False):
    x, y, (_, _, cal, tasks) = dataset()
    stream = cal if calibration else rows(tasks, fresh)
    if not calibration and not fresh:
        stream = np.concatenate(
            [t[2][k * 64 : (k + 1) * 64] for k in range(4) for t in tasks] + [stream]
        )
    net = encoder()
    head = torch.load(VISION / "head.pt", weights_only=True).cuda()
    acts = []

    def hook(module, args):
        a = args[0].requires_grad_()
        a.retain_grad()
        acts.append(a)

    for block in net.blocks:
        block.mlp.fc2.register_forward_pre_hook(hook)
    A, E = [], []
    for ix in np.split(stream, len(stream) // 16):
        logits = representation(net, x[ix]) @ head
        F.cross_entropy(logits, y[ix], reduction="sum").backward()
        with torch.no_grad():
            ones = torch.ones(len(ix), device="cuda")
            pairs = [gain_statistics(a, a.grad, ones) for a in acts]
            A.append(torch.stack([pair[0] for pair in pairs], 1).cpu())
            E.append(torch.stack([pair[1] for pair in pairs], 1).cpu())
            acts.clear()
    if calibration:
        atlas = Atlas.fit(torch.cat(A), torch.cat(E))
        torch.save(vars(atlas), VISION / "calibration.pt")
    else:
        f = torch.cat(E)
        if not fresh:
            from .diagnostics import factorization

            factorization(VISION, torch.cat(A), f)
            f = f[2560:]
        return f.reshape(20, 64, 24, 4096).mean(1)


def calibrate():
    reference(calibration=True)


def direct(fresh=False):
    return reference(fresh=fresh)
