"""Locations for the public checkpoint snapshots and generated artifacts."""

import os
from pathlib import Path

ROOT = Path(os.getenv("PFA_DATA", "data")).expanduser().resolve()
DONOR = os.getenv("PFA_DONOR", "qwen")
if DONOR not in {"qwen", "olmicro"}:
    raise ValueError("PFA_DONOR must be qwen or olmicro")
CROSS = DONOR == "olmicro"
DEPTH, WIDTH = (15, 768) if CROSS else (24, 1024)
DATA = ROOT / ("olmicro" if CROSS else "language")
VISION = ROOT / "vision"
HUB = Path(
    os.getenv(
        "HF_HUB_CACHE",
        Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub",
    )
).expanduser()
MODELS = {
    "olmicro": (
        "allenai/olmicro-450m-base",
        "24b0186980af347b9bad0ffc5b43363fef50892b",
    ),
    "tokenizer": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
    "small": ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"),
    "target": ("Qwen/Qwen3.5-4B-Base", "1001bb4d826a52d1f399e183466143f4da7b741b"),
    "vit_s": (
        "timm/vit_small_patch16_dinov3.lvd1689m",
        "3bf4720a82ec2066db88137180ff1f83a675cef0",
    ),
    "vit_l": (
        "timm/vit_large_patch16_dinov3.lvd1689m",
        "30c1109559f65dea34316b0d4842d35c5771fe11",
    ),
}


def snapshot(key):
    model, rev = MODELS[key]
    return HUB / ("models--" + model.replace("/", "--")) / "snapshots" / rev


SMALL = str(snapshot("small"))
MODEL = str(snapshot("target"))


def download(mode):
    from huggingface_hub import snapshot_download

    for key in (
        ["vit_s", "vit_l"]
        if mode == "vision"
        else ["tokenizer", "small", "target"] + (["olmicro"] if CROSS else [])
    ):
        model, rev = MODELS[key]
        patterns = (
            ["tokenizer.json"] if key == "tokenizer" else ["*.json", "*.safetensors"]
        )
        if key == "olmicro":
            patterns.append("*.py")
        snapshot_download(model, revision=rev, cache_dir=HUB, allow_patterns=patterns)
