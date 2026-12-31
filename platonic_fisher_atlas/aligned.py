"""Align normalized Olmicro states to target prefix boundaries without using future states."""

import bisect
from functools import lru_cache
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from .settings import SMALL, snapshot

DONOR = snapshot("olmicro")
target = Tokenizer.from_file(str(Path(SMALL) / "tokenizer.json"))
donor = Tokenizer.from_file(str(DONOR / "tokenizer.json"))


def model():
    from contextlib import ExitStack
    from unittest.mock import patch

    import transformers.integrations as i

    with ExitStack() as stack:
        if not hasattr(i, "use_kernel_func_from_hub"):
            # The checkpoint uses an older optional fused rotary decorator. Keep its local reference implementation.
            for key in ["use_kernel_func_from_hub", "use_kernelized_func"]:
                stack.enter_context(
                    patch.object(i, key, lambda name: lambda fn: fn, create=True)
                )
        return (
            AutoModelForCausalLM.from_pretrained(
                DONOR,
                trust_remote_code=True,
                local_files_only=True,
                dtype=torch.bfloat16,
            )
            .cuda()
            .eval()
            .requires_grad_(False)
        )


alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
inverse = {chr(x): x for x in alphabet}
inverse.update(
    {chr(256 + i): x for i, x in enumerate(x for x in range(256) if x not in alphabet)}
)


@lru_cache(None)
def piece(is_target, t):
    tok = target if is_target else donor
    if t in specials[is_target]:
        return tok.id_to_token(t).encode()
    return bytes(inverse[c] for c in tok.id_to_token(t))


specials = [set(t.get_added_tokens_decoder()) for t in (donor, target)]
one_byte = {
    inverse[s]: t for s, t in donor.get_vocab().items() if len(s) == 1 and s in inverse
}
assert len(one_byte) == 256


@lru_cache(None)
def align(row):
    raw = b"".join(piece(True, t) for t in row)
    valid = raw.decode("utf-8", errors="ignore")
    tail = raw[len(valid.encode()) :]
    assert raw == valid.encode() + tail
    ids = donor.encode(valid, add_special_tokens=False).ids + [
        one_byte[x] for x in tail
    ]
    spans = [piece(False, t) for t in ids]
    assert b"".join(spans) == raw
    from itertools import accumulate

    ends = list(accumulate(map(len, spans)))
    qends = list(accumulate(len(piece(True, t)) for t in row))
    at = [bisect.bisect_right(ends, v) - 1 for v in qends]
    assert all(
        (u < 0 or ends[u] <= v) and (u + 1 == len(ends) or ends[u + 1] > v)
        for u, v in zip(at, qends)
    )
    return ids, at, sum(u >= 0 and ends[u] == v for u, v in zip(at, qends))


@torch.no_grad()
def forward(sm, xs, seq, ix, T):
    rows = [align(tuple(seq[i])) for i in ix]
    d = max(len(a) for a, _, _ in rows)
    tok = torch.tensor([a + [100277] * (d - len(a)) for a, _, _ in rows], device="cuda")
    j = torch.tensor([b + [-1] * (T - len(b)) for _, b, _ in rows], device="cuda")
    sm.model(input_ids=tok, use_cache=False)
    assert len(xs) == 30
    batch = torch.arange(len(rows), device="cuda")[:, None]
    for k, v in xs.items():
        xs[k] = v[batch, j].masked_fill_((j < 0).unsqueeze(-1), 0)
