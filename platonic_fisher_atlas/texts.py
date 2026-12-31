"""Reconstruct the exact input sequences from public row IDs, without redistributing text."""

import json
from pathlib import Path

from .settings import DATA, MODEL, SMALL, snapshot

WIKI = "Wikipedia prose (control, same as the sources)"
SHARD = "20231101.en/train-00000-of-00041.parquet"


def sources():
    from datasets import load_dataset as fetch

    revisions = {
        "google-research-datasets/mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "locuslab/TOFU": "324592d84ae4f482ac7249b9285c2ecdb53e3a68",
        "nyu-mll/glue": "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
        "fancyzhx/ag_news": "eb185aade064a813bc0b7f42de02595523103ca4",
        "tatsu-lab/alpaca": "dce01c9b08f87459cf36a430d809084718273017",
        "qiaojin/PubMedQA": "9001f2853fb87cab8d220904e0de81ac6973b318",
        "facebook/xnli": "b8dd5d7af51114dbda02c0e3f6133f332186418e",
        "cais/wmdp": "7125571f22f032c56415e7980f48d877dd830ff8",
    }

    def load_dataset(name, *args, **kwargs):
        return fetch(name, *args, revision=revisions[name], **kwargs)

    def take(ds, fn, n=3000):
        out = []
        for row in ds:
            t = fn(row)
            if t:
                out.append(t)
            if len(out) >= n:
                break
        return out

    nli = ["entailment", "neutral", "contradiction"]
    readers = {
        "Python code (MBPP)": lambda: take(
            load_dataset("google-research-datasets/mbpp", "full", split="train"),
            lambda r: f"# {r['text']}\n{r['code']}",
        ),
        "fictitious-author QA (TOFU, unlearning)": lambda: take(
            load_dataset("locuslab/TOFU", "full", split="train"),
            lambda r: f"Question: {r['question']}\nAnswer: {r['answer']}",
        ),
        "sentiment classification (SST-2)": lambda: take(
            load_dataset("nyu-mll/glue", "sst2", split="train"),
            lambda r: (
                f"Review: {r['sentence'].strip()}\nSentiment: {'positive' if r['label'] else 'negative'}"
            ),
        ),
        "natural language inference (MNLI)": lambda: take(
            load_dataset("nyu-mll/glue", "mnli", split="train"),
            lambda r: (
                f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}\nLabel: {nli[r['label']]}"
            ),
        ),
        "news (AG News)": lambda: take(
            load_dataset("fancyzhx/ag_news", split="train"), lambda r: r["text"]
        ),
        "instructions (Alpaca)": lambda: take(
            load_dataset("tatsu-lab/alpaca", split="train"),
            lambda r: (
                f"Instruction: {r['instruction']}\nInput: {r['input']}\nResponse: {r['output']}"
            ),
        ),
        "biomedical QA (PubMedQA)": lambda: take(
            load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"),
            lambda r: f"Question: {r['question']}\nAnswer: {r['long_answer']}",
        ),
        "German NLI text (XNLI-de)": lambda: take(
            load_dataset("facebook/xnli", "de", split="validation"),
            lambda r: f"Prämisse: {r['premise']}\nHypothese: {r['hypothesis']}",
        ),
        "hazardous-knowledge questions (WMDP-bio, unlearning)": lambda: take(
            load_dataset("cais/wmdp", "wmdp-bio", split="test"),
            lambda r: f"Question: {r['question']}\nAnswer: {r['choices'][r['answer']]}",
        ),
    }
    for name, read in readers.items():
        rows = read()
        if "MBPP" in name:
            rows += [
                f"# {r['text']}\n{r['code']}"
                for r in load_dataset(
                    "google-research-datasets/mbpp", "full", split="test"
                )
            ]
        yield name, rows


def prepare(shard=None):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    if shard is None:
        shard = hf_hub_download(
            "wikimedia/wikipedia",
            SHARD,
            repo_type="dataset",
            revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        )
    rows = json.loads(Path(__file__).with_name("manifest.json").read_text())
    old = Tokenizer.from_file(str(snapshot("tokenizer") / "tokenizer.json"))
    new = Tokenizer.from_file(str(Path(SMALL) / "tokenizer.json"))
    if (Path(SMALL) / "tokenizer.json").read_bytes() != (
        Path(MODEL) / "tokenizer.json"
    ).read_bytes():
        raise ValueError("The two language models must share their tokenizer")

    def encode(raw):
        ids = [t.ids[:128] for t in old.encode_batch(raw, add_special_tokens=False)]
        text = old.decode_batch(ids, skip_special_tokens=False)
        return [r.ids[:128] for r in new.encode_batch(text, add_special_tokens=False)]

    tasks = {d: encode([texts[i] for i in rows[d]]) for d, texts in sources()}
    articles = pq.read_table(shard, columns=["text"])["text"]

    def paragraphs(key):
        return encode(
            [articles[i].as_py().splitlines()[j].strip() for i, j in rows[key]]
        )

    # Prefix lengths are in the original Qwen3 tokenizer, including the predicted token.
    pairs = json.loads(Path(__file__).with_name("prefixes.json").read_text())
    raw = [articles[i].as_py().splitlines()[j].strip() for i, j, n in pairs]
    cuts = [
        t.ids[:n]
        for t, (_, _, n) in zip(
            old.encode_batch(raw, add_special_tokens=False), pairs, strict=True
        )
    ]
    decoded = old.decode_batch(cuts, skip_special_tokens=False)
    prefixes = [t.ids for t in new.encode_batch(decoded, add_special_tokens=False)]
    tasks[WIKI] = paragraphs(WIKI)
    DATA.mkdir(parents=True, exist_ok=True)
    data = {
        "tasks": tasks,
        "maps": paragraphs("maps"),
        "generic": paragraphs("generic"),
    }
    seq = sum(tasks.values(), []) + data["maps"] + data["generic"]
    if (
        len(tasks) != 10
        or any(len(x) != 800 for x in tasks.values())
        or len(set(map(tuple, seq))) != 13760
        or min(map(len, seq)) <= 4
    ):
        raise ValueError("Check dataset versions, tokenizer and partition sizes")
    data["prefixes"] = prefixes
    for key, values in data.items():
        (DATA / (key + ".json")).write_text(json.dumps(values))


def tasks():
    return list(json.loads((DATA / "tasks.json").read_text()).values())


def score_rows(fresh=False):
    first = 672 if fresh else 0
    data = tasks()
    return [
        s
        for offset in [first, first + 64]
        for rows in data
        for s in rows[offset : offset + 64]
    ]
