"""Deterministic TinyStories subsets and next-byte batches."""
import argparse
import hashlib
import json
from array import array
from pathlib import Path
import sys
from urllib.request import urlopen

REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
BASE = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REV}"
SPLITS = {"train": ("train", 10000), "validation": ("valid", 500)}
EOS = 256


def encode(stream, limit):
    tokens = array("H")
    story = bytearray()
    count = 0
    for line in stream:
        before, sep, after = line.partition(b"<|endoftext|>")
        story.extend(before)
        if sep:
            content = story.strip()
            if content:
                content.decode("utf8")  # Reject broken input before writing.
                tokens.extend(memoryview(content))
                tokens.append(EOS)
                count += 1
                if count == limit:
                    return tokens
            story = bytearray(after)
    raise ValueError(f"Expected {limit} complete stories, got {count}")


def prepare(root, demo=False):
    root.mkdir(parents=True, exist_ok=True)
    info = {"revision": "demo-v1" if demo else REV, "splits": {}}
    for split, (suffix, limit) in SPLITS.items():
        if demo:
            limit = 12
            lines = [f"A little bird visits {split} tree {i}.<|endoftext|>".encode()
                     for i in range(limit)]
            ids = encode(lines, limit)
        else:
            with urlopen(f"{BASE}/TinyStories-{suffix}.txt", timeout=60) as stream:
                ids = encode(stream, limit)
        if sys.byteorder == "big":
            ids.byteswap()
        raw = ids.tobytes()
        (root / f"{split}.bin").write_bytes(raw)
        info["splits"][split] = dict(stories=limit, tokens=len(ids),
                                     sha256=hashlib.sha256(raw).hexdigest())
    (root / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    return info


def load_split(root, split):
    import torch
    root = Path(root)
    meta = json.loads((root / "manifest.json").read_text(encoding="utf8"))["splits"][split]
    raw = (root / f"{split}.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError(f"Bad checksum: {split}")
    ids = array("H")
    ids.frombytes(raw)
    if sys.byteorder == "big":
        ids.byteswap()
    return torch.frombuffer(ids, dtype=torch.uint16).long()


def train_batch(ids, batch_size, generator, seq_len=128):
    import torch
    starts = torch.randint(len(ids) - seq_len, (batch_size,), generator=generator)
    block = ids[starts[:, None] + torch.arange(seq_len + 1)]
    return block[:, :-1].contiguous(), block[:, 1:].contiguous()


def validation_batches(ids, batch_size, seq_len=128):
    n = (len(ids) - 1) // seq_len * seq_len
    x = ids[:n].reshape(-1, seq_len)
    y = ids[1:n+1].reshape(-1, seq_len)
    for i in range(0, len(x), batch_size):
        yield x[i:i+batch_size], y[i:i+batch_size]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    print(prepare(Path("data/demo" if args.demo else "data/tiny"), args.demo))
