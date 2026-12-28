"""An indexed shard, a replayable sampler and a test with two reader threads."""
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from functools import partial
from concurrent.futures import ThreadPoolExecutor
from pipeline import EXAMPLES, prepare, split, collate, Decoder, train_step

def build(root, records):
    offsets, metadata = [0], []
    with (root/"tokens.bin").open("xb") as f:
        for val, key, body, seats in records:
            if val:
                continue
            assert body and min(body) >= 0 and max(body) < 256
            np.asarray(body, dtype="<u4").tofile(f)
            offsets.append(offsets[-1]+len(body))
            metadata.append([key, seats])
    np.asarray(offsets, dtype="<u8").tofile(root/"offsets.bin")
    info = dict(version=1, tokenizer="raw-utf8", rows=metadata)
    (root/"pending.json").write_text(json.dumps(info), encoding="utf8")
    check(root, info)
    (root/"pending.json").replace(root/"manifest.json")

def check(root, info):
    if info["version"] != 1 or info["tokenizer"] != "raw-utf8":
        raise ValueError("unknown format")
    offsets = np.fromfile(root/"offsets.bin", dtype="<u8")
    size = (root/"tokens.bin").stat().st_size
    if (len(offsets) != len(info["rows"])+1 or offsets[0] != 0
        or not np.all(offsets[1:] > offsets[:-1])
        or int(offsets[-1])*4 != size or size == 0):
        raise ValueError("incorrect offsets")
    return offsets

class Shard(Dataset):
    def __init__(self, root, width):
        info = json.loads((root/"manifest.json").read_text(encoding="utf8"))
        off = check(root, info)
        self.rows = info["rows"]
        self.path, self.buf = root/"tokens.bin", None
        self.spans = []
        for i, (key, seats) in enumerate(self.rows):
            start, stop = map(int, off[i:i+2])
            stride = width-1-bool(seats)
            if stride <= 0:
                raise ValueError("invalid width")
            for j in range(start, stop, stride):
                end = min(j+stride, stop)
                self.spans.append((i, j-start, j, end, end == stop))

    def __len__(self):
        return len(self.spans)

    def __getitem__(self, index):
        if self.buf is None:
            self.buf = np.memmap(self.path, mode="r", dtype="<u4")
        i, offset, start, stop, last = self.spans[index]
        key, seats = self.rows[i]
        body = self.buf[start:stop].tolist()
        head = [256, 259] if seats else [256]
        labels = [-100]*(len(head)-1)+body+[257 if last else -100]
        return (key, offset), head+body, labels, tuple(seats)

def indices(n, seed, rank, replicas, committed=0):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return order[rank::replicas].tolist()[committed:]

def batches(root, committed=0):
    ds = Shard(root, 8)
    sampler = indices(len(ds), 42, 0, 1, committed)
    return DataLoader(ds, sampler=sampler, num_workers=0,
                      batch_size=2, collate_fn=partial(collate, width=8),
                      generator=torch.Generator().manual_seed(3))

def read_pair(root, pair):
    ds = Shard(root, 8)
    return collate([ds[i] for i in pair], 8)

def replay_batches(root, committed):
    order = indices(len(Shard(root, 8)), 42, 0, 1, committed)
    pairs = [order[i:i+2] for i in range(0, len(order), 2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(partial(read_pair, root), pairs))

def test(root):
    records = [json.loads(s) for s in EXAMPLES.read_text(
        encoding="utf8").splitlines()]
    rows = list(prepare(records, {"V"}))
    build(root, rows)
    ds = Shard(root, 8)
    ref = [c for row in rows if not row[0] for c in split(row, 8)]
    assert list(ds) == ref
    first = indices(len(ds), 42, 0, 2)
    second = indices(len(ds), 42, 1, 2)
    assert sorted(first+second) == list(range(len(ds)))
    full = list(batches(root, 0))
    replay = replay_batches(root, committed=2)
    assert len(full) == 3 and len(replay) == 2
    for expected, actual in zip(full[1:], replay):
        assert all(torch.equal(a, b) for a, b in zip(expected, actual))
    torch.manual_seed(104)
    net = Decoder(8)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    steps = [train_step(net, opt, batch) for batch in full]
    assert sum(n for n, _ in steps) == 26
    print(first, second, steps)
    with (root/"tokens.bin").open("ab") as f:
        f.write(b"!")
    try:
        Shard(root, 8)
    except ValueError:
        return
    raise AssertionError("unexpected byte accepted")

if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as path:
        test(Path(path))
