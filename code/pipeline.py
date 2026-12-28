"""From JSON Lines or a local FineWeb Parquet file to a training step."""
from pathlib import Path
import json
import argparse
from collections import Counter
from itertools import islice
import torch
from torch import nn
from torch.nn import functional as F

BOS, EOS, PAD, IMAGE = 256, 257, 258, 259
IGNORE = -100
EXAMPLES = Path(__file__).with_name("examples.jsonl")

def fineweb(path, limit):
    import pyarrow.parquet as pq
    columns = ["id", "url", "dump", "text"]
    batches = pq.ParquetFile(path).iter_batches(
        columns=columns, batch_size=128)
    stream = (r for batch in batches for r in batch.to_pylist())
    for r in islice(stream, limit):
        yield dict(id=r["dump"]+"/"+r["id"], group=r["url"],
                   text=r["text"])

def prepare(records, held):
    audit, rows, ids = Counter(), [], set()
    for r in records:
        if r["id"] in ids:
            raise ValueError("duplicate source id")
        ids.add(r["id"])
        text = r["text"].replace("\r\n", "\n").strip()
        if not text:
            audit["empty"] += 1
            continue
        seats = tuple(r.get("seats", ()))
        if seats and (len(seats) != 4 or not set(seats) <= {0, 1}):
            raise ValueError("bad image")
        rows.append((r["group"] in held, r["id"], text, seats))
    forbidden = {text for val, _, text, _ in rows if val}
    seen = set()
    for val, key, text, seats in rows:
        if not val and text in forbidden:
            audit["overlap"] += 1
        elif (val, text, seats) in seen:
            audit["repeat"] += 1
        else:
            seen.add((val, text, seats))
            audit["valid" if val else "train"] += 1
            yield val, key, list(text.encode("utf8")), seats
    print(dict(audit))

def split(row, width):
    val, key, body, seats = row
    head = [BOS, IMAGE] if seats else [BOS]
    stride = width - len(head)
    if stride < 1:
        raise ValueError("no room for a target")
    for offset in range(0, len(body), stride):
        end = min(offset+stride, len(body))
        x = head + body[offset:end]
        y = [IGNORE]*(len(head)-1) + body[offset:end]
        y += [EOS if end == len(body) else IGNORE]
        yield (key, offset), x, y, seats

def collate(examples, width):
    n = len(examples)
    x = torch.full((n, width), PAD)
    y = torch.full_like(x, IGNORE)
    images = torch.zeros(n, 4)
    for i, (_, tokens, labels, seats) in enumerate(examples):
        x[i, :len(tokens)] = torch.tensor(tokens)
        y[i, :len(tokens)] = torch.tensor(labels)
        if seats:
            images[i] = torch.tensor(seats)
    return x, y, images

class Decoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.words = nn.Embedding(260, 32)
        self.pos = nn.Embedding(width, 32)
        self.image = nn.Linear(4, 32, bias=False)
        self.block = nn.TransformerEncoderLayer(
            32, 4, 64, batch_first=True, dropout=0., norm_first=True)
        self.out = nn.Linear(32, 260)

    def forward(self, x, image):
        t = x.size(1)
        h = self.words(x) + self.pos(torch.arange(t, device=x.device))
        h = h + (x == IMAGE).unsqueeze(-1)*self.image(image)[:, None]
        blocked = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        return self.out(self.block(h, src_mask=blocked))

def train_step(net, opt, batch):
    x, y, images = batch
    opt.zero_grad(set_to_none=True)
    logits = net(x, images)
    n = (y != IGNORE).sum()
    assert n > 0
    loss = F.cross_entropy(logits.transpose(1, 2), y,
                           reduction="sum", ignore_index=IGNORE)/n
    loss.backward()
    assert torch.isfinite(loss)
    opt.step()
    return n.item(), loss.item()

def demo(path=None, limit=32, width=8):
    torch.manual_seed(104)
    torch.set_num_threads(1)
    if path:
        records = list(fineweb(path, limit))
    else:
        records = [json.loads(s) for s in EXAMPLES.read_text(
            encoding="utf-8").splitlines()]
    rows = list(prepare(records, {"V"} if not path else set()))
    chunks = [c for r in rows if not r[0] for c in split(r, width)]
    if not chunks:
        raise ValueError("empty training set")
    for val, key, body, seats in rows:
        if not val:
            targets = [v for (k, _), _, y, _ in chunks if key == k
                       for v in y if v != IGNORE]
            assert targets == body + [EOS]
    net = Decoder(width)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    batch = collate(chunks[:8], width)
    x, y, image = batch
    if path is None:
        assert [r[1] for r in rows] == ["A1","A2","C1","D1","V1"]
        assert x[0, :4].tolist() == [BOS, IMAGE, 51, 54]
        assert y[0, :4].tolist() == [IGNORE, 51, 54, EOS]
        with torch.no_grad():
            out = net(x, image)
            other = x.clone()
            other[0, 2:] = 42
            other[x == PAD] = 42
            test = net(other, image)
            torch.testing.assert_close(out[0, :2], test[0, :2])
            active = y[1:] != IGNORE
            torch.testing.assert_close(out[1:][active], test[1:][active])
    print([c[0] for c in chunks[:8]])
    n, loss = train_step(net, opt, batch)
    if not path:
        assert n == 26 and net.image.weight.grad.norm() > 0
    print(tuple(x.shape), n, round(loss, 6))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet")
    args = parser.parse_args()
    demo(args.parquet, width=256 if args.parquet else 8)
