"""A paired batch experiment on the book's UTF-8 LaTeX files."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import math
from zipfile import ZipFile
import torch
from torch.nn import functional as F
from seats import Block

ROOT = Path(__file__).resolve().parents[1]
TRAIN = "start model longlab horizons media visualresearch dynamics cluster".split()
DEV, TEST = ["forecast"], ["plan"]
T, GROUPS, TARGET = 64, 60, 3.50
SEEDS = range(301, 309)


def corpus(names, digest):
    rows = []
    with ZipFile(ROOT / "code" / "corpus-v1.zip") as archive:
        for name in names:
            raw = archive.read(name + ".tex")
            digest.update(name.encode() + b"\0" + hashlib.sha256(raw).digest())
            rows.append(torch.tensor(list(raw)).unfold(0, T+1, T))
    return torch.cat(rows)


class ByteModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(256, 32)
        self.blocks = torch.nn.Sequential(*[Block(32, 4, 2, 64) for _ in range(2)])
        self.norm = torch.nn.RMSNorm(32)
        torch.nn.init.normal_(self.emb.weight, std=.04)

    def forward(self, rows):
        x = self.emb(rows[:, :-1])
        y = self.norm(self.blocks(x))
        z = F.linear(y, self.emb.weight)
        return F.cross_entropy(z.flatten(0, 1), rows[:, 1:].reshape(-1))


@torch.no_grad()
def score(net, rows):
    return sum(len(p)*net(p).item() for p in rows.split(32))/len(rows)


def update(net, opt, rows, batch):
    for x in rows.split(batch):
        opt.zero_grad(set_to_none=True)
        net(x).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()


def extrapolate_loss(trace):
    # Least squares in log group number at 15, 30 and 45.
    xs = [math.log(j) for j in (15, 30, 45)]
    ys = trace[4::5]
    xm, ym = sum(xs)/3, sum(ys)/3
    slope = sum((x-xm)*y for x, y in zip(xs, ys))/sum((x-xm)**2 for x in xs)
    return ym + slope*(math.log(60)-xm)


def trial(seed, batch, train, dev, test, digest, archive):
    torch.manual_seed(seed)
    net = ByteModel()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.1)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed+1000))
    rows = train[order[:48*GROUPS]].view(GROUPS, 48, T+1)
    trace, first = [], None
    for i, group in enumerate(rows, 1):
        if i == GROUPS:
            buf = io.BytesIO()
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(),
                            order=order, cursor=(i-1)*48, seed=seed,
                            batch=batch, digest=digest), buf)
            if archive:
                (archive / f"{seed}-{batch}.pt").write_bytes(buf.getvalue())
        update(net, opt, group, batch)
        if i % 3 == 0:
            trace.append(score(net, dev))
            if first is None and trace[-1] <= TARGET:
                first = i
        if i == 45:
            forecast = extrapolate_loss(trace)
    # Reconstruct the last group using just the saved state and corpus.
    buf.seek(0)
    state = torch.load(buf, weights_only=True)
    assert state["digest"] == digest
    other = ByteModel()
    other.load_state_dict(state["net"])
    optimizer = torch.optim.AdamW(other.parameters())
    optimizer.load_state_dict(state["opt"])
    c = state["cursor"]
    update(other, optimizer, train[state["order"][c:c+48]], state["batch"])
    for a, b in zip(net.parameters(), other.parameters()):
        assert torch.equal(a, b)
        for k, v in opt.state[a].items():
            assert torch.equal(v, optimizer.state[b][k])
    return [seed, batch, first or "miss", f"{forecast:.6f}",
            f"{score(net, test):.6f}", *(f"{x:.6f}" for x in trace)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=Path, help="new directory for checkpoints and CSV")
    args = parser.parse_args()
    if args.save:
        args.save.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    h = hashlib.sha256()
    train, dev, test = [corpus(part, h) for part in (TRAIN, DEV, TEST)]
    assert len(train) >= 48*GROUPS
    print(h.hexdigest(), len(train), len(dev), len(test))
    print("parameters", sum(p.numel() for p in ByteModel().parameters()))
    records = [["seed", "batch", "hit", "forecast", "test"] +
               [f"dev{i}" for i in range(3, 61, 3)]]
    for seed in SEEDS:
        for b in (12, 16):
            r = trial(seed, b, train, dev, test, h.hexdigest(), args.save)
            print(*r[:5], r[-1], flush=True)
            records.append(r)
    if args.save:
        with (args.save / "trial.csv").open("w", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows(records)
        (args.save / "corpus.txt").write_text(h.hexdigest()+"\n")
