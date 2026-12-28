"""Reconstruct the sixteen final models and measure next-byte reliability."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from trial import TRAIN, DEV, TEST, SEEDS, ByteModel, corpus, update


def metrics(logits, target, bins=10):
    z = logits.reshape(-1, logits.size(-1)).double()
    y = target.reshape(-1)
    assert len(y) and z.size(0) == len(y) and torch.isfinite(z).all()
    lp = z.log_softmax(1)
    p = lp.exp()
    true_lp = lp.gather(1, y[:, None]).flatten()
    loss = -true_lp.mean().item()
    brier = (1 - 2*true_lp.exp() + p.square().sum(1)).mean()
    conf, guess = p.max(1)
    correct = (guess == y).double()
    group = (conf*bins).long().clamp(max=bins-1)
    gap = torch.bincount(group, weights=correct-conf, minlength=bins)
    ece = gap.abs().sum()/len(y)
    by_pos = (-true_lp).view_as(target)
    return [loss, math.exp(loss), loss/math.log(2), correct.mean().item(),
            brier.item(), conf.mean().item(), ece.item(),
            by_pos[:, :8].mean().item(), by_pos[:, 8:].mean().item()]


def smoke():
    # The constant predictor gets one of two labels right at confidence .75.
    scores = torch.tensor([[3., 1.], [3., 1.]], dtype=torch.double).log()
    vals = metrics(scores.repeat(8, 1), torch.tensor([[0, 1]*8]))
    expected = [-.5*math.log(.75*.25), 1/math.sqrt(.75*.25),
                -.5*math.log2(.75*.25), .5, .625, .75, .25]
    assert max(abs(a-b) for a, b in zip(vals, expected)) < 1e-12
    assert abs(vals[7]-vals[8]) < 1e-12
    print("metric check passed")


def evaluate(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    digest = hashlib.sha256()
    train, _, test = [corpus(x, digest) for x in (TRAIN, DEV, TEST)]
    with (folder / "trial.csv").open() as f:
        ref = {(int(r["seed"]), int(r["batch"])): float(r["test"])
               for r in csv.DictReader(f)}
    results = []
    for seed in SEEDS:
        for b in (12, 16):
            state = torch.load(folder / f"{seed}-{b}.pt", weights_only=True)
            assert state["digest"] == digest.hexdigest()
            assert (state["seed"], state["batch"], state["cursor"]) == (seed, b, 2832)
            net = ByteModel()
            net.load_state_dict(state["net"])
            opt = torch.optim.AdamW(net.parameters())
            opt.load_state_dict(state["opt"])
            c = state["cursor"]
            update(net, opt, train[state["order"][c:c+48]], b)
            net.eval()
            with torch.no_grad():
                h = net.norm(net.blocks(net.emb(test[:, :-1])))
                z = F.linear(h, net.emb.weight)
                values = metrics(z, test[:, 1:])
            assert abs(values[0]-ref[seed, b]) < 2e-6
            assert abs((values[-2]+7*values[-1])/8-values[0]) < 1e-10
            results.append([seed, b, *values])
    with (folder / "quality.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("seed batch nll ppl bpb top1 brier confidence ece early late".split())
        writer.writerows(results)
    for b in (12, 16):
        x = torch.tensor([r[2:] for r in results if r[1] == b], dtype=torch.double)
        print(b, "mean", *(round(v, 6) for v in x.mean(0).tolist()))
        print("PPL from mean NLL", math.exp(x.mean(0)[0].item()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    smoke()
    if args.folder:
        evaluate(args.folder)
