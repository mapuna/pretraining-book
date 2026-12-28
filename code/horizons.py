"""Paired training experiment. All tensors stay on the CPU."""
from statistics import mean, stdev
import torch
from torch import nn
from torch.nn import functional as F
from seats import Block

D, V, T = 32, 22, 18
STEPS = 300
MAIN = 6*T*(2*(2*D*(D+16)+3*D*64)+V*D) + 6*2*D*T*(T+1)
EXTRA = (T-1)*(6*2*D*D+4*V*D)
LONG = STEPS*(MAIN+EXTRA)//MAIN

def records(n, generator):
    x, y = torch.randint(7, (2, n, T//3), generator=generator)
    triples = torch.stack((1+x, 8+y, 15+(x+y)%7), -1)
    return F.pad(triples.flatten(1), (1, 0))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = nn.Embedding(V, D)
        nn.init.normal_(self.e.weight, std=.1)
        self.stack = nn.Sequential(Block(D, 4, 2, 64),
                                   Block(D, 4, 2, 64), nn.RMSNorm(D))
        self.aux = nn.Sequential(nn.Linear(2*D, D, bias=False),
                                 nn.SiLU(), nn.RMSNorm(D))

    def forward(self, ids, mode):
        h = self.stack(self.e(ids[:, :-1]))
        logits = F.linear(h, self.e.weight)
        main = F.cross_entropy(logits.transpose(1, 2),
                               ids[:, 1:], reduction='none')
        if mode == 'base':
            return main, None
        side = self.e(ids[:, 1:-1]).detach()
        if mode == 'skip':
            side = torch.zeros_like(side)
        pairs = torch.cat((h[:, :-1], side), dim=-1)
        out = F.linear(self.aux(pairs), self.e.weight.detach())
        extra = F.cross_entropy(out.transpose(1, 2), ids[:, 2:])
        return main, extra

def run(seed, mode, steps=STEPS):
    torch.manual_seed(seed)
    net = Net()
    stream = torch.Generator().manual_seed(100+seed)
    test = records(512, torch.Generator().manual_seed(200+seed))
    opt = torch.optim.AdamW(net.parameters(), lr=.004,
                            betas=(.9, .95), weight_decay=.1)
    results = {}
    for step in range(1, steps+1):
        ids = records(16, stream)
        opt.zero_grad(set_to_none=True)
        main, extra = net(ids, mode)
        loss = main.mean()
        if extra is not None:
            loss = loss + .3*extra
        loss.backward()
        opt.step()
        if step in (100, STEPS, steps):
            with torch.no_grad():
                m, _ = net(test, 'base')
                results[step] = (m.mean().item(), m[:, 2::3].mean().item())
    return results

def experiment():
    torch.set_num_threads(1)
    print(MAIN, EXTRA, LONG)
    rows = []
    for seed in range(8):
        b = run(seed, 'base', LONG)
        s, c = run(seed, 'skip'), run(seed, 'condition')
        row = [b[100], s[100], c[100], b[STEPS], s[STEPS],
               c[STEPS], b[LONG]]
        rows.append(row)
        print(seed, *(round(p[1], 6) for p in row))
    for i, col in enumerate(zip(*rows)):
        print(i, *(round(mean(x), 6) for x in zip(*col)))
    for i, j in [(5, 3), (5, 4), (5, 6)]:
        d = [row[i][1]-row[j][1] for row in rows]
        print(i, j, mean(d), stdev(d), sum(x < 0 for x in d))

if __name__ == '__main__':
    experiment()
