"""Train a small decoder from scratch on generated seating plans."""
import copy
import torch
from torch import nn
import torch.nn.functional as F

def rotate(x):
    # x has shape (batch, heads, time, head width).
    t, a = x.shape[-2:]
    freq = 10000.0 ** (-torch.arange(0, a, 2, device=x.device) / a)
    phase = torch.outer(torch.arange(t, device=x.device), freq)
    c, s = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    u, v = x[..., ::2], x[..., 1::2]
    return torch.stack((u*c-v*s, u*s+v*c), -1).flatten(-2)

class Block(nn.Module):
    def __init__(self, d, h, g, f):
        super().__init__()
        assert d % h == 0 and h % g == 0 and d // h % 2 == 0
        self.a, self.g = d // h, g
        self.r1, self.r2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, d+2*g*self.a, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2*f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        a, n = self.a, self.a*self.g
        def heads(z):
            return z.view(b, t, -1, a).transpose(1, 2)
        q, k, v = self.qkv(self.r1(x)).split([d, n, n], -1)
        q, k, v = heads(q), heads(k), heads(v)
        k = rotate(k).repeat_interleave(d//n, 1)
        v = v.repeat_interleave(d//n, 1)
        y = F.scaled_dot_product_attention(rotate(q), k, v,
                                           is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        u, z = self.up(self.r2(x)).chunk(2, -1)
        return x + self.down(F.silu(u)*z)

class SeatDecoder(nn.Module):
    def __init__(self, d=48, h=4, g=2, f=128, depth=2):
        super().__init__()
        self.embed = nn.Embedding(22, d)
        nn.init.normal_(self.embed.weight, std=0.06)
        self.patch = nn.Linear(4, d, bias=False)
        self.blocks = nn.Sequential(*(Block(d, h, g, f)
                                      for _ in range(depth)))
        self.r = nn.RMSNorm(d)

    def forward(self, ids, image):
        x = self.embed(ids)
        x = torch.cat((x[:, :1]+self.patch(image)[:, None],
                       x[:, 1:]), 1)
        return F.linear(self.r(self.blocks(x)), self.embed.weight)

def data():
    # One free seat in each pair. IDs 1-16 are editions.
    edition, left, right = torch.cartesian_prod(
        torch.arange(16), torch.arange(2), torch.arange(2)).T
    zero = torch.zeros_like(edition)
    image = torch.cat([F.one_hot(left, 2), F.one_hot(right, 2)], 1)
    ids = torch.stack([zero, edition+1, 17+left, 19+right, zero+21], 1)
    test = (edition+2*left+right) % 4 == 0
    return ids, image.float(), test

def loss(net, ids, image):
    logits = net(ids[:, :-1], image)
    return F.cross_entropy(logits.transpose(1, 2), ids[:, 1:])

@torch.no_grad()
def evaluate(net, ids, image):
    out = net(ids[:, :-1], image)
    ans = out[:, 1:3].argmax(-1)
    return (ans == ids[:, 2:4]).all(-1).float().mean().item()

def run(visible=True):
    torch.manual_seed(314)
    torch.set_num_threads(1)
    net = SeatDecoder()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.1)
    ids, image, test = data()
    if not visible:
        image.zero_()
    def step():
        net.train()
        opt.zero_grad(set_to_none=True)
        cost = loss(net, ids[~test], image[~test])
        cost.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return cost.item()
    for _ in range(99):
        step()
    state = copy.deepcopy((net.state_dict(), opt.state_dict()))
    cost = step()
    expected = copy.deepcopy(net.state_dict())
    net.load_state_dict(state[0])
    opt.load_state_dict(state[1])
    assert step() == cost
    for name, value in net.state_dict().items():
        assert torch.equal(value, expected[name])
    net.eval()
    a = evaluate(net, ids[test], image[test])
    b = evaluate(net, ids[test], image[test][:, [1, 0, 3, 2]])
    return sum(p.numel() for p in net.parameters()), cost, a, b

if __name__ == '__main__':
    for visible in (True, False):
        print(visible, run(visible))
