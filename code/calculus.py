"""Reverse a one-layer tied decoder explicitly, then compare to autograd."""
import math
import torch
from torch.nn import functional as F


def rms(x, a):
    r = (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    return a*x/r, r


def reverse_rms(x, a, r, dy):
    w = dy*a
    return w/r - x*(x*w).mean(-1, keepdim=True)/r**3, (dy*x/r).sum(0)


def reverse_shared_heads(att, queries, key, val, dy, o):
    dkey, dval = torch.zeros_like(key), torch.zeros_like(val)
    dqueries = []
    for prob, query, dh in zip(att, queries, (dy@o.T).chunk(2, -1)):
        dp = dh@val.T
        da = prob*(dp - (dp*prob).sum(-1, keepdim=True))
        dqueries.append(da@key/math.sqrt(2))
        dkey += da.T@query/math.sqrt(2)
        dval += prob.T@dh
    return torch.cat(dqueries, -1), dkey, dval


def scatter_lookup(e, ids, dx, dy):
    return torch.zeros_like(e).index_add_(0, ids, dx+dy)


def check():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    ids = torch.tensor([1, 2, 1, 3, 1])
    labels = torch.tensor([2, 1, 3, 1, 0])
    shapes = [(7, 4), (4,), (4, 4), (4, 2), (4, 2), (4, 4),
              (4,), (4, 6), (4, 6), (6, 4), (4,)]
    params = [(torch.randn(s, dtype=torch.double)*.4).requires_grad_()
              for s in shapes]
    e, a, q, k, v, o, b, u, w, c, f = params
    x = e[ids]
    h, r1 = rms(x, a)
    key, val = h@k, h@v
    queries = (h@q).chunk(2, -1)
    mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
    att = [(z@key.T/math.sqrt(2)).masked_fill(mask, -torch.inf).softmax(-1)
           for z in queries]
    joined = torch.cat([p@val for p in att], -1)
    y = x + joined@o
    t, r2 = rms(y, b)
    s, z = t@u, t@w
    gate = F.silu(s)*z
    residual = y + gate@c
    final, r3 = rms(residual, f)
    logits = final@e.T
    loss = F.cross_entropy(logits, labels)
    auto = torch.autograd.grad(loss, params)
    with torch.no_grad():
        dl = (logits.softmax(-1) - F.one_hot(labels, 7))/len(ids)
        de = dl.T@final
        dr, df = reverse_rms(residual, f, r3, dl@e)
        dg = dr@c.T
        p = s.sigmoid()
        ds = dg*z*p*(1+s*(1-p))
        dz = dg*F.silu(s)
        dy, db = reverse_rms(y, b, r2, ds@u.T + dz@w.T)
        dy += dr
        dq, dkey, dval = reverse_shared_heads(att, queries, key, val, dy, o)
        dx, da = reverse_rms(x, a, r1, dq@q.T + dkey@k.T + dval@v.T)
        lookup = scatter_lookup(e, ids, dx, dy)
        explicit = [de+lookup, da, h.T@dq, h.T@dkey, h.T@dval,
                    joined.T@dy, db, t.T@ds, t.T@dz, gate.T@dr, df]
        errors = [(i-j).abs().max().item() for i, j in zip(auto, explicit)]
        assert len(errors) == len(params) and max(errors) < 1e-12
        print("largest error", max(errors), "missing lookup", lookup.abs().max().item())


def curvature():
    # Independent signs in each axis give the four equally likely gradients.
    g = torch.tensor([1., 1.], dtype=torch.double)
    h = torch.diag(g.new_tensor([1., 9.]))
    d = torch.diag(g.new_tensor([1., 1/3]))
    noise = torch.cartesian_prod(g.new_tensor([-2., 2.]), g.new_tensor([-4., 4.]))
    for batch in (1, 2):
        eps = noise if batch == 1 else ((noise[:, None]+noise)/2).reshape(-1, 2)
        v = (g + eps)@d
        eta = 4/3/(2+20/batch)
        step = -eta*v
        change = step@g + .5*((step@h)*step).sum(1)
        predicted = -eta*4/3 + .5*eta**2*(2+20/batch)
        assert abs(change.mean().item()-predicted) < 1e-14
        print(batch, eta, change.mean().item())


if __name__ == "__main__":
    check()
    curvature()
