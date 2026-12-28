"""Reference checks for a shared latent cache and a sparse index."""
import torch
from math import sqrt

def attention(xs, absorbed, keep=None):
    c, k, v, q, u, r = xs
    t, h, a = q.shape
    local = torch.einsum('thj,sj->hts', u, r)
    if absorbed:
        qc = torch.einsum('tha,hca->thc', q, k)
        scores = torch.einsum('thc,sc->hts', qc, c)
    else:
        keys = torch.einsum('sc,hca->sha', c, k)
        scores = torch.einsum('tha,sha->hts', q, keys)
    scores = (scores + local) / sqrt(a + r.size(1))
    mask = torch.ones(t, t, dtype=torch.bool).tril()
    if keep is not None:
        mask &= keep
    assert mask.any(-1).all()
    p = scores.masked_fill(~mask, -torch.inf).softmax(-1)
    if absorbed:
        z = torch.einsum('hts,sc->thc', p, c)
        y = torch.einsum('thc,hcb->thb', z, v)
    else:
        values = torch.einsum('sc,hcb->shb', c, v)
        y = torch.einsum('hts,shb->thb', p, values)
    return y, p

def candidates(index, k):
    assert 1 <= k <= index.size(1)
    allowed = torch.ones_like(index, dtype=torch.bool).tril()
    ids = index.masked_fill(~allowed, -torch.inf).topk(k, -1).indices
    return torch.zeros_like(allowed).scatter(1, ids, True) & allowed

def check():
    torch.set_num_threads(1)
    torch.manual_seed(81)
    shapes = [(31, 9), (4, 9, 6), (4, 9, 5), (31, 4, 6),
              (31, 4, 2), (31, 2)]
    xs = [torch.randn(*s, dtype=torch.float64, requires_grad=True)
          for s in shapes]
    y, p = attention(xs, False)
    z, _ = attention(xs, True)
    direction = torch.randn_like(y)
    ga = torch.autograd.grad(y, xs, direction)
    gb = torch.autograd.grad(z, xs, direction)
    for left, right in zip([y]+list(ga), [z]+list(gb)):
        torch.testing.assert_close(left, right, atol=1e-11, rtol=1e-11)
    with torch.no_grad():
        values = torch.einsum('sc,hcb->shb', xs[0], xs[2])
        bound = values.norm(dim=-1).amax(0)
        for k in [1, 4, 16, 31]:
            keep = candidates(p.mean(0), k)
            approx, _ = attention(xs, True, keep)
            omitted = (p * ~keep).sum(-1).T
            err = (approx-y).norm(dim=-1)
            assert (err <= 2*omitted*bound + 1e-11).all()
            print(k, round(omitted.mean().item(), 5),
                  round(err.mean().item(), 5))

if __name__ == '__main__':
    check()
