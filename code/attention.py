"""One causal head. Run with Python 3 and NumPy."""
import numpy as np

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def init(rng, d):
    shapes = dict(E=(6, d), P=(4, d), U=(2, d),
                  Q=(d, d), K=(d, d), V=(d, d), W=(d, 6))
    return {k: rng.normal(size=s) / np.sqrt(d)
            for k, s in shapes.items()}

def objective(p, tokens, pixels, weights):
    # All rows use the same number of positions.
    x, y = tokens[:, :-1], tokens[:, 1:]
    b, t = x.shape
    h = p['E'][x] + p['P'][:t]
    h[:, 0] += pixels @ p['U']
    q, k, v = [h @ p[key] for key in 'QKV']
    scale = h.shape[-1] ** -0.5
    scores = scale * (q @ k.transpose(0, 2, 1))
    future = np.triu(np.ones((t, t), bool), 1)
    a = softmax(np.where(future, -np.inf, scores))
    z = h + a @ v
    logits = z @ p['W']
    ids = (np.arange(b)[:, None], np.arange(t), y)
    nll = np.logaddexp.reduce(logits, axis=-1) - logits[ids]
    w = weights / weights.sum()
    loss = (w * nll).sum()

    g = {}
    dl = softmax(logits)
    dl[ids] -= 1
    dl *= w[..., None]
    g['W'] = np.einsum('bti,btj->ij', z, dl)
    dz = dl @ p['W'].T
    da = dz @ v.transpose(0, 2, 1)
    ds = a * (da - (da * a).sum(-1, keepdims=True))
    dq = scale * (ds @ k)
    dk = scale * (ds.transpose(0, 2, 1) @ q)
    dv = a.transpose(0, 2, 1) @ dz
    dh = dz.copy()
    for key, grad in zip('QKV', [dq, dk, dv]):
        g[key] = np.einsum('bti,btj->ij', h, grad)
        dh += grad @ p[key].T
    g['U'] = pixels.T @ dh[:, 0]
    g['P'] = np.zeros_like(p['P'])
    g['P'][:t] = dh.sum(0)
    g['E'] = np.zeros_like(p['E'])
    np.add.at(g['E'], x, dh)
    return loss, g, logits

def batch(mode):
    # Bright side (0 or 1), independent nuisance (0 or 1).
    r, n = np.indices((2, 2)).reshape(2, -1)
    start = 0 * r
    cue = r + 1 if mode == 'text' else start
    tok = np.stack([start, cue, n+3, r+1, start+5], 1)
    pixels = np.eye(2)[r] if mode == 'image' else np.zeros((4, 2))
    weights = np.ones((4, 4))
    return tok, pixels, weights

def check(p, rng):
    args = batch('image')
    args[2][0, 1] = 0
    _, g, out = objective(p, *args)
    for key, w in p.items():
        v = rng.normal(size=w.shape)
        eps = 1e-5
        def f(t):
            return objective({**p, key: w + t*v}, *args)[0]
        numeric = (f(eps) - f(-eps)) / (2 * eps)
        np.testing.assert_allclose(numeric, (v*g[key]).sum(),
                                   atol=1e-7, rtol=1e-5)
    args[0][:, 2:] = 0
    changed = objective(p, *args)[2]
    np.testing.assert_allclose(out[:, :2], changed[:, :2])

def fit(mode, steps=600):
    rng = np.random.default_rng(71)
    p = init(rng, 16)
    check(p, rng)
    args = batch(mode)
    for i in range(steps):
        _, g, _ = objective(p, *args)
        for key in p:
            p[key] -= 0.3 * g[key]
    loss, _, out = objective(p, *args)
    def correct(logits):
        return softmax(logits[:, 2])[np.arange(4), args[0][:, 3]].mean()
    flipped = objective(p, args[0], args[1][:, ::-1], args[2])[2]
    return loss, correct(out), correct(flipped)

if __name__ == '__main__':
    for mode in ('text', 'image', 'blind'):
        print(mode, '%.5f %.5f %.5f' % fit(mode))
