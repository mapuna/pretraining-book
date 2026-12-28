"""An exact and a sampled comparison of two conditional models."""
import numpy as np

# Each row is ordered by (last word, earlier marker).
sources = np.array([[.2, .2, .4, .4],
                    [.4, .4, .7, .7],
                    [.01, .39, .61, .99]])
target = np.array([.10, .50, .35, .75])

def grid(n):
    return np.array([(i, j, n-i-j)
                     for i in range(n+1)
                     for j in range(n-i+1)]) / n

def predict(q, short):
    if short:
        means = (q[..., ::2] + q[..., 1::2]) / 2
        return np.repeat(means, 2, axis=-1)
    return q

def risk(q, short):
    p = predict(q, short)
    return -(target*np.log(p)
             + (1-target)*np.log1p(-p)).mean(axis=-1)

def design(w):
    p, c, m = w.T
    return np.column_stack([p, c, m, p*c, p*m, c*m])

def choose(y, actual):
    i = y.argmin()
    return i, actual[i] - actual.min()

def sample(w, rng, n):
    # n examples per context. Use common prefixes of each stream.
    counts = np.rint(w*n).astype(int)
    assert np.all(counts.sum(1) == n)
    successes = np.zeros((len(w), 4))
    for i, source in enumerate(sources):
        draws = rng.random((n, 4)) < source
        prefix = np.vstack([np.zeros(4), draws.cumsum(0)])
        successes += prefix[counts[:, i]]
    return (successes + 0.5) / (n+1)

def run():
    w = grid(20)
    short = risk(w @ sources, True)
    full = risk(w @ sources, False)
    tiny = grid(2)
    x = design(tiny)
    assert np.linalg.matrix_rank(x) == 6
    approx = design(w) @ np.linalg.solve(
        x, risk(tiny @ sources, False))
    for label, scores in [('short', short), ('full', full),
                          ('quadratic', approx)]:
        i, regret = choose(scores, full)
        print(label, w[i], scores[i], full[i], regret)
    assert np.allclose(w[short.argmin()], [.5, .5, 0])
    rng = np.random.default_rng(41)
    for n in (100, 1000, 10000):
        gaps = []
        for _ in range(200):
            q = sample(w, rng, n)
            gaps.append([choose(risk(q, s), full)[1]
                         for s in (True, False)])
        print(n, np.mean(gaps, axis=0))

if __name__ == '__main__':
    run()
