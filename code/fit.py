"""Synthetic experiment. N and D are in billions."""
import numpy as np

def fit(n, d, y):
    best = None
    for a in np.arange(1, 21) / 20:
        for b in np.arange(1, 21) / 20:
            x = np.column_stack([np.ones_like(n), n**-a, d**-b])
            w = np.linalg.lstsq(x, y, rcond=None)[0]
            if min(w) <= 0:
                continue
            error = np.mean((x @ w - y)**2)
            if best is None or error < best[0]:
                best = error, a, b, w
    if best is None:
        raise ValueError("no positive fit")
    return best

if __name__ == '__main__':
    budget = np.repeat([20., 80., 320., 1280.], 3)
    n = np.sqrt(budget / 20) * np.tile([.5, 1., 2.], 4)
    d = budget / n
    y = 1.8 + .4*np.sqrt(4/n) + .4*np.sqrt(80/d)
    train = budget < 1280
    _, a, b, (floor, A, B) = fit(n[train], d[train], y[train])
    pred = floor + A*n**-a + B*d**-b
    np.testing.assert_allclose(pred[~train], y[~train])
    print(a, b, pred[~train])
