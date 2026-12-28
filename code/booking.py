"""Change the association of the row label with the answer."""
import numpy as np
from attention import batch, init, objective, softmax


def experiment(mode, fraction, seed=71):
    rows, pixels, w = batch(mode)
    usual = (rows[:, 2] - 3 == rows[:, 3] - 1)
    w *= np.where(usual, fraction, 1 - fraction)[:, None]
    params = init(np.random.default_rng(seed), 16)
    for step in range(600):
        _, g, _ = objective(params, rows, pixels, w)
        for name in params:
            params[name] -= 0.3 * g[name]

    scores = objective(params, rows, pixels, w)[2]
    q = softmax(scores[:, 2])[np.arange(len(rows)), rows[:, 3]]
    loss = -np.log(q)
    a, b = loss[usual].mean(), loss[~usual].mean()
    return a, b, fraction*a + (1-fraction)*b, (a+b)/2


if __name__ == "__main__":
    print("input fraction usual unusual original balanced")
    for mode in ("blind", "image"):
        for f in (1., .9, .5):
            values = experiment(mode, f)
            print(mode, f, *(f"{x:.5f}" for x in values))
            assert np.isfinite(values).all()
            if f == 1.:
                assert values[0] == values[2]
            if f == .5:
                assert values[2] == values[3]
            if f == .9 and mode == "blind":
                optimum = -f*np.log(f) - (1-f)*np.log(1-f)
                assert 0 <= values[2] - optimum < .002


    print("seed usual_1 unusual_1 usual_0.9 unusual_0.9")
    for seed in range(71, 79):
        a, b, _, _ = experiment("image", 1., seed)
        c, d, _, _ = experiment("image", .9, seed)
        print(seed, *(f"{x:.6f}" for x in (a, b, c, d)))
        assert a < .002 and b > d
