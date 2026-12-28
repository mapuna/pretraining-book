"""Reproduce the seat calculations from the first chapters."""
from collections import Counter, defaultdict
from math import exp, log, log2
import numpy as np
from attention import batch, init, objective, softmax


def conditional_bits(tokens, pictures, position):
    groups = defaultdict(Counter)
    for row, picture in zip(tokens, pictures, strict=True):
        visible = tuple(row[:position]), tuple(picture)
        groups[visible][row[position]] += 1
    total = 0.0
    for counts in groups.values():
        for n in counts.values():
            total -= n * log2(n / sum(counts.values()))
    return total / len(tokens)


def answer_step(s, rate):
    probability = 1 / (1 + exp(-s))
    loss = -log(probability)
    derivative = probability - 1
    return probability, loss, s - rate * derivative


def trace(mode):
    rows, pixels, weights = batch(mode)
    ideal = [conditional_bits(rows, pixels, j) for j in range(1, 5)]
    print(mode, "bits by position", ideal, "\nstep mean_loss answer_loss mean_p_correct")
    params = init(np.random.default_rng(71), 16)
    for step in range(601):
        loss, grads, scores = objective(params, rows, pixels, weights)
        if step in (0, 1, 10, 100, 600):
            prob = softmax(scores[:, 2])[np.arange(len(rows)), rows[:, 3]]
            answer = -np.log(prob).mean()
            print(f"{step:3d} {loss:.6f} {answer:.6f} {prob.mean():.6f}")
        if step < 600:
            for key in params:
                params[key] -= 0.3 * grads[key]
    assert 0 <= loss - log(2)*sum(ideal)/4 < .004
    return ideal


def check_target_change():
    rows, pixels, weights = batch("blind")
    params = init(np.random.default_rng(71), 16)
    before = objective(params, rows, pixels, weights)[2]
    rows[:, 3] = 3 - rows[:, 3]
    after = objective(params, rows, pixels, weights)[2]
    np.testing.assert_array_equal(before[:, :3], after[:, :3])
    assert not np.array_equal(before[:, 3], after[:, 3])


if __name__ == "__main__":
    s = 0.
    for _ in range(3):
        p, loss, s = answer_step(s, 1.)
        print(f"p={p:.6f} loss={loss:.6f} next s={s:.6f}")
    assert trace("text") == [1, 1, 0, 0]
    assert trace("image") == [0, 1, 0, 0]
    assert trace("blind") == [0, 1, 1, 0]
    check_target_change()
