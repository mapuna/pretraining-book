"""Deterministic cluster examples. No network or ML packages required."""
from collections import Counter
from math import expm1, isclose, log1p
from random import Random

def layout(g, j, width):
    # Expert 8*g+j. Each of 64 ranks owns eight experts.
    n = (g//8 + j*width//8) % 8
    slot = (g % width) * (8//width) + j % (8//width)
    return n, slot

def routes(width, burst):
    assert width in (1, 2, 4, 8)
    traffic = Counter()
    load = Counter()
    for src in range(8):
        for i in range(1024):
            g = i % (8 if burst and i < 256 else 64)
            owners = [layout(g, j, width) for j in range(8)]
            load.update(owners)
            for n in {n for n, _ in owners} - {src}:
                traffic[src, n] += 1
    send = [sum(traffic[x, y] for y in range(8)) for x in range(8)]
    recv = [sum(traffic[x, y] for x in range(8)) for y in range(8)]
    assert sum(load.values()) == 8192*8
    assert sum(send) == sum(recv) == 7168*width
    return sum(send), max(send + recv), max(load.values())

def forward_ms(width, burst, gbps=200, tflops=250):
    _, rows, busy = routes(width, burst)
    # Decimal GB/s per node in one direction, TFLOP/s per device.
    exchange = rows * 8192 * 2 / (gbps * 1e6)
    compute = busy * 6 * 8192 * 2560 / (tflops * 1e9)
    return 2 * exchange + compute

def finish(tasks):
    # Topologically sorted tasks. Each resource has a fixed order.
    free, end, parent = {}, {}, {}
    for name, resource, duration, inputs in tasks:
        assert name not in end and duration >= 0
        deps = list(inputs)
        if resource in free:
            deps.append(free[resource])
        prev = max(deps, key=end.get) if deps else None
        end[name] = duration + (end[prev] if prev else 0)
        parent[name], free[resource] = prev, name
    node = max(end, key=end.get)
    path = []
    while node is not None:
        path.append(node)
        node = parent[node]
    return max(end.values()), list(reversed(path))

def stage(split):
    backward = [('I', 'gpu', 3, []), ('W', 'gpu', 4, ['I'])]
    transfer = ('P', 'link', 5, ['I'] if split else ['W'])
    tail = [('U', 'peer', 2, ['P']), ('A', 'gpu', 1, ['W'])]
    return finish(backward + [transfer] + tail)

def expected(interval, save, mean, restore):
    return (mean + restore) * expm1((interval + save)/mean)

def sample(interval, save, mean, restore, trials=200000):
    # Each trial ends when one interval is committed.
    rng = Random(414)
    total = 0.0
    for _ in range(trials):
        while True:
            event = -mean * log1p(-rng.random())
            if event >= interval + save:
                total += interval + save
                break
            total += event + restore
    return total / trials

if __name__ == '__main__':
    for w in [1, 2, 4, 8]:
        counts = Counter(layout(g, j, w)
                         for g in range(64) for j in range(8))
        assert len(counts) == 64 and set(counts.values()) == {8}
        for b in [False, True]:
            print(w, b, *routes(w, b), '%.4f' % forward_ms(w, b))
    assert stage(False)[0] == 14 and stage(True)[0] == 10
    print(stage(False), stage(True))
    for interval in [300, 900, 1800]:
        params = interval, 30, 14400, 120
        exact = expected(*params)
        observed = sample(*params)
        assert isclose(observed, exact, rel_tol=.005)
        print(interval, '%.3f %.3f %.5f' %
              (exact, observed, interval/exact))
