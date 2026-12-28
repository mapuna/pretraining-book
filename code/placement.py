"""Search fixed-batch DDP layouts using per-GPU microbatch observations."""
import argparse
import csv
from itertools import product
from pathlib import Path
from math import isfinite

def enumerate_layouts(groups, rows, length, tail):
    hourly = sum(n*rate for n,rate,_,_ in groups)
    feasible = [[(b,ms) for b,ms in opts.items() if ms is not None]
                for _,_,_,opts in groups]
    for chosen in product(*feasible):
        local = [b for (n,_,_,_), (b,_) in zip(groups,chosen) for _ in range(n)]
        k, rem = divmod(rows, sum(local))
        if rem:
            continue
        ms = k*max(t for b,t in chosen)+tail
        tps = 1000*rows*length/ms
        yield ms, tps, hourly*1e9/(3600*tps), k, local

def plans(file, rows, length, tail, selected=None):
    pools = {}
    with open(file, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            name = r["pool"]
            n, b = int(r["gpus"]), int(r["micro"])
            ms, peak, limit, cost = (float(r[x]) for x in
                ("ms","peak_gib","limit_gib","price_per_gpu_hour"))
            if min(n,b) < 1 or not all(isfinite(x) and x > 0
                                        for x in (ms,peak,limit,cost)):
                raise ValueError("bad profile")
            count, rate, cap, choices = pools.setdefault(name, (n,cost,limit,{}))
            if (count,rate,cap) != (n,cost,limit) or b in choices:
                raise ValueError("inconsistent profile")
            choices[b] = ms if peak <= limit else None
    names = selected or list(pools)
    if len(set(names)) != len(names) or not names or min(rows,length) < 1:
        raise ValueError("choose distinct pools and a positive batch")
    if not isfinite(tail) or tail < 0:
        raise ValueError("bad tail")
    groups = [pools[name] for name in names]
    yield from enumerate_layouts(groups, rows, length, tail)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", default=Path(__file__).with_name("replicas.csv"))
    p.add_argument("--pools", nargs="+")
    p.add_argument("--tail", type=float, default=46.)
    p.add_argument("--rows", type=int, default=192)
    p.add_argument("--length", type=int, default=2048)
    a = p.parse_args()
    results = sorted(plans(a.file, a.rows, a.length, a.tail, a.pools))
    if not results:
        p.error("no feasible layout with this row count")
    for ms, tps, cost, k, local in results:
        print(f"{ms:.1f} ms  {tps:.0f} targets/s  {cost:.2f} per billion",
              "--accum", k, "--micro", ",".join(map(str,local)))
