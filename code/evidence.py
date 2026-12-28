"""Check the paired estimates, the split, and the decision in the text."""
from csv import DictReader
from math import comb, log, sqrt
from statistics import mean, stdev
import hashlib
from placement import plans
from trial import ROOT, TRAIN, DEV, TEST, SEEDS, TARGET, corpus

def sign_tail(n, k):
    return sum(comb(n, i) for i in range(k, n+1))/2**n

def radius(n, look, alpha=.05):
    return sqrt(2*log(2*look*(look+1)/alpha)/n)

def summary():
    h = hashlib.sha256()
    parts = [corpus(names, h) for names in (TRAIN, DEV, TEST)]
    assert h.hexdigest() == "e4da1f318678a8f8bb72a569516b10cf827652dd9976fa6fa8d718a8568161cd"
    print("rows", [len(p) for p in parts])
    windows = [set(bytes(x) for x in p.tolist()) for p in parts]
    print("identical rows", [len(windows[i] & windows[j])
                             for i in range(3) for j in range(i)])
    base = ROOT / "code"
    with (base / "trial.csv").open() as stream:
        obs = list(DictReader(stream))
    runs = {(int(r["seed"]), int(r["batch"])): r for r in obs}
    assert len(obs) == len(runs) == 2*len(SEEDS)
    for b in (12, 16):
        rows = [runs[s, b] for s in SEEDS]
        for r in rows:
            hit = next(t for t in range(3, 61, 3) if float(r[f"dev{t}"]) <= TARGET)
            assert hit == int(r["hit"]) == (6 if b == 12 else 9)
        print("batch", b)
        for key in ("dev3","dev6","dev9","dev15","dev30","dev45","forecast","dev60","test"):
            print(key, round(mean(float(r[key]) for r in rows), 6))
        errors = [float(r["forecast"])-float(r["dev60"]) for r in rows]
        print("bias", mean(errors), "MAE", mean(map(abs,errors)))
    delta = [float(runs[s, 16]["test"])-float(runs[s, 12]["test"]) for s in SEEDS]
    se = stdev(delta)/sqrt(len(delta))
    print(delta, mean(delta), se, mean(delta)-2.365*se, mean(delta)+2.365*se)
    k = sum(x > 0 for x in delta)
    print("two-sided", min(1,2*sign_tail(len(delta), max(k, len(delta)-k))))
    assert k == 8
    a, b = [min(plans(base/"replicas.csv", n, 2048, 46))[1] for n in (192, 256)]
    print("rate ratio", b/a, "time ratio at 4% more targets", 1.04*a/b)
    print("independent tests", 1-.95**20, "look 1", radius(1000,1),
          "look 2", radius(2000,2))

if __name__ == "__main__":
    summary()
