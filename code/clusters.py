"""Inspect the initial alphabet of a constrained grapheme tokenizer."""
from collections import Counter
from scriptlab import PROBES, regex

def clusters(s):
    return regex.findall(r"\X", s)

def fit(words, k):
    counts = Counter(g for w in words for g in clusters(w) if len(g) > 1)
    ordered = sorted(counts, key=lambda g: (-counts[g], g))
    return set(ordered[:k])

def partition(s, keep):
    atoms = []
    for g in clusters(s):
        atoms.extend([g] if g in keep else list(g))
    return atoms

def boundaries(pieces):
    pos = 0
    for piece in pieces[:-1]:
        pos += len(piece.encode())
        yield pos

def inspect(s, keep):
    a = partition(s, keep)
    assert "".join(a) == s
    gold = set(boundaries(clusters(s)))
    predicted = set(boundaries(a))
    assert gold <= predicted
    return len(a), len(predicted-gold)

if __name__ == "__main__":
    words = [s for _, _, s, _ in PROBES[7:20]]
    for k in [0, 4, 8, 16, 32, 64]:
        keep = fit(words, k)
        inside = [inspect(s, keep) for s in words]
        held = [inspect(s, fit(words[:i]+words[i+1:], k))
                for i, s in enumerate(words)]
        print(k, len(keep), *(tuple(map(sum, zip(*rows)))
                             for rows in [inside, held]))
    train = "किताब किताब किताब किताबें किताबें लिखना लिखना".split()
    test = "किताबों लिखावट लिखित".split()
    for k in (0, 2, 4, 8, 16):
        keep = fit(train, k)
        print(k, sorted(keep), [inspect(s, keep) for s in test])
