"""An illustrative reversible encoding for two aligned inventories."""
from itertools import product

# Only the three corresponding letters used below share a row.
ROWS = ("कमल", "કમલ")
INDEX = {c: (r, j) for r, row in enumerate(ROWS)
         for j, c in enumerate(row)}
assert len(INDEX) == 6

def encode(text, state=0):
    ids = []
    for c in text:
        if c not in INDEX:
            ids.extend(c.encode("utf-8"))
            continue
        r, j = INDEX[c]
        if state != r:
            ids.append(256+r)
            state = r
        ids.append(258+j)
    return ids, state

def decode(ids, state=0):
    data = bytearray()
    for i in ids:
        if 0 <= i < 256:
            data.append(i)
        elif 256 <= i < 258:
            state = i-256
        elif 258 <= i < 261:
            data.extend(ROWS[state][i-258].encode("utf-8"))
        else:
            raise ValueError(i)
    return data.decode("utf-8"), state

def test():
    cases = 0
    alphabet = "".join(ROWS)+" \u093cA\ue000𓀀"
    for n in range(5):
        for t in product(alphabet, repeat=n):
            s = "".join(t)
            ids, end = encode(s)
            assert decode(ids) == (s, end)
            for p in range(n+1):
                a, state = encode(s[:p])
                b, final = encode(s[p:], state)
                assert a+b == ids and end == final
                assert decode(a)[0]+decode(b, state)[0] == s
            cases += 1
    a, state = encode(ROWS[1])
    b, _ = encode(ROWS[1], state)
    assert decode(b)[0] == ROWS[0] != ROWS[1]
    print(cases, a, b, decode(b)[0], decode(b, state)[0])

if __name__ == "__main__":
    test()
