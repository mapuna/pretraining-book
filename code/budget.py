"""Closed-form designs. One entry denotes one whole stack."""

# layers, width, KV groups, FF width per expert, experts, choices
designs = [
    (24, 1024, 4, 2816, 1, 1),
    (24, 1536, 4, 4096, 1, 1),
    (24, 2048, 4, 5632, 1, 1),
    (28, 3072, 8, 8192, 1, 1),
    (32, 4096, 8, 14336, 1, 1),
    (40, 5120, 8, 16384, 1, 1),
    (60, 6656, 4, 20480, 1, 1),
    (80, 8192, 8, 28672, 1, 1),
    (96, 12288, 16, 32768, 1, 1),
    (126, 16384, 16, 49152, 1, 1),
    (48, 4096, 8, 1536, 64, 4),
    (64, 6144, 8, 2048, 128, 6),
    (80, 8192, 8, 2048, 256, 8),
    (96, 8192, 8, 2560, 512, 8),
]

def count(row, vocab=65536):
    L, d, g, f, E, k = row
    assert d % (128*g) == 0 and 1 <= k <= E
    router = d*E if E > 1 else 0
    attn = 2*d*(d+128*g)
    base = d*vocab + L*(attn+router)
    unit = L*3*d*f
    norms = (2*L+1)*d
    return base+unit*E+norms, base+unit*k+norms, base+unit*k

def work(row, length=4096):
    L, d = row[:2]
    return 6*count(row)[2] + 6*L*d*(length+1)

def days(row, tokens, devices, rate=250e12):
    return work(row)*tokens/(devices*rate*86400)

if __name__ == '__main__':
    with open('chapters/counts.tex', 'w') as out:
        for i, row in enumerate(designs):
            n, a, _ = count(row)
            cells = [chr(65+i), *row, f'{n/1e9:.3f}',
                     f'{a/1e9:.3f}', f'{work(row)/1e9:.1f}']
            print(' & '.join(map(str, cells)), r'\\', file=out)
            print(chr(65+i), n, a, work(row))

