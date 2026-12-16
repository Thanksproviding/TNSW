# Verify a per-batch (gated) trail aggregate against the single-batch raw-arena
# file. Per-batch files keep an edge only if adopt>0 within that batch, so an
# edge absent from a batch has adopt=0 there and its discards of that batch are
# not in any file. Exact checks: adopt sums per edge; discard sums for every
# edge present in all batches; discard <= old elsewhere.
# usage: aggr_verify.py <old single-batch file> <batch 0> [<batch 1> ...]
import array, os, sys
def load(p):
    x = array.array('i')
    with open(p, 'rb') as f: x.fromfile(f, os.path.getsize(p) // 4)
    return x
def key(x, i): return (x[5*i], x[5*i+1], x[5*i+2])
old = load(sys.argv[1]); bs = [load(p) for p in sys.argv[2:]]
K = len(bs)
pos = [0] * K
n = len(old) // 5
bad_adopt = bad_disc = bad_extra = 0
full = partial = lost_disc = 0
for i in range(n):
    k = key(old, i)
    sa = sd = present = 0
    for b in range(K):
        x = bs[b]; m = len(x) // 5
        while pos[b] < m and key(x, pos[b]) < k: pos[b] += 1
        if pos[b] < m and key(x, pos[b]) == k:
            sa += x[5*pos[b]+3]; sd += x[5*pos[b]+4]; present += 1
    if sa != old[5*i+3]: bad_adopt += 1
    od = old[5*i+4]
    if sd > od or (present == K and sd != od): bad_disc += 1
    if present == K: full += 1
    else: partial += 1; lost_disc += od - sd
last = key(old, n - 1)
for b in range(K):
    x = bs[b]; m = len(x) // 5
    if pos[b] < m: bad_extra += m - pos[b] - (1 if key(x, pos[b]) == last else 0)
print("old edges", n, "checked in all batches", full, "partial", partial)
print("adopt mismatches", bad_adopt, "discard mismatches", bad_disc, "edges not in old", bad_extra)
print("discards on edges gated out of some batch (not verifiable)", lost_disc)
ok = bad_adopt == 0 and bad_disc == 0 and bad_extra == 0
print("VERIFY", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
