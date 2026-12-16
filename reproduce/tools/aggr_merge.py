import array, os, sys
a = array.array('i')
for p in sys.argv[1:3]:
    x = array.array('i')
    with open(p, 'rb') as f: x.fromfile(f, os.path.getsize(p) // 4)
    a.extend(x)
n = len(a) // 5
idx = sorted(range(n), key=lambda i: a[5*i] * 4294967296 + a[5*i+1] * 256 + a[5*i+2])
o = array.array('i')
i = 0
while i < n:
    f, t, l = a[5*idx[i]], a[5*idx[i]+1], a[5*idx[i]+2]
    sa = sd = 0
    while i < n and a[5*idx[i]] == f and a[5*idx[i]+1] == t and a[5*idx[i]+2] == l:
        sa += a[5*idx[i]+3]; sd += a[5*idx[i]+4]; i += 1
    o.extend(array.array('i', (f, t, l, sa, sd)))
with open(sys.argv[3], 'wb') as f: o.tofile(f)
print("records in", n, "out", len(o) // 5)
