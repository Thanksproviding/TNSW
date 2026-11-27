import numpy as np, struct, sys

def rd(path):
    rows = []
    with open(path, 'rb') as f:
        while True:
            hdr = f.read(4)
            if len(hdr) < 4: break
            d = struct.unpack('<i', hdr)[0]
            rows.append(np.frombuffer(f.read(4 * d), dtype=np.float32))
    return np.array(rows)

b = rd(sys.argv[1]); q = rd(sys.argv[2])
print('parsed', b.shape, q.shape, flush=True)
dd = ((q[:, None, :] - b[None, :, :]) ** 2).sum(-1)
gt = np.argsort(dd, axis=1)[:, :100].astype(np.int32)
with open(sys.argv[3], 'wb') as f:
    for row in gt:
        f.write(struct.pack('<i', 100)); row.tofile(f)
print('wrote', sys.argv[3], gt.shape, flush=True)
