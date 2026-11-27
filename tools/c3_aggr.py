import numpy as np, sys

src, dst = sys.argv[1], sys.argv[2]
a = np.fromfile(src, dtype=np.int32).reshape(-1, 5)
print('records', len(a), flush=True)
key = (a[:, 0].astype(np.uint64) << np.uint64(40)) | \
      (a[:, 1].astype(np.uint64) << np.uint64(20)) | a[:, 2].astype(np.uint64)
order = np.argsort(key, kind='stable')
ks = key[order]
bnd = np.empty(len(ks), dtype=bool)
bnd[0] = True
bnd[1:] = ks[1:] != ks[:-1]
seg_id = np.cumsum(bnd) - 1
nseg = int(seg_id[-1]) + 1
sa = np.bincount(seg_id, weights=a[order, 3].astype(np.float64), minlength=nseg)
sd = np.bincount(seg_id, weights=a[order, 4].astype(np.float64), minlength=nseg)
first = order[bnd]
out = np.empty((nseg, 5), dtype=np.int32)
out[:, 0] = a[first, 0]
out[:, 1] = a[first, 1]
out[:, 2] = a[first, 2]
out[:, 3] = np.rint(sa).astype(np.int32)
out[:, 4] = np.rint(sd).astype(np.int32)
keep = out[:, 3] > 0          # kill-rule ablation: zero-adopt edges stay absent
out[keep].tofile(dst)
print('distinct edges', nseg, 'kept(adopt>0)', int(keep.sum()), flush=True)
