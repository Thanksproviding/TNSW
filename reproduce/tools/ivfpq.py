import sys, time
import numpy as np
import faiss


def load_fvecs(path):
    data = np.fromfile(path, dtype=np.float32)
    d = int(data.view(np.int32)[0])
    return data.reshape(-1, d + 1)[:, 1:].copy()


def load_ivecs(path):
    data = np.fromfile(path, dtype=np.int32)
    d = int(data[0])
    return data.reshape(-1, d + 1)[:, 1:].copy()


def cmd_build(base_path, idx_path, nlist, M, nbits, threads):
    faiss.omp_set_num_threads(threads)
    base = load_fvecs(base_path)
    d = base.shape[1]
    quant = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quant, d, nlist, M, nbits)
    t0 = time.time()
    index.train(base)
    index.add(base)
    t1 = time.time()
    faiss.write_index(index, idx_path)
    print("build: N=%d dim=%d nlist=%d M=%d nbits=%d time=%.2fs" %
          (base.shape[0], d, nlist, M, nbits, t1 - t0), flush=True)


def cmd_eval(base_path, idx_path, query_path, gt_path, nprobes_str):
    faiss.omp_set_num_threads(1)
    index = faiss.read_index(idx_path)
    query = load_fvecs(query_path)
    gt = load_ivecs(gt_path)
    dgt = gt.shape[1]
    kmax = 100
    nprobes = [int(x) for x in nprobes_str.split(",")]
    print("eval: nq=%d nprobe_list=%s dgt=%d" % (query.shape[0], nprobes_str, dgt), flush=True)
    for np_ in nprobes:
        index.nprobe = np_
        t0 = time.time()
        D, I = index.search(query, kmax)
        t1 = time.time()
        dt = t1 - t0
        h1 = h10 = h100 = 0
        for i in range(query.shape[0]):
            r = I[i]
            if r[0] == gt[i, 0]:
                h1 += 1
            h10 += len(set(r[:10]) & set(gt[i, :10]))
            h100 += len(set(r[:100]) & set(gt[i, :100]))
        r1 = h1 / query.shape[0]
        r10 = h10 / (query.shape[0] * 10)
        r100 = h100 / (query.shape[0] * 100)
        print("nprobe=%d recall@10=%.4f recall@1=%.4f recall@100=%.4f qps=%.1f t=%.2fs" %
              (np_, r10, r1, r100, query.shape[0] / dt, dt), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: ivfpq.py build <base> <idx> <nlist> <M> <nbits> <threads>")
        print("       ivfpq.py eval <idx> <query> <gt> <nprobe,nprobe,...>")
        sys.exit(2)
    if sys.argv[1] == "build":
        cmd_build(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]),
                  int(sys.argv[6]), int(sys.argv[7]))
    elif sys.argv[1] == "eval":
        cmd_eval("", sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        print("unknown cmd", sys.argv[1])
        sys.exit(2)
