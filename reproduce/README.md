# Reproducing the paper's experiments

Everything in Section 4 of the paper comes from one test, named E36 below:
five methods on six datasets, each dataset one cell, run serially on one
machine with the same resources. This directory holds the scripts that ran
it, the raw logs it produced, and the record of the changes made to the PIGR
release for the baseline runs. `../paper/` turns the logs into the tables
and figures.

## What was run

Hardware and software: Intel Xeon Gold 6342 (AVX-512), 787 GB RAM, no GPU,
GCC with `-O3 -march=native -std=c++17`, `faiss` for IVFPQ. Every process is
pinned to cores 0-17 (`taskset -c 0-17`) with
`OMP_NUM_THREADS=18 OMP_WAIT_POLICY=PASSIVE`; HNSW insertion is sequential,
trail folding runs on 16 threads concurrently with the build, queries run on
one thread.

Datasets (`<tag>`: SIFT1M `sift1m`, GIST1M `gist1m`, DEEP1M `deep1m`,
DBPEDIA `dbpedia1m`, MNIST `mnist`, SIFT10M `sift10m`), each as three files
in `data/`: `<tag>_base.fvecs`, `<tag>_q1k.fvecs` (1000 queries) and
`<tag>_gt1k.ivecs` (exact top-10 of the queries), following the PIGR setup.

| method | how it is obtained | parameters |
|---|---|---|
| HNSW | `tnsw_online` build mode with `TNSW_NOBOX=1 TNSW_NOREC=1` (no trail recording, no refinement) | `M=16`, `efC=96` |
| PIGR | `pigr_box refine` from the PIGR public release, input = the HNSW index above, `PIGR_SNAP_DIR` set | 8 iterations (4 pruning + 4 adding) |
| TNSW | `tnsw_online v4 ... main` | `M=16`, `efC=96`, `nsample=1000`, `seed=1234`, `R=2` rounds |
| NSG | `nsg_online build` (NSG implementation of the PIGR release) | `R=64`, `Lc=256` |
| IVFPQ | `ivfpq.py build` (faiss `IndexIVFPQ`) | `nlist=1024` (256 on MNIST, 4096 on SIFT10M), `M=32` (28 on MNIST), 8-bit codes |

## Layout on the machine

The scripts use one scratch root `R` (edit the `R=` line at the top of each
script):

```
R/bin     tnsw_online, pigr_box2 (the PIGR release's pigr_box), nsg_online, ivfpq.py
R/data    <tag>_base.fvecs, <tag>_q1k.fvecs, <tag>_gt1k.ivecs
R/out/<tag>      indexes, measurement files, eval outputs of the cell
R/logs/<tag>.log, <tag>.abl.log   full stdout of the cell and of its ablation pass
```

## Main cell: `e36_run.sh <tag> [nlist] [pigr_iters]`

For one dataset, in order (each step is skipped if its `.ok_<name>` marker
exists, so the script can be resumed):

1. HNSW: `TNSW_NOBOX=1 TNSW_NOREC=1 tnsw_online <base> out/<tag>/hnsw 16 96 dummy 18 2`
   -> `out/<tag>/hnsw/final.idx`
2. TNSW: `TNSW_PQDIR=out/<tag>/pq tnsw_online v4 <base> out/<tag>/tnsw_main 16 96 18 main 1000 1234`
   -> `out/<tag>/tnsw_main/ref.idx` (rerun once with `TNSW_MERGE_DELTA=0.3`
   if the run exits with code 3 and left no `ref.idx`)
3. PIGR: `PIGR_SNAP_DIR=out/<tag>/pigr/snap pigr_box2 refine <base> <q> <gt> out/<tag>/hnsw/final.idx out/<tag>/pigr.idx 18 <iters> out/<tag>/pigr.csv`
4. NSG: `nsg_online build <base> out/<tag>/nsg.idx 64 256 18`
5. IVFPQ: `ivfpq.py build <base> out/<tag>/ivf.idx <nlist> <M> 8 18`
6. Evaluation: five interleaved repetitions over the five methods; the four
   graph methods at `ef` in {16, 24, 32, 48, 64, 96, 128, 192}
   (`tnsw_online eval <base> <idx> <q> <gt> <efs>`, `nsg_online eval ...`),
   IVFPQ at `nprobe` in {1, 2, 4, 8, 16, 32, 64, 128, 256} (`ivfpq.py eval`).
   Output: `out/<tag>/eval.txt` (`########## <method> rep <k>` blocks).

Every build step runs under `/usr/bin/time -v` (wall clock and peak RSS ->
`out/<tag>/mem.<name>.txt`) together with a 2-second sampler of the
process-tree RSS (`mem.<name>.csv`).

Call `bash e36_run.sh <tag> <nlist> 8` for every dataset (`e36_master.sh`
is the driver that ran them in sequence). The SIFT1M cell was started with
14 PIGR iterations before the 8-iteration protocol was fixed; it is made an
8-iteration cell by `pigr8_sift1m.sh` (`pigr.idx` := the snapshot after
iteration 8), see `PIGR_8ROUNDS_NOTE.txt`.

## Ablation pass: `e36_abl.sh <tag>`

Runs the four ablation arms of TNSW on the dataset, each with a fresh
harvest and the recipe of the main arm (`tnsw_online v4 <base> out/<tag>/tnsw_<arm> 16 96 18 <arm> 1000 1234`
for `<arm>` in `add_only gate_off split2 split4`, sharing the calibration
pair through `TNSW_PQDIR`), then evaluates each arm once and every
per-iteration snapshot of TNSW (`tnsw_main/snap/iter*.idx`) and of PIGR
(`pigr/snap/iter*.idx`) once. Output: `out/<tag>/eval_abl.txt`,
`out/<tag>/eval_snap.txt`.

## The PIGR baseline

The release is used unmodified except for a thread budget read from the
configuration and a per-iteration log/snapshot hook; both are recorded in
`tools/PIGR_baseline_changes.md`.

## From logs to the paper

`results/e36/` is the raw output of the runs the paper reports
(`out/<tag>/{eval,eval_abl,eval_snap}.txt`, `mem.<method>.txt/.csv`, and
`logs/<tag>.log`, `logs/<tag>.abl.log` per dataset). From `../paper/`:

```bash
python consolidate_redo4.py   # ../reproduce/results/e36 -> results_redo4.json (and .md)
python make_tables_v5.py      # LaTeX rows of the tables
python make_equalcost_v5.py   # LaTeX rows of the equal-cost table
python make_figs_v5.py        # figures/ (pdf + png)
```

`consolidate_redo4.py` reads `../reproduce/results/e36` by default
(`E36_RESULTS=<dir>` overrides); run on the included logs it reproduces the
committed `results_redo4.json` exactly, apart from the `source` path recorded
in its `meta`. Build-time accounting: TNSW build time is the wall clock of
the whole `v4` process; PIGR build time is the bare HNSW build time plus the
refinement wall clock to the end of iteration 8.

## Tools

`tools/aggr_verify.py` checks a per-round (gated) aggregate file against a
single-round aggregate of the same trails: adopt sums per edge, discard sums
for every edge present in all rounds, and the discard bound elsewhere;
`tools/aggr_merge.py` concatenates and sorts aggregate files. They were
written to validate the in-flight fold and need the raw-arena aggregate of
the earlier pipeline versions, which is not part of the paper's pipeline.
`tools/nsg_online.cpp` and `tools/ivfpq.py` are the NSG and IVFPQ drivers.

## Caveats

Comparisons should keep the thread count, the base recipe (`M`, `efC`), the
iteration count, and the machine fixed across methods, and should measure
every stage rather than infer one from a difference of totals. The scripts
contain the absolute paths of the machine they ran on; datasets, generated
indexes and build products are not included.
