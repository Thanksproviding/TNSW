# TNSW — Trail-refined Navigable Small World

TNSW is a graph index for approximate nearest neighbor search (ANNS). An HNSW
construction runs a greedy search for every inserted point; TNSW records the
trail of each of those searches while it happens (constant cost per
evaluated edge), folds the stream in flight into per-edge adopt/discard
tables, and refines the finished graph from those tables: edges that searches
evaluate but rarely take are pruned, missing connections are restored by a
two-stage edge addition. The routing evidence is thus a by-product of
construction, and no self-query sweep over the finished graph is needed.

The whole pipeline (instrumented build, harvest, in-flight folding,
aggregation with the support gate, self-source calibration, refinement)
runs in one process: `src/tnsw_online.cpp`, mode `v4`.

## Build

Requires a C++17 compiler with OpenMP:

```bash
g++ -O3 -march=native -std=c++17 -Idriver_inc -Iinclude \
    src/tnsw_online.cpp -o tnsw_online -pthread -fopenmp
```

`src/refine_box.cpp` (the refiner of this repository driven by self-queries on
an already built index) and `reproduce/tools/nsg_online.cpp` (NSG driver) build
with the same command. `reproduce/tools/ivfpq.py` needs Python with `numpy`
and `faiss`.

## Usage

Main pipeline:

```bash
./tnsw_online v4 <base.fvecs> <workdir> <M> <efC> <threads> <arm> [nsample=1000] [seed=1234]
```

`<arm>` selects the variant: `main` is TNSW; `add_only` skips pruning,
`gate_off` disables the adopt-support gate, `split2` / `split4` split the
insertion order into a fixed number of rounds instead of the trail-budget
schedule (the ablation arms of the paper). The workdir receives

- `final.idx` — the HNSW index as built (before refinement);
- `aggr_b<K>.bin` — the per-edge adopt/discard table of round `K`
  (records `from, to, layer, adopt, discard`, `int32`);
- `pq.fvecs`, `pgt.ivecs` — the calibration pair (a sample of base points
  searched against `final.idx`), shared between arms through `TNSW_PQDIR=<dir>`;
- `snap/iter<N>.idx` — the index after refinement iteration `N`;
- `ref.idx` — the refined index; `refine.csv` — per-iteration log.

Standard output ends with a `v4 done:` line that itemizes the wall time of
each stage (build incl. harvest, aggregation, calibration pair, refinement).
Exit code `3` means the trail-budget schedule aborted its chunk merge; rerun
with `TNSW_MERGE_DELTA=0.3`. Refinement parameters are environment variables
with the paper's values as defaults (`TNSW_RHO=0.02`, `TNSW_CORE_K=20`,
`TNSW_SAMPLE=0.7`, `TNSW_EFQ_PRUNE=500`, `TNSW_EFQ_ADD=500`, ...).

Bare HNSW build (trail recording and refinement off; this is the HNSW arm of
the paper and the input index of the PIGR baseline):

```bash
TNSW_NOBOX=1 TNSW_NOREC=1 ./tnsw_online <base.fvecs> <workdir> <M> <efC> dummy <threads> 2
# -> <workdir>/final.idx
```

Recall / QPS on a built index:

```bash
./tnsw_online eval <base.fvecs> <idx> <query.fvecs> <gt.ivecs> <ef,ef,...>
```

Calibration pair on its own:

```bash
./tnsw_online pseudoq <base.fvecs> <idx> <nsample> <seed> <out_q.fvecs> <out_gt.ivecs>
```

Vectors use the standard `.fvecs` format (each row: `int32` dimension header
followed by `dim` `float32` values); ground truth uses `.ivecs` (each row:
`int32` dimension header followed by `dim` `int32` neighbor ids).

## Reproducing the paper

`reproduce/README.md` gives the full protocol of the paper's experiments
(scripts, parameters, measurement) and `reproduce/results/e36/` holds the raw
logs of the runs the paper reports. `paper/` consolidates those logs into
`results_redo4.json` and produces every table and figure of the paper from it.

## Tools

- `tools/c3_aggr.py` — reduces a raw trail ledger (rows of
  `from,to,level,adopt,discard`) into per-edge counters; the in-flight fold of
  `v4` produces the same tables without the ledger.
- `tools/gt_gen.py` — brute-force ground-truth generator for `.fvecs` inputs.
- `reproduce/tools/` — aggregation checks, the NSG and IVFPQ drivers, and the
  record of the changes made to the PIGR release for the baseline runs.

## Data

Datasets and generated indexes are not included. The scripts expect
`<tag>_base.fvecs`, `<tag>_q1k.fvecs` (1000 queries) and `<tag>_gt1k.ivecs`
per dataset. `.fvecs`/`.ivecs`/`.idx`/`.bin` artifacts and build products are
ignored by the repository.

## License and provenance

The graph index library under `include/` contains code derived from the
MIT-licensed research artifact published with PIGR (Zhang and Zheng, KDD 2026);
see `LICENSE`. The refinement of TNSW keeps the two operators of that line of
work but feeds them from the harvested insertion trails instead of self-queries.
