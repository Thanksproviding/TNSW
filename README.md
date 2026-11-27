# TNSW — Trail-refined Navigable Small World

TNSW is a graph index for approximate nearest neighbor search (ANNS). It
harvests the edge-evaluation trails that an HNSW insertion already performs and
turns them into free self-queries, which are then aggregated into per-edge
adopt/discard counters and fed to a post-construction refiner. The result keeps
the recall of a self-query-refined graph while removing the expensive
self-query sweep.

TNSW builds on [PIGR](https://github.com/codenoobzzw/PIGR) (KDD 2026). The
insertion-time trail recorder is an inert hook in an otherwise unmodified copy of
PIGR's HNSW engine; the refiner is reused unchanged.

## Build

Requires a C++17 compiler with OpenMP. From the repository root:

```bash
g++ -O3 -march=native -std=c++17 -Idriver_inc -Iinclude \
    src/tnsw_online.cpp -o tnsw_online -pthread -fopenmp
```

## Usage

Single-process pipeline (instrumented build + harvest + aggregate + PIGR refine,
all in one process):

```bash
./tnsw_online v3 <base.fvecs> <workdir> <M> <efC> <threads> <iters> \
                 [nsample=1000] [seed=1234]
```

The refined graph is written to `<workdir>/ref.idx`; intermediate artifacts
(`aggr.bin`, `pq.fvecs`, `pgt.ivecs`, `final.idx`) are also kept in `<workdir>`.

Recall / QPS evaluation on a built index:

```bash
./tnsw_online eval <base.fvecs> <idx> <query.fvecs> <gt.ivecs> <ef,ef,...>
```

Vectors use the standard `.fvecs` format (each row: `int32` dimension header
followed by `dim` `float32` values); ground truth uses `.ivecs` (each row:
`int32` dimension header followed by `dim` `int32` neighbor ids).

## Tools

- `tools/c3_aggr.py` — reduces a raw trail ledger (rows of
  `from,to,level,adopt,discard`) into per-edge counters. Used by the
  subprocess-chain variant of the pipeline; the `v3` path inlines the same
  reduction and produces byte-identical output.
- `tools/gt_gen.py` — brute-force ground-truth generator for `.fvecs` inputs.

## Data

Datasets and generated indexes are not included. `.fvecs`/`.ivecs`/`.idx`/`.bin`
artifacts and build products are ignored by the repository.
