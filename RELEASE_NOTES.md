# TNSW Release Notes

Artifact release for the paper "Trail-Refined Navigable Small World Graphs
for Approximate Nearest Neighbor Search".

- `src/tnsw_online.cpp`: the single-process pipeline (mode `v4`) -- HNSW
  construction with trail harvest and in-flight folding into per-edge
  tables, aggregation with the adopt-support gate, self-source calibration
  pair, trail-driven refinement, per-iteration snapshots; plus the bare
  build mode (HNSW arm), `eval` and `pseudoq`.
- `src/refine_box.cpp`: the refiner of this repository driven by self-queries
  on a built index (`build` / `refine` / `refine_paths`).
- `include/`, `driver_inc/`: the graph index library and the refinement
  module (see `LICENSE` for provenance).
- `reproduce/`: the experiment scripts of the paper (`e36_run.sh`,
  `e36_abl.sh`, `e36_master.sh`), the NSG / IVFPQ drivers, the record of the
  changes made to the PIGR release for the baseline runs, and the raw logs
  of the paper's runs under `results/e36/`.
- `paper/`: `consolidate_redo4.py` (logs -> `results_redo4.json`) and the
  scripts that produce every table and figure of the paper from that file.
- `tools/`: brute-force ground-truth generator and the standalone
  trail-ledger aggregation script of the earlier pipeline versions.

Known notes:

- Datasets, generated indexes, and build products are not included.
- The paper's experiments were run on one machine with the scripts in
  `reproduce/`, whose absolute paths must be adapted (see
  `reproduce/README.md`).
