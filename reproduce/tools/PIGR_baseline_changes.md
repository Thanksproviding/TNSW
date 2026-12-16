# PIGR baseline: changes made to the public release

The PIGR numbers in the paper come from the authors' public release
(https://github.com/codenoobzzw/PIGR, artifact DOI 10.5281/zenodo.20364034),
program `pigr_box` (mode `refine`), built from the release with three
changes in `include/pigr/impl/refine_hnsw_impl.hpp`. The statistics
collection (PIGR's own self-searches), the calibration on the evaluation
queries and their ground truth, and the two operators are the release's.

## 1. Thread budget

The release sizes its thread pools with a hard-coded `24`. The copy replaces
that constant by a variable that `run()` sets from the configuration, so that
the baseline runs at the same thread count as the other methods:

```cpp
// E36: thread budget for the pools the release hard-codes to 24; run() sets it to Config::threads.
inline int g_thread_budget = 24;
...
// in run():
g_thread_budget = cfg.threads;
```

Every `set_num_threads(...)` and `num_threads(...)` clause in the file reads
`g_thread_budget`.

## 2. Per-iteration log and index snapshot

Inserted in the iteration loop right after the per-iteration `test_and_record`
loop. `e36_t0` is a `std::chrono::steady_clock::time_point` initialised once
at static initialisation, so `cum_wall` is wall clock from the start of the
process to the end of the iteration. The snapshot is inactive unless
`PIGR_SNAP_DIR` is set:

```cpp
// E36 experiment hook (inactive unless PIGR_SNAP_DIR is set):
// per-iteration wall clock + edge accounting, and index snapshot.
{
    static const char *e36_dir = std::getenv("PIGR_SNAP_DIR");
    const auto e36_now = std::chrono::steady_clock::now();
    printf("[e36 round] iter=%d op=%s op_time=%.3f cum_wall=%.3f op_edges=%d pruned_cum=%d truth_add_cum=%d tree_add_cum=%d\n",
           iter, current_operation == OperationType::Pruning ? "prune" : "add",
           opt_time, std::chrono::duration<double>(e36_now - e36_t0).count(), operation_result,
           total_cut_edges, total_truth_add_edges, total_tree_add_edges);
    fflush(stdout);
    if (e36_dir && *e36_dir)
    {
        std::error_code ec;
        std::filesystem::create_directories(e36_dir, ec);
        const std::string snap = std::string(e36_dir) + "/iter" + std::to_string(iter) + ".idx";
        index.save(snap);
        printf("[e36] snapshot saved: %s\n", snap.c_str());
        fflush(stdout);
    }
}
```

The log line and the snapshots are what the per-iteration figure
(`fig:iters`) and the equal-cost table (`tab:equalcost`) of the paper read;
the refinement itself is unaffected.

## 3. External-paths mode (`refine_paths`)

The copy also has a `refine_paths` mode (`Config::paths_path` non-empty) in
which the edge-statistics stage loads pre-harvested search-path evidence from
a file instead of running PIGR's self-searches, and the dynamic `efq`
calibration is skipped. This mode is **not** used for the PIGR numbers in the
paper: every PIGR cell in `e36_run.sh` runs `pigr_box refine`, the release's
own statistics path.
