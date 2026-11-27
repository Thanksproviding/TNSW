#pragma once
// PIGR final refinement runner for HNSW (header-only).
// This header only exposes Config + run(). Implementation is in impl/refine_hnsw_impl.hpp.
//
// Usage (in your minimal .cpp):
//   #define PIGR_ENABLE_REFINER
//   #include <graph/hnsw.hpp>
//   int main() { pigr::refiner::hnsw::Config cfg; ...; return pigr::refiner::hnsw::run(cfg); }

#include <string>
#include <cstdint>

namespace pigr { namespace refiner { namespace hnsw {

struct Config {
    // Required IO paths
    std::string base_path;
    std::string query_path;
    std::string gt_path;
    std::string index_path;

    // Black-box addition: if non-empty, the REFINED index is saved here after run()
    std::string index_out_path;

    // Black-box addition (refine_paths mode): if non-empty, PIGR's own
    // self-search statistics stage is REPLACED by a pre-harvested evidence
    // file (records: int32 from, to, level, adopt, discard — 20 bytes each).
    // Dynamic efq calibration (which needs a query set) is skipped; efq stays
    // at efq_prune_init / efq_add_init. Everything else runs original code.
    std::string paths_path;

    // Output / logging
    std::string log_csv = "out/hnsw_final.csv";

    // Threads
    int threads = 24;

    // Original set_parameters(...) args / knobs (kept as-is to minimize behavioral change)
    int param1 = 16;
    int param2 = 96;
    int param3 = 14;

    // efq knobs
    int efq_prune_init = 500;
    int efq_add_init   = 500;
    float dynamic_target_recall = 0.99f;
    int dynamic_max_efq = 2000;

    // QPS test ks
    int test_k1 = 1;
    int test_k2 = 10;
    int test_k3 = 50;
    int test_k4 = 100;

    // Batch
    int total_batches = 1;
    int batch_threads = 24;

    // Core refinement knobs
    int core_k = 20;
    float prune_ratio = 0.02f;
    int jump_max = -1;     // <=0 means auto: 2*sqrt(core_k)
    int repeat_max = 1;
    double prune_sample_ratio = 0.7;
    // HNSW-specific: allowed levels (e.g., 2 => allow levels {0,1})
    int operation_level_scope = 2;
};

inline int run(const Config& cfg);

} } } // namespace pigr::refiner::hnsw

#include "impl/refine_hnsw_impl.hpp"
