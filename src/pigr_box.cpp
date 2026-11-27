// pigr_box: PIGR as a black box — nothing exposed but inputs and outputs.
//
//   pigr_box build  <base.fvecs> <out.idx> <threads> <M> <efC>
//       Builds a vanilla HNSW index (PIGR's own graph code, the same builder
//       their artifact uses) and saves it.
//
//   pigr_box refine <base.fvecs> <query.fvecs> <gt.ivecs> <in.idx> <out.idx>
//                  <threads> <iterations> [log_csv]
//       Loads the index, runs the UNMODIFIED PIGR refinement pipeline, saves
//       the refined index. All internal knobs stay at artifact defaults
//       (core_k=20, prune_ratio=0.02, jump=auto, repeat=1, sample=0.7,
//       efq 500/500 dynamic to recall 0.99 capped 2000, level scope 2).
//
//   pigr_box refine_paths <base.fvecs> <paths.bin> <in.idx> <out.idx>
//                        <threads> <iterations> [log_csv]
//       Same pipeline, but PIGR's own self-search statistics stage is fed
//       from a pre-harvested search-paths file instead (records of 20 bytes:
//       int32 from, to, level, adopt_count, discard_count). Dynamic efq
//       calibration is skipped (efq fixed at efq_prune_init/efq_add_init).
//       A 1-point dummy query/GT pair is generated for PIGR's logging-only
//       tester; it never touches the graph.
//
// Env overrides (rarely needed): PIGR_M, PIGR_EFC, PIGR_CORE_K, PIGR_RHO,
// PIGR_JUMP, PIGR_REPEAT, PIGR_SAMPLE, PIGR_EFQ_PRUNE, PIGR_EFQ_ADD.
//
// The only source modifications vs the released artifact:
//   1. Config gained index_out_path and run() saves the refined graph
//      (upstream discards it).
//   2. refine_paths mode: Config gained paths_path; the statistics builder
//      loads the evidence table from file instead of self-searching, and the
//      per-iteration dynamic efq calibration (query-set dependent) is
//      skipped. All judgment / pruning / repair code is untouched.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <graph/hnsw.hpp>
#define PIGR_ENABLE_REFINER
#include <pigr/refine_hnsw.hpp>

namespace fs = std::filesystem;

static int arg_or(const char* name, int fallback)
{
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    int p = std::atoi(v);
    return p > 0 ? p : fallback;
}

static double darg_or(const char* name, double fallback)
{
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    double p = std::atof(v);
    return p > 0 ? p : fallback;
}

static void ensure_parent(const std::string& path)
{
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
}

// artifact defaults; env escape hatch only
static void apply_defaults(pigr::refiner::hnsw::Config& cfg)
{
    cfg.param1 = 16;
    cfg.param2 = 96;
    cfg.core_k = arg_or("PIGR_CORE_K", 20);
    cfg.prune_ratio = (float)darg_or("PIGR_RHO", 0.02);
    cfg.jump_max = arg_or("PIGR_JUMP", -1);
    cfg.repeat_max = arg_or("PIGR_REPEAT", 1);
    cfg.prune_sample_ratio = darg_or("PIGR_SAMPLE", 0.7);
    cfg.efq_prune_init = arg_or("PIGR_EFQ_PRUNE", 500);
    cfg.efq_add_init = arg_or("PIGR_EFQ_ADD", 500);
}

// Generate a 1-point dummy query (base row 0) and a 1-row dummy GT so PIGR's
// logging-only tester can run. Returns false on IO failure.
static bool make_dummies(const std::string& base_path, const std::string& out_idx,
                         std::string& q_path, std::string& gt_path)
{
    FILE* bf = std::fopen(base_path.c_str(), "rb");
    if (!bf) return false;
    int32_t dim = 0;
    if (std::fread(&dim, sizeof(dim), 1, bf) != 1 || dim <= 0 || dim > 100000) {
        std::fclose(bf); return false;
    }
    std::vector<float> row((size_t)dim);
    if (std::fread(row.data(), sizeof(float), row.size(), bf) != row.size()) {
        std::fclose(bf); return false;
    }
    std::fclose(bf);

    q_path = out_idx + ".dummyq.fvecs";
    gt_path = out_idx + ".dummygt.ivecs";

    FILE* qf = std::fopen(q_path.c_str(), "wb");
    if (!qf) return false;
    std::fwrite(&dim, sizeof(dim), 1, qf);
    std::fwrite(row.data(), sizeof(float), row.size(), qf);
    std::fclose(qf);

    const int32_t gtk = 100;               // covers test_k4=100
    FILE* gf = std::fopen(gt_path.c_str(), "wb");
    if (!gf) return false;
    std::fwrite(&gtk, sizeof(gtk), 1, gf);
    std::vector<int32_t> zeros((size_t)gtk, 0);
    std::fwrite(zeros.data(), sizeof(int32_t), zeros.size(), gf);
    std::fclose(gf);
    return true;
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: pigr_box build <base> <out.idx> <threads> <M> <efC>\n"
                  << "       pigr_box refine <base> <query> <gt> <in.idx> <out.idx> <threads> <iters> [log_csv]\n"
                  << "       pigr_box refine_paths <base> <paths.bin> <in.idx> <out.idx> <threads> <iters> [log_csv]\n";
        return 2;
    }
    const std::string mode = argv[1];

    if (mode == "build") {
        if (argc < 7) { std::cerr << "build needs 5 args\n"; return 2; }
        std::string base_path = argv[2], out_idx = argv[3];
        int threads = std::atoi(argv[4]);
        int M = std::atoi(argv[5]), efc = std::atoi(argv[6]);
        if (const char* v = std::getenv("PIGR_M")) if (*v) M = std::atoi(v);
        if (const char* v = std::getenv("PIGR_EFC")) if (*v) efc = std::atoi(v);

        auto t0 = std::chrono::steady_clock::now();
        std::cout << "loading base: " << base_path << "\n";
        anns::DataSetWrapper<float> base(base_path);
        anns::graph::HNSW<float, anns::metrics::euclidean> index(M, efc);
        index.set_num_threads(static_cast<size_t>(threads));
        std::cout << "building HNSW M=" << M << " efc=" << efc
                  << " threads=" << threads << "\n";
        index.build(base);
        ensure_parent(out_idx);
        index.save(out_idx);
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "pigr_box build done: " << out_idx
                  << " wall=" << secs << "s\n";
        return 0;
    }

    if (mode == "refine") {
        if (argc < 9) { std::cerr << "refine needs 7 args\n"; return 2; }
        pigr::refiner::hnsw::Config cfg;
        cfg.base_path  = argv[2];
        cfg.query_path = argv[3];
        cfg.gt_path    = argv[4];
        cfg.index_path = argv[5];
        cfg.index_out_path = argv[6];
        cfg.threads    = std::atoi(argv[7]);
        cfg.batch_threads = cfg.threads;
        cfg.param3 = std::atoi(argv[8]);          // iterations
        if (argc > 9) cfg.log_csv = argv[9];
        apply_defaults(cfg);
        ensure_parent(cfg.index_out_path);
        ensure_parent(cfg.log_csv);

        std::cout << "pigr_box refine: base=" << cfg.base_path
                  << " in=" << cfg.index_path << " out=" << cfg.index_out_path
                  << " threads=" << cfg.threads << " iters=" << cfg.param3 << "\n";
        auto t0 = std::chrono::steady_clock::now();
        int rc = pigr::refiner::hnsw::run(cfg);
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "pigr_box refine done rc=" << rc << " wall=" << secs << "s\n";
        return rc;
    }

    if (mode == "refine_paths") {
        if (argc < 8) { std::cerr << "refine_paths needs 6 args\n"; return 2; }
        pigr::refiner::hnsw::Config cfg;
        cfg.base_path  = argv[2];
        cfg.paths_path = argv[3];
        cfg.index_path = argv[4];
        cfg.index_out_path = argv[5];
        cfg.threads    = std::atoi(argv[6]);
        cfg.batch_threads = cfg.threads;
        cfg.param3 = std::atoi(argv[7]);          // iterations
        if (argc > 8) cfg.log_csv = argv[8];
        apply_defaults(cfg);
        ensure_parent(cfg.index_out_path);
        ensure_parent(cfg.log_csv);

        // Optional real query/gt (argv 9/10, after log_csv). Without them the
        // phase-1 dummies cap the calibrator's recall at 1/k -> efq falls back
        // to 2000 -> the global truth-add channel measures every node at full
        // beam and never fires. With real files the calibration conditions
        // match the self-query (refine) arm exactly; evidence still comes
        // solely from the external paths ledger.
        if (argc > 10) {
            cfg.query_path = argv[9];
            cfg.gt_path    = argv[10];
        } else {
            std::string q_path, gt_path;
            if (!make_dummies(cfg.base_path, cfg.index_out_path, q_path, gt_path)) {
                std::cerr << "refine_paths: cannot read base or write dummies\n";
                return 2;
            }
            cfg.query_path = q_path;
            cfg.gt_path    = gt_path;
        }

        std::cout << "pigr_box refine_paths: base=" << cfg.base_path
                  << " paths=" << cfg.paths_path
                  << " in=" << cfg.index_path << " out=" << cfg.index_out_path
                  << " threads=" << cfg.threads << " iters=" << cfg.param3
                  << " query=" << cfg.query_path << "\n";
        auto t0 = std::chrono::steady_clock::now();
        int rc = pigr::refiner::hnsw::run(cfg);
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "pigr_box refine_paths done rc=" << rc << " wall=" << secs << "s\n";
        return rc;
    }

    std::cerr << "unknown mode: " << mode << "\n";
    return 2;
}
