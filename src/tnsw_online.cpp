// tnsw_online: phase-2 driver — insert one point, call the PIGR black box once.
//
//   tnsw_online <base.fvecs> <workdir> <M> <efC> <box_binary> <box_threads>
//               <box_iters> [box_start]
//
// Loop per insertion i:
//   1. insert base[i] into the graph (PIGR's own HNSW code, instrumented
//      copy — recording callback only, search behavior identical);
//      every edge evaluation of the insertion search lands in the
//      trajectory ledger as (from, to, level, adopt|discard).
//   2. append this insertion's records to <workdir>/paths.bin (cumulative).
//   3. save the graph, invoke `<box_binary> refine_paths base paths.bin
//      in.idx out.idx <threads> <iters>` as a subprocess, reload the
//      refined graph, continue.
// The black box itself is never modified. TNSW_NOBOX=1 disables box calls
// (pure sequential build control, same insertion order).
//
// Index format is PIGR's own (anns::graph::HNSW::save/load) — the driver
// and the box share it, no conversion.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// driver_inc shadows include/graph/hnsw.hpp with the instrumented copy
#include <graph/hnsw.hpp>
// v3: refiner linked in-process (de-blackboxed transport). The instrumented
// hnsw copy differs from the engine original only by an inert trace hook,
// unused methods, and a load-time Mmax tolerance that never triggers on
// insertion-built graphs — the refiner's computation is unchanged, verified
// by byte-identical output graphs vs the subprocess arm.
#define PIGR_ENABLE_REFINER
#include <pigr/refine_hnsw.hpp>

namespace fs = std::filesystem;
using Index = anns::graph::HNSW<float, anns::metrics::euclidean>;

struct PathRec
{
    int32_t from, to, level, adopt, discard;
};

// eval mode: tnsw_online eval <base.fvecs> <idx> <query.fvecs> <gt.ivecs> <ef,ef,...>
// loads an index with the same HNSW code, searches queries single-threaded,
// prints recall@10 and QPS per ef — the "competitive vs bare HNSW" meter.
static int run_eval(const std::string &base_path, const std::string &idx_path,
                    const std::string &query_path, const std::string &gt_path,
                    const std::string &efs_str)
{
    anns::DataSetWrapper<float> base(base_path);
    anns::DataSetWrapper<float> query(query_path);
    const size_t k = 10;

    // ground truth: ivecs rows (int32 dim header + dims * int32), keep first k
    std::vector<std::vector<int>> gt(query.num_);
    {
        FILE *gf = std::fopen(gt_path.c_str(), "rb");
        if (!gf) { std::cerr << "cannot read " << gt_path << "\n"; return 2; }
        for (size_t i = 0; i < query.num_; i++)
        {
            int32_t d;
            if (std::fread(&d, 4, 1, gf) != 1 || d < (int32_t)k)
            {
                std::cerr << "bad gt at row " << i << " d=" << d << "\n";
                std::fclose(gf); return 2;
            }
            gt[i].resize(k);
            if (std::fread(gt[i].data(), 4, k, gf) != k) { std::fclose(gf); return 2; }
            std::fseek(gf, 4 * (d - k), SEEK_CUR);
        }
        std::fclose(gf);
    }

    auto idx = std::make_unique<Index>(base, idx_path);
    idx->set_num_threads(1);

    std::vector<size_t> efs;
    {
        size_t v = 0; bool any = false;
        for (char c : efs_str)
        {
            if (c == ',') { if (any) efs.push_back(v); v = 0; any = false; }
            else { v = v * 10 + (c - '0'); any = true; }
        }
        if (any) efs.push_back(v);
    }

    std::cout << "eval: nq=" << query.num_ << " ef_list=" << efs_str << "\n";
    for (size_t ef : efs)
    {
        auto t0 = std::chrono::steady_clock::now();
        auto [dis, knn] = idx->search(query, k, ef);
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        size_t hit = 0;
        for (size_t i = 0; i < query.num_; i++)
        {
            std::vector<bool> in(base.num_, false);
            for (int g : gt[i])
                if (g >= 0 && (size_t)g < base.num_) in[g] = true;
            for (size_t j = 0; j < k; j++)
                if (knn[i * k + j] != MAGIC_ID && in[knn[i * k + j]])
                    hit++;
        }
        double recall = (double)hit / (query.num_ * k);
        std::cout << "ef=" << ef << " recall@" << k << "=" << recall
                  << " qps=" << (query.num_ / dt) << " t=" << dt << "s\n";
        std::fflush(stdout);
    }
    return 0;
}

// pseudoq mode: tnsw_online pseudoq <base.fvecs> <idx> <nsample> <seed> <out_q.fvecs> <out_gt.ivecs>
// Self-source calibration pair for refine_paths: samples base rows as queries,
// searches them on the CURRENT graph at efq=2000 (k=20) with the same HNSW
// code as eval, writes the results as pseudo-GT. Measurement instrument for
// the global truth-add channel's efq calibration — not evidence.
static int run_pseudoq(const std::string &base_path, const std::string &idx_path,
                       int nsample, unsigned seed,
                       const std::string &q_out, const std::string &gt_out)
{
    anns::DataSetWrapper<float> base(base_path);
    if (nsample <= 0 || (size_t)nsample > base.num_) nsample = (int)base.num_;
    auto idx = std::make_unique<Index>(base, idx_path);
    idx->set_num_threads(16);

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> pick(0, (int)base.num_ - 1);
    const size_t row_bytes = 4 + 4 * base.dim_;
    FILE *bf = std::fopen(base_path.c_str(), "rb");
    FILE *qf = std::fopen(q_out.c_str(), "wb");
    if (!bf || !qf) { std::cerr << "pseudoq io error\n"; return 2; }
    std::vector<char> buf(row_bytes);
    for (int s = 0; s < nsample; s++)
    {
        long long id = pick(rng);
        std::fseek(bf, (long long)id * row_bytes, SEEK_SET);
        if (std::fread(buf.data(), 1, row_bytes, bf) != row_bytes)
        {
            std::cerr << "row read fail at " << id << "\n";
            std::fclose(bf); std::fclose(qf); return 2;
        }
        std::fwrite(buf.data(), 1, row_bytes, qf);
    }
    std::fclose(bf);
    std::fclose(qf);

    anns::DataSetWrapper<float> query(q_out);
    // k=100: the engine's tester asserts k <= gt-dim for test_ks up to 100
    const size_t k = 100, efq = 2000;
    auto [dis, knn] = idx->search(query, k, efq);
    FILE *gf = std::fopen(gt_out.c_str(), "wb");
    if (!gf) { std::cerr << "gt write fail\n"; return 2; }
    // search returns heap-order rows; sort each row by distance so the
    // first-k prefix consumed by calibrators is the true top-k
    std::vector<size_t> ord(k);
    for (size_t i = 0; i < query.num_; i++)
    {
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b)
                  { return dis[i * k + a] < dis[i * k + b]; });
        int32_t kk = (int32_t)k;
        std::fwrite(&kk, 4, 1, gf);
        for (size_t j = 0; j < k; j++)
        {
            int32_t id = knn[i * k + ord[j]];
            std::fwrite(&id, 4, 1, gf);
        }
    }
    std::fclose(gf);
    std::cout << "pseudoq: wrote " << query.num_ << " queries + pseudo-GT rows (k=100, efq=2000)\n";
    return 0;
}

static int arg_or2(const char *name, int fallback)
{
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    int p = std::atoi(v);
    return p > 0 ? p : fallback;
}

static double darg_or2(const char *name, double fallback)
{
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    double p = std::atof(v);
    return p > 0 ? p : fallback;
}

// v3 mode: tnsw_online v3 <base.fvecs> <workdir> <M> <efC> <threads> <iters> [nsample=1000] [seed=1234]
// De-blackboxed single-process pipeline. Same implementation content as the v2
// subprocess chain (build+harvest -> c3_aggr.py -> pseudoq -> pigr_box refine_paths),
// transportation inlined:
//   1. build with trajectory recording into an in-memory arena (no 2.18GB
//      intermediate ledger, no per-insertion fwrite/fflush);
//   2. parallel pre-aggregation to per-edge adopt/discard sums with the
//      zero-adopt kill-rule ablation folded in (keep adopt>0). Integer sums +
//      key-sorted emission -> byte-identical to c3_aggr.py output;
//   3. save the bare index;
//   4. self-source calibration pair via the exact pseudoq code path;
//   5. PIGR refinement in-process: same refiner header, same config, same
//      artifact defaults as the pigr_box refine_paths subprocess.
// Validation bar: aggr.bin / pq / pgt / ref.idx all md5-identical to the v2
// chain's artifacts; only the wall clock is allowed to differ.
static int run_v3(const std::string &base_path, const std::string &workdir,
                  int M, int efc, int threads, int iters, int nsample, unsigned seed)
{
    fs::create_directories(workdir);
    const std::string aggr_path = workdir + "/aggr.bin";
    const std::string bare_idx = workdir + "/final.idx";
    const std::string ref_idx = workdir + "/ref.idx";
    const std::string pq_path = workdir + "/pq.fvecs";
    const std::string pgt_path = workdir + "/pgt.ivecs";
    double t_build = 0, t_aggr = 0, t_pq = 0, t_ref = 0;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto secs = [](auto a, auto b)
    { return std::chrono::duration<double>(b - a).count(); };

    anns::DataSetWrapper<float> base(base_path);
    const size_t N = base.num_;
    std::cout << "v3: base " << N << "x" << base.dim_ << " M=" << M << " efc=" << efc
              << " threads=" << threads << " iters=" << iters << "\n";

    std::vector<PathRec> arena;
    long long kept = 0;
    {
        auto idx = std::make_unique<Index>(M, efc);
        idx->prepare(base);
        arena.reserve((size_t)N * 1200);
        idx->trace_cb_ = [&](int from, int to, int level, bool adopted)
        { arena.push_back(PathRec{from, to, level, adopted ? 1 : 0, adopted ? 0 : 1}); };
        idx->tracing_ = true;
        auto t0 = now();
        for (size_t i = 0; i < N; i++)
            idx->insert_one((int)i);
        t_build = secs(t0, now());
        idx->tracing_ = false;
        idx->trace_cb_ = nullptr;
        std::cout << "v3 build: " << t_build << "s events=" << arena.size() << std::flush << "\n";

        // parallel aggregation + ablation, key-sorted emission
        auto t1 = now();
        auto ekey3 = [](const PathRec &r)
        {
            return ((uint64_t)(uint32_t)r.from << 42) | ((uint64_t)(uint32_t)r.to << 21) | (uint32_t)r.level;
        };
        const int nth = 48;
        std::vector<std::unordered_map<uint64_t, std::pair<int64_t, int64_t>>> tmaps(nth);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int t = 0; t < nth; t++)
        {
            auto &m = tmaps[t];
            int64_t lo = (int64_t)arena.size() * t / nth;
            int64_t hi = (int64_t)arena.size() * (t + 1) / nth;
            for (int64_t j = lo; j < hi; j++)
            {
                const PathRec &r = arena[j];
                auto &e = m[ekey3(r)];
                e.first += r.adopt;
                e.second += r.discard;
            }
        }
        std::vector<std::pair<uint64_t, std::pair<int64_t, int64_t>>> flat;
        {
            size_t est = 0;
            for (auto &m : tmaps) est += m.size();
            flat.reserve(est);
            for (auto &m : tmaps)
                for (auto &kv : m) flat.push_back(kv);
        }
        std::sort(flat.begin(), flat.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        FILE *af = std::fopen(aggr_path.c_str(), "wb");
        if (!af) { std::cerr << "cannot write " << aggr_path << "\n"; return 2; }
        // merge runs of equal key (an edge may span several thread shards);
        // emit one record per edge, ablation = keep adopt_sum > 0
        for (size_t i2 = 0; i2 < flat.size(); )
        {
            size_t j2 = i2;
            int64_t sa = 0, sd = 0;
            while (j2 < flat.size() && flat[j2].first == flat[i2].first)
            {
                sa += flat[j2].second.first;
                sd += flat[j2].second.second;
                j2++;
            }
            if (sa > 0)
            {
                PathRec r{(int32_t)(flat[i2].first >> 42),
                          (int32_t)((flat[i2].first >> 21) & ((1ULL << 21) - 1)),
                          (int32_t)(flat[i2].first & ((1ULL << 21) - 1)),
                          (int32_t)sa, (int32_t)sd};
                if (std::fwrite(&r, sizeof(PathRec), 1, af) != 1) { std::fclose(af); return 2; }
                kept++;
            }
            i2 = j2;
        }
        std::fclose(af);
        t_aggr = secs(t1, now());
        std::cout << "v3 aggregate: " << t_aggr << "s distinct=" << flat.size()
                  << " kept=" << kept << "\n";

        idx->save(bare_idx);
    }

    // self-source calibration pair — exact v2 code path (fresh load, same seed)
    {
        auto t2 = now();
        if (nsample <= 0 || (size_t)nsample > N) nsample = (int)N;
        if (run_pseudoq(base_path, bare_idx, nsample, seed, pq_path, pgt_path) != 0) return 2;
        t_pq = secs(t2, now());
    }

    // in-process refinement — same config as pigr_box refine_paths
    {
        pigr::refiner::hnsw::Config cfg;
        cfg.base_path = base_path;
        cfg.paths_path = aggr_path;
        cfg.index_path = bare_idx;
        cfg.index_out_path = ref_idx;
        cfg.threads = threads;
        cfg.batch_threads = threads;
        cfg.param3 = iters;
        cfg.log_csv = workdir + "/refine.csv";
        cfg.query_path = pq_path;
        cfg.gt_path = pgt_path;
        // artifact defaults; env escape hatch only (verbatim from pigr_box)
        cfg.param1 = 16;
        cfg.param2 = 96;
        cfg.core_k = arg_or2("PIGR_CORE_K", 20);
        cfg.prune_ratio = (float)darg_or2("PIGR_RHO", 0.02);
        cfg.jump_max = arg_or2("PIGR_JUMP", -1);
        cfg.repeat_max = arg_or2("PIGR_REPEAT", 1);
        cfg.prune_sample_ratio = darg_or2("PIGR_SAMPLE", 0.7);
        cfg.efq_prune_init = arg_or2("PIGR_EFQ_PRUNE", 500);
        cfg.efq_add_init = arg_or2("PIGR_EFQ_ADD", 500);
        auto t3 = now();
        int rc = pigr::refiner::hnsw::run(cfg);
        t_ref = secs(t3, now());
        std::cout << "v3 refine: rc=" << rc << " " << t_ref << "s\n";
        if (rc != 0) return rc;
    }

    double tot = t_build + t_aggr + t_pq + t_ref;
    std::cout << "v3 done: build=" << t_build << "s aggr=" << t_aggr << "s pseudoq=" << t_pq
              << "s refine=" << t_ref << "s total=" << tot << "s kept_edges=" << kept << "\n";
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && std::string(argv[1]) == "eval")
    {
        if (argc < 7)
        {
            std::cerr << "usage: tnsw_online eval <base.fvecs> <idx> <query.fvecs> <gt.ivecs> <ef,ef,...>\n";
            return 2;
        }
        return run_eval(argv[2], argv[3], argv[4], argv[5], argv[6]);
    }
    if (argc > 1 && std::string(argv[1]) == "pseudoq")
    {
        if (argc < 8)
        {
            std::cerr << "usage: tnsw_online pseudoq <base.fvecs> <idx> <nsample> <seed> <out_q.fvecs> <out_gt.ivecs>\n";
            return 2;
        }
        return run_pseudoq(argv[2], argv[3], std::atoi(argv[4]), (unsigned)std::atoi(argv[5]), argv[6], argv[7]);
    }
    if (argc > 1 && std::string(argv[1]) == "v3")
    {
        if (argc < 8)
        {
            std::cerr << "usage: tnsw_online v3 <base.fvecs> <workdir> <M> <efC> <threads> <iters> [nsample=1000] [seed=1234]\n";
            return 2;
        }
        int nsample = argc > 8 ? std::atoi(argv[8]) : 1000;
        unsigned seed = argc > 9 ? (unsigned)std::atoi(argv[9]) : 1234;
        return run_v3(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]),
                      std::atoi(argv[6]), std::atoi(argv[7]), nsample, seed);
    }
    if (argc < 8)
    {
        std::cerr << "usage: tnsw_online <base.fvecs> <workdir> <M> <efC> <box_binary> <box_threads> <box_iters> [box_start]\n";
        return 2;
    }
    std::string base_path = argv[1];
    std::string workdir = argv[2];
    int M = std::atoi(argv[3]), efc = std::atoi(argv[4]);
    std::string box = argv[5];
    int box_threads = std::atoi(argv[6]);
    int box_iters = std::atoi(argv[7]);
    size_t box_start = argc > 8 ? (size_t)std::atoi(argv[8]) : 1;
    bool nobox = std::getenv("TNSW_NOBOX");
    // TNSW_NOREC=1: disable trajectory recording entirely (pure build arm —
    // lets the harvest overhead be measured as the wall-time difference).
    bool norec = std::getenv("TNSW_NOREC");

    fs::create_directories(workdir);
    std::string paths_path = workdir + "/paths.bin";
    std::string in_idx = workdir + "/cur.idx";
    std::string out_idx = workdir + "/ref.idx";
    std::string log_csv = workdir + "/boxlog.csv";
    // clean slate
    std::remove(paths_path.c_str());
    std::remove(log_csv.c_str());

    std::cout << "tnsw_online: base=" << base_path << " M=" << M << " efc=" << efc
              << " box=" << (nobox ? "OFF" : box) << " iters=" << box_iters
              << " box_start=" << box_start << "\n";

    anns::DataSetWrapper<float> base(base_path);
    const size_t N = base.num_;
    std::cout << "base: " << N << " x " << base.dim_ << "\n";

    auto idx = std::make_unique<Index>(M, efc);
    idx->prepare(base);

    FILE *pf = std::fopen(paths_path.c_str(), "wb");
    if (!pf) { std::cerr << "cannot write " << paths_path << "\n"; return 2; }

    std::vector<PathRec> events;
    // TNSW_ABLATE=1: neutralize the box's zero-adopt kill rule per call by
    // dropping all records of edges whose cumulative adopt count is zero
    // (they become "never evaluated" = exempt). Box untouched.
    bool ablate = std::getenv("TNSW_ABLATE");
    std::string abl_path = workdir + "/paths_abl.bin";
    std::vector<PathRec> all_events;
    std::unordered_map<uint64_t, int> edge_adopt;
    auto ekey = [](const PathRec &r)
    {
        return ((uint64_t)(uint32_t)r.from << 42) | ((uint64_t)(uint32_t)r.to << 22) | (uint32_t)r.level;
    };
    double t_insert = 0, t_box = 0;
    long long total_events = 0, total_records = 0;

    for (size_t i = 0; i < N; i++)
    {
        // arm recorder for this insertion
        events.clear();
        if (!norec)
        {
            idx->trace_cb_ = [&](int from, int to, int level, bool adopted)
            {
                PathRec r{from, to, level, adopted ? 1 : 0, adopted ? 0 : 1};
                events.push_back(r);
            };
            idx->tracing_ = true;
        }

        auto t0 = std::chrono::steady_clock::now();
        idx->insert_one((int)i);
        auto t1 = std::chrono::steady_clock::now();
        t_insert += std::chrono::duration<double>(t1 - t0).count();

        if (!norec)
        {
            idx->tracing_ = false;
            idx->trace_cb_ = nullptr;
        }
        total_events += (long long)events.size();

        // append this insertion's trajectory to the cumulative ledger
        if (!events.empty() && std::fwrite(events.data(), sizeof(PathRec), events.size(), pf) != events.size())
        {
            std::cerr << "paths write failed at insertion " << i << "\n";
            std::fclose(pf); return 2;
        }
        std::fflush(pf);
        total_records += (long long)events.size();
        if (ablate)
        {
            for (const auto &r : events)
            {
                all_events.push_back(r);
                edge_adopt[ekey(r)] += r.adopt;
            }
        }

        // one black-box call per insertion
        if (!nobox && i + 1 >= box_start)
        {
            idx->save(in_idx);
            const std::string feed_path = ablate ? abl_path : paths_path;
            if (ablate)
            {
                FILE *af = std::fopen(abl_path.c_str(), "wb");
                if (!af) { std::cerr << "cannot write " << abl_path << "\n"; std::fclose(pf); return 2; }
                for (const auto &r : all_events)
                    if (edge_adopt[ekey(r)] > 0)
                        std::fwrite(&r, sizeof(PathRec), 1, af);
                std::fclose(af);
            }
            char cmd[4096];
            // env knobs only (box internals untouched): a 96-thread OMP pool
            // burns ~2min/call in spin-waits; capped+passive pool is ~0.2s
            std::snprintf(cmd, sizeof(cmd),
                          "env OMP_NUM_THREADS=%d OMP_WAIT_POLICY=PASSIVE "
                          "%s refine_paths %s %s %s %s %d %d %s > %s/box.out 2>&1",
                          box_threads, box.c_str(), base_path.c_str(), feed_path.c_str(),
                          in_idx.c_str(), out_idx.c_str(), box_threads, box_iters,
                          log_csv.c_str(), workdir.c_str());
            auto t2 = std::chrono::steady_clock::now();
            int rc = std::system(cmd);
            auto t3 = std::chrono::steady_clock::now();
            t_box += std::chrono::duration<double>(t3 - t2).count();
            if (rc != 0)
            {
                std::cerr << "box failed at insertion " << i << " rc=" << rc
                          << " (see " << workdir << "/box.out)\n";
                std::fclose(pf); return 3;
            }
            // reload refined graph
            idx = std::make_unique<Index>(base, out_idx);
            // The index format stores only the level-RNG seed, so a reload
            // resets the generator to stream position 0 — every subsequent
            // insertion would draw the SAME level (0). Advance the stream to
            // where a sequential build would be now (i+1 draws so far, next
            // insertion is i+1 at position i+1), exactly replicating the
            // control arm's level sequence.
            {
                std::uniform_real_distribution<double> burn(0.0, 1.0);
                for (size_t k = 0; k <= i; ++k)
                    burn(idx->level_generator_);
            }
        }

        if ((i + 1) % 100 == 0 || i + 1 == N)
        {
            std::cout << "ins " << (i + 1) << "/" << N
                      << " t_ins=" << t_insert << "s t_box=" << t_box << "s"
                      << " events=" << total_events << "\n";
            std::fflush(stdout);
        }
    }
    std::fclose(pf);

    idx->save(workdir + "/final.idx");
    std::cout << "tnsw_online done: insert=" << t_insert << "s box=" << t_box << "s"
              << " events=" << total_events << " records=" << total_records << "\n";
    return 0;
}
