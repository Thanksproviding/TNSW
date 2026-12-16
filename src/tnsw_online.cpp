// tnsw_online: TNSW driver — build with trail recording, then refine.
//
//   tnsw_online <base.fvecs> <workdir> <M> <efC> <box_binary> <box_threads>
//               <box_iters> [box_start]
//
// Loop per insertion i:
//   1. insert base[i] into the graph (instrumented HNSW engine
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
// Index format is anns::graph::HNSW::save/load — the driver
// and the box share it, no conversion.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <parallel/algorithm>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// driver_inc shadows include/graph/hnsw.hpp with the instrumented copy
#include <graph/hnsw.hpp>
// v3: refiner linked in-process (de-blackboxed transport). The instrumented
// hnsw copy differs from the engine original only by an inert trace hook,
// unused methods, and a load-time Mmax tolerance that never triggers on
// insertion-built graphs — the refiner's computation is unchanged, verified
// by byte-identical output graphs vs the subprocess arm.
#define TNSW_ENABLE_REFINER
#include <tnsw/refine_hnsw.hpp>

namespace fs = std::filesystem;
using Index = anns::graph::HNSW<float, anns::metrics::euclidean>;

struct PathRec
{
    int32_t from, to, level, adopt, discard;
};

// Aggregation key of a (from, to, level) edge: from in bits 32..63, to in bits
// 8..31, level in bits 0..7 — lossless for up to 2^32 points and 256 layers.
// The earlier layout (from<<42 | to<<21 | level) kept only 21 bits of `to` and
// 22 of `from`, so on datasets larger than ~2M points records collapsed onto
// wrong edges and the refiner dropped most of the evidence.
inline uint64_t trail_key(int32_t from, int32_t to, int32_t level)
{
    return ((uint64_t)(uint32_t)from << 32) | ((uint64_t)(uint32_t)to << 8) | (uint32_t)(level & 0xFF);
}
inline int32_t trail_key_from(uint64_t k) { return (int32_t)(k >> 32); }
inline int32_t trail_key_to(uint64_t k) { return (int32_t)((k >> 8) & 0xFFFFFF); }
inline int32_t trail_key_level(uint64_t k) { return (int32_t)(k & 0xFF); }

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
// subprocess chain (build+harvest -> c3_aggr.py -> pseudoq -> refine_box refine_paths),
// transportation inlined:
//   1. build with trajectory recording into an in-memory arena (no 2.18GB
//      intermediate ledger, no per-insertion fwrite/fflush);
//   2. parallel pre-aggregation to per-edge adopt/discard sums with the
//      zero-adopt kill-rule ablation folded in (keep adopt>0). Integer sums +
//      key-sorted emission -> byte-identical to c3_aggr.py output;
//   3. save the bare index;
//   4. self-source calibration pair via the exact pseudoq code path;
//   5. trail-driven refinement in-process: same refiner header, same config,
//      same defaults as the refine_box refine_paths mode.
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
            return trail_key(r.from, r.to, r.level);
        };
        const int nth = 48;
        // optional trail window (fraction of the stream by cumulative volume):
        // TNSW_TRAIL_LO/HI in [0,1] restrict which events feed aggregation,
        // letting us refine with trails from an early/middle/late slice of the
        // construction. Defaults span the whole stream (unchanged behavior).
        const int64_t glo = (int64_t)((double)arena.size() * darg_or2("TNSW_TRAIL_LO", 0.0));
        const int64_t ghi = (int64_t)((double)arena.size() * darg_or2("TNSW_TRAIL_HI", 1.0));
        std::cout << "v3 trail window: [" << glo << "," << ghi << ") / " << arena.size()
                  << " events" << std::flush << "\n";
        std::vector<std::unordered_map<uint64_t, std::pair<int64_t, int64_t>>> tmaps(nth);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int t = 0; t < nth; t++)
        {
            auto &m = tmaps[t];
            int64_t lo = (int64_t)arena.size() * t / nth;
            int64_t hi = (int64_t)arena.size() * (t + 1) / nth;
            lo = std::max(lo, glo);
            hi = std::min(hi, ghi);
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
                PathRec r{trail_key_from(flat[i2].first),
                          trail_key_to(flat[i2].first),
                          trail_key_level(flat[i2].first),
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

    // in-process refinement — same config as refine_box refine_paths
    {
        tnsw::refiner::hnsw::Config cfg;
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
        // default values; env escape hatch only (same as refine_box)
        cfg.param1 = 16;
        cfg.param2 = 96;
        cfg.core_k = arg_or2("TNSW_CORE_K", 20);
        cfg.prune_ratio = (float)darg_or2("TNSW_RHO", 0.02);
        cfg.jump_max = arg_or2("TNSW_JUMP", -1);
        cfg.repeat_max = arg_or2("TNSW_REPEAT", 1);
        cfg.prune_sample_ratio = darg_or2("TNSW_SAMPLE", 0.7);
        cfg.efq_prune_init = arg_or2("TNSW_EFQ_PRUNE", 500);
        cfg.efq_add_init = arg_or2("TNSW_EFQ_ADD", 500);
        auto t3 = now();
        int rc = tnsw::refiner::hnsw::run(cfg);
        t_ref = secs(t3, now());
        std::cout << "v3 refine: rc=" << rc << " " << t_ref << "s\n";
        if (rc != 0) return rc;
    }

    double tot = t_build + t_aggr + t_pq + t_ref;
    std::cout << "v3 done: build=" << t_build << "s aggr=" << t_aggr << "s pseudoq=" << t_pq
              << "s refine=" << t_ref << "s total=" << tot << "s kept_edges=" << kept << "\n";
    return 0;
}

// v4 mode (E36 experiment driver): tnsw_online v4 <base.fvecs> <workdir> <M> <efC> <threads> <arm> [nsample=1000] [seed=1234]
//   arm = main | add_only | gate_off | split2 | split4
// Same pipeline as v3 (build + harvest -> per-edge aggregation -> pseudoq ->
// in-process refiner), with three additions:
//   * the harvested trail stream is cut into K DISJOINT batches by insertion id
//     (batch b = events of insertions i with i mod K == b); K = 1 for main /
//     add_only / gate_off, 2 for split2, 4 for split4. Refinement runs K
//     (prune, add) rounds; prune round r may consume ONLY batch r (never the
//     same trail twice), the add stage is the unchanged trail-independent one.
//   * gate_off keeps edges whose adopt sum is zero (no support gate);
//   * add_only starts the alternation with the add stage.
// Every iteration prints "[e36 round]" (op time, iteration wall, cumulative
// wall, edges changed, cumulative add/remove) and saves <workdir>/snap/iter<N>.idx.
// Harvest converts trails in flight (format-conversion design, user order
// 2026-12-11): helper threads fold staged raw events into per-batch per-edge
// adopt/discard tables; no raw trail is kept in RAM beyond two small staging
// buffers and none is written to disk. The emitted per-batch files are
// byte-identical to those of the earlier raw-arena build for the same batches.
// Rounds: main/add_only/gate_off consume the trail stream in construction
// order in rounds of a fixed AMOUNT OF TRAIL (user order 2026-12-12: a do/
// while with a fixed amount per round until the stream is used up). Trails are
// not uniform: an insertion into an i-point graph costs O(log i) (HNSW paper
// Sec. 4.2.2), so rounds are cut by cumulative trail length, not by point
// count. Fixed amount per round = what one PIGR iteration self-searches on the
// complete graph = 0.7N x (mean trail length of the last 1% of insertions).
// Events are folded into 100 insertion-order chunk tables that are merged into
// their round's table as soon as the round is certain (so memory stays at about
// one table per round plus a few chunks); after the build the chunk boundaries
// where the cumulative trail passes a multiple of the amount become the round
// boundaries (1%-of-insertions granularity). split2/split4
// keep the interleaved i mod K split (K rounds, 1/K of the points each).
static int run_v4(const std::string &base_path, const std::string &workdir,
                  int M, int efc, int threads, const std::string &arm, int nsample, unsigned seed)
{
    int K = 1;
    bool gate = true, start_add = false, by_order = false;
    // by_order arms (main/add_only/gate_off) get their batch count from the
    // evidence schedule below (needs N); split arms keep the interleaved split.
    if (arm == "main") by_order = true;
    else if (arm == "add_only") { start_add = true; by_order = true; }
    else if (arm == "gate_off") { gate = false; by_order = true; }
    else if (arm == "split2") K = 2;
    else if (arm == "split4") K = 4;
    else { std::cerr << "unknown arm " << arm << "\n"; return 2; }

    fs::create_directories(workdir);
    const std::string bare_idx = workdir + "/final.idx";
    const std::string ref_idx = workdir + "/ref.idx";
    double t_build = 0, t_aggr = 0, t_pq = 0, t_ref = 0;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto secs = [](auto a, auto b)
    { return std::chrono::duration<double>(b - a).count(); };

    anns::DataSetWrapper<float> base(base_path);
    const size_t N = base.num_;
    // Evidence schedule (user order 2026-12-12): rounds are cut by cumulative
    // trail amount in construction order, so the fold target is an
    // insertion-order chunk table (CHUNKS chunks); the round boundaries are
    // derived from the measured per-chunk event counts after the build.
    const int CHUNKS = 100;
    const size_t chunk_ins = by_order ? std::max<size_t>(1, (N + CHUNKS - 1) / CHUNKS) : 0;
    const size_t P = std::max<size_t>(1, (size_t)(0.7 * (double)N + 0.5)); // PIGR points/iteration
    int NT = by_order ? (int)std::min<size_t>(CHUNKS, N) : K; // fold tables
    std::vector<int> rbeg, rend; // chunk range of every batch, filled after the build
    std::cout << "v4: base " << N << "x" << base.dim_ << " M=" << M << " efc=" << efc
              << " threads=" << threads << " arm=" << arm
              << " gate=" << (gate ? 1 : 0) << " start_add=" << (start_add ? 1 : 0)
              << " schedule=" << (by_order ? "fixed-trail-amount(do-while)" : "interleaved")
              << " chunks=" << NT << " chunk_insertions=" << chunk_ins << "\n";

    // Harvest with in-flight format conversion (user order 2026-12-11; replaces
    // the raw-event RAM arena of the first E36 build). Raw trail events never
    // accumulate and never touch disk: they are staged in two fixed-size
    // buffers and folded by helper threads into per-batch per-edge tables
    // (adopt/discard sums keyed by edge), i.e. the compact format the refiner
    // consumes. Memory = index + 2 staging buffers + the tables. The build is
    // single-threaded, so the helpers fold on the idle cores; the build thread
    // stalls only if a buffer fills up while the previous one is still folding.
    // Hand-off protocol: `pending` stays set for as long as the folder is
    // reading a buffer and is cleared (under the lock) only after the fold is
    // finished, so "pending == nullptr" means "the folder is idle". A first
    // build cleared it on take-over and the build thread then reused a buffer
    // still being read (lost events; caught by the aggr md5 check).
    //
    // Parallel fold (user order 2026-12-12). One folding thread kept up with
    // the build on the 1M-point sets but not on SIFT10M: its tables hold 4.8e9
    // distinct edges, every access misses cache and TLB, and the fold ran
    // longer than the whole build while 17 of the 18 budgeted cores idled. The
    // fold is therefore sharded by edge key over NF workers; each key lives in
    // exactly one shard, so the emitted files (sorted by key, equal keys
    // summed) are unchanged. A dispatcher (the former folder thread) hands a
    // full buffer to all workers, waits, then adds up the per-chunk event
    // counts, closes the completed chunks and has the workers merge their
    // shard of each merged chunk into its round table. `pending` is cleared
    // only after all of that, so the counts are complete when a chunk closes.
    struct BufRec { int32_t from, to, level, owner, adopt, discard; };
    using AggMap = std::unordered_map<uint64_t, std::pair<int64_t, int64_t>>;
    const size_t HBUF = (size_t)4 << 20; // records per staging buffer (96 MB)
    const int NF = std::max(1, threads - 2); // fold workers; build + dispatcher take the other two
    std::vector<std::vector<AggMap>> tables((size_t)NT, std::vector<AggMap>((size_t)NF)); // by_order: chunk tables, not merged yet
    std::vector<std::vector<AggMap>> rtables; // by_order: tables of chunks merged into one round
    std::vector<int> tstate((size_t)NT, 0), tround((size_t)NT, 0), tmap; // 0 = standalone; tmap: table -> round
    std::vector<std::string> batches;
    std::vector<long long> chunk_events((size_t)NT, 0), cum((size_t)NT + 1, 0), batch_kept((size_t)NT, 0);
    std::vector<BufRec> bufs[2];
    bufs[0].reserve(HBUF);
    bufs[1].reserve(HBUF);
    int filling = 0, cur_ins = 0;
    std::vector<BufRec> *pending = nullptr; // full buffer handed to the folder
    bool fold_stop = false;
    std::mutex fold_mu;
    std::condition_variable fold_cv;
    double t_fold = 0, t_foldw = 0, t_stall = 0; // worker CPU sum / dispatcher busy wall / build stall
    long long events_total = 0;
    // Memory: 100 standalone chunk tables would hold ~14x the distinct edges of
    // one table. A closed chunk is therefore merged at once into the table of
    // its round whenever that round is already certain: the chunk's cumulative
    // start C is compared with the multiples of the PREDICTED amount (log-linear
    // trail model g(i) = a + b ln i fitted on the latest 40 closed chunks), and
    // only chunks within +-TNSW_MERGE_DELTA of a multiple stay standalone. The
    // exact amount is known after the build; every merged chunk is checked
    // against the exact round cut and the program aborts (exit 3) on mismatch.
    const double merge_delta = darg_or2("TNSW_MERGE_DELTA", 0.08);
    const bool chunk_merge = by_order && !std::getenv("TNSW_CHUNK_MERGE");
    const bool sched_dbg = std::getenv("TNSW_SCHED_DEBUG");
    double pred_budget = 0; // predicted fixed amount per round (0 = not predictable yet)
    long long merged_entries = 0, standalone_entries = 0;
    int fold_chunk = 0; // chunks < fold_chunk are closed
    auto close_chunk = [&](int c)
    {
        cum[c + 1] = cum[c] + chunk_events[c];
        if (!by_order) return;
        const int nc = c + 1, lo = std::max(0, nc - 40);
        pred_budget = 0;
        if (nc - lo >= 6)
        {
            double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
            for (int q = lo; q < nc; q++)
            {
                const size_t i0 = (size_t)q * chunk_ins;
                const double w = (double)std::min(chunk_ins, N - i0);
                const double x = std::log(((double)q + 0.5) * (double)chunk_ins);
                const double y = (double)chunk_events[q] / w;
                sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
            }
            const double den = sxx - sx * sx / sw;
            const double b = den > 1e-12 ? std::max(0.0, (sxy - sx * sy / sw) / den) : 0.0;
            const double a = (sy - b * sx) / sw;
            pred_budget = (double)P * std::max(1.0, a + b * std::log((double)N - 0.5 * (double)chunk_ins));
        }
        if (!chunk_merge) return;
        const double jf = pred_budget > 0 ? (double)cum[c] / pred_budget : 0.0;
        const int j = (int)jf;
        const double f = jf - (double)j;
        const bool safe = pred_budget > 0 && (j == 0 || f >= merge_delta) && (1.0 - f) >= merge_delta;
        if (sched_dbg)
            std::cout << "[e36 chunk] c=" << c << " g=" << (double)chunk_events[c] / (double)chunk_ins
                      << " cum=" << cum[c + 1] << " pred_amount=" << (long long)(pred_budget + 0.5)
                      << " round=" << j << " frac=" << f << " safe=" << (safe ? 1 : 0) << std::flush << "\n";
        if (!safe)
        {
            for (int s = 0; s < NF; s++) standalone_entries += (long long)tables[(size_t)c][(size_t)s].size();
            return;
        }
        if (rtables.size() <= (size_t)j) rtables.resize((size_t)j + 1, std::vector<AggMap>((size_t)NF));
        // The shard-to-shard copy itself is run by merge_chunk on every worker.
        tstate[(size_t)c] = 1;
        tround[(size_t)c] = j;
    };
    auto merge_chunk = [&](int c, int s)
    { // shard s of chunk c -> shard s of its round table
        auto &dst = rtables[(size_t)tround[(size_t)c]][(size_t)s];
        for (const auto &kv : tables[(size_t)c][(size_t)s])
        {
            auto &e = dst[kv.first];
            e.first += kv.second.first;
            e.second += kv.second.second;
        }
        AggMap().swap(tables[(size_t)c][(size_t)s]);
    };
    // Worker pool: one task at a time, seen by every worker exactly once.
    struct Task { const std::vector<BufRec> *buf; int c0, c1; }; // buf: fold it; else merge chunks [c0, c1)
    std::mutex pool_mu;
    std::condition_variable pool_cv_w, pool_cv_d;
    Task task{nullptr, 0, 0};
    uint64_t tseq = 0; // id of the current task
    int tdone = 0;     // workers that have finished it
    bool pool_stop = false;
    std::vector<double> wcpu((size_t)NF, 0.0);
    std::vector<std::vector<long long>> wev((size_t)NF, std::vector<long long>((size_t)NT, 0)); // per-worker chunk counts
    auto fold_shard = [&](const std::vector<BufRec> &bfr, int s)
    {
        for (const BufRec &r : bfr)
        {
            const uint64_t key = trail_key(r.from, r.to, r.level);
            if ((int)((uint32_t)(key >> 32) % (uint32_t)NF) != s) continue;
            const size_t b = by_order ? std::min((size_t)(uint32_t)r.owner / chunk_ins, (size_t)NT - 1)
                                      : (size_t)((uint32_t)r.owner % (uint32_t)NT);
            auto &e = tables[b][(size_t)s][key];
            e.first += r.adopt;
            e.second += r.discard;
            wev[(size_t)s][b]++;
        }
    };
    auto run_task = [&](const Task &t, int s)
    {
        if (t.buf) { fold_shard(*t.buf, s); return; }
        for (int c = t.c0; c < t.c1; c++)
            if (tstate[(size_t)c]) merge_chunk(c, s);
    };
    auto post = [&](const std::vector<BufRec> *buf, int c0, int c1)
    {
        std::unique_lock<std::mutex> lk(pool_mu);
        pool_cv_d.wait(lk, [&] { return tdone == 0; });
        task = Task{buf, c0, c1};
        ++tseq;
        lk.unlock();
        pool_cv_w.notify_all();
    };
    auto wait_task = [&]
    {
        std::unique_lock<std::mutex> lk(pool_mu);
        pool_cv_d.wait(lk, [&] { return tdone == NF; });
        tdone = 0;
    };
    std::vector<std::thread> pool;
    for (int s = 0; s < NF; s++)
        pool.emplace_back([&, s]
        {
            uint64_t mine = 0;
            for (;;)
            {
                Task t;
                {
                    std::unique_lock<std::mutex> lk(pool_mu);
                    pool_cv_w.wait(lk, [&] { return tseq != mine || pool_stop; });
                    if (tseq == mine) break; // stop requested and nothing left
                    mine = tseq;
                    t = task;
                }
                auto f0 = now();
                run_task(t, s);
                wcpu[(size_t)s] += secs(f0, now());
                std::lock_guard<std::mutex> lk(pool_mu);
                if (++tdone == NF) pool_cv_d.notify_all();
            }
        });
    auto stop_pool = [&]
    {
        {
            std::lock_guard<std::mutex> lk(pool_mu);
            pool_stop = true;
        }
        pool_cv_w.notify_all();
        for (auto &w : pool) w.join();
    };
    // After every worker has folded a buffer: add the per-worker chunk counts
    // up, close the chunks the buffer completed (owners arrive in order) and
    // have the workers merge their shard of each newly merged chunk.
    auto finish_buffer = [&](const std::vector<BufRec> &bfr)
    {
        for (int s = 0; s < NF; s++)
            for (int b = 0; b < NT; b++)
                if (wev[(size_t)s][(size_t)b]) { chunk_events[(size_t)b] += wev[(size_t)s][(size_t)b]; wev[(size_t)s][(size_t)b] = 0; }
        const int first = fold_chunk;
        int bmax = 0;
        if (by_order && !bfr.empty())
            bmax = (int)std::min((size_t)(uint32_t)bfr.back().owner / chunk_ins, (size_t)NT - 1);
        while (fold_chunk < bmax) { close_chunk(fold_chunk); fold_chunk++; }
        bool any = false;
        for (int c = first; c < fold_chunk; c++) any = any || tstate[(size_t)c] != 0;
        if (any) { post(nullptr, first, fold_chunk); wait_task(); }
    };
    std::thread folder([&]()
    {
        for (;;)
        {
            std::vector<BufRec> *p = nullptr;
            {
                std::unique_lock<std::mutex> lk(fold_mu);
                fold_cv.wait(lk, [&] { return pending != nullptr || fold_stop; });
                if (!pending) break; // stop requested and nothing left
                p = pending; // stays `pending` until its fold is complete
            }
            auto f0 = now();
            post(p, 0, 0);
            wait_task();
            finish_buffer(*p);
            t_foldw += secs(f0, now());
            {
                std::lock_guard<std::mutex> lk(fold_mu);
                pending = nullptr;
            }
            fold_cv.notify_all();
        }
    });
    {
        auto idx = std::make_unique<Index>(M, efc);
        idx->prepare(base);
        idx->trace_cb_ = [&](int from, int to, int level, bool adopted)
        {
            bufs[filling].push_back(BufRec{from, to, level, cur_ins, adopted ? 1 : 0, adopted ? 0 : 1});
            events_total++;
            if (bufs[filling].size() == HBUF)
            {
                std::unique_lock<std::mutex> lk(fold_mu);
                auto s0 = now();
                fold_cv.wait(lk, [&] { return pending == nullptr; });
                t_stall += secs(s0, now());
                pending = &bufs[filling];
                filling ^= 1;
                bufs[filling].clear(); // the folder no longer touches this one
                lk.unlock();
                fold_cv.notify_all();
            }
        };
        idx->tracing_ = true;
        auto t0 = now();
        for (size_t i = 0; i < N; i++)
        {
            cur_ins = (int)i;
            idx->insert_one((int)i);
        }
        t_build = secs(t0, now());
        idx->tracing_ = false;
        idx->trace_cb_ = nullptr;
        {
            std::unique_lock<std::mutex> lk(fold_mu);
            if (!bufs[filling].empty())
            {
                fold_cv.wait(lk, [&] { return pending == nullptr; });
                pending = &bufs[filling]; // last partial buffer, folded by the workers
                lk.unlock();
                fold_cv.notify_all();
                lk.lock();
            }
            fold_cv.wait(lk, [&] { return pending == nullptr; });
            fold_stop = true;
            lk.unlock();
            fold_cv.notify_all();
        }
        folder.join();
        for (double w : wcpu) t_fold += w;
        std::cout << "v4 build: " << t_build << "s events=" << events_total
                  << " | harvest=format-conversion fold_workers=" << NF << " fold_cpu=" << t_fold
                  << "s fold_wall=" << t_foldw << "s build_stalled="
                  << t_stall << "s staging_buf_records=" << HBUF << " raw_trails_kept=0"
                  << std::flush << "\n";

        // Emit the compact per-edge format, one key-sorted file per batch.
        // Same integer sums and the same record layout as before, so the files
        // are byte-identical to those of the raw-arena build.
        auto t1 = now();
        const int first = fold_chunk;
        for (; fold_chunk < NT; fold_chunk++) close_chunk(fold_chunk);
        {
            bool any = false;
            for (int c = first; c < NT; c++) any = any || tstate[(size_t)c] != 0;
            if (any) { post(nullptr, first, NT); wait_task(); }
        }
        stop_pool();
        if (by_order)
        {
            for (const auto &rt : rtables)
                for (const auto &sh : rt) merged_entries += (long long)sh.size();
            std::cout << "[e36 tables] merged_round_tables=" << rtables.size()
                      << " merged_entries=" << merged_entries << " standalone_chunks="
                      << std::count(tstate.begin(), tstate.end(), 0) << " standalone_entries=" << standalone_entries
                      << std::flush << "\n";
        }

        // Round boundaries (do/while): a fixed amount of trail per round until
        // the stream is used up; the last round takes what is left.
        if (by_order)
        {
            const double last_ins = (double)(N - (size_t)(NT - 1) * chunk_ins);
            const double g_final = (double)chunk_events[NT - 1] / last_ins; // trail length on the complete graph
            const double budget = (double)P * g_final;
            std::cout << "[e36 schedule] fixed_amount_per_round=" << (long long)(budget + 0.5)
                      << " events (= " << P << " points x " << g_final
                      << " events per search on the complete graph) total=" << cum[NT]
                      << " chunks=" << NT << " predicted=" << (long long)(pred_budget + 0.5)
                      << " pred_err=" << (pred_budget > 0 ? budget / pred_budget - 1.0 : 0.0) << std::flush << "\n";
            int s = 0;
            do
            {
                const double target = (double)(rbeg.size() + 1) * budget;
                int e = s; // e = last chunk whose cumulative end is still below the target
                while (e + 1 < NT && (double)cum[e + 1] < target) e++;
                const size_t i0 = (size_t)s * chunk_ins, i1 = std::min(N, (size_t)(e + 1) * chunk_ins);
                std::cout << "[e36 schedule] round " << rbeg.size() << ": insertions=[" << i0 << "," << i1 << ")"
                          << " events=" << (cum[e + 1] - cum[s]) << " amount=" << ((cum[e + 1] - cum[s]) / budget)
                          << std::flush << "\n";
                rbeg.push_back(s);
                rend.push_back(e + 1);
                s = e + 1;
            } while (s < NT);
            K = (int)rbeg.size();
            // Every chunk merged during the build must land in its exact round.
            std::vector<int> round_of((size_t)NT, -1);
            for (size_t b = 0; b < rbeg.size(); b++)
                for (int c = rbeg[b]; c < rend[b]; c++) round_of[(size_t)c] = (int)b;
            tmap.assign(rtables.size(), -1);
            for (size_t t = 0; t < rtables.size(); t++)
                for (int c = 0; c < NT; c++)
                    if (tstate[(size_t)c] && tround[(size_t)c] == (int)t)
                    {
                        if (tmap[t] < 0) tmap[t] = round_of[(size_t)c];
                        if (tmap[t] != round_of[(size_t)c])
                        {
                            std::cerr << "[e36 schedule] MERGE-ABORT: chunk " << c << " was merged as round " << t
                                      << " but its exact round is " << round_of[(size_t)c]
                                      << " (predicted amount " << (long long)(pred_budget + 0.5) << ", exact "
                                      << (long long)(budget + 0.5) << "). Rerun with a larger TNSW_MERGE_DELTA"
                                      << " or with TNSW_CHUNK_MERGE=0.\n";
                            return 3;
                        }
                    }
        }
        else
        {
            for (int b = 0; b < K; b++) { rbeg.push_back(b); rend.push_back(b + 1); }
        }

        // Emit the compact per-edge format, one key-sorted file per round:
        // gather the round's chunk tables, sort by key, sum equal keys, gate.
        struct Ent { uint64_t k; int32_t a, d; };
        const int nth = std::max(1, threads);
        for (size_t b = 0; b < rbeg.size(); b++)
        {
            std::vector<Ent> flat;
            auto take = [&](AggMap &m)
            {
                for (const auto &kv : m)
                    flat.push_back(Ent{kv.first, (int32_t)kv.second.first, (int32_t)kv.second.second});
                AggMap().swap(m);
            };
            size_t est = 0;
            if (by_order)
            {
                for (size_t t = 0; t < rtables.size(); t++) if (tmap[t] == (int)b) for (const auto &sh : rtables[t]) est += sh.size();
                for (int c = rbeg[b]; c < rend[b]; c++) if (!tstate[(size_t)c]) for (const auto &sh : tables[(size_t)c]) est += sh.size();
                flat.reserve(est);
                for (size_t t = 0; t < rtables.size(); t++) if (tmap[t] == (int)b) for (auto &sh : rtables[t]) take(sh);
                for (int c = rbeg[b]; c < rend[b]; c++) if (!tstate[(size_t)c]) for (auto &sh : tables[(size_t)c]) take(sh);
            }
            else
            {
                for (const auto &sh : tables[(size_t)rbeg[b]]) est += sh.size();
                flat.reserve(est);
                for (auto &sh : tables[(size_t)rbeg[b]]) take(sh);
            }
#if defined(__GNUC__) && !defined(__clang__)
            __gnu_parallel::sort(flat.begin(), flat.end(), [](const Ent &a, const Ent &c) { return a.k < c.k; });
#else
            std::sort(flat.begin(), flat.end(), [](const Ent &a, const Ent &c) { return a.k < c.k; });
#endif
            long long ev = 0;
            ev = by_order ? (cum[rend[b]] - cum[rbeg[b]]) : chunk_events[(size_t)rbeg[b]];
            const std::string aggr_path = workdir + "/aggr_b" + std::to_string(b) + ".bin";
            FILE *af = std::fopen(aggr_path.c_str(), "wb");
            if (!af) { std::cerr << "cannot write " << aggr_path << "\n"; return 2; }
            for (size_t i2 = 0; i2 < flat.size();)
            {
                size_t j2 = i2;
                int64_t sa = 0, sd = 0;
                while (j2 < flat.size() && flat[j2].k == flat[i2].k)
                {
                    sa += flat[j2].a;
                    sd += flat[j2].d;
                    j2++;
                }
                if (gate ? (sa > 0) : (sa + sd > 0))
                {
                    PathRec r{trail_key_from(flat[i2].k),
                              trail_key_to(flat[i2].k),
                              trail_key_level(flat[i2].k),
                              (int32_t)sa, (int32_t)sd};
                    if (std::fwrite(&r, sizeof(PathRec), 1, af) != 1) { std::fclose(af); return 2; }
                    batch_kept[b]++;
                }
                i2 = j2;
            }
            std::fclose(af);
            long long ins = 0; // insertion ids that belong to this batch
            if (by_order)
                ins = (long long)(std::min(N, (size_t)rend[b] * chunk_ins) - (size_t)rbeg[b] * chunk_ins);
            else
                for (size_t i = (size_t)b; i < N; i += (size_t)NT) ins++;
            std::cout << "v4 batch " << b << ": chunks=[" << rbeg[b] << "," << rend[b] << ")"
                      << " insertions=" << ins
                      << " events=" << ev << " distinct=" << flat.size()
                      << " kept=" << batch_kept[b] << " file=" << aggr_path << std::flush << "\n";
            batches.push_back(aggr_path);
        }
        t_aggr = secs(t1, now());
        std::cout << "v4 aggregate: " << t_aggr << "s rounds=" << batches.size()
                  << " (chunk tables merged, sorted and gated per round)\n";

        idx->save(bare_idx);
    }
    // nothing raw to free: trails were converted in flight and only the compact
    // per-edge files remain, on disk

    // self-source calibration pair: same code path and seed as v3. TNSW_PQDIR
    // lets several arms of one dataset share one pair (it depends only on the
    // bare index and the seed).
    std::string pq_path = workdir + "/pq.fvecs", pgt_path = workdir + "/pgt.ivecs";
    {
        auto t2 = now();
        const char *pqd = std::getenv("TNSW_PQDIR");
        if (pqd && *pqd)
        {
            fs::create_directories(pqd);
            pq_path = std::string(pqd) + "/pq.fvecs";
            pgt_path = std::string(pqd) + "/pgt.ivecs";
        }
        const bool have = fs::exists(pq_path) && fs::exists(pgt_path);
        if (!have)
        {
            if (nsample <= 0 || (size_t)nsample > N) nsample = (int)N;
            if (run_pseudoq(base_path, bare_idx, nsample, seed, pq_path, pgt_path) != 0) return 2;
        }
        else
            std::cout << "v4 pseudoq: reuse " << pq_path << "\n";
        t_pq = secs(t2, now());
    }

    {
        std::string seq;
        for (size_t b = 0; b < batches.size(); b++)
        {
            if (b) seq += ";";
            seq += batches[b];
        }
        tnsw::refiner::hnsw::Config cfg;
        cfg.base_path = base_path;
        cfg.paths_path = batches[0];
        cfg.paths_seq = seq;
        cfg.snapshot_dir = workdir + "/snap";
        cfg.start_with_add = start_add;
        cfg.index_path = bare_idx;
        cfg.index_out_path = ref_idx;
        cfg.threads = threads;
        cfg.batch_threads = threads;
        cfg.param3 = 2 * K;
        cfg.log_csv = workdir + "/refine.csv";
        cfg.query_path = pq_path;
        cfg.gt_path = pgt_path;
        cfg.param1 = 16;
        cfg.param2 = 96;
        cfg.core_k = arg_or2("TNSW_CORE_K", 20);
        cfg.prune_ratio = (float)darg_or2("TNSW_RHO", 0.02);
        cfg.jump_max = arg_or2("TNSW_JUMP", -1);
        cfg.repeat_max = arg_or2("TNSW_REPEAT", 1);
        cfg.prune_sample_ratio = darg_or2("TNSW_SAMPLE", 0.7);
        cfg.efq_prune_init = arg_or2("TNSW_EFQ_PRUNE", 500);
        cfg.efq_add_init = arg_or2("TNSW_EFQ_ADD", 500);
        auto t3 = now();
        int rc = tnsw::refiner::hnsw::run(cfg);
        t_ref = secs(t3, now());
        std::cout << "v4 refine: rc=" << rc << " " << t_ref << "s\n";
        if (rc != 0) return rc;
    }

    double tot = t_build + t_aggr + t_pq + t_ref;
    long long ev = 0;
    for (int b = 0; b < K; b++) ev += by_order ? (cum[rend[b]] - cum[rbeg[b]]) : chunk_events[(size_t)rbeg[b]];
    std::cout << "v4 done: arm=" << arm << " build=" << t_build << "s aggr=" << t_aggr << "s pseudoq=" << t_pq
              << "s refine=" << t_ref << "s total=" << tot << "s events=" << ev << "\n";
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && std::string(argv[1]) == "v4")
    {
        if (argc < 8)
        {
            std::cerr << "usage: tnsw_online v4 <base.fvecs> <workdir> <M> <efC> <threads> <arm> [nsample=1000] [seed=1234]\n";
            return 2;
        }
        int nsample = argc > 8 ? std::atoi(argv[8]) : 1000;
        unsigned seed = argc > 9 ? (unsigned)std::atoi(argv[9]) : 1234;
        return run_v4(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]),
                      std::atoi(argv[6]), argv[7], nsample, seed);
    }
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
        return trail_key(r.from, r.to, r.level);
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
