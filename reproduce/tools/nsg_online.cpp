#include <graph/nsg.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using Index = anns::graph::NSG<float, anns::metrics::euclidean>;

static int run_build(const std::string &base_path, const std::string &idx_path,
                     int R, int Lc, int threads)
{
    anns::DataSetWrapper<float> base(base_path);
    Index index(R, Lc);
    index.set_num_threads(threads);
    auto t0 = std::chrono::steady_clock::now();
    index.build(base);
    auto t1 = std::chrono::steady_clock::now();
    index.save(idx_path);
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "build: N=" << base.num_ << " dim=" << base.dim_
              << " R=" << R << " Lc=" << Lc << " time=" << dt << "s\n";
    return 0;
}

static int run_eval(const std::string &base_path, const std::string &idx_path,
                    const std::string &query_path, const std::string &gt_path,
                    const std::string &efs_str)
{
    anns::DataSetWrapper<float> base(base_path);
    anns::DataSetWrapper<float> query(query_path);
    anns::DataSetWrapper<int> gt(gt_path);
    const size_t dgt = gt.dim_;
    const size_t kmax = 100;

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

    auto idx = std::make_unique<Index>(base, idx_path);
    idx->set_num_threads(1);

    std::cout << "eval: nq=" << query.num_ << " ef_list=" << efs_str << " dgt=" << dgt << "\n";
    for (size_t ef : efs)
    {
        auto t0 = std::chrono::steady_clock::now();
        auto [dis, knn] = idx->search(query, kmax, ef);
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        size_t h1 = 0, h10 = 0, h100 = 0;
        for (size_t i = 0; i < query.num_; i++)
        {
            std::vector<std::pair<float, int>> r(kmax);
            for (size_t j = 0; j < kmax; j++)
                r[j] = {dis[i * kmax + j], knn[i * kmax + j]};
            std::sort(r.begin(), r.end());

            if (r[0].second == gt.base_[i * dgt + 0]) h1++;

            for (int j = 0; j < 10; j++)
            {
                int g = gt.base_[i * dgt + j];
                for (int jj = 0; jj < 10; jj++)
                    if (r[jj].second == g) { h10++; break; }
            }
            for (int j = 0; j < 100; j++)
            {
                int g = gt.base_[i * dgt + j];
                for (int jj = 0; jj < 100; jj++)
                    if (r[jj].second == g) { h100++; break; }
            }
        }
        double r1 = (double)h1 / query.num_;
        double r10 = (double)h10 / (query.num_ * 10);
        double r100 = (double)h100 / (query.num_ * 100);
        std::cout << "ef=" << ef << " recall@10=" << r10 << " recall@1=" << r1
                  << " recall@100=" << r100 << " qps=" << (query.num_ / dt)
                  << " t=" << dt << "s\n";
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && std::string(argv[1]) == "build")
    {
        if (argc < 7)
        {
            std::cerr << "usage: nsg_online build <base.fvecs> <out.idx> <R> <Lc> <threads>\n";
            return 2;
        }
        return run_build(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]), std::atoi(argv[6]));
    }
    if (argc > 1 && std::string(argv[1]) == "eval")
    {
        if (argc < 7)
        {
            std::cerr << "usage: nsg_online eval <base.fvecs> <idx> <query.fvecs> <gt.ivecs> <ef,ef,...>\n";
            return 2;
        }
        return run_eval(argv[2], argv[3], argv[4], argv[5], argv[6]);
    }
    std::cerr << "usage: nsg_online build|eval ...\n";
    return 2;
}
