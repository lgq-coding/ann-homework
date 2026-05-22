// pq_simd_openmp.h
#pragma once
#include <queue>
#include <vector>
#include <algorithm>
#include <omp.h>
#include "pq_simd.h"   // 包含已有的全局变量和函数声明

// 并行构建 LUT（按 centroid 分块，利用 OpenMP 循环并行）
inline void build_lut_parallel_openmp(const float* query, float* lut, int num_threads) {
    int total_centroids = PQ_M * PQ_N_CENT;  // 1024
    int sub_dim = PQ_D_SUB;
    int n_cent = PQ_N_CENT;
    float* codebook = pq_codebook; // SoA 格式

    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int cid = 0; cid < total_centroids; ++cid) {
        int m = cid / n_cent;
        int k = cid % n_cent;
        const float* q_sub = query + m * sub_dim;
        const float* cent = codebook + m * n_cent * sub_dim + k; // SoA: 第 k 个中心的起始
        float ip = 0.0f;
        for (int d = 0; d < sub_dim; ++d) {
            ip += q_sub[d] * cent[d * n_cent];
        }
        lut[cid] = ip;   // cid = m * n_cent + k
    }
}

// 并行查表累加（base 分块），每个线程维护局部小顶堆，最后合并
inline std::vector<uint32_t> pq_scan_parallel_openmp(const uint8_t* base_codes, const float* lut,
                                                     size_t base_number, size_t p, int num_threads) {
    int M = PQ_M;
    int n_cent = PQ_N_CENT;
    // 存储每个线程的局部结果（内积, 索引），按内积降序
    std::vector<std::vector<std::pair<float, uint32_t>>> local_results(num_threads);

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        using Pair = std::pair<float, uint32_t>;
        auto cmp = [](const Pair& a, const Pair& b) { return a.first > b.first; }; // 小顶堆
        std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> local_heap(cmp);

        #pragma omp for schedule(static)
        for (size_t i = 0; i < base_number; ++i) {
            const uint8_t* code = base_codes + i * M;
            float ip = 0.0f;
            for (int m = 0; m < M; ++m) {
                ip += lut[m * n_cent + code[m]];
            }
            if (local_heap.size() < p) {
                local_heap.emplace(ip, i);
            } else if (ip > local_heap.top().first) {
                local_heap.emplace(ip, i);
                local_heap.pop();
            }
        }

        // 转存并降序排列
        std::vector<Pair> local_vec;
        local_vec.reserve(local_heap.size());
        while (!local_heap.empty()) {
            local_vec.push_back(local_heap.top());
            local_heap.pop();
        }
        // 小顶堆 pop 出的是升序，反转得到降序
        std::reverse(local_vec.begin(), local_vec.end());
        local_results[tid] = std::move(local_vec);
    }

    // 合并所有线程的候选，使用全局小顶堆选出内积最大的 p 个
    using Pair = std::pair<float, uint32_t>;
    auto cmp_global = [](const Pair& a, const Pair& b) { return a.first > b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp_global)> global_heap(cmp_global);
    for (auto& vec : local_results) {
        for (auto& item : vec) {
            if (global_heap.size() < p) {
                global_heap.push(item);
            } else if (item.first > global_heap.top().first) {
                global_heap.pop();
                global_heap.push(item);
            }
        }
    }

    // 提取候选索引（降序，但不要求顺序，返回即可）
    std::vector<uint32_t> candidates;
    candidates.reserve(global_heap.size());
    while (!global_heap.empty()) {
        candidates.push_back(global_heap.top().second);
        global_heap.pop();
    }
    // 注意：此时 candidates 内积从大到小顺序（因为小顶堆 pop 出最小，反转后才是降序，这里不反转也没关系）
    return candidates;
}

// 主函数：并行 PQ 搜索（OpenMP）
inline std::priority_queue<std::pair<float, uint32_t>>
pq_search_parallel_openmp(float* base, const float* query, size_t base_number,
                          size_t vecdim, size_t k, size_t p, int num_threads) {
    if (!pq_built) return {};

    // 1. 构建 LUT（并行）
    std::vector<float> lut(PQ_M * PQ_N_CENT);
    build_lut_parallel_openmp(query, lut.data(), num_threads);

    // 2. 查表累加，获取候选索引（并行）
    std::vector<uint32_t> candidates = pq_scan_parallel_openmp(pq_codes, lut.data(), base_number, p, num_threads);

    // 3. 精排：精确计算距离（串行，但候选数量已经缩小到 p，一般 p 不大）
    std::priority_queue<std::pair<float, uint32_t>> final_queue;
    for (uint32_t idx : candidates) {
        float dist = SQInnerProductSIMD(base + idx * vecdim, query, vecdim);
        if (final_queue.size() < k) {
            final_queue.push({dist, idx});
        } else if (dist < final_queue.top().first) {
            final_queue.push({dist, idx});
            final_queue.pop();
        }
    }
    return final_queue;
}