// ivf_pq_simd_openmp.h
#pragma once

#include <vector>
#include <queue>
#include <algorithm>
#include <cstdint>
#include <omp.h>
#include "simd8_neon.h"
#include "pq_simd.h"          // 提供 pq_codebook, pq_codes, PQ_M, PQ_N_CENT, PQ_D_SUB
#include "ivf_pq_simd.h"      // 提供 IVFPQIndex, build_lut_ivfpq, pq_adc_distance

// IVF-PQ 并行搜索（OpenMP 版本）
// 参数与串行 ivfpq_search 相同，增加 num_threads
inline std::priority_queue<std::pair<float, uint32_t>>
ivfpq_search_parallel_openmp(const IVFPQIndex& index, const float* base, const float* query,
                             size_t k, size_t nprobe, size_t p, int num_threads) {
    size_t dim = index.dim;
    size_t nlist = index.nlist;

    // 1. 粗排（串行，开销小）
    std::vector<std::pair<float, size_t>> cent_dist(nlist);
    for (size_t c = 0; c < nlist; ++c) {
        const float* cent = index.centroids.data() + c * dim;
        float dist = InnerProductSIMD(query, cent, dim);
        cent_dist[c] = {dist, c};
    }
    std::partial_sort(cent_dist.begin(), cent_dist.begin() + nprobe, cent_dist.end(),
                      [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                          return a.first < b.first;
                      });

    std::vector<size_t> selected_clusters(nprobe);
    for (size_t i = 0; i < nprobe; ++i) {
        selected_clusters[i] = cent_dist[i].second;
    }

    // 2. 构建全局 LUT（串行）
    std::vector<float> lut(PQ_M * PQ_N_CENT);
    build_lut_ivfpq(query, lut.data());

    // 3. OpenMP 并行扫描：每个线程处理一部分簇，维护局部大顶堆
    omp_set_num_threads(num_threads);
    std::vector<std::vector<std::pair<float, uint32_t>>> local_results(num_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        using Pair = std::pair<float, uint32_t>;
        auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; }; // 大顶堆
        std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);

        // 循环分配簇（轮询方式，保证每个线程处理大致相等数量的簇）
        for (size_t i = tid; i < nprobe; i += nth) {
            size_t c = selected_clusters[i];
            for (uint32_t idx : index.inverted_lists[c]) {
                const uint8_t* code = pq_codes + idx * PQ_M;
                float ip = 0.0f;
                for (int m = 0; m < PQ_M; ++m) {
                    ip += lut[m * PQ_N_CENT + code[m]];
                }
                float dist = 1.0f - ip;
                if (heap.size() < p) {
                    heap.push({dist, idx});
                } else if (dist < heap.top().first) {
                    heap.push({dist, idx});
                    heap.pop();
                }
            }
        }

        // 转存为升序
        std::vector<Pair> local_vec;
        local_vec.reserve(heap.size());
        while (!heap.empty()) {
            local_vec.push_back(heap.top());
            heap.pop();
        }
        std::reverse(local_vec.begin(), local_vec.end());
        local_results[tid] = std::move(local_vec);
    }

    // 4. 合并所有线程的局部候选，选出全局距离最小的 p 个
    using Pair = std::pair<float, uint32_t>;
    auto cmp_global = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp_global)> global_heap(cmp_global);

    for (const auto& vec : local_results) {
        for (const auto& item : vec) {
            if (global_heap.size() < p) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.push(item);
                global_heap.pop();
            }
        }
    }

    // 5. 收集候选索引
    std::vector<uint32_t> candidates;
    candidates.reserve(global_heap.size());
    while (!global_heap.empty()) {
        candidates.push_back(global_heap.top().second);
        global_heap.pop();
    }

    // 6. 精排（串行）
    std::priority_queue<std::pair<float, uint32_t>> final_heap;
    for (uint32_t idx : candidates) {
        const float* vec = base + idx * dim;
        float dist = InnerProductSIMD(query, vec, dim);
        if (final_heap.size() < k) {
            final_heap.push({dist, idx});
        } else if (dist < final_heap.top().first) {
            final_heap.push({dist, idx});
            final_heap.pop();
        }
    }
    return final_heap;
}