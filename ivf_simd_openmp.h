// ivf_simd_openmp.h
#pragma once

#include <vector>
#include <queue>
#include <algorithm>
#include <cstdint>
#include <omp.h>
#include "simd8_neon.h"

// 假设 IVFIndex 已在外部定义（例如 ivf_simd.h）
// 如果未定义，请取消注释下面的结构体（或包含 ivf_simd.h）
/*
struct IVFIndex {
    std::vector<float> centroids;
    std::vector<std::vector<uint32_t>> inverted_lists;
    size_t nlist;
    size_t dim;
};
*/

inline std::priority_queue<std::pair<float, uint32_t>>
ivf_search_parallel_openmp(const IVFIndex& index, const float* base, const float* query,
                           size_t k, size_t nprobe, size_t p, int num_threads) {
    size_t dim = index.dim;
    size_t nlist = index.nlist;

    // 1. 粗排：计算 query 到所有簇中心的距离（串行，计算量小）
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

    // 收集选中的簇索引
    std::vector<size_t> selected_clusters(nprobe);
    for (size_t i = 0; i < nprobe; ++i) {
        selected_clusters[i] = cent_dist[i].second;
    }

    // 2. 并行精排：使用 OpenMP 将选中的簇分块给各线程
    omp_set_num_threads(num_threads);
    std::vector<std::vector<std::pair<float, uint32_t>>> local_results(num_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        using Pair = std::pair<float, uint32_t>;
        auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
        std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);

        // 循环划分簇：每个线程处理 selected_clusters 中索引 % num_threads == tid 的簇
        for (size_t i = 0; i < nprobe; ++i) {
            if (i % num_threads != (size_t)tid) continue;
            size_t c = selected_clusters[i];
            for (uint32_t idx : index.inverted_lists[c]) {
                const float* vec = base + idx * dim;
                float dist = InnerProductSIMD(query, vec, dim);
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

    // 3. 合并所有局部结果
    std::priority_queue<std::pair<float, uint32_t>> global_heap;
    for (const auto& vec : local_results) {
        for (const auto& item : vec) {
            if (global_heap.size() < k) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.push(item);
                global_heap.pop();
            }
        }
    }
    return global_heap;
}