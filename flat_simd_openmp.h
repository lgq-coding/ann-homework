#ifndef FLAT_SIMD_OPENMP_H
#define FLAT_SIMD_OPENMP_H

#include <queue>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <omp.h>
#include "simd8_neon.h"   

std::priority_queue<std::pair<float, uint32_t>> flat_search_parallel_openmp(
    float* base, float* query, size_t base_number, size_t vecdim,
    size_t k, size_t p, int num_threads) {

    if (p < k) p = k;
    omp_set_num_threads(num_threads);

    // 存储每个线程的局部结果（升序排列，距离从小到大）
    std::vector<std::vector<std::pair<float, uint32_t>>> local_results(num_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        using Pair = std::pair<float, uint32_t>;
        // 大顶堆，保留距离最小的 p 个（堆顶是这 p 个中距离最大的）
        auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
        std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> local_heap(cmp);

        #pragma omp for schedule(static)  // 均匀划分 base 向量
        for (size_t i = 0; i < base_number; ++i) {
            float dis = InnerProductSIMD(base + i * vecdim, query, vecdim);
            if (local_heap.size() < p) {
                local_heap.emplace(dis, i);
            } else if (dis < local_heap.top().first) {
                local_heap.emplace(dis, i);
                local_heap.pop();
            }
        }

        // 转存为升序 vector
        std::vector<Pair> local_vec;
        local_vec.reserve(local_heap.size());
        while (!local_heap.empty()) {
            local_vec.push_back(local_heap.top());
            local_heap.pop();
        }
        std::reverse(local_vec.begin(), local_vec.end());
        local_results[tid] = std::move(local_vec);
    }

    // 合并：使用默认大顶堆（堆顶是当前堆中的最大值）
    std::priority_queue<std::pair<float, uint32_t>> global_heap;

    for (auto& vec : local_results) {
        for (auto& item : vec) {
            if (global_heap.size() < k) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.pop();
                global_heap.push(item);
            }
        }
    }

    return global_heap;
}

#endif // FLAT_SIMD_OPENMP_H