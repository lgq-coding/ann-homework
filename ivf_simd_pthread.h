// ivf_simd_pthread.h
#pragma once

#include <pthread.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstdint>
#include <cstring>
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

struct IVFSearchParam {
    const IVFIndex* index;
    const float* base;
    const float* query;
    size_t k;                 // 最终需要的 top-k
    size_t p;                 // 每个线程保留的局部候选数
    const std::vector<size_t>* cluster_ids;
    std::vector<std::pair<float, uint32_t>>* local_result;
};

void* ivf_search_worker(void* arg) {
    IVFSearchParam* param = (IVFSearchParam*)arg;
    const IVFIndex* index = param->index;
    const float* base = param->base;
    const float* query = param->query;
    size_t p = param->p;
    size_t dim = index->dim;

    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);

    for (size_t cid : *(param->cluster_ids)) {
        for (uint32_t idx : index->inverted_lists[cid]) {
            const float* vec = base + idx * dim;
            float dist = InnerProductSIMD(query, vec, dim);   // 距离，越小越近
            if (heap.size() < p) {
                heap.push({dist, idx});
            } else if (dist < heap.top().first) {
                heap.push({dist, idx});
                heap.pop();
            }
        }
    }

    param->local_result->clear();
    param->local_result->reserve(heap.size());
    while (!heap.empty()) {
        param->local_result->push_back(heap.top());
        heap.pop();
    }
    // 大顶堆 pop 出来是降序，反转得到升序
    std::reverse(param->local_result->begin(), param->local_result->end());
    return nullptr;
}

inline std::priority_queue<std::pair<float, uint32_t>>
ivf_search_parallel_pthread(const IVFIndex& index, const float* base, const float* query,
                            size_t k, size_t nprobe, size_t p, int num_threads) {
    size_t dim = index.dim;
    size_t nlist = index.nlist;

    // 粗排：计算 query 到所有簇中心的距离（距离 = 1 - 内积）
    std::vector<std::pair<float, size_t>> cent_dist(nlist);
    for (size_t c = 0; c < nlist; ++c) {
        const float* cent = index.centroids.data() + c * dim;
        float dist = InnerProductSIMD(query, cent, dim);
        cent_dist[c] = {dist, c};
    }

    // 按距离升序，选出前 nprobe 个最近的簇（显式类型，兼容 C++11）
    std::partial_sort(cent_dist.begin(), cent_dist.begin() + nprobe, cent_dist.end(),
                      [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                          return a.first < b.first;
                      });

    // 收集选中的簇索引
    std::vector<size_t> selected_clusters(nprobe);
    for (size_t i = 0; i < nprobe; ++i) {
        selected_clusters[i] = cent_dist[i].second;
    }

    // 将选中的簇分配给线程（轮询分配）
    std::vector<std::vector<size_t>> thread_clusters(num_threads);
    for (size_t i = 0; i < nprobe; ++i) {
        thread_clusters[i % num_threads].push_back(selected_clusters[i]);
    }

    // 创建工作线程进行精排
    std::vector<IVFSearchParam> params(num_threads);
    std::vector<std::vector<std::pair<float, uint32_t>>> local_results(num_threads);
    std::vector<pthread_t> threads(num_threads);

    for (int t = 0; t < num_threads; ++t) {
        params[t] = {&index, base, query, k, p, &thread_clusters[t], &local_results[t]};
        pthread_create(&threads[t], nullptr, ivf_search_worker, &params[t]);
    }
    for (int t = 0; t < num_threads; ++t) {
        pthread_join(threads[t], nullptr);
    }

    // 合并所有线程的局部候选，选出全局最小的 k 个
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