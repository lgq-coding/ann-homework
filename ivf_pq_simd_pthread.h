// ivf_pq_simd_pthread.h
#pragma once

#include <pthread.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "simd8_neon.h"
#include "pq_simd.h"          // 提供 pq_codebook, pq_codes, PQ_M, PQ_N_CENT, PQ_D_SUB
#include "ivf_pq_simd.h"      // 提供 IVFPQIndex, build_lut_ivfpq, pq_adc_distance

// 线程参数：负责一部分簇的精排扫描
struct IVFPQScanParam {
    const IVFPQIndex* index;
    const float* base;                     // 原始向量（本阶段未使用，保留一致）
    const float* query;                    // 查询向量（未使用，保留）
    const std::vector<float>* lut;         // 全局 LUT（内积表）
    size_t p;                              // 每个线程保留的候选数
    const std::vector<size_t>* cluster_ids; // 本线程负责的簇索引列表
    std::vector<std::pair<float, uint32_t>>* local_result; // 输出升序（距离小→大）
};

void* ivfpq_scan_worker(void* arg) {
    IVFPQScanParam* param = (IVFPQScanParam*)arg;
    const IVFPQIndex* index = param->index;
    const std::vector<float>* lut = param->lut;
    size_t p = param->p;
    int M = PQ_M;
    int n_cent = PQ_N_CENT;

    using Pair = std::pair<float, uint32_t>;
    // 大顶堆：保留距离最小的 p 个（堆顶是其中最大的距离）
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);

    for (size_t cid : *(param->cluster_ids)) {
        for (uint32_t idx : index->inverted_lists[cid]) {
            const uint8_t* code = pq_codes + idx * M;
            float ip = 0.0f;
            for (int m = 0; m < M; ++m) {
                ip += (*lut)[m * n_cent + code[m]];
            }
            float dist = 1.0f - ip;   // 距离（越小越近）
            if (heap.size() < p) {
                heap.push({dist, idx});
            } else if (dist < heap.top().first) {
                heap.push({dist, idx});
                heap.pop();
            }
        }
    }

    // 转存为升序（距离从小到大）
    param->local_result->clear();
    param->local_result->reserve(heap.size());
    while (!heap.empty()) {
        param->local_result->push_back(heap.top());
        heap.pop();
    }
    std::reverse(param->local_result->begin(), param->local_result->end());
    return nullptr;
}

// 并行 IVF-PQ 搜索（方法一）
inline std::priority_queue<std::pair<float, uint32_t>>
ivfpq_search_parallel_pthread(const IVFPQIndex& index, const float* base, const float* query,
                              size_t k, size_t nprobe, size_t p, int num_threads) {
    size_t dim = index.dim;
    size_t nlist = index.nlist;

    // 1. 粗排（与串行完全相同）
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

    // 2. 构建全局 LUT（与串行完全相同）
    std::vector<float> lut(PQ_M * PQ_N_CENT);
    build_lut_ivfpq(query, lut.data());

    // 3. 将选中的簇分配给多个线程（轮询分配，保证单线程时全部分配给线程0）
    std::vector<std::vector<size_t>> thread_clusters(num_threads);
    for (size_t i = 0; i < nprobe; ++i) {
        thread_clusters[i % num_threads].push_back(selected_clusters[i]);
    }

    // 4. 并行扫描
    std::vector<IVFPQScanParam> params(num_threads);
    std::vector<std::vector<std::pair<float, uint32_t>>> local_results(num_threads);
    std::vector<pthread_t> threads(num_threads);

    for (int t = 0; t < num_threads; ++t) {
        params[t] = {&index, base, query, &lut, p, &thread_clusters[t], &local_results[t]};
        pthread_create(&threads[t], nullptr, ivfpq_scan_worker, &params[t]);
    }
    for (int t = 0; t < num_threads; ++t) {
        pthread_join(threads[t], nullptr);
    }

    // 5. 合并所有线程的局部候选，选出全局距离最小的 p 个（关键：堆大小限制为 p，不是 k）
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

    // 6. 收集候选索引（数量为 min(p, 总候选数)）
    std::vector<uint32_t> candidates;
    candidates.reserve(global_heap.size());
    while (!global_heap.empty()) {
        candidates.push_back(global_heap.top().second);
        global_heap.pop();
    }

    // 7. 精排：与串行完全相同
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