// pq_simd_pthread.h
#pragma once
#include <pthread.h>
#include <queue>
#include <vector>
#include <algorithm>
#include "pq_simd.h"   // 包含已有的全局变量和函数声明

// ===================== 线程参数结构体 =====================

// LUT 构建线程参数
struct LUTBuildParam {
    const float* query;          // 查询向量
    float* lut;                  // 输出 LUT (M * 256)
    int start_cid;               // 起始 centroid 索引 (0 到 M*256-1)
    int end_cid;                 // 结束 centroid 索引 (不包含)
};

// 查表累加线程参数
struct PQScanParam {
    const uint8_t* base_codes;   // 全局编码
    const float* lut;            // 已构建的 LUT
    size_t base_number;          // base 向量总数
    size_t start_idx;            // 起始 base 索引
    size_t end_idx;              // 结束 base 索引 (不包含)
    size_t p;                    // 每个线程保留的候选数
    std::vector<std::pair<float, uint32_t>>* local_result; // 输出局部候选 (内积, 索引)，按内积降序
};

// ===================== LUT 构建工作线程 =====================

void* build_lut_worker(void* arg) {
    LUTBuildParam* p = (LUTBuildParam*)arg;
    const float* query = p->query;
    float* lut = p->lut;
    int M = PQ_M;
    int sub_dim = PQ_D_SUB;
    int n_cent_per_sub = PQ_N_CENT;

    // 预先将码本转为 SoA 格式（已在 pq_simd.h 中完成）
    float* codebook = pq_codebook; // SoA: [M][sub_dim][256]

    for (int cid = p->start_cid; cid < p->end_cid; ++cid) {
        int m = cid / n_cent_per_sub;          // 子空间索引
        int k = cid % n_cent_per_sub;          // 中心索引
        const float* q_sub = query + m * sub_dim;
        // SoA 格式下，第 m 个子空间、第 k 个中心的起始地址
        const float* cent = codebook + m * n_cent_per_sub * sub_dim + k;
        // 计算内积：逐个维度累加（可以使用 SIMD，这里简单循环）
        float ip = 0.0f;
        for (int d = 0; d < sub_dim; ++d) {
            ip += q_sub[d] * cent[d * n_cent_per_sub];
        }
        lut[m * n_cent_per_sub + k] = ip;
    }
    return nullptr;
}

// ===================== 查表累加工作线程 =====================

void* pq_scan_worker(void* arg) {
    PQScanParam* p = (PQScanParam*)arg;
    int M = PQ_M;
    int n_cent = PQ_N_CENT;
    const uint8_t* codes = p->base_codes;
    const float* lut = p->lut;
    size_t p_val = p->p;

    // 小顶堆，保留内积最大的 p_val 个（堆顶是当前 p 个中最小的内积）
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first > b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> local_heap(cmp);

    for (size_t i = p->start_idx; i < p->end_idx; ++i) {
        const uint8_t* code = codes + i * M;
        // 查表累加内积
        float ip = 0.0f;
        for (int m = 0; m < M; ++m) {
            ip += lut[m * n_cent + code[m]];
        }
        if (local_heap.size() < p_val) {
            local_heap.emplace(ip, i);
        } else if (ip > local_heap.top().first) {
            local_heap.emplace(ip, i);
            local_heap.pop();
        }
    }

    // 转存局部结果并降序排列（内积从大到小）
    p->local_result->clear();
    p->local_result->reserve(local_heap.size());
    while (!local_heap.empty()) {
        p->local_result->push_back(local_heap.top());
        local_heap.pop();
    }
    // 当前是升序（小顶堆 pop 出从小到大），反转得到降序
    std::reverse(p->local_result->begin(), p->local_result->end());
    return nullptr;
}

// ===================== 主函数：并行 PQ 搜索 =====================

std::priority_queue<std::pair<float, uint32_t>>
pq_search_parallel_pthread(float* base, const float* query, size_t base_number,
                           size_t vecdim, size_t k, size_t p, int num_threads) {
    if (!pq_built) return {};

    // 1. 并行构建 LUT (按 centroid 分块)
    int total_centroids = PQ_M * PQ_N_CENT;  // = 4 * 256 = 1024
    std::vector<float> lut(total_centroids);
    std::vector<pthread_t> lut_threads(num_threads);
    std::vector<LUTBuildParam> lut_params(num_threads);
    int chunk = (total_centroids + num_threads - 1) / num_threads;
    for (int t = 0; t < num_threads; ++t) {
        lut_params[t] = {
            query,
            lut.data(),
            t * chunk,
            std::min((t+1) * chunk, total_centroids)
        };
        pthread_create(&lut_threads[t], nullptr, build_lut_worker, &lut_params[t]);
    }
    for (int t = 0; t < num_threads; ++t) {
        pthread_join(lut_threads[t], nullptr);
    }

    // 2. 并行查表累加 (base 分块)
    std::vector<PQScanParam> scan_params(num_threads);
    std::vector<std::vector<std::pair<float, uint32_t>>> local_results(num_threads);
    std::vector<pthread_t> scan_threads(num_threads);
    size_t chunk_base = (base_number + num_threads - 1) / num_threads;
    for (int t = 0; t < num_threads; ++t) {
        scan_params[t] = {
            pq_codes,
            lut.data(),
            base_number,
            t * chunk_base,
            std::min((t+1) * chunk_base, base_number),
            p,
            &local_results[t]
        };
        pthread_create(&scan_threads[t], nullptr, pq_scan_worker, &scan_params[t]);
    }
    for (int t = 0; t < num_threads; ++t) {
        pthread_join(scan_threads[t], nullptr);
    }

    // 3. 合并所有线程的局部候选，选出全局内积最大的 p 个
    // 使用小顶堆合并 (堆顶是最小的内积)
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first > b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> global_heap(cmp);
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

    // 收集候选索引 (全局内积最大的 p 个，按内积升序)
    std::vector<uint32_t> candidates;
    candidates.reserve(global_heap.size());
    while (!global_heap.empty()) {
        candidates.push_back(global_heap.top().second);
        global_heap.pop();
    }
    // 候选索引目前是内积升序（小顶堆 pop 出最小），但精排阶段不需要顺序，可以反转或不反转
    // 为了后续精排方便，不反转也可以

    // 4. 精排：精确计算距离（使用 SQInnerProductSIMD），选出 top-k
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