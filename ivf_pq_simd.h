// ivf_pq_simd.h
#pragma once

#include <vector>
#include <queue>
#include <algorithm>
#include <cstdint>
#include <random>
#include <cstring>
#include <limits>
#include "simd8_neon.h"

// 假设全局 PQ 参数和变量已在 pq_simd.h 中定义
// 如果尚未包含，请取消注释以下声明（实际使用时只需包含 pq_simd.h）
/*
extern float* pq_codebook;             // M * 256 * sub_dim (SoA格式)
extern uint8_t* pq_codes;              // base_num * M
static const int PQ_M = 4;
static const int PQ_N_CENT = 256;
static const int PQ_D_SUB = 24;
*/

// IVF-PQ 索引结构
struct IVFPQIndex {
    std::vector<float> centroids;          // nlist * dim
    std::vector<std::vector<uint32_t>> inverted_lists; // 每个簇的向量索引
    size_t nlist;
    size_t dim;
};

// 构建 IVF-PQ 索引（使用原始向量进行聚类，构建倒排列表）
inline IVFPQIndex build_ivfpq_index(const float* base, size_t base_num, size_t dim, size_t nlist, int max_iter = 20) {
    IVFPQIndex index;
    index.nlist = nlist;
    index.dim = dim;
    index.centroids.resize(nlist * dim);
    index.inverted_lists.resize(nlist);

    // 随机初始化簇中心
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<size_t> dis(0, base_num - 1);
    for (size_t i = 0; i < nlist; ++i) {
        size_t idx = dis(gen);
        std::memcpy(index.centroids.data() + i * dim, base + idx * dim, dim * sizeof(float));
    }

    std::vector<size_t> assignments(base_num);
    std::vector<size_t> cluster_sizes(nlist, 0);
    std::vector<float> new_centroids(nlist * dim, 0.0f);

    for (int iter = 0; iter < max_iter; ++iter) {
        // 分配每个向量到最近的簇中心（距离 = 1-内积）
        for (size_t i = 0; i < base_num; ++i) {
            const float* vec = base + i * dim;
            float best_dist = std::numeric_limits<float>::max();
            size_t best_cluster = 0;
            for (size_t c = 0; c < nlist; ++c) {
                const float* cent = index.centroids.data() + c * dim;
                float dist = InnerProductSIMD(vec, cent, dim);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_cluster = c;
                }
            }
            assignments[i] = best_cluster;
        }

        // 重置累积器
        std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);
        std::fill(cluster_sizes.begin(), cluster_sizes.end(), 0);

        // 累加向量和
        for (size_t i = 0; i < base_num; ++i) {
            size_t c = assignments[i];
            const float* vec = base + i * dim;
            float* cent_acc = new_centroids.data() + c * dim;
            for (size_t d = 0; d < dim; ++d) {
                cent_acc[d] += vec[d];
            }
            cluster_sizes[c]++;
        }

        // 计算新中心
        for (size_t c = 0; c < nlist; ++c) {
            if (cluster_sizes[c] == 0) continue;
            float* cent = index.centroids.data() + c * dim;
            float* acc = new_centroids.data() + c * dim;
            for (size_t d = 0; d < dim; ++d) {
                cent[d] = acc[d] / cluster_sizes[c];
            }
        }
    }

    // 构建倒排列表（存储向量索引）
    for (size_t i = 0; i < base_num; ++i) {
        size_t c = assignments[i];
        index.inverted_lists[c].push_back(static_cast<uint32_t>(i));
    }

    return index;
}

// 构建 LUT（查询向量到各子空间中心的距离表，ADC方式）
inline void build_lut_ivfpq(const float* query, float* lut) {
    int M = PQ_M;
    int sub_dim = PQ_D_SUB;
    int n_cent = PQ_N_CENT;
    // 码本已经是 SoA 格式: [M][sub_dim][256]
    float* codebook = pq_codebook;
    for (int m = 0; m < M; ++m) {
        const float* q_sub = query + m * sub_dim;
        const float* soa = codebook + m * n_cent * sub_dim;
        float* lut_m = lut + m * n_cent;
        // 每次计算 8 个中心，使用 SIMD
        for (int c = 0; c < n_cent; c += 8) {
            // compute_ip_8_centroids 需要实现，这里简化：直接逐个计算
            for (int k = 0; k < 8 && c + k < n_cent; ++k) {
                float ip = 0.0f;
                const float* cent = soa + (c + k); // SoA: 第 (c+k) 个中心的所有维度连续
                for (int d = 0; d < sub_dim; ++d) {
                    ip += q_sub[d] * cent[d * n_cent];
                }
                lut_m[c + k] = ip;   // 存储内积，距离 = 1-ip 待后续转换
            }
        }
    }
}

// 根据 PQ codes 和 LUT 计算近似距离（ADC，返回距离 = 1 - 内积）
inline float pq_adc_distance(const uint8_t* code, const float* lut) {
    int M = PQ_M;
    int n_cent = PQ_N_CENT;
    float ip = 0.0f;
    for (int m = 0; m < M; ++m) {
        ip += lut[m * n_cent + code[m]];
    }
    return 1.0f - ip;   // 转换为距离（越小越相似）
}

// IVF-PQ 搜索（串行 baseline）
// 参数：
//   index   : IVFPQIndex 索引
//   base    : 原始向量数据（用于精排）
//   query   : 查询向量
//   k       : 最终返回的邻居数
//   nprobe  : 粗排访问的簇数
//   p       : 粗选候选数（PQ 距离筛选后保留的候选数，一般 p >= k）
inline std::priority_queue<std::pair<float, uint32_t>>
ivfpq_search(const IVFPQIndex& index, const float* base, const float* query,
             size_t k, size_t nprobe, size_t p) {
    size_t dim = index.dim;
    size_t nlist = index.nlist;

    // 1. 粗排：计算 query 到所有簇中心的距离（使用 SIMD）
    std::vector<std::pair<float, size_t>> cent_dist(nlist);
    for (size_t c = 0; c < nlist; ++c) {
        const float* cent = index.centroids.data() + c * dim;
        float dist = InnerProductSIMD(query, cent, dim); // 距离（1-内积）
        cent_dist[c] = {dist, c};
    }
    // 按距离升序，选前 nprobe 个簇
    std::partial_sort(cent_dist.begin(), cent_dist.begin() + nprobe, cent_dist.end(),
                      [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                          return a.first < b.first;
                      });

    // 2. 构建 LUT（用于 PQ 距离计算）
    std::vector<float> lut(PQ_M * PQ_N_CENT);
    build_lut_ivfpq(query, lut.data());

    // 3. 扫描选中簇中的向量，使用 PQ ADC 距离，选出距离最小的 p 个候选
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; }; // 大顶堆
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> rough_heap(cmp);

    for (size_t i = 0; i < nprobe; ++i) {
        size_t c = cent_dist[i].second;
        for (uint32_t idx : index.inverted_lists[c]) {
            const uint8_t* code = pq_codes + idx * PQ_M;
            float dist = pq_adc_distance(code, lut.data()); // 近似距离
            if (rough_heap.size() < p) {
                rough_heap.push({dist, idx});
            } else if (dist < rough_heap.top().first) {
                rough_heap.push({dist, idx});
                rough_heap.pop();
            }
        }
    }

    // 4. 收集候选索引（不一定有序）
    std::vector<uint32_t> candidates;
    candidates.reserve(rough_heap.size());
    while (!rough_heap.empty()) {
        candidates.push_back(rough_heap.top().second);
        rough_heap.pop();
    }

    // 5. 精排：使用原始向量和精确距离（InnerProductSIMD）计算，选出最终的 top-k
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