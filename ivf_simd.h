// ivf_simd.h
#pragma once

#include <vector>
#include <queue>
#include <algorithm>
#include <cstdint>
#include <random>
#include <limits>
#include <cstring>
#include "simd8_neon.h"

struct IVFIndex {
    std::vector<float> centroids;
    std::vector<std::vector<uint32_t>> inverted_lists;
    size_t nlist;
    size_t dim;
};

// 构建 IVF 索引（纯串行 KMeans）
inline IVFIndex build_ivf_index(const float* base, size_t base_num, size_t dim, size_t nlist, int max_iter = 20) {
    IVFIndex index;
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
        // 分配每个向量到最近的簇中心（距离 = 1 - 内积）
        for (size_t i = 0; i < base_num; ++i) {
            const float* vec = base + i * dim;
            float best_dist = std::numeric_limits<float>::max();
            size_t best_cluster = 0;
            for (size_t c = 0; c < nlist; ++c) {
                const float* cent = index.centroids.data() + c * dim;
                float dist = InnerProductSIMD(vec, cent, dim); // 直接返回距离（1 - 内积）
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

        // 累加每个簇的向量和
        for (size_t i = 0; i < base_num; ++i) {
            size_t c = assignments[i];
            const float* vec = base + i * dim;
            float* cent_acc = new_centroids.data() + c * dim;
            for (size_t d = 0; d < dim; ++d) {
                cent_acc[d] += vec[d];
            }
            cluster_sizes[c]++;
        }

        // 计算新的中心（平均值）
        for (size_t c = 0; c < nlist; ++c) {
            if (cluster_sizes[c] == 0) continue;
            float* cent = index.centroids.data() + c * dim;
            float* acc = new_centroids.data() + c * dim;
            for (size_t d = 0; d < dim; ++d) {
                cent[d] = acc[d] / cluster_sizes[c];
            }
        }
    }

    // 构建倒排列表
    for (size_t i = 0; i < base_num; ++i) {
        size_t c = assignments[i];
        index.inverted_lists[c].push_back(static_cast<uint32_t>(i));
    }

    return index;
}

// IVF 查询（串行 baseline）
inline std::priority_queue<std::pair<float, uint32_t>>
ivf_search(const IVFIndex& index, const float* base, const float* query, size_t k, size_t nprobe) {
    size_t dim = index.dim;
    size_t nlist = index.nlist;

    // 1. 计算 query 到所有簇中心的距离（距离越小越相似）
    std::vector<std::pair<float, size_t>> cent_dist(nlist);
    for (size_t c = 0; c < nlist; ++c) {
        const float* cent = index.centroids.data() + c * dim;
        float dist = InnerProductSIMD(query, cent, dim); // 距离（1-内积）
        cent_dist[c] = {dist, c};
    }

    // 按距离升序，取前 nprobe 个最近的簇
    std::partial_sort(cent_dist.begin(), cent_dist.begin() + nprobe, cent_dist.end(),
                      [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                          return a.first < b.first;
                      });

    // 2. 扫描这些簇中的向量，使用大顶堆保留距离最小的 k 个（堆顶是当前 k 个中距离最大的）
    std::priority_queue<std::pair<float, uint32_t>> heap;

    for (size_t i = 0; i < nprobe; ++i) {
        size_t c = cent_dist[i].second;
        for (uint32_t idx : index.inverted_lists[c]) {
            const float* vec = base + idx * dim;
            float dist = InnerProductSIMD(query, vec, dim); // 直接使用距离
            if (heap.size() < k) {
                heap.push({dist, idx});
            } else if (dist < heap.top().first) {
                heap.push({dist, idx});
                heap.pop();
            }
        }
    }

    return heap;
}