// ivf_pq_percluster.h
#pragma once

#include <vector>
#include <queue>
#include <algorithm>
#include <cstdint>
#include <random>
#include <cstring>
#include <limits>
#include <cstdio>
#include <cassert>
#include "simd8_neon.h"

// // ========== 全局参数 ==========
// static const int PQ_M = 4;            // 子空间个数 (96 / 24)
// static const int PQ_N_CENT = 256;     // 每个子空间的聚类中心数
// static const int PQ_D_SUB = 24;       // 每个子空间的维度

// ========== 持久化索引结构 ==========
struct IVFPQPerClusterIndex {
    // IVF 部分
    std::vector<float> centroids;               // nlist * dim
    std::vector<std::vector<uint32_t>> inverted_lists; // 每个簇的全局向量索引
    size_t nlist;
    size_t dim;

    // 每个簇独立的 PQ 数据（从文件加载后填充）
    std::vector<std::vector<uint8_t>> cluster_codes;   // [nlist][cluster_size * PQ_M]
    std::vector<std::vector<float>> cluster_codebooks; // [nlist][PQ_M * PQ_N_CENT * PQ_D_SUB] (SoA)

    // 文件路径前缀（用于保存/加载）
    std::string prefix;

    // 保存所有数据到文件（前缀 + ".centroids", ".ivf", ".codes", ".codebooks"）
    void save(const std::string& prefix) const {
        // 保存 centroids
        FILE* f = fopen((prefix + ".centroids").c_str(), "wb");
        fwrite(&nlist, sizeof(size_t), 1, f);
        fwrite(&dim, sizeof(size_t), 1, f);
        fwrite(centroids.data(), sizeof(float), nlist * dim, f);
        fclose(f);

        // 保存 inverted_lists (每个簇的长度 + 索引数组)
        f = fopen((prefix + ".ivf").c_str(), "wb");
        size_t total_indices = 0;
        for (auto& lst : inverted_lists) total_indices += lst.size();
        fwrite(&nlist, sizeof(size_t), 1, f);
        fwrite(&total_indices, sizeof(size_t), 1, f);
        for (auto& lst : inverted_lists) {
            size_t sz = lst.size();
            fwrite(&sz, sizeof(size_t), 1, f);
            fwrite(lst.data(), sizeof(uint32_t), sz, f);
        }
        fclose(f);

        // 保存 cluster_codes (每个簇的编码)
        f = fopen((prefix + ".codes").c_str(), "wb");
        fwrite(&nlist, sizeof(size_t), 1, f);
        for (size_t c = 0; c < nlist; ++c) {
            size_t sz = cluster_codes[c].size();
            fwrite(&sz, sizeof(size_t), 1, f);
            if (sz > 0) fwrite(cluster_codes[c].data(), sizeof(uint8_t), sz, f);
        }
        fclose(f);

        // 保存 cluster_codebooks (每个簇的码本)
        f = fopen((prefix + ".codebooks").c_str(), "wb");
        fwrite(&nlist, sizeof(size_t), 1, f);
        int codebook_size = PQ_M * PQ_N_CENT * PQ_D_SUB;
        for (size_t c = 0; c < nlist; ++c) {
            size_t sz = cluster_codebooks[c].size();
            fwrite(&sz, sizeof(size_t), 1, f);
            if (sz > 0) {
                assert(sz == codebook_size);
                fwrite(cluster_codebooks[c].data(), sizeof(float), sz, f);
            }
        }
        fclose(f);
    }

    // 从文件加载
    void load(const std::string& prefix) {
        this->prefix = prefix;
        FILE* f = fopen((prefix + ".centroids").c_str(), "rb");
        if (!f) { fprintf(stderr, "Cannot load %s.centroids\n", prefix.c_str()); exit(1); }
        fread(&nlist, sizeof(size_t), 1, f);
        fread(&dim, sizeof(size_t), 1, f);
        centroids.resize(nlist * dim);
        fread(centroids.data(), sizeof(float), nlist * dim, f);
        fclose(f);

        // load inverted_lists
        f = fopen((prefix + ".ivf").c_str(), "rb");
        if (!f) { fprintf(stderr, "Cannot load %s.ivf\n", prefix.c_str()); exit(1); }
        size_t loaded_nlist, total_indices;
        fread(&loaded_nlist, sizeof(size_t), 1, f);
        fread(&total_indices, sizeof(size_t), 1, f);
        assert(loaded_nlist == nlist);
        inverted_lists.resize(nlist);
        for (size_t c = 0; c < nlist; ++c) {
            size_t sz;
            fread(&sz, sizeof(size_t), 1, f);
            inverted_lists[c].resize(sz);
            if (sz > 0) fread(inverted_lists[c].data(), sizeof(uint32_t), sz, f);
        }
        fclose(f);

        // load cluster_codes
        f = fopen((prefix + ".codes").c_str(), "rb");
        if (!f) { fprintf(stderr, "Cannot load %s.codes\n", prefix.c_str()); exit(1); }
        size_t codes_nlist;
        fread(&codes_nlist, sizeof(size_t), 1, f);
        assert(codes_nlist == nlist);
        cluster_codes.resize(nlist);
        for (size_t c = 0; c < nlist; ++c) {
            size_t sz;
            fread(&sz, sizeof(size_t), 1, f);
            cluster_codes[c].resize(sz);
            if (sz > 0) fread(cluster_codes[c].data(), sizeof(uint8_t), sz, f);
        }
        fclose(f);

        // load cluster_codebooks
        f = fopen((prefix + ".codebooks").c_str(), "rb");
        if (!f) { fprintf(stderr, "Cannot load %s.codebooks\n", prefix.c_str()); exit(1); }
        size_t cb_nlist;
        fread(&cb_nlist, sizeof(size_t), 1, f);
        assert(cb_nlist == nlist);
        cluster_codebooks.resize(nlist);
        for (size_t c = 0; c < nlist; ++c) {
            size_t sz;
            fread(&sz, sizeof(size_t), 1, f);
            cluster_codebooks[c].resize(sz);
            if (sz > 0) fread(cluster_codebooks[c].data(), sizeof(float), sz, f);
        }
        fclose(f);
    }
};

// ========== 辅助函数：对单个簇训练 PQ（已完整实现） ==========
void train_pq_on_vectors(const float* vectors, size_t cluster_size, size_t dim,
                         std::vector<float>& codebook, std::vector<uint8_t>& codes) {
    int M = PQ_M;
    int sub_dim = PQ_D_SUB;
    int n_cent = PQ_N_CENT;
    assert(dim == M * sub_dim);
    codebook.resize(M * n_cent * sub_dim);
    codes.resize(cluster_size * M);

    for (int m = 0; m < M; ++m) {
        // 提取子空间子向量
        std::vector<float> sub_vectors(cluster_size * sub_dim);
        for (size_t i = 0; i < cluster_size; ++i) {
            const float* src = vectors + i * dim + m * sub_dim;
            memcpy(&sub_vectors[i * sub_dim], src, sub_dim * sizeof(float));
        }

        // 随机初始化聚类中心
        std::vector<float> centers(n_cent * sub_dim);
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<size_t> dis(0, cluster_size - 1);
        for (int c = 0; c < n_cent; ++c) {
            size_t idx = dis(gen);
            memcpy(&centers[c * sub_dim], &sub_vectors[idx * sub_dim], sub_dim * sizeof(float));
        }

        std::vector<int> assignments(cluster_size);
        std::vector<int> counts(n_cent, 0);
        std::vector<float> new_centers(n_cent * sub_dim, 0.0f);
        const int max_iter = 20;
        for (int iter = 0; iter < max_iter; ++iter) {
            // 分配
            for (size_t i = 0; i < cluster_size; ++i) {
                const float* vec = &sub_vectors[i * sub_dim];
                float best_dist = std::numeric_limits<float>::max();
                int best_c = 0;
                for (int c = 0; c < n_cent; ++c) {
                    const float* cent = &centers[c * sub_dim];
                    float dist = 0.0f;
                    for (int d = 0; d < sub_dim; ++d) {
                        float diff = vec[d] - cent[d];
                        dist += diff * diff;
                    }
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_c = c;
                    }
                }
                assignments[i] = best_c;
            }
            // 更新中心
            std::fill(new_centers.begin(), new_centers.end(), 0.0f);
            std::fill(counts.begin(), counts.end(), 0);
            for (size_t i = 0; i < cluster_size; ++i) {
                int c = assignments[i];
                const float* vec = &sub_vectors[i * sub_dim];
                float* acc = &new_centers[c * sub_dim];
                for (int d = 0; d < sub_dim; ++d) acc[d] += vec[d];
                counts[c]++;
            }
            for (int c = 0; c < n_cent; ++c) {
                if (counts[c] == 0) continue;
                float* cent = &centers[c * sub_dim];
                const float* acc = &new_centers[c * sub_dim];
                for (int d = 0; d < sub_dim; ++d) cent[d] = acc[d] / counts[c];
            }
        }

        // 保存该子空间的码本（AoS 格式）
        for (int c = 0; c < n_cent; ++c) {
            memcpy(&codebook[m * n_cent * sub_dim + c * sub_dim],
                   &centers[c * sub_dim], sub_dim * sizeof(float));
        }

        // 编码
        for (size_t i = 0; i < cluster_size; ++i) {
            const float* vec = &sub_vectors[i * sub_dim];
            float best_dist = std::numeric_limits<float>::max();
            int best_c = 0;
            for (int c = 0; c < n_cent; ++c) {
                const float* cent = &centers[c * sub_dim];
                float dist = 0.0f;
                for (int d = 0; d < sub_dim; ++d) {
                    float diff = vec[d] - cent[d];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_c = c;
                }
            }
            codes[i * M + m] = static_cast<uint8_t>(best_c);
        }
    }

    // 转换整个 codebook 为 SoA 格式: [M][sub_dim][256]
    std::vector<float> soa_codebook(codebook.size());
    for (int m = 0; m < M; ++m) {
        const float* src = codebook.data() + m * n_cent * sub_dim;
        float* dst = soa_codebook.data() + m * n_cent * sub_dim;
        for (int d = 0; d < sub_dim; ++d) {
            for (int k = 0; k < n_cent; ++k) {
                dst[d * n_cent + k] = src[k * sub_dim + d];
            }
        }
    }
    codebook.swap(soa_codebook);
}

// ========== 构建索引（IVF + 每簇独立 PQ）并保存到文件 ==========
inline IVFPQPerClusterIndex build_ivfpq_percluster_index(const float* base, size_t base_num,
                                                         size_t dim, size_t nlist,
                                                         const std::string& save_prefix,
                                                         int max_iter = 20) {
    IVFPQPerClusterIndex index;
    index.nlist = nlist;
    index.dim = dim;
    index.centroids.resize(nlist * dim);
    index.inverted_lists.resize(nlist);
    index.cluster_codes.resize(nlist);
    index.cluster_codebooks.resize(nlist);

    // ---------------- 1. IVF 聚类（与之前串行 IVF 相同）----------------
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<size_t> dis(0, base_num - 1);
    for (size_t i = 0; i < nlist; ++i) {
        size_t idx = dis(gen);
        memcpy(index.centroids.data() + i * dim, base + idx * dim, dim * sizeof(float));
    }

    std::vector<size_t> assignments(base_num);
    std::vector<size_t> cluster_sizes(nlist, 0);
    std::vector<float> new_centroids(nlist * dim, 0.0f);

    for (int iter = 0; iter < max_iter; ++iter) {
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

        std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);
        std::fill(cluster_sizes.begin(), cluster_sizes.end(), 0);
        for (size_t i = 0; i < base_num; ++i) {
            size_t c = assignments[i];
            const float* vec = base + i * dim;
            float* cent_acc = new_centroids.data() + c * dim;
            for (size_t d = 0; d < dim; ++d) cent_acc[d] += vec[d];
            cluster_sizes[c]++;
        }
        for (size_t c = 0; c < nlist; ++c) {
            if (cluster_sizes[c] == 0) continue;
            float* cent = index.centroids.data() + c * dim;
            const float* acc = new_centroids.data() + c * dim;
            for (size_t d = 0; d < dim; ++d) cent[d] = acc[d] / cluster_sizes[c];
        }
    }

    // 构建倒排列表
    for (size_t i = 0; i < base_num; ++i) {
        size_t c = assignments[i];
        index.inverted_lists[c].push_back(static_cast<uint32_t>(i));
    }

    // ---------------- 2. 对每个簇独立训练 PQ ----------------
    printf("Training per‑cluster PQ...\n");
    for (size_t c = 0; c < nlist; ++c) {
        size_t cluster_size = index.inverted_lists[c].size();
        if (cluster_size == 0) {
            index.cluster_codes[c].clear();
            index.cluster_codebooks[c].clear();
            continue;
        }
        // 收集簇内原始向量
        std::vector<float> cluster_vectors(cluster_size * dim);
        for (size_t j = 0; j < cluster_size; ++j) {
            uint32_t idx = index.inverted_lists[c][j];
            memcpy(&cluster_vectors[j * dim], base + idx * dim, dim * sizeof(float));
        }
        train_pq_on_vectors(cluster_vectors.data(), cluster_size, dim,
                            index.cluster_codebooks[c], index.cluster_codes[c]);
        if (c % 50 == 0) printf("  trained cluster %zu / %zu\n", c, nlist);
    }

    // 保存到文件
    index.save(save_prefix);
    printf("Index saved to %s.*\n", save_prefix.c_str());

    return index;
}

// ========== 查询（加载已保存的索引） ==========
inline std::priority_queue<std::pair<float, uint32_t>>
ivfpq_percluster_search(const IVFPQPerClusterIndex& index, const float* base, const float* query,
                         size_t k, size_t nprobe, size_t p) {
    size_t dim = index.dim;
    size_t nlist = index.nlist;
    int M = PQ_M;
    int n_cent = PQ_N_CENT;

    // 1. 粗排：计算到所有簇中心的距离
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

    // 2. 对每个选中簇构建 LUT 并扫描
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> rough_heap(cmp);

    for (size_t i = 0; i < nprobe; ++i) {
        size_t c = cent_dist[i].second;
        if (index.cluster_codes[c].empty()) continue;

        const float* codebook = index.cluster_codebooks[c].data();
        std::vector<float> lut(M * n_cent);
        // 构建 LUT
        for (int m = 0; m < M; ++m) {
            const float* q_sub = query + m * PQ_D_SUB;
            const float* soa = codebook + m * n_cent * PQ_D_SUB;
            float* lut_m = lut.data() + m * n_cent;
            for (int k = 0; k < n_cent; ++k) {
                float ip = 0.0f;
                const float* cent = soa + k; // SoA 格式
                for (int d = 0; d < PQ_D_SUB; ++d) {
                    ip += q_sub[d] * cent[d * n_cent];
                }
                lut_m[k] = ip;
            }
        }

        const uint8_t* codes = index.cluster_codes[c].data();
        size_t cluster_size = index.inverted_lists[c].size();
        for (size_t j = 0; j < cluster_size; ++j) {
            const uint8_t* code = codes + j * M;
            float ip = 0.0f;
            for (int m = 0; m < M; ++m) {
                ip += lut[m * n_cent + code[m]];
            }
            float dist = 1.0f - ip;
            uint32_t idx = index.inverted_lists[c][j];
            if (rough_heap.size() < p) {
                rough_heap.push({dist, idx});
            } else if (dist < rough_heap.top().first) {
                rough_heap.push({dist, idx});
                rough_heap.pop();
            }
        }
    }

    // 3. 精排：原始向量精确距离
    std::vector<uint32_t> candidates;
    candidates.reserve(rough_heap.size());
    while (!rough_heap.empty()) {
        candidates.push_back(rough_heap.top().second);
        rough_heap.pop();
    }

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