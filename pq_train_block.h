#ifndef PQ_TRAIN_BLOCK_H
#define PQ_TRAIN_BLOCK_H

#include <arm_neon.h>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>

static const int TB_M = 4;
static const int TB_K = 256;
static const int TB_DSUB = 24;
static const int TB_BLOCK = 2000;    // 分块大小，L2友好
static const int TB_ITERS = 25;

// 将 AoS [n][TB_DSUB] 转为 SoA [TB_DSUB][n]
inline void aos_to_soa(const float* aos, float* soa, int n) {
    for (int d = 0; d < TB_DSUB; ++d) {
        float* dst = soa + d * n;
        for (int i = 0; i < n; ++i) {
            dst[i] = aos[i * TB_DSUB + d];
        }
    }
}

// 核心：跨向量并行，一次计算 8 个子向量与一个类中心的内积
// soa: [TB_DSUB][n] 布局
// start: 起始子向量索引
// centroid: 单个类中心 [TB_DSUB]
// out_ip: 输出 8 个内积值
inline void compute_ip_8vec(const float* soa, int n, int start,
                            const float* centroid, float* out_ip) {
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    for (int d = 0; d < TB_DSUB; ++d) {
        float cd = centroid[d];
        float32x4_t low  = vld1q_f32(soa + d * n + start);
        float32x4_t high = vld1q_f32(soa + d * n + start + 4);
        float32x4_t cq = vdupq_n_f32(cd);
        sum0 = vmlaq_f32(sum0, low, cq);
        sum1 = vmlaq_f32(sum1, high, cq);
    }
    vst1q_f32(out_ip, sum0);
    vst1q_f32(out_ip + 4, sum1);
}

// 训练一个子空间（完整 KMeans + 编码）
void train_subspace_blocked(const float* sub_aos, int n,
                            float* centroids_out,
                            uint8_t* labels_out, int stride) {
    // 1. 转为 SoA
    std::vector<float> soa(n * TB_DSUB);
    aos_to_soa(sub_aos, soa.data(), n);

    // 2. 随机初始化类中心 (AoS)
    std::vector<float> centroids(TB_K * TB_DSUB);
    for (int k = 0; k < TB_K; ++k) {
        int idx = rand() % n;
        std::memcpy(&centroids[k * TB_DSUB],
                    sub_aos + idx * TB_DSUB,
                    TB_DSUB * sizeof(float));
    }

    std::vector<uint8_t> labels(n);
    // 每个子向量到所有中心的距离（内积的负数，这里我们直接用内积，找最大）
    std::vector<float> ip_table(TB_K);  // 单个向量到所有中心的内积

    for (int iter = 0; iter < TB_ITERS; ++iter) {
        // ---- E-step：block 化 ----
        for (int b = 0; b < n; b += TB_BLOCK) {
            int end = std::min(n, b + TB_BLOCK);
            for (int i = b; i < end; i += 8) {
                int vl = std::min(8, end - i);
                // 初始化 8 个向量的内积累加器为 0
                // 因为内积需要遍历所有中心，我们先清零
                // 我们用 vector 存储 8 个向量到当前中心的内积
                std::vector<float> ip8[8]; // 每个向量存 TB_K 个内积
                for (int v = 0; v < vl; ++v) ip8[v].resize(TB_K, 0.0f);

                // 对每个中心计算这 8 个向量的内积
                for (int k = 0; k < TB_K; ++k) {
                    float ip_tmp[8];
                    compute_ip_8vec(soa.data(), n, i, &centroids[k * TB_DSUB], ip_tmp);
                    for (int v = 0; v < vl; ++v) {
                        ip8[v][k] = ip_tmp[v];
                    }
                }

                // 找最大内积，确定标签
                for (int v = 0; v < vl; ++v) {
                    float best_ip = -1e30f;
                    int best_k = 0;
                    for (int k = 0; k < TB_K; ++k) {
                        if (ip8[v][k] > best_ip) {
                            best_ip = ip8[v][k];
                            best_k = k;
                        }
                    }
                    labels[i + v] = (uint8_t)best_k;
                }
            }
        }

        // ---- M-step：更新类中心 ----
        std::vector<int> cnt(TB_K, 0);
        std::vector<float> new_centroids(TB_K * TB_DSUB, 0.0f);
        for (int i = 0; i < n; ++i) {
            int k = labels[i];
            const float* x = sub_aos + i * TB_DSUB;
            float* nc = &new_centroids[k * TB_DSUB];
            for (int d = 0; d < TB_DSUB; ++d) nc[d] += x[d];
            cnt[k]++;
        }
        for (int k = 0; k < TB_K; ++k) {
            if (cnt[k] > 0) {
                float* nc = &new_centroids[k * TB_DSUB];
                float inv = 1.0f / cnt[k];
                for (int d = 0; d < TB_DSUB; ++d) nc[d] *= inv;
            } else {
                int ridx = rand() % n;
                memcpy(&new_centroids[k * TB_DSUB],
                       sub_aos + ridx * TB_DSUB,
                       TB_DSUB * sizeof(float));
            }
        }
        centroids.swap(new_centroids);
    }

    // 最终编码（使用最终类中心）
    for (int i = 0; i < n; i += 8) {
        int vl = std::min(8, n - i);
        std::vector<float> ip8[8];
        for (int v = 0; v < vl; ++v) ip8[v].resize(TB_K, 0.0f);
        for (int k = 0; k < TB_K; ++k) {
            float ip_tmp[8];
            compute_ip_8vec(soa.data(), n, i, &centroids[k * TB_DSUB], ip_tmp);
            for (int v = 0; v < vl; ++v) ip8[v][k] = ip_tmp[v];
        }
        for (int v = 0; v < vl; ++v) {
            float best_ip = -1e30f;
            int best_k = 0;
            for (int k = 0; k < TB_K; ++k) {
                if (ip8[v][k] > best_ip) {
                    best_ip = ip8[v][k];
                    best_k = k;
                }
            }
            labels_out[(i + v) * stride] = (uint8_t)best_k; // stride=M时交错存储
        }
    }
    std::memcpy(centroids_out, centroids.data(),
                TB_K * TB_DSUB * sizeof(float));
}

// 训练完整 PQ
inline void train_pq_blocked(const float* base, int n_base, int dim,
                             float* codebook, uint8_t* codes) {
    std::vector<float> subvecs(n_base * TB_DSUB);
    for (int m = 0; m < TB_M; ++m) {
        // 提取第 m 个子空间子向量
        for (int i = 0; i < n_base; ++i) {
            memcpy(&subvecs[i * TB_DSUB],
                   base + i * dim + m * TB_DSUB,
                   TB_DSUB * sizeof(float));
        }
        train_subspace_blocked(subvecs.data(), n_base,
                               codebook + m * TB_K * TB_DSUB,
                               codes + m, TB_M);
    }
}

#endif