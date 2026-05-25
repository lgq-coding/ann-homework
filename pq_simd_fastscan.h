// pq_fastscan_working.h
#pragma once

#include <vector>
#include <queue>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include "pq_simd.h"   // 需要 pq_codebook, pq_codes, PQ_M, PQ_N_CENT, PQ_D_SUB, pq_built

// ========== 参数 ==========
static const size_t BBS = 32;          // 块大小（可调，必须为 2 的幂）

// ---------- 构建浮点 LUT（复用原有函数）----------
// 注意：您原有代码中已有 build_lut_ivfpq 或类似的函数，这里直接调用
// 如果没有，提供一个简单实现
inline void build_lut_pq(const float* query, float* lut) {
    int M = PQ_M;
    int sub_dim = PQ_D_SUB;
    int n_cent = PQ_N_CENT;
    float* codebook = pq_codebook;  // SoA 格式: [M][sub_dim][256]
    for (int m = 0; m < M; ++m) {
        const float* q_sub = query + m * sub_dim;
        const float* soa = codebook + m * n_cent * sub_dim;
        float* lut_m = lut + m * n_cent;
        for (int c = 0; c < n_cent; ++c) {
            float ip = 0.0f;
            const float* cent = soa + c; // SoA: 第 c 个中心首地址
            for (int d = 0; d < sub_dim; ++d) {
                ip += q_sub[d] * cent[d * n_cent];
            }
            lut_m[c] = ip;   // 内积
        }
    }
}

// ---------- LUT 量化（每个子空间独立，非对称量化）----------
inline void quantize_lut_per_subspace(const float* float_lut, uint8_t* int8_lut,
                                      float* min_vals, float* scales) {
    int M = PQ_M;
    int n_cent = PQ_N_CENT;
    for (int m = 0; m < M; ++m) {
        const float* src = float_lut + m * n_cent;
        uint8_t* dst = int8_lut + m * n_cent;
        float min_val = src[0], max_val = src[0];
        for (int i = 1; i < n_cent; ++i) {
            if (src[i] < min_val) min_val = src[i];
            if (src[i] > max_val) max_val = src[i];
        }
        float range = max_val - min_val;
        float scale = (range == 0) ? 1.0f : 255.0f / range;
        for (int i = 0; i < n_cent; ++i) {
            dst[i] = (uint8_t)((src[i] - min_val) * scale);
        }
        min_vals[m] = min_val;
        scales[m] = scale;
    }
}

// ---------- 数据库编码块重排（列优先）----------
inline void rearrange_codes_blocked(const uint8_t* codes, size_t base_num, size_t M,
                                    size_t bbs, uint8_t* codes_rearranged) {
    size_t nblocks = (base_num + bbs - 1) / bbs;
    for (size_t ib = 0; ib < nblocks; ++ib) {
        size_t block_start = ib * bbs;
        size_t block_size = std::min(bbs, base_num - block_start);
        uint8_t* dst = codes_rearranged + ib * bbs * M;
        memset(dst, 0, bbs * M);   // 尾部填充 0
        for (size_t j = 0; j < block_size; ++j) {
            const uint8_t* src = codes + (block_start + j) * M;
            for (size_t m = 0; m < M; ++m) {
                dst[m * bbs + j] = src[m];
            }
        }
    }
}

// ---------- 标量块处理（正确，无 SIMD）----------
inline void scalar_fastscan_block(const uint8_t* codes_block, const uint8_t* lut_quantized,
                                  const float* min_vals, const float* scales,
                                  size_t block_size, float* distances) {
    const int M = PQ_M;
    const size_t bbs = BBS;
    // 初始化 distances 为 0（调用前已清零）
    for (int m = 0; m < M; ++m) {
        const uint8_t* lut_m = lut_quantized + m * PQ_N_CENT;
        float inv_scale = 1.0f / scales[m];
        float min_val = min_vals[m];
        for (size_t i = 0; i < block_size; ++i) {
            uint8_t qval = lut_m[codes_block[m * bbs + i]];
            distances[i] += (float)qval * inv_scale + min_val;
        }
    }
}
inline void neon_fastscan_block(const uint8_t* codes_block, const uint8_t* lut_quantized,
                                const float* min_vals, const float* scales,
                                size_t block_size, float* distances) {
    const int M = PQ_M;
    const int bbs = BBS;
    for (int m = 0; m < M; ++m) {
        const uint8_t* lut_m = lut_quantized + m * PQ_N_CENT;
        float inv_scale = 1.0f / scales[m];
        float min_val = min_vals[m];

        size_t i = 0;
        // 一次处理 4 个向量（使用 NEON 累加）
        for (; i + 4 <= block_size; i += 4) {
            // 标量查表（保证正确）
            uint8_t idx0 = codes_block[m * bbs + i];
            uint8_t idx1 = codes_block[m * bbs + i+1];
            uint8_t idx2 = codes_block[m * bbs + i+2];
            uint8_t idx3 = codes_block[m * bbs + i+3];
            float v0 = (float)lut_m[idx0];
            float v1 = (float)lut_m[idx1];
            float v2 = (float)lut_m[idx2];
            float v3 = (float)lut_m[idx3];
            // 打包成 float32x4_t 并去量化
            float32x4_t f = {v0, v1, v2, v3};
            f = vmlaq_n_f32(vdupq_n_f32(min_val), f, inv_scale);
            // 累加到 distances
            float32x4_t d = vld1q_f32(distances + i);
            d = vaddq_f32(d, f);
            vst1q_f32(distances + i, d);
        }
        // 剩余不足 4 个的向量（标量）
        for (; i < block_size; ++i) {
            distances[i] += ((float)lut_m[codes_block[m * bbs + i]] * inv_scale + min_val);
        }
    }
}

// ---------- 主函数：FastScan 搜索（串行，与原始 pq_search 接口一致）----------
inline std::priority_queue<std::pair<float, uint32_t>>
pq_fastscan_search(float* base, const float* query, size_t base_number, size_t vecdim,
                   size_t k, size_t p) {
    if (!pq_built) return {};

    // 1. 构建浮点 LUT
    std::vector<float> float_lut(PQ_M * PQ_N_CENT);
    build_lut_pq(query, float_lut.data());

    // 2. 量化为 8-bit LUT
    std::vector<uint8_t> int8_lut(PQ_M * PQ_N_CENT);
    std::vector<float> min_vals(PQ_M), scales(PQ_M);
    quantize_lut_per_subspace(float_lut.data(), int8_lut.data(), min_vals.data(), scales.data());

    // 3. 块重排（只做一次，静态变量）
    static std::vector<uint8_t> codes_rearranged;
    static bool rearranged = false;
    if (!rearranged) {
        size_t nblocks = (base_number + BBS - 1) / BBS;
        codes_rearranged.resize(nblocks * BBS * PQ_M);
        rearrange_codes_blocked(pq_codes, base_number, PQ_M, BBS, codes_rearranged.data());
        rearranged = true;
    }

    // 4. 分块计算内积和（存入 distances 数组）
    std::vector<float> distances(base_number, 0.0f);
    size_t nblocks = (base_number + BBS - 1) / BBS;
    for (size_t ib = 0; ib < nblocks; ++ib) {
        size_t block_start = ib * BBS;
        size_t block_size = std::min(BBS, base_number - block_start);
        const uint8_t* block_ptr = codes_rearranged.data() + ib * BBS * PQ_M;
        neon_fastscan_block(block_ptr, int8_lut.data(), min_vals.data(), scales.data(),
                              block_size, distances.data() + block_start);
    }

    // 5. 将内积和转换为距离（距离 = 1 - 内积和）
    for (size_t i = 0; i < base_number; ++i) {
        distances[i] = 1.0f - distances[i];
    }

    // 6. 选择 top-p 候选（与原始 pq_search 完全一致）
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);
    for (size_t i = 0; i < base_number; ++i) {
        float dist = distances[i];
        if (heap.size() < p) {
            heap.push({dist, i});
        } else if (dist < heap.top().first) {
            heap.push({dist, i});
            heap.pop();
        }
    }

    // 7. 精排（原始向量精确距离）
    std::vector<uint32_t> candidates;
    candidates.reserve(heap.size());
    while (!heap.empty()) {
        candidates.push_back(heap.top().second);
        heap.pop();
    }
    std::priority_queue<std::pair<float, uint32_t>> final_heap;
    for (uint32_t idx : candidates) {
        float dist = InnerProductSIMD(base + idx * vecdim, query, vecdim);
        if (final_heap.size() < k) {
            final_heap.push({dist, idx});
        } else if (dist < final_heap.top().first) {
            final_heap.push({dist, idx});
            final_heap.pop();
        }
    }
    return final_heap;
}