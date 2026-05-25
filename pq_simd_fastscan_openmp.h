// pq_fastscan_neon_openmp.h
#pragma once

#include <vector>
#include <queue>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <omp.h>
#include <arm_neon.h>
#include "pq_simd.h"

// static const size_t BBS = 32;

// ---------- LUT 构建、量化、重排（与之前完全相同）----------
// inline void build_lut_pq(const float* query, float* lut) {
//     int M = PQ_M;
//     int sub_dim = PQ_D_SUB;
//     int n_cent = PQ_N_CENT;
//     float* codebook = pq_codebook;
//     for (int m = 0; m < M; ++m) {
//         const float* q_sub = query + m * sub_dim;
//         const float* soa = codebook + m * n_cent * sub_dim;
//         float* lut_m = lut + m * n_cent;
//         for (int c = 0; c < n_cent; ++c) {
//             float ip = 0.0f;
//             const float* cent = soa + c;
//             for (int d = 0; d < sub_dim; ++d) {
//                 ip += q_sub[d] * cent[d * n_cent];
//             }
//             lut_m[c] = ip;
//         }
//     }
// }



// inline void rearrange_codes_blocked(const uint8_t* codes, size_t base_num, size_t M,
//                                     size_t bbs, uint8_t* codes_rearranged) {
//     size_t nblocks = (base_num + bbs - 1) / bbs;
//     for (size_t ib = 0; ib < nblocks; ++ib) {
//         size_t block_start = ib * bbs;
//         size_t block_size = std::min(bbs, base_num - block_start);
//         uint8_t* dst = codes_rearranged + ib * bbs * M;
//         memset(dst, 0, bbs * M);
//         for (size_t j = 0; j < block_size; ++j) {
//             const uint8_t* src = codes + (block_start + j) * M;
//             for (size_t m = 0; m < M; ++m) {
//                 dst[m * bbs + j] = src[m];
//             }
//         }
//     }
// }

// // ---------- NEON 优化的块处理（标量查表 + 向量累加）----------
// inline void neon_fastscan_block(const uint8_t* codes_block, const uint8_t* lut_quantized,
//                                 const float* min_vals, const float* scales,
//                                 size_t block_size, float* distances) {
//     const int M = PQ_M;
//     const int bbs = BBS;
//     for (int m = 0; m < M; ++m) {
//         const uint8_t* lut_m = lut_quantized + m * PQ_N_CENT;
//         float inv_scale = 1.0f / scales[m];
//         float min_val = min_vals[m];

//         size_t i = 0;
//         // 一次处理 4 个向量（使用 NEON 累加）
//         for (; i + 4 <= block_size; i += 4) {
//             // 标量查表（保证正确）
//             uint8_t idx0 = codes_block[m * bbs + i];
//             uint8_t idx1 = codes_block[m * bbs + i+1];
//             uint8_t idx2 = codes_block[m * bbs + i+2];
//             uint8_t idx3 = codes_block[m * bbs + i+3];
//             float v0 = (float)lut_m[idx0];
//             float v1 = (float)lut_m[idx1];
//             float v2 = (float)lut_m[idx2];
//             float v3 = (float)lut_m[idx3];
//             // 打包成 float32x4_t 并去量化
//             float32x4_t f = {v0, v1, v2, v3};
//             f = vmlaq_n_f32(vdupq_n_f32(min_val), f, inv_scale);
//             // 累加到 distances
//             float32x4_t d = vld1q_f32(distances + i);
//             d = vaddq_f32(d, f);
//             vst1q_f32(distances + i, d);
//         }
//         // 剩余不足 4 个的向量（标量）
//         for (; i < block_size; ++i) {
//             distances[i] += ((float)lut_m[codes_block[m * bbs + i]] * inv_scale + min_val);
//         }
//     }
// }

// ---------- OpenMP 并行主搜索函数（使用 NEON 块处理）----------
inline std::priority_queue<std::pair<float, uint32_t>>
pq_fastscan_search_parallel(float* base, const float* query, size_t base_number, size_t vecdim,
                            size_t k, size_t p, int num_threads) {
    if (!pq_built) return {};

    // 1. 构建浮点 LUT
    std::vector<float> float_lut(PQ_M * PQ_N_CENT);
    build_lut_pq(query, float_lut.data());

    // 2. 量化 LUT
    std::vector<uint8_t> int8_lut(PQ_M * PQ_N_CENT);
    std::vector<float> min_vals(PQ_M), scales(PQ_M);
    quantize_lut_per_subspace(float_lut.data(), int8_lut.data(), min_vals.data(), scales.data());

    // 3. 块重排（线程安全，只做一次）
    static std::vector<uint8_t> codes_rearranged;
    static bool rearranged = false;
    #pragma omp critical
    {
        if (!rearranged) {
            size_t nblocks = (base_number + BBS - 1) / BBS;
            codes_rearranged.resize(nblocks * BBS * PQ_M);
            rearrange_codes_blocked(pq_codes, base_number, PQ_M, BBS, codes_rearranged.data());
            rearranged = true;
        }
    }

    // 4. 并行分块计算距离（使用 NEON 块处理）
    std::vector<float> distances(base_number, 0.0f);
    size_t nblocks = (base_number + BBS - 1) / BBS;

    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (size_t ib = 0; ib < nblocks; ++ib) {
        size_t block_start = ib * BBS;
        size_t block_size = std::min(BBS, base_number - block_start);
        const uint8_t* block_ptr = codes_rearranged.data() + ib * BBS * PQ_M;
        neon_fastscan_block(block_ptr, int8_lut.data(), min_vals.data(), scales.data(),
                            block_size, distances.data() + block_start);
    }

    // 5. 转换为距离
    for (size_t i = 0; i < base_number; ++i) {
        distances[i] = 1.0f - distances[i];
    }

    // 6. 筛选 top-p（串行）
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

    // 7. 精排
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