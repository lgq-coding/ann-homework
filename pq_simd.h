#pragma once
#include <vector>
#include <queue>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <arm_neon.h>

// 前向声明
float SQInnerProductSIMD(const float* a, const float* b, int dim);
void convert_codebook_to_soa(); // 仅用于优化

// PQ 参数常量
static const int PQ_M = 4;             // 子空间数
static const int PQ_N_CENT = 256;      // 每个子空间聚类数
static const int PQ_D_SUB = 24;        // 每子空间维度 (96 / 4)

// 全局数据声明
extern float* pq_codebook;             // M * N_CENT * D_SUB 个 float
extern uint8_t* pq_codes;              // N_BASE * M 个 uint8
extern bool pq_built;

// 辅助：加载二进制文件
inline void* load_binary(const char* filename, size_t expected_size) {
    FILE* f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", filename); exit(1); }
    void* data = malloc(expected_size);
    size_t n = fread(data, 1, expected_size, f);
    fclose(f);
    if (n != expected_size) { fprintf(stderr, "Size mismatch for %s\n", filename); exit(1); }
    return data;
}

// 构建 PQ 索引（从文件加载）
inline void build_pq_index(const char* codebook_file, const char* codes_file, size_t n_base) {
    size_t cb_size = PQ_M * PQ_N_CENT * PQ_D_SUB * sizeof(float);
    pq_codebook = (float*)load_binary(codebook_file, cb_size);

    size_t codes_size = n_base * PQ_M * sizeof(uint8_t);
    pq_codes = (uint8_t*)load_binary(codes_file, codes_size);

    convert_codebook_to_soa(); // 仅用于优化的 pq 方案
    pq_built = true;
    printf("PQ index loaded: codebook %zu bytes, codes %zu bytes\n", cb_size, codes_size);
}

// 跨 centroid 并行：一次计算 8 个中心的内积
inline void compute_ip_8_centroids(const float* x, const float* soa_ptr, float* lut_m) {
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    for (int d = 0; d < PQ_D_SUB; ++d) {
        float xd = x[d];
        float32x4_t low  = vld1q_f32(soa_ptr + d * PQ_N_CENT);
        float32x4_t high = vld1q_f32(soa_ptr + d * PQ_N_CENT + 4);
        float32x4_t xq = vdupq_n_f32(xd);
        sum0 = vmlaq_f32(sum0, low, xq);
        sum1 = vmlaq_f32(sum1, high, xq);
    }
    vst1q_f32(lut_m, sum0);
    vst1q_f32(lut_m + 4, sum1);
}

// 将码本从 AoS [M][K][D] 转为 SoA [M][D][K] 以便跨 centroid 并行
inline void convert_codebook_to_soa() {
    float* soa = (float*)malloc(PQ_M * PQ_N_CENT * PQ_D_SUB * sizeof(float));
    for (int m = 0; m < PQ_M; ++m) {
        const float* src = pq_codebook + m * PQ_N_CENT * PQ_D_SUB;
        float* dst = soa + m * PQ_N_CENT * PQ_D_SUB;
        for (int d = 0; d < PQ_D_SUB; ++d)
            for (int k = 0; k < PQ_N_CENT; ++k)
                dst[d * PQ_N_CENT + k] = src[k * PQ_D_SUB + d];
    }
    free(pq_codebook);
    pq_codebook = soa;
}

// ADC 查询
// 构建 LUT：对查询向量 q 的 4 个子段，分别计算与 256 个中心的距离，存入 lut
inline void build_lut_simd(const float* q, float* lut) {
    // lut 结构：M * N_CENT，按行优先存储 [M=4][256]
    for (int m = 0; m < PQ_M; ++m) {
        const float* q_sub = q + m * PQ_D_SUB;   // 查询子向量（24 维）
        float* lut_m = lut + m * PQ_N_CENT;      // 指向第 m 个子 LUT
        // 对每个中心计算内积距离（1 - dot(q_sub, cb)）
        // 使用 SIMD 一次处理 8 个 float，每个中心 24 维需 3 次迭代
        for (int c = 0; c < PQ_N_CENT; ++c) {
            const float* cb = pq_codebook + (m * PQ_N_CENT + c) * PQ_D_SUB;
            float32x4_t sum1 = vdupq_n_f32(0.0f);
            float32x4_t sum2 = vdupq_n_f32(0.0f);
            // 24 维循环展开：0~7, 8~15, 16~23
            for (int i = 0; i < PQ_D_SUB; i += 8) {
                float32x4_t a1 = vld1q_f32(q_sub + i);
                float32x4_t a2 = vld1q_f32(q_sub + i + 4);
                float32x4_t b1 = vld1q_f32(cb + i);
                float32x4_t b2 = vld1q_f32(cb + i + 4);
                sum1 = vmlaq_f32(sum1, a1, b1);
                sum2 = vmlaq_f32(sum2, a2, b2);
            }
            float32x4_t sum_total = vaddq_f32(sum1, sum2);
            float dot = vaddvq_f32(sum_total);
            lut_m[c] = dot;   // 内积距离
        }
    }
}

// 优化的 LUT 构建（使用跨 centroid 并行）
inline void build_lut_optimized(const float* q, float* lut) {
    for (int m = 0; m < PQ_M; ++m) {
        const float* q_sub = q + m * PQ_D_SUB;
        const float* soa = pq_codebook + m * PQ_N_CENT * PQ_D_SUB;
        float* lut_m = lut + m * PQ_N_CENT;
        for (int c = 0; c < PQ_N_CENT; c += 8) {
            compute_ip_8_centroids(q_sub, soa + c, lut_m + c);
        }
    }
}

// 查表累加：根据 base 编码 o[0..3] 从 LUT 中累加距离
inline float scan_codes_adc(const uint8_t* codes, const float* lut) {
    // 朴素版本（可优化为批量处理或 SIMD）
    float dist = 0.0f;
    dist += lut[codes[0]];                           // 子空间 0
    dist += lut[PQ_N_CENT + codes[1]];               // 子空间 1
    dist += lut[2 * PQ_N_CENT + codes[2]];           // 子空间 2
    dist += lut[3 * PQ_N_CENT + codes[3]];           // 子空间 3
    return dist;
}

// PQ 搜索（单查询）
inline std::priority_queue<std::pair<float, uint32_t>>
pq_search(const float* base, const float* query, size_t base_number, size_t vecdim, size_t k, size_t p) {
    if (!pq_built) return {};

    // 1. 构建 LUT
    std::vector<float> lut(PQ_M * PQ_N_CENT);
    build_lut_optimized(query, lut.data());/////

    // 2. 粗排：扫描所有编码，累加距离得 top-p 候选
    auto cmp = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
        return a.first > b.first;  // 小的内积在堆顶
    };
    std::priority_queue<std::pair<float, uint32_t>, std::vector<std::pair<float, uint32_t>>, decltype(cmp)> rough_queue(cmp);

    for (size_t i = 0; i < base_number; ++i) {
        float ip = scan_codes_adc(pq_codes + i * PQ_M, lut.data());
        if (rough_queue.size() < p) {
            rough_queue.push({ip, i});
        } else if (ip > rough_queue.top().first) {
            rough_queue.push({ip, i});
            rough_queue.pop();
        }
    }

    // 3. 收集候选索引
    std::vector<uint32_t> candidates;
    candidates.reserve(p);
    while (!rough_queue.empty()) {
        candidates.push_back(rough_queue.top().second);
        rough_queue.pop();
    }

    // 4. 精排：用 SQInnerProductSIMD 精确计算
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

// 优化的查表累加（4路展开+预取）—— 放在 pq_search_optimized 中
inline std::priority_queue<std::pair<float, uint32_t>>
pq_search_optimized(const float* base, const float* query, size_t base_number, size_t vecdim, size_t k, size_t p) {
    if (!pq_built) return {};

    std::vector<float> lut(PQ_M * PQ_N_CENT);
    build_lut_simd(query, lut.data());

    // 小顶堆
    auto cmp = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
        return a.first > b.first;
    };
    std::priority_queue<std::pair<float, uint32_t>, std::vector<std::pair<float, uint32_t>>, decltype(cmp)> rough_queue(cmp);

    size_t i = 0;
    // 预取第一组
    if (base_number > 8) {
        __builtin_prefetch(pq_codes + 8 * PQ_M, 0, 3);
    }

    // 4路展开
    for (; i + 3 < base_number; i += 4) {
        if (i + 12 < base_number) {
            __builtin_prefetch(pq_codes + (i + 12) * PQ_M, 0, 3);
        }
        const uint8_t* c0 = pq_codes + i * PQ_M;
        const uint8_t* c1 = c0 + PQ_M;
        const uint8_t* c2 = c0 + 2 * PQ_M;
        const uint8_t* c3 = c0 + 3 * PQ_M;

        float ip0 = lut[c0[0]] + lut[PQ_N_CENT + c0[1]] + lut[2*PQ_N_CENT + c0[2]] + lut[3*PQ_N_CENT + c0[3]];
        float ip1 = lut[c1[0]] + lut[PQ_N_CENT + c1[1]] + lut[2*PQ_N_CENT + c1[2]] + lut[3*PQ_N_CENT + c1[3]];
        float ip2 = lut[c2[0]] + lut[PQ_N_CENT + c2[1]] + lut[2*PQ_N_CENT + c2[2]] + lut[3*PQ_N_CENT + c2[3]];
        float ip3 = lut[c3[0]] + lut[PQ_N_CENT + c3[1]] + lut[2*PQ_N_CENT + c3[2]] + lut[3*PQ_N_CENT + c3[3]];

        auto insert = [&](float ip_val, size_t idx) {
            if (rough_queue.size() < p) {
                rough_queue.push({ip_val, idx});
            } else if (ip_val > rough_queue.top().first) {
                rough_queue.push({ip_val, idx});
                rough_queue.pop();
            }
        };
        insert(ip0, i);
        insert(ip1, i+1);
        insert(ip2, i+2);
        insert(ip3, i+3);
    }

    // 剩余部分
    for (; i < base_number; ++i) {
        const uint8_t* c = pq_codes + i * PQ_M;
        float ip = lut[c[0]] + lut[PQ_N_CENT + c[1]] + lut[2*PQ_N_CENT + c[2]] + lut[3*PQ_N_CENT + c[3]];
        if (rough_queue.size() < p) {
            rough_queue.push({ip, i});
        } else if (ip > rough_queue.top().first) {
            rough_queue.push({ip, i});
            rough_queue.pop();
        }
    }

    // 精排
    std::vector<uint32_t> candidates;
    candidates.reserve(p);
    while (!rough_queue.empty()) {
        candidates.push_back(rough_queue.top().second);
        rough_queue.pop();
    }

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
