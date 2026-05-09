#pragma once
#include <queue>
#include <vector>
#include <cfloat>
#include <cstdint>
#include "simd8_neon.h"

extern std::vector<uint8_t> sq_codes;
extern std::vector<float> sq_min;
extern std::vector<float> sq_max;
extern bool sq_built;


inline uint32_t L1U8SIMD(const uint8_t* a, const uint8_t* b, int dim) {
    uint32x4_t sum = vdupq_n_u32(0);
    for(int i = 0; i < dim; i += 16){
        __builtin_prefetch(a + i + 16,0,1);
        __builtin_prefetch(b + i + 16,0,1);
        uint8x16_t va = vld1q_u8(a + i);
        uint8x16_t vb = vld1q_u8(b + i);
        uint8x16_t diff = vabdq_u8(va, vb);
        uint16x8_t diff_low = vmovl_u8(vget_low_u8(diff));
        uint16x8_t diff_high = vmovl_u8(vget_high_u8(diff));
        sum = vaddq_u32(sum, vpaddlq_u16(diff_low));
        sum = vaddq_u32(sum, vpaddlq_u16(diff_high));
    }
    return vaddvq_u32(sum);
}

float SQInnerProductSIMD(const float* a, const float* b, int dim) {
    simd8float32 sum(0.0f);
    for (int i=0; i < dim; i += 8) {
        __builtin_prefetch(a + i + 16,0,1);//预取下一轮需要访问的数据，减少内存访问延迟
        __builtin_prefetch(b + i + 16,0,1);
        simd8float32 va(a + i);
        simd8float32 vb(b + i);
        sum += va * vb;
    }
    
    float32x4_t low=sum.data.val[0];
    float32x4_t high=sum.data.val[1];
    float result = vaddvq_f32(low) + vaddvq_f32(high);//使用水平求和指令 vaddvq_f32 简化结尾累加
    return 1.0f - result; 
}

inline void build_sq_index(const float* base, size_t base_number, size_t vecdim) {
    sq_min.assign(vecdim, FLT_MAX);
    sq_max.assign(vecdim, -FLT_MAX);

    for(size_t i = 0; i < base_number; ++i) {
        const float* v = base + i * vecdim;
        for(size_t d = 0; d < vecdim; ++d) {
            if(v[d] < sq_min[d]) sq_min[d] = v[d];
            if(v[d] > sq_max[d]) sq_max[d] = v[d];
        }
    }

    sq_codes.resize(base_number * vecdim);
    for(size_t i = 0; i < base_number; ++i) {
        const float* v = base + i * vecdim;
        uint8_t* q = sq_codes.data() + i * vecdim;
        for(size_t d = 0; d < vecdim; ++d) {
            float range = sq_max[d] - sq_min[d];
            float norm = (range > 1e-8f) ? (v[d] - sq_min[d]) / range : 0.5f;
            q[d] = (uint8_t)(255.0f * norm);
        }
    }
    sq_built = true;
}

inline std::priority_queue<std::pair<float, uint32_t> > sq_search(float* base, float* query, size_t base_number, size_t vecdim, size_t k, size_t p) {
    if(!sq_built) return {};
    // 1、量化查询向量
    std::vector<uint8_t> q_quant(vecdim);
    for(size_t d = 0; d < vecdim; ++d) {
        float range = sq_max[d] - sq_min[d];
        float norm = (range > 1e-8f) ? (query[d] - sq_min[d]) / range : 0.5f;
        q_quant[d] = (uint8_t)(255.0f * norm);
    }
    // 2、粗排
    std::priority_queue<std::pair<uint32_t, uint32_t> > rough_q;
    for(size_t i = 0; i < base_number; ++i) {
        uint32_t dis = L1U8SIMD(sq_codes.data() + i * vecdim, q_quant.data(), vecdim);
        if(rough_q.size() < p) {
            rough_q.push({dis, i});
        } else if(dis < rough_q.top().first) {
            rough_q.push({dis, i});
            rough_q.pop();
        }
    }
    // 3、收集候选索引
    std::vector<uint32_t> candidates;
    candidates.reserve(p);
    while(!rough_q.empty()) {
        candidates.push_back(rough_q.top().second);
        rough_q.pop();
    }
    // 4、精排
    std::priority_queue<std::pair<float, uint32_t> > final_q;
    for(uint32_t idx : candidates) {
        float dis = SQInnerProductSIMD(base + idx * vecdim, query, vecdim);
        if(final_q.size() < k) {
            final_q.push({dis, idx});
        } else if(dis < final_q.top().first) {
            final_q.push({dis, idx});
            final_q.pop();
        }
    }
    return final_q;
}

