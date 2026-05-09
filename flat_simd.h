#pragma once
#include <queue>
#include "simd8_neon.h"


float InnerProductSIMD(const float* a, const float* b, int dim) {
    simd8float32 sum(0.0f);
    for (int i=0; i < dim; i += 8) {
        __builtin_prefetch(a + i + 16,0,1);//预取下一轮需要访问的数据，减少内存访问延迟
        __builtin_prefetch(b + i + 16,0,1);
        simd8float32 va(a + i);
        simd8float32 vb(b + i);
        sum += va * vb;
    }
    // float temp[8];
    // sum.store(temp);
    // float result = 0.0f;
    // for (int i=0; i < 8; ++i) {
    //     result += temp[i];
    // }
    float32x4_t low=sum.data.val[0];
    float32x4_t high=sum.data.val[1];
    float result = vaddvq_f32(low) + vaddvq_f32(high);//使用水平求和指令 vaddvq_f32 简化结尾累加
    return 1.0f - result; 
}

std::priority_queue<std::pair<float, uint32_t> > new_flat_search(float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t> > q;

    for(int i = 0; i < base_number; ++i) {
        float dis= InnerProductSIMD(base + i*vecdim, query, vecdim);

        if(q.size() < k) {
            q.push({dis, i});
        } else {
            if(dis < q.top().first) {
                q.push({dis, i});
                q.pop();
            }
        }
    }
    return q;
}

