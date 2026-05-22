#include <pthread.h>
#include <vector>
#include <algorithm>
#include <queue>
#include <cstdint>
#include "simd8_neon.h"

// 线程参数
struct FlatThreadParam {
    const float* base;
    const float* query;
    size_t dim;
    size_t start_idx;
    size_t end_idx;      // 不包含
    size_t p;            // 每个线程保留的局部候选数 (p >= k)
    std::vector<std::pair<float, uint32_t>>* local_result;  // 输出升序 (距离小 -> 大)
};

void* flat_worker_pthread(void* arg) {
    
    auto* p = static_cast<FlatThreadParam*>(arg);
    
    using Pair = std::pair<float, uint32_t>;
    // 大顶堆：保留距离最小的 p 个 (堆顶是这 p 个中距离最大的)
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> local_heap(cmp);

    for (size_t i = p->start_idx; i < p->end_idx; ++i) {
        float dis = InnerProductSIMD(p->base + i * p->dim, p->query, p->dim);
        if (local_heap.size() < p->p) {
            local_heap.emplace(dis, i);
        } else if (dis < local_heap.top().first) {
            local_heap.emplace(dis, i);
            local_heap.pop();
        }
    }

    // 转存为升序 vector (距离从小到大)
    p->local_result->clear();
    p->local_result->reserve(local_heap.size());
    while (!local_heap.empty()) {
        p->local_result->push_back(local_heap.top());
        local_heap.pop();
    }
    // 此时 vector 是降序（大顶堆 pop 出距离从大到小），反转得到升序
    std::reverse(p->local_result->begin(), p->local_result->end());
    return nullptr;
}

// 主函数：并行 flat search，返回大顶堆（与 new_flat_search 格式一致）
std::priority_queue<std::pair<float, uint32_t>> flat_search_parallel_pthread(
    float* base, float* query, size_t base_number, size_t vecdim,
    size_t k, size_t p, int num_threads) {
    

    if (p < k) p = k;   // 保证 p >= k

    // 划分区间
    size_t chunk = (base_number + num_threads - 1) / num_threads;
    std::vector<FlatThreadParam> params(num_threads);
    std::vector<std::vector<std::pair<float, uint32_t>>> local_results(num_threads);
    std::vector<pthread_t> threads(num_threads);

    for (int t = 0; t < num_threads; ++t) {
        params[t] = {
            base, query, vecdim,
            t * chunk,
            std::min((t+1) * chunk, base_number),
            p,
            &local_results[t]
        };
        pthread_create(&threads[t], nullptr, flat_worker_pthread, &params[t]);
    }
    for (int t = 0; t < num_threads; ++t) {
        pthread_join(threads[t], nullptr);
    }

    
    // 使用默认大顶堆（堆顶是当前堆中的最大值）
    std::priority_queue<std::pair<float, uint32_t>> global_heap;

    for (auto& vec : local_results) {
        for (auto& item : vec) {
            if (global_heap.size() < k) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.pop();
                global_heap.push(item);
            }
        }
    }

    // 直接返回，类型完全匹配
    return global_heap;
}