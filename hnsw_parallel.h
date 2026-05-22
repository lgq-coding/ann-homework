// hnsw_parallel.h
#pragma once

#include <queue>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <cstdio>
#include "hnswlib/hnswlib/hnswlib.h"

// 全局单例索引（与 baseline 共用，避免重复构建）
// inline hnswlib::HierarchicalNSW<float>* get_hnsw_index(const float* base, size_t base_num, size_t dim,
//                                                        const std::string& index_path = "files/hnsw.index",
//                                                        int M = 16, int ef_construction = 200) {
//     static hnswlib::HierarchicalNSW<float>* index = nullptr;
//     static std::once_flag init_flag;

//     std::call_once(init_flag, [&]() {
//         FILE* f = fopen(index_path.c_str(), "rb");
//         if (f) {
//             fclose(f);
//             hnswlib::L2Space* space = new hnswlib::L2Space(dim);
//             index = new hnswlib::HierarchicalNSW<float>(space, base_num);
//             index->loadIndex(index_path, space, base_num);
//             printf("Loaded HNSW index from %s\n", index_path.c_str());
//         } else {
//             hnswlib::L2Space* space = new hnswlib::L2Space(dim);
//             index = new hnswlib::HierarchicalNSW<float>(space, base_num, M, ef_construction);
//             for (size_t i = 0; i < base_num; ++i) {
//                 index->addPoint(base + i * dim, i);
//             }
//             index->saveIndex(index_path);
//             printf("Built HNSW index and saved to %s\n", index_path.c_str());
//         }
//     });
//     return index;
// }

// 并行搜索：多入口点（每个线程独立搜索，最后合并）
// 参数：base, query, base_number, vecdim, k, num_entries (线程数), ef_search
inline std::priority_queue<std::pair<float, uint32_t>>
hnsw_search_parallel(float* base, float* query, size_t base_number, size_t vecdim,
                     size_t k, int num_entries, int ef_search) {
    auto index = get_hnsw_index(base, base_number, vecdim);
    index->setEf(ef_search);

    std::vector<std::priority_queue<std::pair<float, uint32_t>>> local_results(num_entries);
    std::vector<std::thread> threads;

    for (int t = 0; t < num_entries; ++t) {
        threads.emplace_back([index, query, k, &local_results, t]() {
            auto result = index->searchKnn(query, k);
            std::priority_queue<std::pair<float, uint32_t>> converted;
            while (!result.empty()) {
                converted.push({result.top().first, static_cast<uint32_t>(result.top().second)});
                result.pop();
            }
            local_results[t] = std::move(converted);
        });
    }
    for (auto& th : threads) th.join();

    // 合并所有局部堆，选出全局最小的 k 个距离
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first > b.first; }; // 小顶堆
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> global_heap(cmp);

    for (auto& heap : local_results) {
        std::vector<Pair> items;
        while (!heap.empty()) {
            items.push_back(heap.top());
            heap.pop();
        }
        for (auto& item : items) {
            if (global_heap.size() < k) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.pop();
                global_heap.push(item);
            }
        }
    }

    // 转回大顶堆返回
    std::priority_queue<std::pair<float, uint32_t>> result;
    while (!global_heap.empty()) {
        result.push(global_heap.top());
        global_heap.pop();
    }
    return result;
}