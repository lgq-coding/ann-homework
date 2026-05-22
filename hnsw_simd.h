// hnsw_simd.h
#pragma once

#include <queue>
#include <cstdint>
#include <mutex>
#include <string>
#include <cstdio>
#include "hnswlib/hnswlib/hnswlib.h"

// 全局单例 HNSW 索引（线程安全，支持从文件加载或新建）
inline hnswlib::HierarchicalNSW<float>* get_hnsw_index(const float* base, size_t base_num, size_t dim,
                                                       const std::string& index_path = "files/hnsw.index",
                                                       int M = 16, int ef_construction = 200) {
    static hnswlib::HierarchicalNSW<float>* index = nullptr;
    static std::once_flag init_flag;

    std::call_once(init_flag, [&]() {
        // 检查索引文件是否存在
        FILE* f = fopen(index_path.c_str(), "rb");
        if (f) {
            fclose(f);
            // 加载已存在的索引
            hnswlib::L2Space* space = new hnswlib::L2Space(dim);
            index = new hnswlib::HierarchicalNSW<float>(space, base_num);
            index->loadIndex(index_path, space, base_num);
            printf("Loaded HNSW index from %s\n", index_path.c_str());
        } else {
            // 构建新索引
            hnswlib::L2Space* space = new hnswlib::L2Space(dim);
            index = new hnswlib::HierarchicalNSW<float>(space, base_num, M, ef_construction);
            for (size_t i = 0; i < base_num; ++i) {
                index->addPoint(base + i * dim, i);
            }
            index->saveIndex(index_path);
            printf("Built HNSW index and saved to %s\n", index_path.c_str());
        }
    });
    return index;
}

// 设置查询时的 ef 参数
inline void hnsw_set_ef(int ef) {
    auto idx = get_hnsw_index(nullptr, 0, 0);
    idx->setEf(ef);
}

// HNSW 串行搜索（baseline）
inline std::priority_queue<std::pair<float, uint32_t>>
hnsw_search(float* base, float* query, size_t base_number, size_t vecdim, size_t k, int ef_search) {
    auto index = get_hnsw_index(base, base_number, vecdim);
    index->setEf(ef_search);
    auto result = index->searchKnn(query, k);
    std::priority_queue<std::pair<float, uint32_t>> converted;
    while (!result.empty()) {
        converted.push({result.top().first, static_cast<uint32_t>(result.top().second)});
        result.pop();
    }
    return converted;
}