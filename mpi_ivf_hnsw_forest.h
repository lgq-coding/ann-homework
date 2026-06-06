#ifndef MPI_IVF_HNSW_FOREST_H
#define MPI_IVF_HNSW_FOREST_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstring>
#include <unordered_set>
#include "hnswlib/hnswlib/hnswlib.h"
#include "ivf_simd.h"

// 分布式倒排森林结构
struct InvertedForest {
    std::vector<std::vector<uint32_t>> local_lists;   // 本进程负责的倒排列表（每个簇一个）
    std::vector<size_t> local_cluster_ids;            // 对应簇的全局ID
    size_t nlist_local;
    size_t dim;
};

// 构建全局 IVF 索引，广播中心点，每个进程构建相同的第一层 HNSW（中心图）
// 返回森林结构 + 第一层 HNSW 指针（所有进程拥有相同指针，但各自独立分配内存）
inline std::pair<InvertedForest, hnswlib::HierarchicalNSW<float>*>
mpi_build_inverted_forest(const float* base, size_t base_num, size_t dim,
                          size_t nlist, int rank, int size,
                          int M = 16, int ef_construction = 200) {
    InvertedForest forest;
    forest.dim = dim;

    // 0号进程构建全局 IVF 索引
    IVFIndex global_ivf;
    if (rank == 0) {
        global_ivf = build_ivf_index(base, base_num, dim, nlist);
    }

    // 广播簇中心
    size_t nlist_global = nlist;
    MPI_Bcast(&nlist_global, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    std::vector<float> centers(nlist_global * dim);
    if (rank == 0) {
        memcpy(centers.data(), global_ivf.centroids.data(), nlist_global * dim * sizeof(float));
    }
    MPI_Bcast(centers.data(), nlist_global * dim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 构建第一层 HNSW
    hnswlib::L2Space* space = new hnswlib::L2Space(dim);
    hnswlib::HierarchicalNSW<float>* first_level =
        new hnswlib::HierarchicalNSW<float>(space, nlist_global, M, ef_construction);
    for (size_t c = 0; c < nlist_global; ++c) {
        first_level->addPoint(centers.data() + c * dim, c);
    }

    // 广播每个簇的倒排列表大小和内容（所有进程获得完整列表）
    // 这样每个进程都有全局倒排列表，然后只保留自己负责的部分。
    std::vector<std::vector<uint32_t>> full_lists(nlist_global);
    if (rank == 0) {
        for (size_t c = 0; c < nlist_global; ++c) {
            full_lists[c] = global_ivf.inverted_lists[c];
        }
    }
    // 广播每个簇的列表大小
    for (size_t c = 0; c < nlist_global; ++c) {
        size_t list_sz = 0;
        if (rank == 0) list_sz = full_lists[c].size();
        MPI_Bcast(&list_sz, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        if (rank != 0) full_lists[c].resize(list_sz);
        if (list_sz > 0) {
            MPI_Bcast(full_lists[c].data(), list_sz, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
        }
    }

    // 确定本进程负责的簇范围
    size_t cluster_per_proc = (nlist_global + size - 1) / size;
    size_t start = rank * cluster_per_proc;
    size_t end = std::min(start + cluster_per_proc, nlist_global);
    forest.nlist_local = end - start;
    forest.local_cluster_ids.resize(forest.nlist_local);
    forest.local_lists.resize(forest.nlist_local);
    for (size_t i = 0; i < forest.nlist_local; ++i) {
        size_t c = start + i;
        forest.local_cluster_ids[i] = c;
        forest.local_lists[i] = std::move(full_lists[c]);
    }

    return {forest, first_level};
}

// 释放资源
inline void free_inverted_forest(InvertedForest& forest) {
    forest.local_lists.clear();
    forest.local_cluster_ids.clear();
}

// 本地搜索：使用第一层 HNSW 找到最近的 probe 个簇，然后扫描本地倒排列表中属于这些簇的向量
// base: 全局原始向量数据（所有进程都有完整副本）
inline std::vector<std::pair<float, uint32_t>> local_forest_search(
    hnswlib::HierarchicalNSW<float>* first_level,
    const InvertedForest& forest,
    const float* base,
    const float* query,
    size_t p, int probe) {
    if (!first_level) return {};

    // 第一层 HNSW 搜索，得到最近的 probe 个簇
    first_level->setEf(probe);
    auto top = first_level->searchKnn(query, probe);
    std::unordered_set<size_t> target_clusters;
    while (!top.empty()) {
        target_clusters.insert(top.top().second);
        top.pop();
    }

    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);
    size_t dim = forest.dim;

    for (size_t i = 0; i < forest.nlist_local; ++i) {
        size_t cid = forest.local_cluster_ids[i];
        if (target_clusters.find(cid) == target_clusters.end()) continue;
        for (uint32_t idx : forest.local_lists[i]) {
            const float* vec = base + idx * dim;
            float dist = InnerProductSIMD(query, vec, dim);   // 距离越小越近
            if (heap.size() < p) {
                heap.push({dist, idx});
            } else if (dist < heap.top().first) {
                heap.push({dist, idx});
                heap.pop();
            }
        }
    }

    // 转为升序 vector 返回
    std::vector<Pair> local_candidates;
    local_candidates.reserve(heap.size());
    while (!heap.empty()) {
        local_candidates.push_back(heap.top());
        heap.pop();
    }
    std::reverse(local_candidates.begin(), local_candidates.end());
    return local_candidates;
}

// MPI 归并函数（与之前版本相同）
// inline std::priority_queue<std::pair<float, uint32_t>> mpi_merge_topk(
//     const std::vector<std::pair<float, uint32_t>>& local_candidates,
//     int rank, int size, size_t k) {
//     int local_cnt = static_cast<int>(local_candidates.size());
//     std::vector<int> recv_counts(size, 0);
//     MPI_Gather(&local_cnt, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

//     if (rank == 0) {
//         int total = 0;
//         for (int c : recv_counts) total += c;
//         std::vector<float> all_dists(total);
//         std::vector<uint32_t> all_idxs(total);
//         int offset = 0;
//         // 自己的结果
//         for (int i = 0; i < local_cnt; ++i) {
//             all_dists[offset + i] = local_candidates[i].first;
//             all_idxs[offset + i] = local_candidates[i].second;
//         }
//         offset += local_cnt;
//         // 接收其他进程的结果
//         for (int p = 1; p < size; ++p) {
//             if (recv_counts[p] > 0) {
//                 MPI_Recv(&all_dists[offset], recv_counts[p], MPI_FLOAT, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
//                 MPI_Recv(&all_idxs[offset], recv_counts[p], MPI_UNSIGNED, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
//                 offset += recv_counts[p];
//             }
//         }
//         // 归并得到全局 top-k
//         using Pair = std::pair<float, uint32_t>;
//         auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
//         std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> global_heap(cmp);
//         for (int i = 0; i < total; ++i) {
//             Pair item = {all_dists[i], all_idxs[i]};
//             if (global_heap.size() < k) {
//                 global_heap.push(item);
//             } else if (item.first < global_heap.top().first) {
//                 global_heap.push(item);
//                 global_heap.pop();
//             }
//         }
//         // 转换为默认大顶堆返回（与 flat_search 等接口兼容）
//         std::priority_queue<std::pair<float, uint32_t>> result;
//         while (!global_heap.empty()) {
//             result.push(global_heap.top());
//             global_heap.pop();
//         }
//         return result;
//     } else {
//         // 非0进程发送结果
//         if (local_cnt > 0) {
//             std::vector<float> send_dists(local_cnt);
//             std::vector<uint32_t> send_idxs(local_cnt);
//             for (int i = 0; i < local_cnt; ++i) {
//                 send_dists[i] = local_candidates[i].first;
//                 send_idxs[i] = local_candidates[i].second;
//             }
//             MPI_Send(send_dists.data(), local_cnt, MPI_FLOAT, 0, 0, MPI_COMM_WORLD);
//             MPI_Send(send_idxs.data(), local_cnt, MPI_UNSIGNED, 0, 0, MPI_COMM_WORLD);
//         }
//         return {};
//     }
// }

#endif // MPI_IVF_HNSW_FOREST_H