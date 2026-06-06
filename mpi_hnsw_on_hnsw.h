// mpi_hnsw_on_hnsw_ivf.h
#ifndef MPI_HNSW_ON_HNSW_IVF_H
#define MPI_HNSW_ON_HNSW_IVF_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstring>
#include <unordered_set>
#include <numeric>
#include "hnswlib/hnswlib/hnswlib.h"
#include "ivf_simd.h"          // 提供 build_ivf_index, IVFIndex, InnerProductSIMD

// 两层 HNSW 索引结构
struct TwoLevelHNSW {
    hnswlib::HierarchicalNSW<float>* first_level;          // 第一层 HNSW，节点是 IVF 聚类中心
    std::vector<hnswlib::HierarchicalNSW<float>*> second_level; // 第二层子图，每个簇一个 HNSW
    std::vector<size_t> cluster_global_ids;                // 第二层子图对应的全局簇ID
    size_t dim;
};

// 释放资源
inline void free_hnsw_on_hnsw(TwoLevelHNSW& idx) {
    if (idx.first_level) delete idx.first_level;
    for (auto hnsw : idx.second_level) if (hnsw) delete hnsw;
    idx.second_level.clear();
}

// 构建两层 HNSW 索引（所有进程参与，每个进程负责部分第二层子图）
inline TwoLevelHNSW mpi_build_hnsw_on_hnsw(const float* base, size_t base_num, size_t dim,
                                               size_t nlist, int rank, int size,
                                               int M1 = 16, int ef_construction1 = 200,
                                               int M2 = 16, int ef_construction2 = 200) {
    TwoLevelHNSW idx;
    idx.dim = dim;

    // 0号进程构建全局 IVF 索引
    IVFIndex global_ivf;
    if (rank == 0) {
        global_ivf = build_ivf_index(base, base_num, dim, nlist);
    }

    // 广播聚类中心（所有进程都需要构建第一层 HNSW）
    size_t nlist_global = nlist;
    MPI_Bcast(&nlist_global, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    std::vector<float> centers(nlist_global * dim);
    if (rank == 0) {
        std::memcpy(centers.data(), global_ivf.centroids.data(), nlist_global * dim * sizeof(float));
    }
    MPI_Bcast(centers.data(), nlist_global * dim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 所有进程构建相同的第一层 HNSW
    hnswlib::L2Space* space1 = new hnswlib::L2Space(dim);
    idx.first_level = new hnswlib::HierarchicalNSW<float>(space1, nlist_global, M1, ef_construction1);
    for (size_t c = 0; c < nlist_global; ++c) {
        idx.first_level->addPoint(centers.data() + c * dim, c);
    }

    // 分配簇给各进程（轮询分配，用于第二层）
    size_t cluster_per_proc = (nlist_global + size - 1) / size;
    size_t start = rank * cluster_per_proc;
    size_t end = std::min(start + cluster_per_proc, nlist_global);
    idx.cluster_global_ids.resize(end - start);
    for (size_t i = 0; i < end - start; ++i) idx.cluster_global_ids[i] = start + i;

    if (rank == 0) {
        // 发送倒排列表数据给其他进程
        for (int p = 1; p < size; ++p) {
            size_t p_start = p * cluster_per_proc;
            size_t p_end = std::min(p_start + cluster_per_proc, nlist_global);
            size_t p_nlist = p_end - p_start;
            MPI_Send(&p_nlist, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
            for (size_t c = p_start; c < p_end; ++c) {
                size_t list_sz = global_ivf.inverted_lists[c].size();
                MPI_Send(&list_sz, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
                if (list_sz > 0) {
                    MPI_Send(global_ivf.inverted_lists[c].data(), list_sz, MPI_UNSIGNED, p, 0, MPI_COMM_WORLD);
                }
            }
        }
        // 0号进程自己的第二层子图
        idx.second_level.resize(end - start, nullptr);
        for (size_t i = 0; i < end - start; ++i) {
            size_t c = start + i;
            const auto& vec_list = global_ivf.inverted_lists[c];
            size_t cluster_size = vec_list.size();
            if (cluster_size == 0) continue;
            std::vector<float> cluster_vecs(cluster_size * dim);
            for (size_t j = 0; j < cluster_size; ++j) {
                uint32_t global_idx = vec_list[j];
                std::memcpy(&cluster_vecs[j * dim], base + global_idx * dim, dim * sizeof(float));
            }
            hnswlib::L2Space* space2 = new hnswlib::L2Space(dim);
            hnswlib::HierarchicalNSW<float>* hnsw = new hnswlib::HierarchicalNSW<float>(space2, cluster_size, M2, ef_construction2);
            for (size_t j = 0; j < cluster_size; ++j) {
                hnsw->addPoint(&cluster_vecs[j * dim], vec_list[j]);
            }
            idx.second_level[i] = hnsw;
        }
    } else {
        // 非0进程接收倒排列表并构建第二层子图
        size_t p_nlist;
        MPI_Recv(&p_nlist, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        idx.second_level.resize(p_nlist, nullptr);
        for (size_t i = 0; i < p_nlist; ++i) {
            size_t list_sz;
            MPI_Recv(&list_sz, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (list_sz > 0) {
                std::vector<uint32_t> ids(list_sz);
                MPI_Recv(ids.data(), list_sz, MPI_UNSIGNED, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                std::vector<float> cluster_vecs(list_sz * dim);
                for (size_t j = 0; j < list_sz; ++j) {
                    uint32_t global_idx = ids[j];
                    std::memcpy(&cluster_vecs[j * dim], base + global_idx * dim, dim * sizeof(float));
                }
                hnswlib::L2Space* space2 = new hnswlib::L2Space(dim);
                hnswlib::HierarchicalNSW<float>* hnsw = new hnswlib::HierarchicalNSW<float>(space2, list_sz, M2, ef_construction2);
                for (size_t j = 0; j < list_sz; ++j) {
                    hnsw->addPoint(&cluster_vecs[j * dim], ids[j]);
                }
                idx.second_level[i] = hnsw;
            }
        }
    }
    return idx;
}

// 本地搜索（每个进程调用，返回局部候选）
inline std::vector<std::pair<float, uint32_t>> local_hnsw_on_hnsw_search(
    const TwoLevelHNSW& idx,
    const float* query,
    size_t p, int ef_search, int probe) {
    if (!idx.first_level) return {};
    // 第一层 HNSW 搜索，找到最近的 probe 个簇
    idx.first_level->setEf(probe);
    auto top = idx.first_level->searchKnn(query, probe);
    std::unordered_set<size_t> target_clusters;
    while (!top.empty()) {
        target_clusters.insert(top.top().second);
        top.pop();
    }
    // 在本地拥有的第二层子图中，只搜索那些属于 target_clusters 的
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);
    for (size_t i = 0; i < idx.second_level.size(); ++i) {
        size_t cid = idx.cluster_global_ids[i];
        if (target_clusters.find(cid) == target_clusters.end()) continue;
        auto hnsw = idx.second_level[i];
        if (!hnsw) continue;
        hnsw->setEf(ef_search);
        auto result = hnsw->searchKnn(query, p);
        while (!result.empty()) {
            float d = result.top().first;
            uint32_t global_idx = result.top().second;
            if (heap.size() < p) {
                heap.push({d, global_idx});
            } else if (d < heap.top().first) {
                heap.push({d, global_idx});
                heap.pop();
            }
            result.pop();
        }
    }
    // 转换为升序 vector
    std::vector<Pair> local_candidates;
    local_candidates.reserve(heap.size());
    while (!heap.empty()) {
        local_candidates.push_back(heap.top());
        heap.pop();
    }
    std::reverse(local_candidates.begin(), local_candidates.end());
    return local_candidates;
}

// MPI 归并函数（收集所有进程的局部候选，0号进程返回全局 top-k）
inline std::priority_queue<std::pair<float, uint32_t>> mpi_merge_topk(
    const std::vector<std::pair<float, uint32_t>>& local_candidates,
    int rank, int size, size_t k) {
    int local_cnt = static_cast<int>(local_candidates.size());
    std::vector<int> recv_counts(size, 0);
    MPI_Gather(&local_cnt, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int total = 0;
        for (int c : recv_counts) total += c;
        std::vector<float> all_dists(total);
        std::vector<uint32_t> all_idxs(total);
        int offset = 0;
        // 自己的结果
        for (int i = 0; i < local_cnt; ++i) {
            all_dists[offset + i] = local_candidates[i].first;
            all_idxs[offset + i] = local_candidates[i].second;
        }
        offset += local_cnt;
        // 接收其他进程的结果
        for (int p = 1; p < size; ++p) {
            if (recv_counts[p] > 0) {
                MPI_Recv(&all_dists[offset], recv_counts[p], MPI_FLOAT, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Recv(&all_idxs[offset], recv_counts[p], MPI_UNSIGNED, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                offset += recv_counts[p];
            }
        }
        // 归并得到全局最小的 k 个距离
        using Pair = std::pair<float, uint32_t>;
        auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
        std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> global_heap(cmp);
        for (int i = 0; i < total; ++i) {
            Pair item = {all_dists[i], all_idxs[i]};
            if (global_heap.size() < k) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.push(item);
                global_heap.pop();
            }
        }
        // 转换为默认大顶堆返回（与 flat_search 等接口兼容）
        std::priority_queue<std::pair<float, uint32_t>> result;
        while (!global_heap.empty()) {
            result.push(global_heap.top());
            global_heap.pop();
        }
        return result;
    } else {
        // 非0进程发送局部结果
        if (local_cnt > 0) {
            std::vector<float> send_dists(local_cnt);
            std::vector<uint32_t> send_idxs(local_cnt);
            for (int i = 0; i < local_cnt; ++i) {
                send_dists[i] = local_candidates[i].first;
                send_idxs[i] = local_candidates[i].second;
            }
            MPI_Send(send_dists.data(), local_cnt, MPI_FLOAT, 0, 0, MPI_COMM_WORLD);
            MPI_Send(send_idxs.data(), local_cnt, MPI_UNSIGNED, 0, 0, MPI_COMM_WORLD);
        }
        return {};
    }
}

#endif // MPI_HNSW_ON_HNSW_IVF_H