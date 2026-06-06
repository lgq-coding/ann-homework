// mpi_ivf_hnsw.h
#ifndef MPI_IVF_HNSW_H
#define MPI_IVF_HNSW_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstring>
#include "hnswlib/hnswlib/hnswlib.h"
#include "ivf_simd.h"          // 提供 IVFIndex, build_ivf_index, InnerProductSIMD

struct DistributedIVFHNSW {
    std::vector<hnswlib::HierarchicalNSW<float>*> subgraphs;
    std::vector<size_t> cluster_global_ids;
    std::vector<std::vector<uint32_t>> cluster_indices;
    size_t nlist_local;
    size_t dim;
};

// 构建分布式 IVF-HNSW 索引（每个进程为自己负责的簇构建 HNSW）
inline DistributedIVFHNSW mpi_build_ivf_hnsw(const float* base, size_t base_num, size_t dim,
                                             size_t nlist, int rank, int size,
                                             int M = 16, int ef_construction = 200) {
    DistributedIVFHNSW dist;
    dist.dim = dim;
    // 简单平均分配簇（可改为按大小负载均衡）
    size_t cluster_per_proc = (nlist + size - 1) / size;
    size_t start = rank * cluster_per_proc;
    size_t end = std::min(start + cluster_per_proc, nlist);
    dist.nlist_local = end - start;

    IVFIndex global_index;
    if (rank == 0) {
        global_index = build_ivf_index(base, base_num, dim, nlist);
    }

    if (rank == 0) {
        // 分配簇给各进程（简单轮询）
        std::vector<std::vector<size_t>> proc_clusters(size);
        for (size_t c = 0; c < nlist; ++c) {
            int target = c / cluster_per_proc;
            proc_clusters[target].push_back(c);
        }
        // 发送给其他进程
        for (int p = 1; p < size; ++p) {
            size_t p_nlist = proc_clusters[p].size();
            MPI_Send(&p_nlist, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
            if (p_nlist == 0) continue;
            MPI_Send(proc_clusters[p].data(), p_nlist, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
            for (size_t c : proc_clusters[p]) {
                size_t list_sz = global_index.inverted_lists[c].size();
                MPI_Send(&list_sz, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
                if (list_sz > 0)
                    MPI_Send(global_index.inverted_lists[c].data(), list_sz, MPI_UNSIGNED, p, 0, MPI_COMM_WORLD);
            }
        }
        // 0号进程自己的数据
        dist.nlist_local = proc_clusters[0].size();
        dist.cluster_global_ids = proc_clusters[0];
        dist.cluster_indices.resize(dist.nlist_local);
        for (size_t i = 0; i < dist.nlist_local; ++i) {
            size_t c = dist.cluster_global_ids[i];
            dist.cluster_indices[i] = global_index.inverted_lists[c];
        }
    } else {
        MPI_Recv(&dist.nlist_local, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (dist.nlist_local > 0) {
            dist.cluster_global_ids.resize(dist.nlist_local);
            MPI_Recv(dist.cluster_global_ids.data(), dist.nlist_local, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            dist.cluster_indices.resize(dist.nlist_local);
            for (size_t i = 0; i < dist.nlist_local; ++i) {
                size_t list_sz;
                MPI_Recv(&list_sz, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (list_sz > 0) {
                    dist.cluster_indices[i].resize(list_sz);
                    MPI_Recv(dist.cluster_indices[i].data(), list_sz, MPI_UNSIGNED, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                }
            }
        }
    }

    // 每个进程为自己的簇构建 HNSW 子图
    dist.subgraphs.resize(dist.nlist_local, nullptr);
    for (size_t i = 0; i < dist.nlist_local; ++i) {
        size_t cluster_size = dist.cluster_indices[i].size();
        if (cluster_size == 0) continue;
        // 收集簇内原始向量
        std::vector<float> cluster_vecs(cluster_size * dim);
        for (size_t j = 0; j < cluster_size; ++j) {
            uint32_t global_idx = dist.cluster_indices[i][j];
            memcpy(&cluster_vecs[j * dim], base + global_idx * dim, dim * sizeof(float));
        }
        hnswlib::L2Space* space = new hnswlib::L2Space(dim);
        hnswlib::HierarchicalNSW<float>* hnsw = new hnswlib::HierarchicalNSW<float>(space, cluster_size, M, ef_construction);
        for (size_t j = 0; j < cluster_size; ++j) {
            uint32_t global_idx = dist.cluster_indices[i][j];
            hnsw->addPoint(&cluster_vecs[j * dim], global_idx);
        }
        dist.subgraphs[i] = hnsw;
    }
    return dist;
}

inline void free_ivf_hnsw(DistributedIVFHNSW& dist) {
    for (auto hnsw : dist.subgraphs) {
        if (hnsw) delete hnsw;
    }
    dist.subgraphs.clear();
}

// 本地搜索：在每个子图上执行 HNSW 搜索（串行），合并局部 top-p
inline std::vector<std::pair<float, uint32_t>> local_hnsw_search(const DistributedIVFHNSW& dist,
                                                                 const float* query,
                                                                 size_t p, int ef_search) {
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);
    for (size_t i = 0; i < dist.nlist_local; ++i) {
        if (!dist.subgraphs[i]) continue;
        dist.subgraphs[i]->setEf(ef_search);
        auto result = dist.subgraphs[i]->searchKnn(query, p);
        while (!result.empty()) {
            float d = result.top().first;
            uint32_t idx = result.top().second;
            if (heap.size() < p) {
                heap.push({d, idx});
            } else if (d < heap.top().first) {
                heap.push({d, idx});
                heap.pop();
            }
            result.pop();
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

// MPI 并行 IVF-HNSW 搜索（串行版本）
inline std::priority_queue<std::pair<float, uint32_t>> mpi_ivf_hnsw_search(
    const float* query,
    const DistributedIVFHNSW& dist,
    size_t k, size_t p, int ef_search,
    int rank, int size) {
    size_t dim = dist.dim;

    // 广播查询
    float* q_buf = new float[dim];
    if (rank == 0) std::memcpy(q_buf, query, dim * sizeof(float));
    MPI_Bcast(q_buf, dim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 本地搜索
    auto local_candidates = local_hnsw_search(dist, q_buf, p, ef_search);
    delete[] q_buf;

    // 收集各进程候选数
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
        // 接收其他进程
        for (int p = 1; p < size; ++p) {
            if (recv_counts[p] > 0) {
                MPI_Recv(&all_dists[offset], recv_counts[p], MPI_FLOAT, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Recv(&all_idxs[offset], recv_counts[p], MPI_UNSIGNED, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                offset += recv_counts[p];
            }
        }
        // 合并全局 top-p
        using Pair = std::pair<float, uint32_t>;
        auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
        std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> global_heap(cmp);
        for (int i = 0; i < total; ++i) {
            Pair item = {all_dists[i], all_idxs[i]};
            if (global_heap.size() < p) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.push(item);
                global_heap.pop();
            }
        }
        // 转为默认大顶堆返回
        std::priority_queue<std::pair<float, uint32_t>> result;
        while (!global_heap.empty()) {
            result.push(global_heap.top());
            global_heap.pop();
        }
        return result;
    } else {
        // 非0进程发送结果
        std::vector<float> send_dists(local_cnt);
        std::vector<uint32_t> send_idxs(local_cnt);
        for (int i = 0; i < local_cnt; ++i) {
            send_dists[i] = local_candidates[i].first;
            send_idxs[i] = local_candidates[i].second;
        }
        MPI_Send(send_dists.data(), local_cnt, MPI_FLOAT, 0, 0, MPI_COMM_WORLD);
        MPI_Send(send_idxs.data(), local_cnt, MPI_UNSIGNED, 0, 0, MPI_COMM_WORLD);
        return {};
    }
}

#endif // MPI_IVF_HNSW_H