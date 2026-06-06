// mpi_ivf_hnsw_openmp.h
#ifndef MPI_IVF_HNSW_OPENMP_H
#define MPI_IVF_HNSW_OPENMP_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstring>
#include <omp.h>
#include "hnswlib/hnswlib/hnswlib.h"
#include "ivf_simd.h"

// struct DistributedIVFHNSW {
//     std::vector<hnswlib::HierarchicalNSW<float>*> subgraphs;
//     std::vector<size_t> cluster_global_ids;
//     std::vector<std::vector<uint32_t>> cluster_indices;
//     size_t nlist_local;
//     size_t dim;
// };

// 广播全局 IVF 索引（避免点对点死锁）
inline IVFIndex broadcast_ivf_index(const IVFIndex& local_index, int rank) {
    IVFIndex index;
    if (rank == 0) index = local_index;
    MPI_Bcast(&index.nlist, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&index.dim, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    size_t total_centroids = index.nlist * index.dim;
    if (rank != 0) index.centroids.resize(total_centroids);
    MPI_Bcast(index.centroids.data(), total_centroids, MPI_FLOAT, 0, MPI_COMM_WORLD);
    index.inverted_lists.resize(index.nlist);
    for (size_t c = 0; c < index.nlist; ++c) {
        size_t list_sz = 0;
        if (rank == 0) list_sz = local_index.inverted_lists[c].size();
        MPI_Bcast(&list_sz, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        if (rank != 0) index.inverted_lists[c].resize(list_sz);
        if (list_sz > 0) {
            MPI_Bcast(index.inverted_lists[c].data(), list_sz, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
        }
    }
    return index;
}

// 构建分布式 IVF-HNSW 索引（每个进程为自己负责的簇构建 HNSW 子图）
inline DistributedIVFHNSW mpi_build_ivf_hnsw_pa(const float* base, size_t base_num, size_t dim,
                                             size_t nlist, int rank, int size,
                                             int M = 16, int ef_construction = 200) {
    DistributedIVFHNSW dist;
    dist.dim = dim;
    size_t cluster_per_proc = (nlist + size - 1) / size;
    size_t start = rank * cluster_per_proc;
    size_t end = std::min(start + cluster_per_proc, nlist);
    dist.nlist_local = end - start;
    dist.cluster_global_ids.resize(dist.nlist_local);
    for (size_t i = 0; i < dist.nlist_local; ++i)
        dist.cluster_global_ids[i] = start + i;

    IVFIndex global_index;
    if (rank == 0) {
        global_index = build_ivf_index(base, base_num, dim, nlist);
    }
    IVFIndex full_index = broadcast_ivf_index(global_index, rank);

    dist.cluster_indices.resize(dist.nlist_local);
    for (size_t i = 0; i < dist.nlist_local; ++i) {
        size_t cid = dist.cluster_global_ids[i];
        dist.cluster_indices[i] = full_index.inverted_lists[cid];
    }

    dist.subgraphs.resize(dist.nlist_local, nullptr);
    for (size_t i = 0; i < dist.nlist_local; ++i) {
        size_t cluster_size = dist.cluster_indices[i].size();
        if (cluster_size == 0) continue;
        std::vector<float> cluster_vecs(cluster_size * dim);
        for (size_t j = 0; j < cluster_size; ++j) {
            uint32_t idx = dist.cluster_indices[i][j];
            memcpy(&cluster_vecs[j * dim], base + idx * dim, dim * sizeof(float));
        }
        hnswlib::L2Space* space = new hnswlib::L2Space(dim);
        hnswlib::HierarchicalNSW<float>* hnsw = new hnswlib::HierarchicalNSW<float>(space, cluster_size, M, ef_construction);
        for (size_t j = 0; j < cluster_size; ++j) {
            hnsw->addPoint(&cluster_vecs[j * dim], dist.cluster_indices[i][j]);
        }
        dist.subgraphs[i] = hnsw;
    }
    return dist;
}

// inline void free_ivf_hnsw(DistributedIVFHNSW& dist) {
//     for (auto hnsw : dist.subgraphs) if (hnsw) delete hnsw;
//     dist.subgraphs.clear();
// }

// 本地搜索（每个子图内部使用 OpenMP 多线程，依赖于修改后的 hnswlib searchBaseLayerST）
inline std::vector<std::pair<float, uint32_t>> local_hnsw_search_parallel(
    const DistributedIVFHNSW& dist,
    const float* query,
    size_t p, int ef_search,
    int threads_per_graph) {
    omp_set_num_threads(threads_per_graph);
    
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
    
    omp_set_num_threads(1); // 恢复
    std::vector<Pair> local_candidates;
    local_candidates.reserve(heap.size());
    while (!heap.empty()) {
        local_candidates.push_back(heap.top());
        heap.pop();
    }
    std::reverse(local_candidates.begin(), local_candidates.end());
    return local_candidates;
}

// MPI 并行搜索（OpenMP 版本）
inline std::priority_queue<std::pair<float, uint32_t>> mpi_ivf_hnsw_search_parallel(
    const float* query,
    const DistributedIVFHNSW& dist,
    size_t k, size_t p, int ef_search,
    int rank, int size,
    int threads_per_graph) {
    size_t dim = dist.dim;
    float* q_buf = new float[dim];
    if (rank == 0) std::memcpy(q_buf, query, dim * sizeof(float));
    MPI_Bcast(q_buf, dim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    auto local_candidates = local_hnsw_search_parallel(dist, q_buf, p, ef_search, threads_per_graph);
    delete[] q_buf;

    int local_cnt = static_cast<int>(local_candidates.size());
    std::vector<int> recv_counts(size, 0);
    MPI_Gather(&local_cnt, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int total = 0;
        for (int c : recv_counts) total += c;
        std::vector<float> all_dists(total);
        std::vector<uint32_t> all_idxs(total);
        int offset = 0;
        for (int i = 0; i < local_cnt; ++i) {
            all_dists[offset + i] = local_candidates[i].first;
            all_idxs[offset + i] = local_candidates[i].second;
        }
        offset += local_cnt;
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
        std::priority_queue<std::pair<float, uint32_t>> result;
        while (!global_heap.empty()) {
            result.push(global_heap.top());
            global_heap.pop();
        }
        return result;
    } else {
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

#endif