// mpi_partition_hnsw.h
#ifndef MPI_PARTITION_HNSW_H
#define MPI_PARTITION_HNSW_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstring>
#include <random>
#include "hnswlib/hnswlib/hnswlib.h"

// 每个进程的本地索引
struct LocalPartition {
    hnswlib::HierarchicalNSW<float>* index;
    size_t num_vectors;
    size_t dim;
};

// 随机划分数据并构建本地 HNSW 索引（所有进程调用）
inline LocalPartition mpi_build_partition_hnsw(const float* base, size_t base_num, size_t dim,
                                               int rank, int size,
                                               int M = 16, int ef_construction = 200) {
    LocalPartition local;
    local.dim = dim;
    local.num_vectors = 0;
    local.index = nullptr;

    if (rank == 0) {
        // 生成随机排列的索引
        std::vector<uint32_t> indices(base_num);
        std::iota(indices.begin(), indices.end(), 0);
        std::random_device rd;
        std::mt19937 g(rd());
        std::shuffle(indices.begin(), indices.end(), g);
        
        // 划分给各进程（轮询）
        std::vector<std::vector<uint32_t>> send_ids(size);
        std::vector<std::vector<float>> send_data(size);
        for (size_t i = 0; i < base_num; ++i) {
            int target = i % size;
            send_ids[target].push_back(indices[i]);
            const float* vec = base + indices[i] * dim;
            send_data[target].insert(send_data[target].end(), vec, vec + dim);
        }
        // 发送给其他进程
        for (int p = 1; p < size; ++p) {
            size_t cnt = send_ids[p].size();
            MPI_Send(&cnt, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
            if (cnt > 0) {
                MPI_Send(send_ids[p].data(), cnt, MPI_UNSIGNED, p, 0, MPI_COMM_WORLD);
                MPI_Send(send_data[p].data(), cnt * dim, MPI_FLOAT, p, 0, MPI_COMM_WORLD);
            }
        }
        // 0号进程自己的数据
        local.num_vectors = send_ids[0].size();
        if (local.num_vectors > 0) {
            // 构建 HNSW
            hnswlib::L2Space* space = new hnswlib::L2Space(dim);
            local.index = new hnswlib::HierarchicalNSW<float>(space, local.num_vectors, M, ef_construction);
            for (size_t i = 0; i < local.num_vectors; ++i) {
                local.index->addPoint(&send_data[0][i * dim], send_ids[0][i]);
            }
        }
    } else {
        // 非0进程接收数据
        size_t cnt;
        MPI_Recv(&cnt, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        local.num_vectors = cnt;
        if (cnt > 0) {
            std::vector<uint32_t> ids(cnt);
            std::vector<float> data(cnt * dim);
            MPI_Recv(ids.data(), cnt, MPI_UNSIGNED, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(data.data(), cnt * dim, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            hnswlib::L2Space* space = new hnswlib::L2Space(dim);
            local.index = new hnswlib::HierarchicalNSW<float>(space, cnt, M, ef_construction);
            for (size_t i = 0; i < cnt; ++i) {
                local.index->addPoint(&data[i * dim], ids[i]);
            }
        }
    }
    return local;
}

inline void free_partition_hnsw(LocalPartition& local) {
    if (local.index) delete local.index;
}

// 本地搜索
inline std::vector<std::pair<float, uint32_t>> local_partition_search(
    LocalPartition& local, const float* query, size_t p, int ef_search) {
    if (!local.index || local.num_vectors == 0) return {};
    local.index->setEf(ef_search);
    auto result = local.index->searchKnn(query, p);
    std::vector<std::pair<float, uint32_t>> candidates;
    while (!result.empty()) {
        candidates.emplace_back(result.top().first, result.top().second);
        result.pop();
    }
    std::reverse(candidates.begin(), candidates.end());
    return candidates;
}

// MPI 归并得到全局 top-k
inline std::priority_queue<std::pair<float, uint32_t>> mpi_partition_merge(
    const std::vector<std::pair<float, uint32_t>>& local_candidates,
    int rank, int size, size_t k) {
    int local_cnt = local_candidates.size();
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
        std::priority_queue<std::pair<float, uint32_t>> result;
        while (!global_heap.empty()) {
            result.push(global_heap.top());
            global_heap.pop();
        }
        return result;
    } else {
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
#endif