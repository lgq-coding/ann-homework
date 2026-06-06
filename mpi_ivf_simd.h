// mpi_ivf_simd.h
#ifndef MPI_IVF_SIMD_H
#define MPI_IVF_SIMD_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstring>
#include "ivf_simd.h"       // 提供 IVFIndex, build_ivf_index, InnerProductSIMD

// 分布式索引结构
struct DistributedIVF {
    IVFIndex local_index;        // 当前进程持有的部分索引
    size_t global_nlist;         // 全局簇总数
    size_t local_start_cid;      // 本地第一个簇对应的全局簇ID（暂未使用）
};

// 构建并分发索引（0号进程构建全局索引，然后按簇划分分发给各进程）
inline DistributedIVF mpi_build_distributed_ivf(const float* base, size_t base_num, size_t dim,
                                                size_t nlist, int rank, int size) {
    DistributedIVF dist;
    dist.global_nlist = nlist;
    size_t cluster_per_proc = (nlist + size - 1) / size;
    size_t start = rank * cluster_per_proc;
    size_t end = std::min(start + cluster_per_proc, nlist);
    dist.local_start_cid = start;
    dist.local_index.nlist = end - start;
    dist.local_index.dim = dim;

    if (rank == 0) {
        // 0号进程构建全局 IVF 索引
        IVFIndex global = build_ivf_index(base, base_num, dim, nlist);
        // 分配本地部分
        dist.local_index.centroids.assign(global.centroids.begin() + start * dim,
                                          global.centroids.begin() + end * dim);
        dist.local_index.inverted_lists.assign(global.inverted_lists.begin() + start,
                                               global.inverted_lists.begin() + end);
        // 发送给其他进程
        for (int p = 1; p < size; ++p) {
            size_t p_start = p * cluster_per_proc;
            size_t p_end = std::min(p_start + cluster_per_proc, nlist);
            size_t p_nlist = p_end - p_start;
            MPI_Send(&p_nlist, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
            MPI_Send(&dim, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
            if (p_nlist > 0) {
                MPI_Send(global.centroids.data() + p_start * dim, p_nlist * dim, MPI_FLOAT, p, 0, MPI_COMM_WORLD);
                for (size_t c = p_start; c < p_end; ++c) {
                    size_t list_sz = global.inverted_lists[c].size();
                    MPI_Send(&list_sz, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
                    if (list_sz > 0)
                        MPI_Send(global.inverted_lists[c].data(), list_sz, MPI_UNSIGNED, p, 0, MPI_COMM_WORLD);
                }
            }
        }
    } else {
        // 非0进程接收数据
        MPI_Recv(&dist.local_index.nlist, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        size_t recv_dim;
        MPI_Recv(&recv_dim, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (dist.local_index.nlist > 0) {
            dist.local_index.centroids.resize(dist.local_index.nlist * recv_dim);
            MPI_Recv(dist.local_index.centroids.data(), dist.local_index.nlist * recv_dim, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            dist.local_index.inverted_lists.resize(dist.local_index.nlist);
            for (size_t i = 0; i < dist.local_index.nlist; ++i) {
                size_t list_sz;
                MPI_Recv(&list_sz, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (list_sz > 0) {
                    dist.local_index.inverted_lists[i].resize(list_sz);
                    MPI_Recv(dist.local_index.inverted_lists[i].data(), list_sz, MPI_UNSIGNED, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                }
            }
        }
    }
    return dist;
}

// 本地 IVF 搜索（基于当前进程的局部索引）
inline std::vector<std::pair<float, uint32_t>> local_ivf_search(const DistributedIVF& dist,
                                                                const float* query,
                                                                const float* base,
                                                                size_t k, size_t nprobe, size_t p) {
    size_t dim = dist.local_index.dim;
    size_t local_nlist = dist.local_index.nlist;
    size_t local_nprobe = std::min(nprobe, local_nlist);

    // 计算查询到本地所有簇中心的距离（InnerProductSIMD 直接返回距离）
    std::vector<std::pair<float, size_t>> cent_dist(local_nlist);
    for (size_t i = 0; i < local_nlist; ++i) {
        const float* cent = dist.local_index.centroids.data() + i * dim;
        float dist = InnerProductSIMD(query, cent, dim);   // 直接使用返回值
        cent_dist[i] = {dist, i};
    }
    // 选择最近的 local_nprobe 个簇（距离升序）
    std::partial_sort(cent_dist.begin(), cent_dist.begin() + local_nprobe, cent_dist.end(),
                      [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                          return a.first < b.first;
                      });

    // 扫描这些簇中的向量，使用大顶堆保留最小的 p 个距离
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);
    for (size_t i = 0; i < local_nprobe; ++i) {
        size_t local_cid = cent_dist[i].second;
        for (uint32_t idx : dist.local_index.inverted_lists[local_cid]) {
            const float* vec = base + idx * dim;
            float d = InnerProductSIMD(query, vec, dim);   // 直接使用返回值，不要再做 1-d
            if (heap.size() < p) {
                heap.push({d, idx});
            } else if (d < heap.top().first) {
                heap.push({d, idx});
                heap.pop();
            }
        }
    }
    // 转为升序 vector 并返回
    std::vector<Pair> result;
    result.reserve(heap.size());
    while (!heap.empty()) {
        result.push_back(heap.top());
        heap.pop();
    }
    std::reverse(result.begin(), result.end());
    return result;
}

// MPI 并行 IVF 搜索（主函数）
inline std::priority_queue<std::pair<float, uint32_t>> mpi_ivf_search(
    const float* query,
    const DistributedIVF& dist,
    const float* base,          // 全局 base 向量（所有进程都需要，或者可以通过索引访问）
    size_t k, size_t nprobe, size_t p,
    int rank, int size) {
    // 1. 广播查询向量
    size_t dim = dist.local_index.dim;
    float* q_buf = new float[dim];
    if (rank == 0) {
        std::memcpy(q_buf, query, dim * sizeof(float));
    }
    MPI_Bcast(q_buf, dim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 2. 本地搜索
    auto local_candidates = local_ivf_search(dist, q_buf, base, k, nprobe, p);
    delete[] q_buf;

    // 3. 收集结果到 0 号进程并归并
    int local_cnt = static_cast<int>(local_candidates.size());
    std::vector<int> recv_counts(size, 0);
    MPI_Gather(&local_cnt, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        // 计算总候选数
        int total = 0;
        for (int c : recv_counts) total += c;
        std::vector<float> all_dists(total);
        std::vector<uint32_t> all_idxs(total);
        int offset = 0;
        // 先放入自己的结果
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
        // 归并得到全局 top-k（使用默认大顶堆，直接返回即可）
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
        // 注意：返回类型要求 std::priority_queue<std::pair<float, uint32_t>>，默认大顶堆。
        // 但我们这里 global_heap 使用的是自定义比较器（也是大顶堆），类型不匹配。
        // 解决：创建一个默认大顶堆，将元素转移过去。
        std::priority_queue<std::pair<float, uint32_t>> result;
        while (!global_heap.empty()) {
            result.push(global_heap.top());
            global_heap.pop();
        }
        return result;
    } else {
        // 非 0 进程发送自己的结果
        std::vector<float> send_dists(local_cnt);
        std::vector<uint32_t> send_idxs(local_cnt);
        for (int i = 0; i < local_cnt; ++i) {
            send_dists[i] = local_candidates[i].first;
            send_idxs[i] = local_candidates[i].second;
        }
        MPI_Send(send_dists.data(), local_cnt, MPI_FLOAT, 0, 0, MPI_COMM_WORLD);
        MPI_Send(send_idxs.data(), local_cnt, MPI_UNSIGNED, 0, 0, MPI_COMM_WORLD);
        return {};   // 非 0 进程返回空堆
    }
}

#endif // MPI_IVF_SIMD_H