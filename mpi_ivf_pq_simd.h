// mpi_ivf_pq_simd.h
#ifndef MPI_IVF_PQ_SIMD_H
#define MPI_IVF_PQ_SIMD_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstring>
#include "ivf_pq_simd.h"   // 提供 IVFPQIndex, build_ivfpq_index, build_lut_ivfpq, pq_adc_distance
#include "pq_simd.h"       // 提供 pq_codes, PQ_M, PQ_N_CENT, pq_built, build_pq_index

// 分布式 IVF-PQ 索引结构
struct DistributedIVFPQ {
    IVFPQIndex local_index;          // 当前进程持有的部分索引（簇中心 + 倒排列表）
    size_t global_nlist;             // 全局簇总数
    size_t local_start_cid;          // 本地第一个簇对应的全局簇ID（可选）
};

// 构建并分发 IVF-PQ 索引（所有进程调用，0号进程构建全局索引后分发）
inline DistributedIVFPQ mpi_build_distributed_ivfpq(const float* base, size_t base_num, size_t dim,
                                                    size_t nlist, int rank, int size) {
    DistributedIVFPQ dist;
    dist.global_nlist = nlist;
    // 每个进程分到的簇数（前 size-1 个进程可能多一个）
    size_t base_per_proc = nlist / size;
    size_t remainder = nlist % size;
    size_t start = rank * base_per_proc + std::min(rank, (int)remainder);
    size_t end = start + base_per_proc + (rank < (int)remainder ? 1 : 0);
    dist.local_start_cid = start;
    dist.local_index.nlist = end - start;
    dist.local_index.dim = dim;

    if (rank == 0) {
        // 0号进程构建全局 IVF-PQ 索引（聚类 + 倒排列表）
        IVFPQIndex global = build_ivfpq_index(base, base_num, dim, nlist);
        // 分配本地部分
        dist.local_index.centroids.assign(global.centroids.begin() + start * dim,
                                          global.centroids.begin() + end * dim);
        dist.local_index.inverted_lists.assign(global.inverted_lists.begin() + start,
                                               global.inverted_lists.begin() + end);
        // 发送给其他进程
        for (int p = 1; p < size; ++p) {
            size_t p_start = p * base_per_proc + std::min(p, (int)remainder);
            size_t p_end = p_start + base_per_proc + (p < (int)remainder ? 1 : 0);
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

// 本地 IVF-PQ 搜索（与串行 ivfpq_search 逻辑完全一致，但使用本地索引）
inline std::vector<std::pair<float, uint32_t>> local_ivfpq_search(const DistributedIVFPQ& dist,
                                                                  const float* query,
                                                                  const float* base, // 全局 base（仅用于获取原始向量，但本函数不精排，故未使用）
                                                                  size_t k, size_t nprobe, size_t p,
                                                                  const std::vector<float>& lut) {
    size_t dim = dist.local_index.dim;
    size_t local_nlist = dist.local_index.nlist;
    size_t local_nprobe = std::min(nprobe, local_nlist);

    // 1. 粗排：计算 query 到本地簇中心的距离（使用 InnerProductSIMD，返回距离）
    std::vector<std::pair<float, size_t>> cent_dist(local_nlist);
    for (size_t c = 0; c < local_nlist; ++c) {
        const float* cent = dist.local_index.centroids.data() + c * dim;
        float d = InnerProductSIMD(query, cent, dim);   // 距离 = 1-内积
        cent_dist[c] = {d, c};
    }
    // 按距离升序，选前 local_nprobe 个簇
    std::partial_sort(cent_dist.begin(), cent_dist.begin() + local_nprobe, cent_dist.end(),
                      [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                          return a.first < b.first;
                      });

    // 2. 扫描选中簇中的向量，使用 PQ ADC 距离（复用串行函数 pq_adc_distance）
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; }; // 大顶堆
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> rough_heap(cmp);
    for (size_t i = 0; i < local_nprobe; ++i) {
        size_t local_cid = cent_dist[i].second;
        for (uint32_t idx : dist.local_index.inverted_lists[local_cid]) {
            const uint8_t* code = pq_codes + idx * PQ_M;
            float dist = pq_adc_distance(code, lut.data());   // 直接调用串行函数
            if (rough_heap.size() < p) {
                rough_heap.push({dist, idx});
            } else if (dist < rough_heap.top().first) {
                rough_heap.push({dist, idx});
                rough_heap.pop();
            }
        }
    }

    // 3. 收集候选结果并返回（升序）
    std::vector<Pair> result;
    result.reserve(rough_heap.size());
    while (!rough_heap.empty()) {
        result.push_back(rough_heap.top());
        rough_heap.pop();
    }
    std::reverse(result.begin(), result.end());
    return result;
}

// MPI 并行 IVF-PQ 搜索
inline std::priority_queue<std::pair<float, uint32_t>> mpi_ivfpq_search(
    const float* query,
    const DistributedIVFPQ& dist,
    const float* base,
    size_t k, size_t nprobe, size_t p,
    int rank, int size) {
    size_t dim = dist.local_index.dim;

    // 1. 广播查询
    float* q_buf = new float[dim];
    if (rank == 0) std::memcpy(q_buf, query, dim * sizeof(float));
    MPI_Bcast(q_buf, dim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 2. 每个进程独立构建 LUT
    std::vector<float> lut(PQ_M * PQ_N_CENT);
    build_lut_ivfpq(q_buf, lut.data());

    // 3. 本地搜索（返回近似距离候选）
    auto local_candidates = local_ivfpq_search(dist, q_buf, base, k, nprobe, p, lut);
    delete[] q_buf;

    // 4. 收集各进程的候选数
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

        // 5. 全局合并：保留近似距离最小的 p 个候选（注意：不是 k）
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

        // 6. 精排：用原始向量精确距离重新计算，选出最终的 top‑k
        std::vector<uint32_t> candidates;
        candidates.reserve(global_heap.size());
        while (!global_heap.empty()) {
            candidates.push_back(global_heap.top().second);
            global_heap.pop();
        }
        // 注意：candidates 中顺序是距离升序（大顶堆的堆顶是最大值，pop 出来是降序？实际上 global_heap 是大顶堆，堆顶最大，pop 得到从大到小。但我们不需要顺序，精排会重新排序）
        std::priority_queue<std::pair<float, uint32_t>> final_heap;
        for (uint32_t idx : candidates) {
            const float* vec = base + idx * dim;
            float dist = InnerProductSIMD(query, vec, dim);
            if (final_heap.size() < k) {
                final_heap.push({dist, idx});
            } else if (dist < final_heap.top().first) {
                final_heap.push({dist, idx});
                final_heap.pop();
            }
        }
        return final_heap;
    } else {
        // 非 0 进程发送结果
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

#endif // MPI_IVF_PQ_SIMD_H