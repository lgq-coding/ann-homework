// mpi_ivf_pq_simd_openmp.h
#ifndef MPI_IVF_PQ_SIMD_OPENMP_H
#define MPI_IVF_PQ_SIMD_OPENMP_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstring>
#include <omp.h>
#include "ivf_pq_simd.h"
#include "pq_simd.h"

// struct DistributedIVFPQ {
//     IVFPQIndex local_index;
//     size_t global_nlist;
//     size_t local_start_cid;
// };

// // 构建并分发 IVF-PQ 索引（与之前相同，省略 MPI 通信细节，但保留完整功能）
// inline DistributedIVFPQ mpi_build_distributed_ivfpq(const float* base, size_t base_num, size_t dim,
//                                                     size_t nlist, int rank, int size) {
//     DistributedIVFPQ dist;
//     dist.global_nlist = nlist;
//     size_t base_per_proc = nlist / size;
//     size_t remainder = nlist % size;
//     size_t start = rank * base_per_proc + std::min(rank, (int)remainder);
//     size_t end = start + base_per_proc + (rank < (int)remainder ? 1 : 0);
//     dist.local_start_cid = start;
//     dist.local_index.nlist = end - start;
//     dist.local_index.dim = dim;

//     if (rank == 0) {
//         IVFPQIndex global = build_ivfpq_index(base, base_num, dim, nlist);
//         dist.local_index.centroids.assign(global.centroids.begin() + start * dim,
//                                           global.centroids.begin() + end * dim);
//         dist.local_index.inverted_lists.assign(global.inverted_lists.begin() + start,
//                                                global.inverted_lists.begin() + end);
//         for (int p = 1; p < size; ++p) {
//             size_t p_start = p * base_per_proc + std::min(p, (int)remainder);
//             size_t p_end = p_start + base_per_proc + (p < (int)remainder ? 1 : 0);
//             size_t p_nlist = p_end - p_start;
//             MPI_Send(&p_nlist, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
//             MPI_Send(&dim, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
//             if (p_nlist > 0) {
//                 MPI_Send(global.centroids.data() + p_start * dim, p_nlist * dim, MPI_FLOAT, p, 0, MPI_COMM_WORLD);
//                 for (size_t c = p_start; c < p_end; ++c) {
//                     size_t list_sz = global.inverted_lists[c].size();
//                     MPI_Send(&list_sz, 1, MPI_UNSIGNED_LONG_LONG, p, 0, MPI_COMM_WORLD);
//                     if (list_sz > 0)
//                         MPI_Send(global.inverted_lists[c].data(), list_sz, MPI_UNSIGNED, p, 0, MPI_COMM_WORLD);
//                 }
//             }
//         }
//     } else {
//         MPI_Recv(&dist.local_index.nlist, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
//         size_t recv_dim;
//         MPI_Recv(&recv_dim, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
//         if (dist.local_index.nlist > 0) {
//             dist.local_index.centroids.resize(dist.local_index.nlist * recv_dim);
//             MPI_Recv(dist.local_index.centroids.data(), dist.local_index.nlist * recv_dim, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
//             dist.local_index.inverted_lists.resize(dist.local_index.nlist);
//             for (size_t i = 0; i < dist.local_index.nlist; ++i) {
//                 size_t list_sz;
//                 MPI_Recv(&list_sz, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
//                 if (list_sz > 0) {
//                     dist.local_index.inverted_lists[i].resize(list_sz);
//                     MPI_Recv(dist.local_index.inverted_lists[i].data(), list_sz, MPI_UNSIGNED, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
//                 }
//             }
//         }
//     }
//     return dist;
// }

// 本地 IVF-PQ 搜索（使用 OpenMP 并行处理每个簇内的向量）
inline std::vector<std::pair<float, uint32_t>> local_ivfpq_search_parallel(
    const DistributedIVFPQ& dist,
    const float* query,
    const float* base,      // 全局 base（仅在精排时使用，本地搜索未用）
    size_t k, size_t nprobe, size_t p,
    const std::vector<float>& lut,
    int num_threads) {
    omp_set_num_threads(num_threads);
    size_t dim = dist.local_index.dim;
    size_t local_nlist = dist.local_index.nlist;
    size_t local_nprobe = std::min(nprobe, local_nlist);

    // 粗排（串行，簇数少）
    std::vector<std::pair<float, size_t>> cent_dist(local_nlist);
    for (size_t c = 0; c < local_nlist; ++c) {
        const float* cent = dist.local_index.centroids.data() + c * dim;
        float d = InnerProductSIMD(query, cent, dim);
        cent_dist[c] = {d, c};
    }
    std::partial_sort(cent_dist.begin(), cent_dist.begin() + local_nprobe, cent_dist.end(),
                      [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                          return a.first < b.first;
                      });

    // 每个线程维护一个局部大顶堆（默认比较器，堆顶最大）
    using Pair = std::pair<float, uint32_t>;
    std::vector<std::priority_queue<Pair>> thread_heaps(num_threads);

    #pragma omp parallel for schedule(guided)
    for (size_t i = 0; i < local_nprobe; ++i) {
        int tid = omp_get_thread_num();
        size_t local_cid = cent_dist[i].second;
        for (uint32_t idx : dist.local_index.inverted_lists[local_cid]) {
            const uint8_t* code = pq_codes + idx * PQ_M;
            float dist = pq_adc_distance(code, lut.data());
            auto& heap = thread_heaps[tid];
            if (heap.size() < p) {
                heap.push({dist, idx});
            } else if (dist < heap.top().first) {
                heap.push({dist, idx});
                heap.pop();
            }
        }
    }

    // 合并所有线程的局部堆（全局大顶堆）
    std::priority_queue<Pair> global_heap;   // 默认大顶堆
    for (auto& heap : thread_heaps) {
        std::vector<Pair> tmp;
        while (!heap.empty()) {
            tmp.push_back(heap.top());
            heap.pop();
        }
        for (auto& item : tmp) {
            if (global_heap.size() < p) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.push(item);
                global_heap.pop();
            }
        }
    }

    // 转为升序返回
    std::vector<Pair> result;
    result.reserve(global_heap.size());
    while (!global_heap.empty()) {
        result.push_back(global_heap.top());
        global_heap.pop();
    }
    std::reverse(result.begin(), result.end());
    return result;
}

// MPI 主搜索函数（支持 OpenMP 并行）
inline std::priority_queue<std::pair<float, uint32_t>> mpi_ivfpq_search_openmp(
    const float* query,
    const DistributedIVFPQ& dist,
    const float* base,
    size_t k, size_t nprobe, size_t p,
    int rank, int size,
    int threads_per_proc) {
    size_t dim = dist.local_index.dim;

    // 1. 广播查询
    float* q_buf = new float[dim];
    if (rank == 0) std::memcpy(q_buf, query, dim * sizeof(float));
    MPI_Bcast(q_buf, dim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 2. 构建 LUT
    std::vector<float> lut(PQ_M * PQ_N_CENT);
    build_lut_ivfpq(q_buf, lut.data());

    // 3. 本地并行搜索
    auto local_candidates = local_ivfpq_search_parallel(dist, q_buf, base, k, nprobe, p, lut, threads_per_proc);
    delete[] q_buf;

    // 4. 收集各进程候选数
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

        // 全局合并，保留 p 个候选（近似距离最小）
        using Pair = std::pair<float, uint32_t>;
        std::priority_queue<Pair> global_heap;   // 大顶堆
        for (int i = 0; i < total; ++i) {
            Pair item = {all_dists[i], all_idxs[i]};
            if (global_heap.size() < p) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.push(item);
                global_heap.pop();
            }
        }

        // 精排：用原始向量精确距离重新计算
        std::vector<uint32_t> candidates;
        candidates.reserve(global_heap.size());
        while (!global_heap.empty()) {
            candidates.push_back(global_heap.top().second);
            global_heap.pop();
        }
        std::priority_queue<std::pair<float, uint32_t>> final_heap; // 大顶堆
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
        // 非 0 进程发送局部结果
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

#endif // MPI_IVF_PQ_SIMD_OPENMP_H