// mpi_ivf_pq_simd_pthread.h
#ifndef MPI_IVF_PQ_SIMD_PTHREAD_H
#define MPI_IVF_PQ_SIMD_PTHREAD_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstring>
#include <pthread.h>
#include "ivf_pq_simd.h"
#include "pq_simd.h"

// 分布式 IVF-PQ 索引结构（同前）
// struct DistributedIVFPQ {
//     IVFPQIndex local_index;
//     size_t global_nlist;
//     size_t local_start_cid;
// };

// 构建并分发索引，可以复用之前的

// 本地搜索时使用的线程参数
struct ThreadParam {
    const DistributedIVFPQ* dist;
    const float* query;
    const std::vector<float>* lut;
    size_t p;
    std::vector<size_t> cluster_ids;    // 本线程负责的簇索引（局部索引）
    std::vector<std::pair<float, uint32_t>>* local_result;
};

void* local_ivfpq_worker(void* arg) {
    ThreadParam* param = (ThreadParam*)arg;
    const DistributedIVFPQ& dist = *(param->dist);
    const float* query = param->query;
    const std::vector<float>& lut = *(param->lut);
    size_t p = param->p;
    size_t dim = dist.local_index.dim;

    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);

    for (size_t local_cid : param->cluster_ids) {
        for (uint32_t idx : dist.local_index.inverted_lists[local_cid]) {
            const uint8_t* code = pq_codes + idx * PQ_M;
            float dist = pq_adc_distance(code, lut.data());
            if (heap.size() < p) {
                heap.push({dist, idx});
            } else if (dist < heap.top().first) {
                heap.push({dist, idx});
                heap.pop();
            }
        }
    }

    // 转存结果
    param->local_result->clear();
    param->local_result->reserve(heap.size());
    while (!heap.empty()) {
        param->local_result->push_back(heap.top());
        heap.pop();
    }
    std::reverse(param->local_result->begin(), param->local_result->end());
    return nullptr;
}

// 本地 IVF-PQ 搜索（使用 Pthread 并行处理每个簇内的向量）
inline std::vector<std::pair<float, uint32_t>> local_ivfpq_search_pthread(
    const DistributedIVFPQ& dist,
    const float* query,
    const float* base,
    size_t k, size_t nprobe, size_t p,
    const std::vector<float>& lut,
    int num_threads) {
    size_t dim = dist.local_index.dim;
    size_t local_nlist = dist.local_index.nlist;
    size_t local_nprobe = std::min(nprobe, local_nlist);

    // 粗排（串行）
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

    // 收集选中簇的局部索引
    std::vector<size_t> selected_clusters(local_nprobe);
    for (size_t i = 0; i < local_nprobe; ++i) {
        selected_clusters[i] = cent_dist[i].second;
    }

    // 将选中的簇分配给线程（轮询）
    std::vector<std::vector<size_t>> thread_clusters(num_threads);
    for (size_t i = 0; i < local_nprobe; ++i) {
        thread_clusters[i % num_threads].push_back(selected_clusters[i]);
    }

    // 启动线程
    std::vector<ThreadParam> params(num_threads);
    std::vector<std::vector<std::pair<float, uint32_t>>> local_results(num_threads);
    std::vector<pthread_t> threads(num_threads);

    for (int t = 0; t < num_threads; ++t) {
        params[t].dist = &dist;
        params[t].query = query;
        params[t].lut = &lut;
        params[t].p = p;
        params[t].cluster_ids = std::move(thread_clusters[t]); // 注意：此处需要复制，但为了效率可先构造再移动
        params[t].local_result = &local_results[t];
        pthread_create(&threads[t], nullptr, local_ivfpq_worker, &params[t]);
    }
    for (int t = 0; t < num_threads; ++t) {
        pthread_join(threads[t], nullptr);
    }

    // 合并所有线程的局部候选（与之前的合并逻辑相同）
    using Pair = std::pair<float, uint32_t>;
    auto cmp = [](const Pair& a, const Pair& b) { return a.first < b.first; };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> global_heap(cmp);
    for (auto& vec : local_results) {
        for (auto& item : vec) {
            if (global_heap.size() < p) {
                global_heap.push(item);
            } else if (item.first < global_heap.top().first) {
                global_heap.push(item);
                global_heap.pop();
            }
        }
    }

    std::vector<Pair> result;
    result.reserve(global_heap.size());
    while (!global_heap.empty()) {
        result.push_back(global_heap.top());
        global_heap.pop();
    }
    std::reverse(result.begin(), result.end());
    return result;
}

// MPI 主搜索函数（与纯 MPI 版本类似，但调用上面的 Pthread 版本）
inline std::priority_queue<std::pair<float, uint32_t>> mpi_ivfpq_search_pthread(
    const float* query,
    const DistributedIVFPQ& dist,
    const float* base,
    size_t k, size_t nprobe, size_t p,
    int rank, int size,
    int threads_per_proc) {
    size_t dim = dist.local_index.dim;

    // 广播查询
    float* q_buf = new float[dim];
    if (rank == 0) std::memcpy(q_buf, query, dim * sizeof(float));
    MPI_Bcast(q_buf, dim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 构建 LUT
    std::vector<float> lut(PQ_M * PQ_N_CENT);
    build_lut_ivfpq(q_buf, lut.data());

    // 本地 Pthread 并行搜索
    auto local_candidates = local_ivfpq_search_pthread(dist, q_buf, base, k, nprobe, p, lut, threads_per_proc);
    delete[] q_buf;

    // 收集结果到 0 号进程并归并（与纯 MPI 版本相同）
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
        // 合并成全局 p 个候选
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
        // 精排
        std::vector<uint32_t> candidates;
        candidates.reserve(global_heap.size());
        while (!global_heap.empty()) {
            candidates.push_back(global_heap.top().second);
            global_heap.pop();
        }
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