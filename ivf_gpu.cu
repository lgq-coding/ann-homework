// ivf_gpu.cu
// 编译: nvcc -O3 -std=c++11 -o ivf_gpu ivf_gpu.cu
// 运行: ./ivf_gpu [data_path]

#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <set>
#include <chrono>
#include <cstring>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>

// ---------- 加载数据 ----------
template<typename T>
T* LoadData(const std::string& path, size_t& n, size_t& d) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin.is_open()) {
        std::cerr << "Error: cannot open " << path << std::endl;
        exit(1);
    }
    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);
    T* data = new T[n * d];
    for (size_t i = 0; i < n; ++i)
        fin.read((char*)(data + i * d), d * sizeof(T));
    fin.close();
    std::cout << "Loaded " << path << ": " << n << " vectors, dim=" << d << std::endl;
    return data;
}

// ---------- CPU 端 K‑Means 聚类 ----------
struct IVFIndex {
    std::vector<float> centroids;
    std::vector<std::vector<uint32_t>> inverted_lists;
    size_t nlist;
    size_t dim;
};

IVFIndex build_ivf_index(const float* base, size_t base_num, size_t dim,
                         size_t nlist, int max_iter = 20) {
    IVFIndex index;
    index.nlist = nlist;
    index.dim = dim;
    index.centroids.resize(nlist * dim);
    index.inverted_lists.resize(nlist);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<size_t> dis(0, base_num - 1);
    for (size_t i = 0; i < nlist; ++i) {
        size_t idx = dis(gen);
        memcpy(&index.centroids[i * dim], base + idx * dim, dim * sizeof(float));
    }

    std::vector<size_t> assignments(base_num);
    std::vector<size_t> cluster_sizes(nlist, 0);
    std::vector<float> new_centroids(nlist * dim, 0.0f);

    for (int iter = 0; iter < max_iter; ++iter) {
        for (size_t i = 0; i < base_num; ++i) {
            const float* vec = base + i * dim;
            float best_dist = 1e30f;
            size_t best_cluster = 0;
            for (size_t c = 0; c < nlist; ++c) {
                const float* cent = index.centroids.data() + c * dim;
                float inner = 0.0f;
                for (size_t d = 0; d < dim; ++d) inner += vec[d] * cent[d];
                float dist = 1.0f - inner;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_cluster = c;
                }
            }
            assignments[i] = best_cluster;
        }

        std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);
        std::fill(cluster_sizes.begin(), cluster_sizes.end(), 0);
        for (size_t i = 0; i < base_num; ++i) {
            size_t c = assignments[i];
            const float* vec = base + i * dim;
            float* acc = &new_centroids[c * dim];
            for (size_t d = 0; d < dim; ++d) acc[d] += vec[d];
            cluster_sizes[c]++;
        }
        for (size_t c = 0; c < nlist; ++c) {
            if (cluster_sizes[c] == 0) continue;
            float* cent = &index.centroids[c * dim];
            const float* acc = &new_centroids[c * dim];
            for (size_t d = 0; d < dim; ++d) cent[d] = acc[d] / cluster_sizes[c];
        }
    }

    for (size_t i = 0; i < base_num; ++i) {
        index.inverted_lists[assignments[i]].push_back((uint32_t)i);
    }
    return index;
}

// ---------- GPU 矩阵乘法：C = A * B^T (A: N×d, B: M×d, C: N×M) ----------
__global__ void matmul_kernel(const float* A, const float* B, float* C,
                              int N, int d, int M) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= M) return;
    float sum = 0.0f;
    for (int k = 0; k < d; ++k)
        sum += A[row * d + k] * B[col * d + k];
    C[row * M + col] = sum;
}

// ---------- 主程序 ----------
int main(int argc, char* argv[]) {
    std::string data_path = (argc > 1) ? argv[1] : "./data/";
    if (data_path.back() != '/') data_path += '/';

    size_t test_num = 0, base_num = 0, gt_ld = 0, dim = 0;
    float* test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_num, dim);
    int* test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_num, gt_ld);
    float* base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_num, dim);
    test_num = 2000;
    const size_t k = 10;

    // ---------- 构建 IVF 索引 ----------
    size_t nlist = 256;
    IVFIndex index = build_ivf_index(base, base_num, dim, nlist, 20);
    std::cout << "IVF index built, nlist=" << nlist << std::endl;

    // 将 base 向量拷贝到 GPU 一次（常驻）
    float* d_base;
    cudaMalloc(&d_base, base_num * dim * sizeof(float));
    cudaMemcpy(d_base, base, base_num * dim * sizeof(float), cudaMemcpyHostToDevice);

    const size_t BATCH_SIZE = 128;   // 可根据显存调整
    size_t num_batches = (test_num + BATCH_SIZE - 1) / BATCH_SIZE;
    std::vector<std::pair<float, int64_t>> per_query(test_num);

    for (size_t batch = 0; batch < num_batches; ++batch) {
        size_t start = batch * BATCH_SIZE;
        size_t end = std::min(start + BATCH_SIZE, test_num);
        size_t M = end - start;

        // ----- 1. 对每个查询，在 CPU 上计算到所有簇中心的距离，选 nprobe 个 -----
        const int nprobe = 10;
        std::vector<std::vector<uint32_t>> query_candidate_indices(M);
        for (size_t j = 0; j < M; ++j) {
            const float* q = test_query + (start + j) * dim;
            std::vector<std::pair<float, size_t>> cent_dist(nlist);
            for (size_t c = 0; c < nlist; ++c) {
                const float* cent = index.centroids.data() + c * dim;
                float inner = 0.0f;
                for (size_t d = 0; d < dim; ++d) inner += q[d] * cent[d];
                cent_dist[c] = {1.0f - inner, c};
            }
            std::partial_sort(cent_dist.begin(), cent_dist.begin() + nprobe, cent_dist.end());
            for (int i = 0; i < nprobe; ++i) {
                size_t cid = cent_dist[i].second;
                const auto& list = index.inverted_lists[cid];
                query_candidate_indices[j].insert(query_candidate_indices[j].end(),
                                                   list.begin(), list.end());
            }
        }

        // ----- 2. 对整个 batch 进行计时（含 GPU 计算） -----
        auto t0 = std::chrono::steady_clock::now();

        // 对每个查询单独处理（GPU 计算子矩阵）
        for (size_t j = 0; j < M; ++j) {
            const auto& cand_idx = query_candidate_indices[j];
            size_t N_sub = cand_idx.size();
            if (N_sub == 0) continue;

            // 构建子矩阵：N_sub × dim
            std::vector<float> sub_mat(N_sub * dim);
            for (size_t i = 0; i < N_sub; ++i) {
                uint32_t idx = cand_idx[i];
                memcpy(&sub_mat[i * dim], base + idx * dim, dim * sizeof(float));
            }

            // 拷贝子矩阵到 GPU
            float *d_sub, *d_query, *d_dist;
            cudaMalloc(&d_sub, N_sub * dim * sizeof(float));
            cudaMalloc(&d_query, 1 * dim * sizeof(float));
            cudaMalloc(&d_dist, N_sub * 1 * sizeof(float));
            cudaMemcpy(d_sub, sub_mat.data(), N_sub * dim * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_query, test_query + (start + j) * dim, dim * sizeof(float), cudaMemcpyHostToDevice);

            // 矩阵乘法：d_dist = d_sub * d_query^T (N_sub × 1)
            dim3 block(16, 16);
            dim3 grid((1 + block.x - 1) / block.x, (N_sub + block.y - 1) / block.y);
            matmul_kernel<<<grid, block>>>(d_sub, d_query, d_dist, N_sub, dim, 1);
            cudaDeviceSynchronize();

            // 拷贝结果到 CPU
            std::vector<float> dist_cpu(N_sub);
            cudaMemcpy(dist_cpu.data(), d_dist, N_sub * sizeof(float), cudaMemcpyDeviceToHost);

            // 选 top‑k
            std::vector<std::pair<float, uint32_t>> items;
            items.reserve(N_sub);
            for (size_t i = 0; i < N_sub; ++i) {
                float inner = dist_cpu[i];
                items.push_back({1.0f - inner, cand_idx[i]});
            }
            std::partial_sort(items.begin(), items.begin() + k, items.end());

            // 计算 recall
            std::set<uint32_t> gt_set;
            for (size_t t = 0; t < k; ++t)
                gt_set.insert(test_gt[(start + j) * gt_ld + t]);
            size_t correct = 0;
            for (size_t i = 0; i < k; ++i) {
                if (gt_set.count(items[i].second)) ++correct;
            }
            per_query[start + j].first = float(correct) / k;

            cudaFree(d_sub);
            cudaFree(d_query);
            cudaFree(d_dist);
        }

        auto t1 = std::chrono::steady_clock::now();
        double batch_latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        double per_query_us = batch_latency_us / M;
        for (size_t j = 0; j < M; ++j)
            per_query[start + j].second = (int64_t)per_query_us;
    }

    // 输出平均结果
    float avg_recall = 0.0f;
    int64_t avg_latency = 0;
    for (size_t i = 0; i < test_num; ++i) {
        avg_recall += per_query[i].first;
        avg_latency += per_query[i].second;
    }
    avg_recall /= test_num;
    avg_latency /= test_num;

    printf("average recall: %.6f\n", avg_recall);
    printf("average latency (us): %ld\n", avg_latency);

    cudaFree(d_base);
    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    return 0;
}