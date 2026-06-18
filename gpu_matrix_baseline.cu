// gpu_matrix_baseline.cu
// 编译: nvcc -O3 -std=c++11 -o gpu_matrix_baseline gpu_matrix_baseline.cu
// 运行: ./gpu_matrix_baseline [data_path]

#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <set>
#include <chrono>
#include <cstring>
#include <algorithm>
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
    test_num = 2000;          // 只测前 2000 个查询
    const size_t k = 10;

    const size_t BATCH_SIZE = 512;
    size_t num_batches = (test_num + BATCH_SIZE - 1) / BATCH_SIZE;
    std::vector<std::pair<float, int64_t>> per_query(test_num);  // recall, latency_us

    for (size_t batch = 0; batch < num_batches; ++batch) {
        size_t start = batch * BATCH_SIZE;
        size_t end = std::min(start + BATCH_SIZE, test_num);
        size_t M = end - start;

        // 收集当前批次的查询向量（行主序 M×dim）
        std::vector<float> queries(M * dim);
        for (size_t i = 0; i < M; ++i)
            memcpy(&queries[i * dim], test_query + (start + i) * dim, dim * sizeof(float));

        // ---------- GPU 计算内积矩阵 ----------
        float *d_base, *d_queries, *d_dist;
        cudaMalloc(&d_base, base_num * dim * sizeof(float));
        cudaMalloc(&d_queries, M * dim * sizeof(float));
        cudaMalloc(&d_dist, base_num * M * sizeof(float));

        cudaMemcpy(d_base, base, base_num * dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_queries, queries.data(), M * dim * sizeof(float), cudaMemcpyHostToDevice);

        dim3 block(16, 16);
        dim3 grid((M + block.x - 1) / block.x, (base_num + block.y - 1) / block.y);

        auto t0 = std::chrono::steady_clock::now();
        matmul_kernel<<<grid, block>>>(d_base, d_queries, d_dist, base_num, dim, M);
        cudaDeviceSynchronize();

        // 将内积矩阵拷回 CPU
        std::vector<float> inner_cpu(base_num * M);
        cudaMemcpy(inner_cpu.data(), d_dist, base_num * M * sizeof(float), cudaMemcpyDeviceToHost);

        cudaFree(d_base);
        cudaFree(d_queries);
        cudaFree(d_dist);

        // ---------- CPU 为每个查询选 top‑k（距离 = 1 - 内积，越小越近） ----------
        for (size_t j = 0; j < M; ++j) {
            std::vector<std::pair<float, uint32_t>> items;
            items.reserve(base_num);
            for (size_t i = 0; i < base_num; ++i) {
                float inner = inner_cpu[i * M + j];
                float dist = 1.0f - inner;
                items.push_back({dist, (uint32_t)i});
            }
            // 取出最小的 k 个
            std::partial_sort(items.begin(), items.begin() + k, items.end());
            // 构建 priority_queue（与之前接口一致）
            std::priority_queue<std::pair<float, uint32_t>> heap;
            for (size_t i = 0; i < k; ++i)
                heap.push(items[i]);

            // 计算 recall
            std::set<uint32_t> gt_set;
            for (size_t t = 0; t < k; ++t)
                gt_set.insert(test_gt[(start + j) * gt_ld + t]);
            size_t correct = 0;
            auto h = heap;
            while (!h.empty()) {
                if (gt_set.count(h.top().second)) ++correct;
                h.pop();
            }
            float recall = float(correct) / k;
            per_query[start + j].first = recall;
        }
        auto t1 = std::chrono::steady_clock::now();
        double latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        double per_us = latency_us / M;
        for (size_t j = 0; j < M; ++j)
            per_query[start + j].second = (int64_t)per_us;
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

    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    return 0;
}