// ivf_pq_gpu_final.cu
// 编译: nvcc -O3 -std=c++11 -o ivf_pq_gpu_final ivf_pq_gpu_final.cu
// 运行: ./ivf_pq_gpu_final ./data/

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

// ---------- 数据加载 ----------
template<typename T>
T* LoadData(const std::string& path, size_t& n, size_t& d) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin.is_open()) {
        std::cerr << "Error: cannot open " << path << std::endl;
        exit(1);
    }
    uint32_t n32, d32;
    fin.read((char*)&n32, 4);
    fin.read((char*)&d32, 4);
    n = n32;
    d = d32;
    if (n == 0 || d == 0 || n > 10000000 || d > 100000) {
        std::cerr << "Invalid dimensions: n=" << n << ", d=" << d << std::endl;
        exit(1);
    }
    T* data = new T[n * d];
    fin.read((char*)data, n * d * sizeof(T));
    fin.close();
    std::cout << "Loaded " << path << ": " << n << " vectors, dim=" << d << std::endl;
    return data;
}

// ---------- IVF 索引构建（固定种子） ----------
struct IVFIndex {
    std::vector<float> centroids;
    std::vector<std::vector<uint32_t>> inverted_lists;
    size_t nlist;
    size_t dim;
};

IVFIndex build_ivf_index(const float* base, size_t base_num, size_t dim,
                         size_t nlist, int max_iter = 20, unsigned seed = 42) {
    IVFIndex index;
    index.nlist = nlist;
    index.dim = dim;
    index.centroids.resize(nlist * dim);
    index.inverted_lists.resize(nlist);

    std::mt19937 gen(seed);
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

// ---------- PQ 训练（固定种子） ----------
struct PQIndex {
    int M = 4;
    int n_cent = 256;
    int sub_dim;
    std::vector<float> codebook;  // SoA: [M][sub_dim][n_cent]
    std::vector<uint8_t> codes;
};

PQIndex build_pq_index(const float* base, size_t base_num, size_t dim,
                       int M = 4, int n_cent = 256, int max_iter = 20, unsigned seed = 43) {
    PQIndex pq;
    pq.M = M;
    pq.n_cent = n_cent;
    pq.sub_dim = dim / M;
    pq.codebook.resize(M * n_cent * pq.sub_dim);
    pq.codes.resize(base_num * M);

    std::mt19937 gen(seed);
    std::uniform_int_distribution<size_t> dis(0, base_num - 1);

    for (int m = 0; m < M; ++m) {
        std::vector<float> sub_vectors(base_num * pq.sub_dim);
        for (size_t i = 0; i < base_num; ++i) {
            const float* src = base + i * dim + m * pq.sub_dim;
            memcpy(&sub_vectors[i * pq.sub_dim], src, pq.sub_dim * sizeof(float));
        }

        std::vector<float> centers(n_cent * pq.sub_dim);
        for (int c = 0; c < n_cent; ++c) {
            size_t idx = dis(gen);
            memcpy(&centers[c * pq.sub_dim], &sub_vectors[idx * pq.sub_dim], pq.sub_dim * sizeof(float));
        }

        std::vector<int> assignments(base_num);
        std::vector<int> counts(n_cent, 0);
        std::vector<float> new_centers(n_cent * pq.sub_dim, 0.0f);

        for (int iter = 0; iter < max_iter; ++iter) {
            for (size_t i = 0; i < base_num; ++i) {
                const float* vec = &sub_vectors[i * pq.sub_dim];
                float best_dist = 1e30f;
                int best_c = 0;
                for (int c = 0; c < n_cent; ++c) {
                    const float* cent = &centers[c * pq.sub_dim];
                    float dist = 0.0f;
                    for (int d = 0; d < pq.sub_dim; ++d) {
                        float diff = vec[d] - cent[d];
                        dist += diff * diff;
                    }
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_c = c;
                    }
                }
                assignments[i] = best_c;
            }

            std::fill(new_centers.begin(), new_centers.end(), 0.0f);
            std::fill(counts.begin(), counts.end(), 0);
            for (size_t i = 0; i < base_num; ++i) {
                int c = assignments[i];
                const float* vec = &sub_vectors[i * pq.sub_dim];
                float* acc = &new_centers[c * pq.sub_dim];
                for (int d = 0; d < pq.sub_dim; ++d) acc[d] += vec[d];
                counts[c]++;
            }
            for (int c = 0; c < n_cent; ++c) {
                if (counts[c] == 0) continue;
                float* cent = &centers[c * pq.sub_dim];
                const float* acc = &new_centers[c * pq.sub_dim];
                for (int d = 0; d < pq.sub_dim; ++d) cent[d] = acc[d] / counts[c];
            }
        }

        float* dst = pq.codebook.data() + m * n_cent * pq.sub_dim;
        for (int d = 0; d < pq.sub_dim; ++d) {
            for (int c = 0; c < n_cent; ++c) {
                dst[d * n_cent + c] = centers[c * pq.sub_dim + d];
            }
        }

        for (size_t i = 0; i < base_num; ++i) {
            const float* vec = &sub_vectors[i * pq.sub_dim];
            float best_dist = 1e30f;
            int best_c = 0;
            for (int c = 0; c < n_cent; ++c) {
                const float* cent = &centers[c * pq.sub_dim];
                float dist = 0.0f;
                for (int d = 0; d < pq.sub_dim; ++d) {
                    float diff = vec[d] - cent[d];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_c = c;
                }
            }
            pq.codes[i * M + m] = (uint8_t)best_c;
        }
    }
    return pq;
}

// ---------- CPU 内积（用于精排） ----------
float inner_product(const float* a, const float* b, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

// ---------- GPU 内核 ----------
__global__ void pq_distance_kernel(const uint8_t* codes, const float* lut, int M, int n_cent,
                                   int num_codes, float* dist) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_codes) return;
    const uint8_t* code = codes + idx * M;
    float ip = 0.0f;
    for (int m = 0; m < M; ++m) {
        ip += lut[m * n_cent + code[m]];
    }
    dist[idx] = 1.0f - ip;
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
    const size_t p = 500;   // 候选数

    size_t nlist = 256;
    IVFIndex ivf = build_ivf_index(base, base_num, dim, nlist, 20, 42);
    std::cout << "IVF index built, nlist=" << nlist << std::endl;

    PQIndex pq = build_pq_index(base, base_num, dim, 4, 256, 20, 43);
    std::cout << "PQ index built, M=" << pq.M << ", sub_dim=" << pq.sub_dim << std::endl;

    uint8_t* d_codes_all;
    cudaMalloc(&d_codes_all, base_num * pq.M * sizeof(uint8_t));
    cudaMemcpy(d_codes_all, pq.codes.data(), base_num * pq.M * sizeof(uint8_t), cudaMemcpyHostToDevice);

    const size_t BATCH_SIZE = 128;
    size_t num_batches = (test_num + BATCH_SIZE - 1) / BATCH_SIZE;
    std::vector<std::pair<float, int64_t>> per_query(test_num);

    for (size_t batch = 0; batch < num_batches; ++batch) {
        size_t start = batch * BATCH_SIZE;
        size_t end = std::min(start + BATCH_SIZE, test_num);
        size_t M = end - start;

        const int nprobe = 20;
        std::vector<std::vector<uint32_t>> query_candidates(M);
        for (size_t j = 0; j < M; ++j) {
            const float* q = test_query + (start + j) * dim;
            std::vector<std::pair<float, size_t>> cent_dist(nlist);
            for (size_t c = 0; c < nlist; ++c) {
                const float* cent = ivf.centroids.data() + c * dim;
                float inner = 0.0f;
                for (size_t d = 0; d < dim; ++d) inner += q[d] * cent[d];
                cent_dist[c] = {1.0f - inner, c};
            }
            std::partial_sort(cent_dist.begin(), cent_dist.begin() + nprobe, cent_dist.end());
            for (int i = 0; i < nprobe; ++i) {
                size_t cid = cent_dist[i].second;
                const auto& list = ivf.inverted_lists[cid];
                query_candidates[j].insert(query_candidates[j].end(), list.begin(), list.end());
            }
        }

        auto t0 = std::chrono::steady_clock::now();

        for (size_t j = 0; j < M; ++j) {
            const auto& cand = query_candidates[j];
            size_t num_codes = cand.size();
            if (num_codes == 0) continue;

            // 构建 LUT
            std::vector<float> lut(pq.M * pq.n_cent);
            for (int m = 0; m < pq.M; ++m) {
                const float* q_sub = test_query + (start + j) * dim + m * pq.sub_dim;
                float* lut_m = lut.data() + m * pq.n_cent;
                const float* cent_base = pq.codebook.data() + (m * pq.sub_dim) * pq.n_cent;
                for (int c = 0; c < pq.n_cent; ++c) {
                    float ip = 0.0f;
                    for (int d = 0; d < pq.sub_dim; ++d) {
                        ip += q_sub[d] * cent_base[d * pq.n_cent + c];
                    }
                    lut_m[c] = ip;
                }
            }

            // 提取候选编码
            std::vector<uint8_t> codes_sub(num_codes * pq.M);
            for (size_t i = 0; i < num_codes; ++i) {
                uint32_t idx = cand[i];
                memcpy(&codes_sub[i * pq.M], &pq.codes[idx * pq.M], pq.M * sizeof(uint8_t));
            }

            uint8_t* d_codes_sub;
            float* d_lut;
            float* d_dist;
            cudaMalloc(&d_codes_sub, num_codes * pq.M * sizeof(uint8_t));
            cudaMalloc(&d_lut, pq.M * pq.n_cent * sizeof(float));
            cudaMalloc(&d_dist, num_codes * sizeof(float));
            cudaMemcpy(d_codes_sub, codes_sub.data(), num_codes * pq.M * sizeof(uint8_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_lut, lut.data(), pq.M * pq.n_cent * sizeof(float), cudaMemcpyHostToDevice);

            int threads = 256;
            int blocks = (num_codes + threads - 1) / threads;
            pq_distance_kernel<<<blocks, threads>>>(d_codes_sub, d_lut, pq.M, pq.n_cent, num_codes, d_dist);
            cudaDeviceSynchronize();

            std::vector<float> dist_cpu(num_codes);
            cudaMemcpy(dist_cpu.data(), d_dist, num_codes * sizeof(float), cudaMemcpyDeviceToHost);

            // ---- 选出近似距离最小的 p 个候选（精排候选） ----
            std::vector<std::pair<float, uint32_t>> approx_items;
            approx_items.reserve(num_codes);
            for (size_t i = 0; i < num_codes; ++i)
                approx_items.push_back({dist_cpu[i], cand[i]});
            std::partial_sort(approx_items.begin(), approx_items.begin() + std::min(p, num_codes), approx_items.end());

            // ---- 精排：用原始向量精确计算距离，重新选 top-k ----
            std::vector<std::pair<float, uint32_t>> exact_items;
            size_t num_candidates = std::min(p, num_codes);
            exact_items.reserve(num_candidates);
            for (size_t i = 0; i < num_candidates; ++i) {
                uint32_t idx = approx_items[i].second;
                const float* vec = base + idx * dim;
                float inner = inner_product(test_query + (start + j) * dim, vec, dim);
                float dist = 1.0f - inner;
                exact_items.push_back({dist, idx});
            }
            std::partial_sort(exact_items.begin(), exact_items.begin() + k, exact_items.end());

            // 计算 recall
            std::set<uint32_t> gt_set;
            for (size_t t = 0; t < k; ++t)
                gt_set.insert(test_gt[(start + j) * gt_ld + t]);
            size_t correct = 0;
            for (size_t i = 0; i < k; ++i) {
                if (gt_set.count(exact_items[i].second)) ++correct;
            }
            per_query[start + j].first = float(correct) / k;

            cudaFree(d_codes_sub);
            cudaFree(d_lut);
            cudaFree(d_dist);
        }

        auto t1 = std::chrono::steady_clock::now();
        double batch_latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        double per_query_us = batch_latency_us / M;
        for (size_t j = 0; j < M; ++j)
            per_query[start + j].second = (int64_t)per_query_us;
    }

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

    cudaFree(d_codes_all);
    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    return 0;
}