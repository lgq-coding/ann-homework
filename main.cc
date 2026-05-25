#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <sys/time.h>
#include <omp.h>
#include "hnswlib/hnswlib/hnswlib.h"
#include "flat_scan.h"
// 可以自行添加需要的头文件
#include "simd8_neon.h"
#include "flat_simd.h"
#include "sq_simd.h"
#include "pq_simd.h"
#include "flat_simd_pthread.h"
#include "flat_simd_openmp.h"
#include "pq_simd_pthread.h"
#include "pq_simd_openmp.h"
#include "ivf_simd.h"
#include "ivf_simd_pthread.h"
#include "ivf_simd_openmp.h"
#include "ivf_pq_simd.h"
#include "ivf_pq_simd_v2.h"
#include "ivf_pq_simd_pthread.h"
#include "ivf_pq_simd_openmp.h"
#include "hnsw_simd.h"
#include "hnsw_parallel.h"
#include "pq_simd_fastscan.h"
#include "pq_simd_fastscan_openmp.h"

using namespace hnswlib;

// std::vector<uint8_t> sq_codes;
// std::vector<float> sq_min;
// std::vector<float> sq_max;
// bool sq_built = false;

float* pq_codebook = nullptr; 
uint8_t* pq_codes = nullptr;  
bool pq_built = false;

template<typename T>
T *LoadData(std::string data_path, size_t& n, size_t& d)
{
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    fin.read((char*)&n,4);
    fin.read((char*)&d,4);
    T* data = new T[n*d];
    int sz = sizeof(T);
    for(int i = 0; i < n; ++i){
        fin.read(((char*)data + i*d*sz), d*sz);
    }
    fin.close();

    std::cerr<<"load data "<<data_path<<"\n";
    std::cerr<<"dimension: "<<d<<"  number:"<<n<<"  size_per_element:"<<sizeof(T)<<"\n";

    return data;
}

struct SearchResult
{
    float recall;
    int64_t latency; // 单位us
};

void build_index(float* base, size_t base_number, size_t vecdim)
{
    const int efConstruction = 150; // 为防止索引构建时间过长，efc建议设置200以下
    const int M = 16; // M建议设置为16以下

    HierarchicalNSW<float> *appr_alg;
    InnerProductSpace ipspace(vecdim);
    appr_alg = new HierarchicalNSW<float>(&ipspace, base_number, M, efConstruction);

    appr_alg->addPoint(base, 0);
    #pragma omp parallel for
    for(int i = 1; i < base_number; ++i) {
        appr_alg->addPoint(base + 1ll*vecdim*i, i);
    }

    char path_index[1024] = "files/hnsw.index";
    appr_alg->saveIndex(path_index);
}


int main(int argc, char *argv[])
{
    size_t test_number = 0, base_number = 0;
    size_t test_gt_d = 0, vecdim = 0;

    std::string data_path = "/anndata/"; 
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    // 只测试前2000条查询
    test_number = 2000;

    const size_t k = 10;

    std::vector<SearchResult> results;
    results.resize(test_number);

    // 如果你需要保存索引，可以在这里添加你需要的函数，你可以将下面的注释删除来查看pbs是否将build.index返回到你的files目录中
    // 要保存的目录必须是files/*
    // 每个人的目录空间有限，不需要的索引请及时删除，避免占空间太大
    // 不建议在正式测试查询时同时构建索引，否则性能波动会较大
    // 下面是一个构建hnsw索引的示例
    // build_index(base, base_number, vecdim);
    // build_sq_index(base, base_number, vecdim);
    // 以下为 SIMD 最终方案 
    // 如果要用 PQ ，必须有下面的代码来加载 PQ 的码本和编码
    build_pq_index("files/pq_codebook.fbin", "files/pq_codes.fbin", base_number);
    // 如果要用 IVF，必须有下面的代码来构建 IVF 索引
    // IVFIndex ivf_index = build_ivf_index(base, base_number, vecdim, 256); // 256 个簇
    // 以下为 IVF-PQ 的方案一及对应多线程版本所需代码
    // build_pq_index("files/pq_codebook.fbin", "files/pq_codes.fbin", base_number);
    // IVFPQIndex ivfpq_index = build_ivfpq_index(base, base_number, vecdim, 256);
    // 以下为 IVF-PQ 的方案二所需代码（每簇独立训练 PQ 并保存到文件）
    // std::string index_prefix = "files/ivfpq_percluster";
    // IVFPQPerClusterIndex ivfpq_index;
    // bool index_exists = (fopen((index_prefix + ".centroids").c_str(), "rb") != nullptr);
    // if (index_exists) {
    //     ivfpq_index.load(index_prefix);
    //     printf("Loaded existing index from %s\n", index_prefix.c_str());
    // } else {
    //     size_t nlist = 256;   // 簇数量
    //     ivfpq_index = build_ivfpq_percluster_index(base, base_number, vecdim, nlist, index_prefix);
    // }
    
    // 查询测试代码
    for(int i = 0; i < test_number; ++i) {
        const unsigned long Converter = 1000 * 1000;
        struct timeval val;
        int ret = gettimeofday(&val, NULL);

        // 该文件已有代码中你只能修改该函数的调用方式
        // 可以任意修改函数名，函数参数或者改为调用成员函数，但是不能修改函数返回值。
        // auto res = new_flat_search(base, test_query + i*vecdim, base_number, vecdim, k);
        // auto res = sq_search(base, test_query + i*vecdim, base_number, vecdim, k, 50);
        // 以下为 SIMD 最终方案
        // auto res = pq_search(base, test_query + i*vecdim, base_number, vecdim, k, 1000);
        // 以下是多线程实验所有查询方案
        // auto res = flat_search_parallel_pthread(base, test_query + i*vecdim, base_number, vecdim, k, 10, 6);
        // auto res = flat_search_parallel_openmp(base, test_query + i*vecdim, base_number, vecdim, k, 100, 6);
        // auto res = pq_search_parallel_pthread(base, test_query + i*vecdim, base_number, vecdim, k, 1000, 6);
        // auto res = pq_search_parallel_openmp(base, test_query + i*vecdim, base_number, vecdim, k, 1000, 6);
        // auto res = ivf_search(ivf_index, base, test_query + i*vecdim, k, 10);
        // auto res = ivf_search_parallel_pthread(ivf_index, base, test_query + i*vecdim, k, 10, 10, 6);
        // auto res = ivf_search_parallel_openmp(ivf_index, base, test_query + i*vecdim, k, 10, 10, 6);
        // auto res = ivfpq_search(ivfpq_index, base, test_query + i*vecdim, k, 20, 1000);
        // auto res = ivfpq_percluster_search(ivfpq_index, base, test_query + i*vecdim, k, 10, 1000);
        // auto res = ivfpq_search_parallel_pthread(ivfpq_index, base, test_query + i*vecdim, k, 20, 1000, 2);
        // auto res = ivfpq_search_parallel_openmp(ivfpq_index, base, test_query + i*vecdim, k, 20, 1000, 4);
        // omp_set_num_threads(4); // 注：此处代码用于并行的HNSW，如果要用这一方案，需要替换hnswalg.h中searchBaseLayerST为文件中注释的部分
        auto res = hnsw_search(base, test_query + i*vecdim, base_number, vecdim, k, 100);
        // 以下为另一种多入口点方案的尝试
        // auto res = hnsw_search_parallel(base, test_query + i*vecdim, base_number, vecdim, k, 2, 100);
        // auto res = pq_fastscan_search(base, test_query + i*vecdim, base_number, vecdim, k, 1000);
        // auto res = pq_fastscan_search_parallel(base, test_query + i*vecdim, base_number, vecdim, k, 1000, 6);

        struct timeval newVal;
        ret = gettimeofday(&newVal, NULL);
        int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec) - (val.tv_sec * Converter + val.tv_usec);

        std::set<uint32_t> gtset;
        for(int j = 0; j < k; ++j){
            int t = test_gt[j + i*test_gt_d];
            gtset.insert(t);
        }

        size_t acc = 0;
        while (res.size()) {   
            int x = res.top().second;
            if(gtset.find(x) != gtset.end()){
                ++acc;
            }
            res.pop();
        }
        float recall = (float)acc/k;

        results[i] = {recall, diff};
    }

    float avg_recall = 0, avg_latency = 0;
    for(int i = 0; i < test_number; ++i) {
        avg_recall += results[i].recall;
        avg_latency += results[i].latency;
    }

    // 浮点误差可能导致一些精确算法平均recall不是1
    std::cout << "average recall: "<<avg_recall / test_number<<"\n";
    std::cout << "average latency (us): "<<avg_latency / test_number<<"\n";
    return 0;
}
