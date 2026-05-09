#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import struct, numpy as np, os

# 配置 
DATA_DIR = "/anndata"                  # 服务器数据集路径
N_BASE = 100000
N_CENTROIDS = 256
VEC_DIM = 96
M = 4                                  # 子空间数 (96/4=24 维每段)
D_SUB = VEC_DIM // M                   # 24
BASE_FILE = "DEEP100K.base.100k.fbin"

# 读取 big-endian float32 数据
def load_fbin(filename, n, d):
    with open(filename, "rb") as f:
        f.read(8)           # 跳过头部
        data = f.read()
    arr = np.frombuffer(data, dtype=np.float32)
    return arr.reshape(n, d)

print("Loading base...")
base = load_fbin(os.path.join(DATA_DIR, BASE_FILE), N_BASE, VEC_DIM)
print("Base loaded, shape:", base.shape)

# 转成二维数组便于索引
base = base.reshape(N_BASE, M, D_SUB)

# 对每个子空间进行 KMeans 聚类
from sklearn.cluster import KMeans

codebooks = np.zeros((M, N_CENTROIDS, D_SUB), dtype=np.float32)
codes = np.zeros((N_BASE, M), dtype=np.uint8)

for m in range(M):
    print(f"Clustering sub-space {m+1}/{M}...")
    sub_vectors = base[:, m, :]   # (N_BASE, D_SUB)
    norms = np.linalg.norm(sub_vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    sub_vectors = sub_vectors / norms
    kmeans = KMeans(n_clusters=N_CENTROIDS, random_state=42, n_init=10)
    kmeans.fit(sub_vectors)
    centers = kmeans.cluster_centers_
    
    norms_centers = np.linalg.norm(centers, axis=1, keepdims=True)
    norms_centers[norms_centers == 0] = 1.0
    centers = centers / norms_centers
   
    codebooks[m] = centers
    codes[:, m] = kmeans.labels_
    print(f"  Inertia: {kmeans.inertia_:.2f}")

# 保存为二进制文件
OUT_DIR = "."
# 码本文件：M * N_CENTROIDS * D_SUB 个 float32
with open(os.path.join(OUT_DIR, "pq_codebook.fbin"), "wb") as f:
    codebooks.tofile(f)
# 编码文件：N_BASE * M 个 uint8
with open(os.path.join(OUT_DIR, "pq_codes.fbin"), "wb") as f:
    codes.tofile(f)
print(f"Saved pq_codebook.fbin ({codebooks.nbytes} bytes)")
print(f"Saved pq_codes.fbin ({codes.nbytes} bytes)")