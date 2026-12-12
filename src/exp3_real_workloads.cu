#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
              cudaGetErrorString(err));                                        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static constexpr size_t PAGE_64K = 65536ULL;
static constexpr size_t HUGE_512M = 512ULL * 1024ULL * 1024ULL;

__global__ void clock_warmup_kernel(uint64_t* sink, int iters) {
  uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  uint64_t x = tid + 1;
  for (int i = 0; i < iters; ++i) x = x * 6364136223846793005ULL + 1442695040888963407ULL;
  if (tid == 0) *sink = x;
}

void warmup_gpu(int gpu_id) {
  CUDA_CHECK(cudaSetDevice(gpu_id));
  uint64_t* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));
  clock_warmup_kernel<<<608, 256>>>(d_sink, 50000);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_sink));
}

void* alloc_aligned_mmap(size_t size, bool huge, int numa_node) {
  size_t align = huge ? HUGE_512M : PAGE_64K;
  size_t alloc_sz = size + align;
  void* raw = mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) { perror("mmap"); exit(1); }
  uintptr_t r = reinterpret_cast<uintptr_t>(raw);
  uintptr_t aligned = (r + align - 1) & ~(align - 1);
  if (aligned > r) munmap(raw, aligned - r);
  size_t suffix = (r + alloc_sz) - (aligned + size);
  if (suffix > 0) munmap(reinterpret_cast<void*>(aligned + size), suffix);
  void* ptr = reinterpret_cast<void*>(aligned);
  madvise(ptr, size, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
  unsigned long nodemask = 1UL << numa_node;
  if (mbind(ptr, size, MPOL_BIND, &nodemask, 64, MPOL_MF_STRICT | MPOL_MF_MOVE) != 0) {
    perror("mbind"); exit(1);
  }
  size_t n_threads = 16;
  std::vector<std::thread> ths;
  size_t chunk = (size / n_threads) & ~(PAGE_64K - 1);
  for (size_t t = 0; t < n_threads; ++t) {
    size_t off = t * chunk;
    size_t end = (t + 1 == n_threads) ? size : off + chunk;
    ths.emplace_back([p = static_cast<uint8_t*>(ptr), off, end]() {
      for (size_t i = off; i < end; i += PAGE_64K) p[i] = static_cast<uint8_t>((i >> 16) | 1);
    });
  }
  for (auto& th : ths) th.join();
  return ptr;
}

// =========================================================================
// Workload 1: DLRM / RecSys Sparse EmbeddingBag Gather-Reduce (FP16 -> FP32)
// Each warp processes one bag of L indices, reducing D FP16 elements (vec4/float2 loads)
// =========================================================================
__global__ void dlrm_embedding_bag_kernel(const __half* __restrict__ table,
                                          const uint64_t* __restrict__ indices,
                                          float* __restrict__ out,
                                          int batch_size,
                                          int pool_L,
                                          int dim) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp_id >= batch_size) return;
  const uint64_t* bag = indices + (size_t)warp_id * pool_L;
  // Each lane handles elements lane, lane+32, ...
  for (int d = lane * 2; d < dim; d += 64) {
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int l = 0; l < pool_L; ++l) {
      uint64_t row = bag[l];
      const __half2* row_ptr = reinterpret_cast<const __half2*>(table + row * (size_t)dim + d);
      __half2 h = *row_ptr;
      float2 f = __half22float2(h);
      acc0 += f.x;
      acc1 += f.y;
    }
    out[(size_t)warp_id * dim + d] = acc0;
    out[(size_t)warp_id * dim + d + 1] = acc1;
  }
}

// =========================================================================
// Workload 2: GNN GraphSAGE Node-Feature Gather + Mean Aggregation (FP32)
// =========================================================================
__global__ void gnn_sage_gather_kernel(const float* __restrict__ feats,
                                       const uint64_t* __restrict__ nbr_indices,
                                       float* __restrict__ out,
                                       int n_targets,
                                       int fanout,
                                       int feat_dim) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp_id >= n_targets) return;
  const uint64_t* nbrs = nbr_indices + (size_t)warp_id * fanout;
  float inv_f = 1.0f / (float)fanout;
  for (int d = lane; d < feat_dim; d += 32) {
    float acc = 0.0f;
    for (int k = 0; k < fanout; ++k) {
      acc += feats[nbrs[k] * (size_t)feat_dim + d];
    }
    out[(size_t)warp_id * feat_dim + d] = acc * inv_f;
  }
}

// =========================================================================
// Workload 3: Billion-Scale ANN Vector Search Candidate Reranking (FP16 L2 distance)
// =========================================================================
__global__ void ann_rerank_l2_kernel(const __half* __restrict__ db,
                                     const __half* __restrict__ queries,
                                     const uint64_t* __restrict__ cand_ids,
                                     float* __restrict__ dists,
                                     int n_queries,
                                     int n_cands,
                                     int dim) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int total_pairs = n_queries * n_cands;
  if (warp_id >= total_pairs) return;
  int qid = warp_id / n_cands;
  uint64_t vid = cand_ids[warp_id];
  const __half2* qptr = reinterpret_cast<const __half2*>(queries + (size_t)qid * dim);
  const __half2* vptr = reinterpret_cast<const __half2*>(db + vid * (size_t)dim);
  float sum = 0.0f;
  for (int d = lane; d < dim / 2; d += 32) {
    float2 qf = __half22float2(qptr[d]);
    float2 vf = __half22float2(vptr[d]);
    float dx = qf.x - vf.x;
    float dy = qf.y - vf.y;
    sum += dx * dx + dy * dy;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  if (lane == 0) dists[warp_id] = sum;
}

std::vector<uint64_t> gen_indices(size_t count, uint64_t n_rows, double zipf_alpha, uint64_t seed) {
  std::vector<uint64_t> out(count);
  std::mt19937_64 rng(seed);
  if (zipf_alpha == 0.0) {
    std::uniform_int_distribution<uint64_t> dist(0, n_rows - 1);
    for (size_t i = 0; i < count; ++i) out[i] = dist(rng);
  } else {
    // Fast exact discrete Zipf over buckets of 256 rows (4M buckets max) mapped to scattered rows
    uint64_t n_buckets = std::min<uint64_t>(n_rows, 1ULL << 20);
    std::vector<double> cdf(n_buckets);
    double sum = 0.0;
    for (uint64_t i = 0; i < n_buckets; ++i) {
      sum += std::pow((double)(i + 1), -zipf_alpha);
      cdf[i] = sum;
    }
    std::uniform_real_distribution<double> udist(0.0, sum);
    uint64_t stride = n_rows / n_buckets;
    for (size_t i = 0; i < count; ++i) {
      double u = udist(rng);
      auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
      uint64_t rank = (uint64_t)std::min<size_t>(it - cdf.begin(), n_buckets - 1);
      // Hash rank so hot buckets scatter uniformly across physical pages
      uint64_t h = (rank * 0x9e3779b97f4a7c15ULL) >> (64 - 20);
      uint64_t base = (h % n_buckets) * stride;
      out[i] = (base + (rng() % stride)) % n_rows;
    }
  }
  return out;
}

int main() {
  warmup_gpu(0);
  CUDA_CHECK(cudaSetDevice(0));
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  printf("=== EXP3_REAL_IRREGULAR_WORKLOADS (GPU0 -> NUMA0) ===\n");
  printf("workload,dist,size_gb,vec_bytes,mode,med_ms,eff_gbs,speedup_vs_64k\n");

  for (size_t gb : {8, 16, 32, 64}) {
    size_t sz = gb * 1024ULL * 1024ULL * 1024ULL;
    void* buf64k = alloc_aligned_mmap(sz, false, 0);
    void* buf512m = alloc_aligned_mmap(sz, true, 0);
    // Also test cudaHostRegister on 64k for 64GB
    bool do_reg = (gb == 64);

    // 1. DLRM EmbeddingBag: dim=128 FP16 (256 B/row) & dim=512 FP16 (1024 B/row), L=32, batch=16384
    for (int dim : {128, 512}) {
      for (double alpha : {0.0, 0.8}) {
        int batch = 16384, L = 32;
        uint64_t n_rows = sz / ((size_t)dim * sizeof(__half));
        auto h_idx = gen_indices((size_t)batch * L, n_rows, alpha, 101 + dim);
        uint64_t* d_idx = nullptr;
        float* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_idx, h_idx.size() * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)batch * dim * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        int warps = batch;
        int threads = 256;
        int blocks = (warps * 32 + threads - 1) / threads;
        double bytes_moved = (double)batch * L * dim * sizeof(__half);

        auto bench_dlrm = [&](void* buf) {
          dlrm_embedding_bag_kernel<<<blocks, threads>>>(static_cast<const __half*>(buf), d_idx, d_out, batch, L, dim);
          CUDA_CHECK(cudaDeviceSynchronize());
          std::vector<double> ms_v;
          for (int r = 0; r < 5; ++r) {
            CUDA_CHECK(cudaEventRecord(ev0));
            dlrm_embedding_bag_kernel<<<blocks, threads>>>(static_cast<const __half*>(buf), d_idx, d_out, batch, L, dim);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms_v.push_back(ms);
          }
          std::sort(ms_v.begin(), ms_v.end());
          return ms_v[2];
        };
        double ms64 = bench_dlrm(buf64k);
        double ms512 = bench_dlrm(buf512m);
        const char* dname = (alpha == 0.0) ? "uniform" : "zipf0.8";
        printf("dlrm_emb,%s,%zu,%d,ats_64k,%.3f,%.2f,1.00\n", dname, gb, dim * 2, ms64, bytes_moved / (ms64 * 1e6));
        printf("dlrm_emb,%s,%zu,%d,ats_512m,%.3f,%.2f,%.2f\n", dname, gb, dim * 2, ms512, bytes_moved / (ms512 * 1e6), ms64 / ms512);
        if (do_reg) {
          CUDA_CHECK(cudaHostRegister(buf64k, sz, cudaHostRegisterDefault));
          double msreg = bench_dlrm(buf64k);
          CUDA_CHECK(cudaHostUnregister(buf64k));
          printf("dlrm_emb,%s,%zu,%d,gmmu_reg_64k,%.3f,%.2f,%.2f\n", dname, gb, dim * 2, msreg, bytes_moved / (msreg * 1e6), ms64 / msreg);
        }
        fflush(stdout);
        CUDA_CHECK(cudaFree(d_idx));
        CUDA_CHECK(cudaFree(d_out));
      }
    }

    // 2. GNN GraphSAGE Gather: feat_dim=256 FP32 (1024 B/node), fanout=16, targets=32768
    {
      int targets = 32768, fanout = 16, fdim = 256;
      uint64_t n_nodes = sz / ((size_t)fdim * sizeof(float));
      for (double alpha : {0.0, 0.8}) {
        auto h_idx = gen_indices((size_t)targets * fanout, n_nodes, alpha, 202);
        uint64_t* d_idx = nullptr;
        float* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_idx, h_idx.size() * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)targets * fdim * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        int threads = 256;
        int blocks = (targets * 32 + threads - 1) / threads;
        double bytes_moved = (double)targets * fanout * fdim * sizeof(float);

        auto bench_gnn = [&](void* buf) {
          gnn_sage_gather_kernel<<<blocks, threads>>>(static_cast<const float*>(buf), d_idx, d_out, targets, fanout, fdim);
          CUDA_CHECK(cudaDeviceSynchronize());
          std::vector<double> ms_v;
          for (int r = 0; r < 5; ++r) {
            CUDA_CHECK(cudaEventRecord(ev0));
            gnn_sage_gather_kernel<<<blocks, threads>>>(static_cast<const float*>(buf), d_idx, d_out, targets, fanout, fdim);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms_v.push_back(ms);
          }
          std::sort(ms_v.begin(), ms_v.end());
          return ms_v[2];
        };
        double ms64 = bench_gnn(buf64k);
        double ms512 = bench_gnn(buf512m);
        const char* dname = (alpha == 0.0) ? "uniform" : "zipf0.8";
        printf("gnn_sage,%s,%zu,%d,ats_64k,%.3f,%.2f,1.00\n", dname, gb, fdim * 4, ms64, bytes_moved / (ms64 * 1e6));
        printf("gnn_sage,%s,%zu,%d,ats_512m,%.3f,%.2f,%.2f\n", dname, gb, fdim * 4, ms512, bytes_moved / (ms512 * 1e6), ms64 / ms512);
        fflush(stdout);
        CUDA_CHECK(cudaFree(d_idx));
        CUDA_CHECK(cudaFree(d_out));
      }
    }

    // 3. ANN Vector Search Reranking: dim=128 FP16 (256 B/vec), 2048 queries x 256 cands = 524,288 pairs
    {
      int nq = 2048, nc = 256, dim = 128;
      uint64_t n_vecs = sz / ((size_t)dim * sizeof(__half));
      auto h_idx = gen_indices((size_t)nq * nc, n_vecs, 0.0, 303);
      uint64_t* d_idx = nullptr;
      __half* d_q = nullptr;
      float* d_dists = nullptr;
      CUDA_CHECK(cudaMalloc(&d_idx, h_idx.size() * sizeof(uint64_t)));
      CUDA_CHECK(cudaMalloc(&d_q, (size_t)nq * dim * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&d_dists, (size_t)nq * nc * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_q, 0, (size_t)nq * dim * sizeof(__half)));
      int threads = 256;
      int blocks = (nq * nc * 32 + threads - 1) / threads;
      double bytes_moved = (double)nq * nc * dim * sizeof(__half);

      auto bench_ann = [&](void* buf) {
        ann_rerank_l2_kernel<<<blocks, threads>>>(static_cast<const __half*>(buf), d_q, d_idx, d_dists, nq, nc, dim);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> ms_v;
        for (int r = 0; r < 5; ++r) {
          CUDA_CHECK(cudaEventRecord(ev0));
          ann_rerank_l2_kernel<<<blocks, threads>>>(static_cast<const __half*>(buf), d_q, d_idx, d_dists, nq, nc, dim);
          CUDA_CHECK(cudaEventRecord(ev1));
          CUDA_CHECK(cudaEventSynchronize(ev1));
          float ms = 0;
          CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
          ms_v.push_back(ms);
        }
        std::sort(ms_v.begin(), ms_v.end());
        return ms_v[2];
      };
      double ms64 = bench_ann(buf64k);
      double ms512 = bench_ann(buf512m);
      printf("ann_rerank,uniform,%zu,%d,ats_64k,%.3f,%.2f,1.00\n", gb, dim * 2, ms64, bytes_moved / (ms64 * 1e6));
      printf("ann_rerank,uniform,%zu,%d,ats_512m,%.3f,%.2f,%.2f\n", gb, dim * 2, ms512, bytes_moved / (ms512 * 1e6), ms64 / ms512);
      fflush(stdout);
      CUDA_CHECK(cudaFree(d_idx));
      CUDA_CHECK(cudaFree(d_q));
      CUDA_CHECK(cudaFree(d_dists));
    }

    munmap(buf64k, sz);
    munmap(buf512m, sz);
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  printf("\nEXP3_DONE\n");
  return 0;
}
