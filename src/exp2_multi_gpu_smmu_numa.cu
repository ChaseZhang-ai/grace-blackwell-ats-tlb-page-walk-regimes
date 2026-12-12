#include <cuda_runtime.h>
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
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

__device__ __forceinline__ uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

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

__global__ void random_gather_kernel(const uint64_t* __restrict__ buf,
                                     uint64_t n_pages,
                                     int iters_per_thread,
                                     uint64_t seed,
                                     uint64_t* __restrict__ out_sink) {
  uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  uint64_t st = seed ^ (tid * 0x9e3779b97f4a7c15ULL + 1ULL);
  uint64_t acc = 0;
  for (int i = 0; i < iters_per_thread; i += 4) {
    uint64_t r0 = splitmix64(st);
    uint64_t r1 = splitmix64(st);
    uint64_t r2 = splitmix64(st);
    uint64_t r3 = splitmix64(st);
    uint64_t p0 = (__umul64hi(r0, n_pages)) << 13;
    uint64_t p1 = (__umul64hi(r1, n_pages)) << 13;
    uint64_t p2 = (__umul64hi(r2, n_pages)) << 13;
    uint64_t p3 = (__umul64hi(r3, n_pages)) << 13;
    uint64_t o0 = ((r0 >> 32) & 511ULL) << 4;
    uint64_t o1 = ((r1 >> 32) & 511ULL) << 4;
    uint64_t o2 = ((r2 >> 32) & 511ULL) << 4;
    uint64_t o3 = ((r3 >> 32) & 511ULL) << 4;
    uint64_t v0, v1, v2, v3;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v0) : "l"(buf + p0 + o0));
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v1) : "l"(buf + p1 + o1));
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v2) : "l"(buf + p2 + o2));
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v3) : "l"(buf + p3 + o3));
    acc ^= (v0 + v1 + v2 + v3);
  }
  if (tid == 0) *out_sink = acc;
}

// Zipfian gather using precomputed HBM index sample table (4M samples drawn from exact Zipf(alpha, N))
__global__ void indexed_gather_kernel(const uint64_t* __restrict__ buf,
                                      const uint32_t* __restrict__ page_indices,
                                      uint32_t n_samples_mask,
                                      int iters_per_thread,
                                      uint64_t seed,
                                      uint64_t* __restrict__ out_sink) {
  uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  uint64_t st = seed ^ (tid * 0x9e3779b97f4a7c15ULL + 1ULL);
  uint64_t acc = 0;
  for (int i = 0; i < iters_per_thread; i += 4) {
    uint64_t r0 = splitmix64(st);
    uint64_t r1 = splitmix64(st);
    uint64_t r2 = splitmix64(st);
    uint64_t r3 = splitmix64(st);
    uint64_t p0 = ((uint64_t)page_indices[r0 & n_samples_mask]) << 13;
    uint64_t p1 = ((uint64_t)page_indices[r1 & n_samples_mask]) << 13;
    uint64_t p2 = ((uint64_t)page_indices[r2 & n_samples_mask]) << 13;
    uint64_t p3 = ((uint64_t)page_indices[r3 & n_samples_mask]) << 13;
    uint64_t o0 = ((r0 >> 32) & 511ULL) << 4;
    uint64_t o1 = ((r1 >> 32) & 511ULL) << 4;
    uint64_t o2 = ((r2 >> 32) & 511ULL) << 4;
    uint64_t o3 = ((r3 >> 32) & 511ULL) << 4;
    uint64_t v0, v1, v2, v3;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v0) : "l"(buf + p0 + o0));
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v1) : "l"(buf + p1 + o1));
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v2) : "l"(buf + p2 + o2));
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v3) : "l"(buf + p3 + o3));
    acc ^= (v0 + v1 + v2 + v3);
  }
  if (tid == 0) *out_sink = acc;
}

__global__ void pchase_kernel(const uint64_t* __restrict__ buf,
                              uint64_t start_idx,
                              int n_iters,
                              uint64_t* __restrict__ out_ns,
                              uint64_t* __restrict__ out_sink) {
  uint64_t idx = start_idx;
  for (int i = 0; i < 2048; ++i) {
    uint64_t next;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(next) : "l"(buf + idx));
    idx = next;
  }
  uint64_t t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (int i = 0; i < n_iters; ++i) {
    uint64_t next;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(next) : "l"(buf + idx));
    idx = next;
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  *out_ns = t1 - t0;
  *out_sink = idx;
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
      for (size_t i = off; i < end; i += PAGE_64K) p[i] = static_cast<uint8_t>(i);
    });
  }
  for (auto& th : ths) th.join();
  return ptr;
}

// Run N GPUs in barrier-synchronized steady-state batches so all GPUs overlap 100% during timed window
std::vector<double> run_concurrent_gpus(const std::vector<int>& gpus,
                                        const std::vector<void*>& ptrs,
                                        size_t size, int blocks, int threads, int iters, int reps) {
  int n = (int)gpus.size();
  std::vector<double> out_gops(n, 0.0);
  std::atomic<int> phase_ready{0};
  std::atomic<int> phase_go{0};
  std::vector<std::thread> ths;
  uint64_t n_pages = size / PAGE_64K;
  double total_ops = (double)blocks * threads * iters;

  for (int i = 0; i < n; ++i) {
    ths.emplace_back([&, i]() {
      CUDA_CHECK(cudaSetDevice(gpus[i]));
      uint64_t* d_sink = nullptr;
      CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));
      cudaEvent_t ev0, ev1;
      CUDA_CHECK(cudaEventCreate(&ev0));
      CUDA_CHECK(cudaEventCreate(&ev1));
      // Warmup
      random_gather_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(ptrs[i]),
                                                n_pages, iters, 1 + i, d_sink);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<double> vals;
      for (int r = 0; r < reps; ++r) {
        // Barrier before each timed repeat so all GPUs start together
        phase_ready.fetch_add(1);
        while (phase_go.load() <= r) {}
        CUDA_CHECK(cudaEventRecord(ev0));
        random_gather_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(ptrs[i]),
                                                  n_pages, iters, 1000 + r * 10 + i, d_sink);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        vals.push_back(total_ops / (ms * 1e6));
      }
      CUDA_CHECK(cudaEventDestroy(ev0));
      CUDA_CHECK(cudaEventDestroy(ev1));
      CUDA_CHECK(cudaFree(d_sink));
      std::sort(vals.begin(), vals.end());
      out_gops[i] = vals[reps / 2];
    });
  }
  for (int r = 0; r < reps; ++r) {
    while (phase_ready.load() < (r + 1) * n) {}
    phase_go.store(r + 1);
  }
  for (auto& th : ths) th.join();
  return out_gops;
}

double run_pchase(int gpu_id, void* ptr, size_t size, int n_iters) {
  size_t n_pages = size / PAGE_64K;
  std::vector<uint64_t> perm(n_pages);
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937_64 rng(42);
  std::shuffle(perm.begin(), perm.end(), rng);
  uint64_t* p = static_cast<uint64_t*>(ptr);
  size_t stride_u64 = PAGE_64K / sizeof(uint64_t);
  for (size_t i = 0; i < n_pages; ++i) {
    uint64_t cur = perm[i], nxt = perm[(i + 1) % n_pages];
    uint64_t cur_off = ((cur * 2654435761ULL) & 511ULL) << 4;
    uint64_t nxt_off = ((nxt * 2654435761ULL) & 511ULL) << 4;
    p[cur * stride_u64 + cur_off] = nxt * stride_u64 + nxt_off;
  }
  CUDA_CHECK(cudaSetDevice(gpu_id));
  uint64_t *d_ns = nullptr, *d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_ns, sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));
  std::vector<double> vals;
  for (int r = 0; r < 5; ++r) {
    pchase_kernel<<<1, 1>>>(static_cast<const uint64_t*>(ptr), 0, n_iters, d_ns, d_sink);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint64_t ns = 0;
    CUDA_CHECK(cudaMemcpy(&ns, d_ns, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    vals.push_back((double)ns / n_iters);
  }
  CUDA_CHECK(cudaFree(d_ns));
  CUDA_CHECK(cudaFree(d_sink));
  std::sort(vals.begin(), vals.end());
  return vals[2];
}

int main() {
  int sm_count = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
  int blocks = sm_count * 4, threads = 256, iters = 256;
  for (int g = 0; g < 4; ++g) warmup_gpu(g);

  // =========================================================================
  // EXP 2A: Multi-GPU Shared-SMMU Contention (1-GPU, 2-GPU same-socket, 2-GPU cross-socket, 4-GPU)
  // =========================================================================
  printf("=== EXP2A_MULTI_GPU_SMMU_CONTENTION ===\n");
  printf("config,mode,size_gb,agg_gops,per_gpu_mean_gops,per_gpu_gops_list\n");
  for (size_t gb : {8, 16, 20, 32, 64}) {
    size_t sz = gb * 1024ULL * 1024ULL * 1024ULL;
    for (bool huge : {false, true}) {
      const char* mname = huge ? "ats_512m" : "ats_64k";
      // Allocate 4 disjoint local buffers: b0,b1 on NUMA 0; b2,b3 on NUMA 1
      void* b0 = alloc_aligned_mmap(sz, huge, 0);
      void* b1 = alloc_aligned_mmap(sz, huge, 0);
      void* b2 = alloc_aligned_mmap(sz, huge, 1);
      void* b3 = alloc_aligned_mmap(sz, huge, 1);

      auto report = [&](const char* cfg, std::vector<int> gs, std::vector<void*> ps) {
        auto res = run_concurrent_gpus(gs, ps, sz, blocks, threads, iters, 5);
        double agg = 0;
        for (double v : res) agg += v;
        printf("%s,%s,%zu,%.4f,%.4f,", cfg, mname, gb, agg, agg / res.size());
        for (size_t i = 0; i < res.size(); ++i) printf("%s%.4f", i ? ";" : "", res[i]);
        printf("\n");
        fflush(stdout);
      };

      report("solo_gpu0", {0}, {b0});
      report("same_socket_0_1", {0, 1}, {b0, b1});
      report("cross_socket_0_2", {0, 2}, {b0, b2});
      report("quad_gpu_0_1_2_3", {0, 1, 2, 3}, {b0, b1, b2, b3});

      munmap(b0, sz); munmap(b1, sz); munmap(b2, sz); munmap(b3, sz);
    }
  }

  // =========================================================================
  // EXP 2B: Cross-Socket NUMA Page-Walk Amplification (GPU0 -> NUMA 0 vs NUMA 1)
  // =========================================================================
  printf("\n=== EXP2B_CROSS_SOCKET_NUMA_AMPLIFICATION ===\n");
  printf("mode,numa,size_gb,med_gops,eff_128b_gbs,pchase_ns\n");
  for (bool huge : {false, true}) {
    const char* mname = huge ? "ats_512m" : "ats_64k";
    for (int node : {0, 1}) {
      for (size_t gb : {1, 4, 16, 20, 32, 64}) {
        size_t sz = gb * 1024ULL * 1024ULL * 1024ULL;
        void* ptr = alloc_aligned_mmap(sz, huge, node);
        auto res = run_concurrent_gpus({0}, {ptr}, sz, blocks, threads, iters, 5);
        double ns = run_pchase(0, ptr, sz, 30000);
        printf("%s,%d,%zu,%.4f,%.2f,%.2f\n", mname, node, gb, res[0], res[0] * 128.0, ns);
        fflush(stdout);
        munmap(ptr, sz);
      }
    }
  }

  // =========================================================================
  // EXP 2C: Zipfian Access Skew Sweep at 64 GB (1,048,576 64KB pages)
  // =========================================================================
  printf("\n=== EXP2C_ZIPFIAN_SKEW_64GB ===\n");
  printf("alpha,tail_mass_gt_262144,ats_64k_gops,ats_512m_gops,speedup_512m_over_64k\n");
  {
    size_t sz = 64ULL * 1024ULL * 1024ULL * 1024ULL;
    uint32_t N = (uint32_t)(sz / PAGE_64K);  // 1,048,576 pages
    void* buf64k = alloc_aligned_mmap(sz, false, 0);
    void* buf512m = alloc_aligned_mmap(sz, true, 0);
    constexpr uint32_t M = 1U << 22;  // 4,194,304 pre-sampled indices
    std::vector<uint32_t> h_idx(M);
    uint32_t* d_idx = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_idx, M * sizeof(uint32_t)));
    uint64_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // Random permutation of page IDs so hot pages are scattered across the 64GB address space
    std::vector<uint32_t> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(2026);
    std::shuffle(perm.begin(), perm.end(), rng);

    for (double alpha : {0.0, 0.5, 0.7, 0.85, 1.0, 1.15}) {
      // Build exact discrete Zipf CDF over N pages
      std::vector<double> cdf(N);
      double sum = 0.0;
      for (uint32_t i = 0; i < N; ++i) {
        sum += (alpha == 0.0) ? 1.0 : std::pow((double)(i + 1), -alpha);
        cdf[i] = sum;
      }
      double top_256k_mass = cdf[262144 - 1] / sum;
      double tail_mass = 1.0 - top_256k_mass;
      std::uniform_real_distribution<double> dist(0.0, sum);
      for (uint32_t s = 0; s < M; ++s) {
        double u = dist(rng);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        uint32_t rank = (uint32_t)std::min<size_t>(it - cdf.begin(), N - 1);
        h_idx[s] = perm[rank];
      }
      CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), M * sizeof(uint32_t), cudaMemcpyHostToDevice));

      auto bench = [&](void* buf) {
        indexed_gather_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(buf), d_idx, M - 1, iters, 1, d_sink);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> vals;
        double total_ops = (double)blocks * threads * iters;
        for (int r = 0; r < 5; ++r) {
          CUDA_CHECK(cudaEventRecord(ev0));
          indexed_gather_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(buf), d_idx, M - 1, iters, 100 + r, d_sink);
          CUDA_CHECK(cudaEventRecord(ev1));
          CUDA_CHECK(cudaEventSynchronize(ev1));
          float ms = 0;
          CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
          vals.push_back(total_ops / (ms * 1e6));
        }
        std::sort(vals.begin(), vals.end());
        return vals[2];
      };

      double g64 = bench(buf64k);
      double g512 = bench(buf512m);
      printf("%.2f,%.4f,%.4f,%.4f,%.2f\n", alpha, tail_mass, g64, g512, g512 / g64);
      fflush(stdout);
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_idx));
    munmap(buf64k, sz);
    munmap(buf512m, sz);
  }

  printf("\nEXP2_DONE\n");
  return 0;
}
