#include <cuda_runtime.h>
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
#include <fstream>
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

struct SmapsInfo {
  size_t rss_kb = 0;
  size_t anon_huge_kb = 0;
  size_t kernel_page_kb = 0;
};

SmapsInfo query_smaps(void* addr) {
  SmapsInfo info;
  uintptr_t target = reinterpret_cast<uintptr_t>(addr);
  std::ifstream f("/proc/self/smaps");
  std::string line;
  bool in_vma = false;
  while (std::getline(f, line)) {
    uintptr_t start = 0, end = 0;
    char perms[8];
    if (sscanf(line.c_str(), "%lx-%lx %4s", &start, &end, perms) == 3 &&
        (perms[0] == 'r' || perms[0] == '-')) {
      if (target >= start && target < end) in_vma = true;
      else if (in_vma) break;
    } else if (in_vma) {
      size_t val = 0;
      if (sscanf(line.c_str(), "Rss: %zu kB", &val) == 1) info.rss_kb = val;
      else if (sscanf(line.c_str(), "AnonHugePages: %zu kB", &val) == 1) info.anon_huge_kb = val;
      else if (sscanf(line.c_str(), "KernelPageSize: %zu kB", &val) == 1) info.kernel_page_kb = val;
    }
  }
  return info;
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Warmup kernel to lock GPU SM clock at boost before any timing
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

// Random-page gather with configurable spatial reuse k (k consecutive 128B lines per page visit)
__global__ void random_gather_reuse_kernel(const uint64_t* __restrict__ buf,
                                           uint64_t n_pages,
                                           int k_lines_per_page,
                                           int page_visits_per_thread,
                                           uint64_t seed,
                                           uint64_t* __restrict__ out_sink) {
  uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  uint64_t st = seed ^ (tid * 0x9e3779b97f4a7c15ULL + 1ULL);
  uint64_t acc = 0;
  if (k_lines_per_page == 1) {
    for (int i = 0; i < page_visits_per_thread; i += 4) {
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
  } else {
    uint64_t max_start = 512ULL - k_lines_per_page;
    for (int i = 0; i < page_visits_per_thread; ++i) {
      uint64_t r = splitmix64(st);
      uint64_t p = (__umul64hi(r, n_pages)) << 13;
      uint64_t base_line = (r >> 32) % (max_start + 1);
      const uint64_t* base_ptr = buf + p + (base_line << 4);
      for (int j = 0; j < k_lines_per_page; ++j) {
        uint64_t v;
        asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(base_ptr + (j << 4)));
        acc ^= v;
      }
    }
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

struct Stats { double med, iqr, min_v, max_v; };

Stats run_gather_stats(int gpu_id, void* ptr, size_t size, int blocks, int threads,
                       int k_lines, int page_visits, int reps) {
  CUDA_CHECK(cudaSetDevice(gpu_id));
  uint64_t* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));
  uint64_t n_pages = size / PAGE_64K;
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  random_gather_reuse_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(ptr),
                                                  n_pages, k_lines, page_visits, 1, d_sink);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> gops;
  double total_lines = (double)blocks * threads * page_visits * k_lines;
  for (int r = 0; r < reps; ++r) {
    CUDA_CHECK(cudaEventRecord(ev0));
    random_gather_reuse_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(ptr),
                                                    n_pages, k_lines, page_visits, 1000 + r, d_sink);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    gops.push_back(total_lines / (ms * 1e6));
  }
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_sink));
  std::sort(gops.begin(), gops.end());
  double med = gops[reps / 2];
  double q1 = gops[reps / 4];
  double q3 = gops[(3 * reps) / 4];
  return {med, q3 - q1, gops.front(), gops.back()};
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
  int blocks = sm_count * 4, threads = 256;
  warmup_gpu(0);

  // =========================================================================
  // EXP 1A: Razor-Sharp Cliff Boundary Sweep (14.0 GiB to 20.0 GiB in 256 MiB steps)
  // =========================================================================
  printf("=== EXP1A_RAZOR_CLIFF_BOUNDARY (GPU0 -> NUMA0, ats_64k) ===\n");
  printf("size_mb,n_64k_pages,med_gops,iqr_gops,eff_128b_gbs\n");
  std::vector<size_t> cliff_mbs = {
      14336, 15360, 15616, 15872, 16000, 16128, 16256, 16384,
      16512, 16640, 16768, 16896, 17152, 17408, 17920, 18432, 19456, 20480
  };
  for (size_t mb : cliff_mbs) {
    size_t sz = mb * 1024ULL * 1024ULL;
    void* ptr = alloc_aligned_mmap(sz, false, 0);
    Stats st = run_gather_stats(0, ptr, sz, blocks, threads, 1, 256, 5);
    printf("%zu,%zu,%.4f,%.4f,%.2f\n", mb, sz / PAGE_64K, st.med, st.iqr, st.med * 128.0);
    fflush(stdout);
    munmap(ptr, sz);
  }

  // =========================================================================
  // EXP 1B: All 5 Host Backing Modes + Latency Across 1, 4, 16, 20, 32, 64 GB
  // =========================================================================
  printf("\n=== EXP1B_BACKING_MODES (GPU0 -> NUMA0) ===\n");
  printf("mode,size_gb,rss_mb,anon_huge_mb,med_gops,iqr_gops,eff_128b_gbs,pchase_ns\n");
  std::vector<size_t> mode_gbs = {1, 4, 16, 20, 32, 64};

  // ats_64k, ats_512m, gmmu_reg_64k, gmmu_reg_512m
  for (int m = 0; m < 4; ++m) {
    bool huge = (m == 1 || m == 3);
    bool reg = (m == 2 || m == 3);
    const char* name = (m == 0) ? "ats_64k" : (m == 1) ? "ats_512m" :
                       (m == 2) ? "gmmu_reg_64k" : "gmmu_reg_512m";
    for (size_t gb : mode_gbs) {
      size_t sz = gb * 1024ULL * 1024ULL * 1024ULL;
      void* ptr = alloc_aligned_mmap(sz, huge, 0);
      SmapsInfo sm = query_smaps(ptr);
      if (reg) CUDA_CHECK(cudaHostRegister(ptr, sz, cudaHostRegisterDefault));
      Stats st = run_gather_stats(0, ptr, sz, blocks, threads, 1, 256, 5);
      double ns = run_pchase(0, ptr, sz, 30000);
      printf("%s,%zu,%.1f,%.1f,%.4f,%.4f,%.2f,%.2f\n",
             name, gb, sm.rss_kb / 1024.0, sm.anon_huge_kb / 1024.0,
             st.med, st.iqr, st.med * 128.0, ns);
      fflush(stdout);
      if (reg) CUDA_CHECK(cudaHostUnregister(ptr));
      munmap(ptr, sz);
    }
  }

  // cudaHostAlloc (bound to NUMA 0 via set_mempolicy)
  {
    unsigned long nodemask = 1UL << 0;
    set_mempolicy(MPOL_BIND, &nodemask, 64);
    for (size_t gb : {1, 4, 16, 20, 32}) {
      size_t sz = gb * 1024ULL * 1024ULL * 1024ULL;
      void* ptr = nullptr;
      cudaError_t err = cudaHostAlloc(&ptr, sz, cudaHostAllocDefault);
      if (err != cudaSuccess) {
        printf("cuda_host_alloc,%zu,ERR,ERR,0,0,0,0\n", gb);
        fflush(stdout);
        continue;
      }
      SmapsInfo sm = query_smaps(ptr);
      Stats st = run_gather_stats(0, ptr, sz, blocks, threads, 1, 256, 5);
      double ns = run_pchase(0, ptr, sz, 30000);
      printf("cuda_host_alloc,%zu,%.1f,%.1f,%.4f,%.4f,%.2f,%.2f\n",
             gb, sm.rss_kb / 1024.0, sm.anon_huge_kb / 1024.0,
             st.med, st.iqr, st.med * 128.0, ns);
      fflush(stdout);
      CUDA_CHECK(cudaFreeHost(ptr));
    }
    set_mempolicy(MPOL_DEFAULT, nullptr, 0);
  }

  // =========================================================================
  // EXP 1C: Concurrency / Active-Block Saturation Sweep (16GB vs 64GB, ats_64k vs ats_512m)
  // =========================================================================
  printf("\n=== EXP1C_CONCURRENCY_SATURATION (GPU0 -> NUMA0) ===\n");
  printf("mode,size_gb,blocks,med_gops,eff_128b_gbs\n");
  std::vector<int> blk_list = {1, 2, 4, 8, 16, 32, 76, 152, 304, 608};
  for (size_t gb : {16, 64}) {
    size_t sz = gb * 1024ULL * 1024ULL * 1024ULL;
    for (bool huge : {false, true}) {
      void* ptr = alloc_aligned_mmap(sz, huge, 0);
      for (int b : blk_list) {
        int visits = (b < 32) ? 2048 : 256;
        Stats st = run_gather_stats(0, ptr, sz, b, 256, 1, visits, 5);
        printf("%s,%zu,%d,%.4f,%.2f\n", huge ? "ats_512m" : "ats_64k", gb, b, st.med, st.med * 128.0);
        fflush(stdout);
      }
      munmap(ptr, sz);
    }
  }

  // =========================================================================
  // EXP 1D: Spatial Reuse / Feature-Width Sweep (k lines/page at 64GB)
  // =========================================================================
  printf("\n=== EXP1D_SPATIAL_REUSE_CROSSOVER (GPU0 -> NUMA0, 64GB) ===\n");
  printf("mode,k_lines,vector_bytes,med_glines_s,eff_128b_gbs\n");
  {
    size_t sz = 64ULL * 1024ULL * 1024ULL * 1024ULL;
    std::vector<int> ks = {1, 2, 4, 8, 16, 32, 64, 128, 256};
    for (bool huge : {false, true}) {
      void* ptr = alloc_aligned_mmap(sz, huge, 0);
      for (int k : ks) {
        int visits = std::max(8, 256 / k);
        Stats st = run_gather_stats(0, ptr, sz, blocks, 256, k, visits, 5);
        printf("%s,%d,%d,%.4f,%.2f\n", huge ? "ats_512m" : "ats_64k", k, k * 128, st.med, st.med * 128.0);
        fflush(stdout);
      }
      munmap(ptr, sz);
    }
  }

  printf("\nEXP1_DONE\n");
  return 0;
}
