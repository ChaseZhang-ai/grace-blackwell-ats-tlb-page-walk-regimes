#include <cuda_runtime.h>
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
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
    if (line.find('-') != std::string::npos && line.find(':') == std::string::npos) {
      uintptr_t start = 0, end = 0;
      if (sscanf(line.c_str(), "%lx-%lx", &start, &end) == 2) {
        if (target >= start && target < end) {
          in_vma = true;
        } else if (in_vma) {
          break;
        }
      }
    } else if (in_vma) {
      size_t val = 0;
      if (sscanf(line.c_str(), "Rss: %zu kB", &val) == 1) info.rss_kb = val;
      else if (sscanf(line.c_str(), "AnonHugePages: %zu kB", &val) == 1) info.anon_huge_kb = val;
      else if (sscanf(line.c_str(), "KernelPageSize: %zu kB", &val) == 1) info.kernel_page_kb = val;
    }
  }
  return info;
}

int query_numa_node(void* addr) {
  int status = -999;
  void* pages[1] = {addr};
  if (move_pages(0, 1, pages, nullptr, &status, 0) != 0) return -998;
  return status;
}

enum class BackingMode {
  ATS_64K,
  ATS_512M,
  GMMU_REG_64K,
  GMMU_REG_512M,
  HBM_GMMU
};

const char* mode_name(BackingMode m) {
  switch (m) {
    case BackingMode::ATS_64K: return "ats_64k";
    case BackingMode::ATS_512M: return "ats_512m";
    case BackingMode::GMMU_REG_64K: return "gmmu_reg_64k";
    case BackingMode::GMMU_REG_512M: return "gmmu_reg_512m";
    case BackingMode::HBM_GMMU: return "hbm_gmmu";
  }
  return "unknown";
}

struct Buffer {
  void* raw_ptr = nullptr;
  void* ptr = nullptr;
  size_t raw_size = 0;
  size_t size = 0;
  BackingMode mode;
  int numa_node = -1;
  int gpu_id = 0;
  SmapsInfo smaps;
  int actual_node = -1;
};

Buffer alloc_buffer(size_t size, BackingMode mode, int numa_node, int gpu_id) {
  Buffer b;
  b.size = size;
  b.mode = mode;
  b.numa_node = numa_node;
  b.gpu_id = gpu_id;
  CUDA_CHECK(cudaSetDevice(gpu_id));

  if (mode == BackingMode::HBM_GMMU) {
    CUDA_CHECK(cudaMalloc(&b.ptr, size));
    CUDA_CHECK(cudaMemset(b.ptr, 0, size));
    return b;
  }

  // Reserve aligned region for 512MB THP alignment
  size_t align = (mode == BackingMode::ATS_512M || mode == BackingMode::GMMU_REG_512M)
                     ? HUGE_512M : PAGE_64K;
  size_t alloc_sz = size + align;
  void* raw = mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) {
    perror("mmap");
    exit(1);
  }
  uintptr_t r = reinterpret_cast<uintptr_t>(raw);
  uintptr_t aligned = (r + align - 1) & ~(align - 1);
  // Trim prefix and suffix so the VMA itself is exact size and aligned
  if (aligned > r) {
    munmap(raw, aligned - r);
  }
  size_t suffix = (r + alloc_sz) - (aligned + size);
  if (suffix > 0) {
    munmap(reinterpret_cast<void*>(aligned + size), suffix);
  }
  b.raw_ptr = reinterpret_cast<void*>(aligned);
  b.ptr = b.raw_ptr;
  b.raw_size = size;

  if (mode == BackingMode::ATS_64K || mode == BackingMode::GMMU_REG_64K) {
    madvise(b.ptr, size, MADV_NOHUGEPAGE);
  } else {
    madvise(b.ptr, size, MADV_HUGEPAGE);
  }

  unsigned long nodemask = 1UL << numa_node;
  if (mbind(b.ptr, size, MPOL_BIND, &nodemask, 64, MPOL_MF_STRICT | MPOL_MF_MOVE) != 0) {
    perror("mbind");
    exit(1);
  }

  // Fault all pages on target NUMA node in parallel using OpenMP-like std::thread
  size_t n_threads = 16;
  std::vector<std::thread> ths;
  size_t chunk = (size / n_threads) & ~(PAGE_64K - 1);
  for (size_t t = 0; t < n_threads; ++t) {
    size_t off = t * chunk;
    size_t end = (t + 1 == n_threads) ? size : off + chunk;
    ths.emplace_back([ptr = static_cast<uint8_t*>(b.ptr), off, end]() {
      for (size_t i = off; i < end; i += PAGE_64K) {
        ptr[i] = static_cast<uint8_t>(i & 0xFF);
      }
    });
  }
  for (auto& th : ths) th.join();

  b.smaps = query_smaps(b.ptr);
  b.actual_node = query_numa_node(b.ptr);

  if (mode == BackingMode::GMMU_REG_64K || mode == BackingMode::GMMU_REG_512M) {
    CUDA_CHECK(cudaHostRegister(b.ptr, size, cudaHostRegisterDefault));
  }
  return b;
}

void free_buffer(Buffer& b) {
  CUDA_CHECK(cudaSetDevice(b.gpu_id));
  if (b.mode == BackingMode::HBM_GMMU) {
    CUDA_CHECK(cudaFree(b.ptr));
  } else {
    if (b.mode == BackingMode::GMMU_REG_64K || b.mode == BackingMode::GMMU_REG_512M) {
      CUDA_CHECK(cudaHostUnregister(b.ptr));
    }
    munmap(b.raw_ptr, b.raw_size);
  }
  b.ptr = nullptr;
}

// Pointer-chase latency kernel (1 thread, dependent 64-bit loads bypassing L1)
__global__ void pchase_kernel(const uint64_t* __restrict__ buf,
                              uint64_t start_idx,
                              int n_iters,
                              uint64_t* __restrict__ out_ns,
                              uint64_t* __restrict__ out_sink) {
  uint64_t idx = start_idx;
  // Warmup 1024 hops
  for (int i = 0; i < 1024; ++i) {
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

// High-concurrency random-page gather throughput kernel
// Each thread uses a fast splitmix64 PRNG to generate random 64KB page indices
// across [0, n_pages) and a random 128B cache line within that page, issuing ld.global.cg.
__device__ __forceinline__ uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

__global__ void random_gather_kernel(const uint64_t* __restrict__ buf,
                                     uint64_t n_pages,
                                     uint64_t page_mask_shift,  // 13 for 64KB (8192 uint64s/page)
                                     int iters_per_thread,
                                     uint64_t seed,
                                     uint64_t* __restrict__ out_sink) {
  uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  uint64_t st = seed ^ (tid * 0x9e3779b97f4a7c15ULL + 1ULL);
  uint64_t acc = 0;
  // Unroll 4x for ILP
  for (int i = 0; i < iters_per_thread; i += 4) {
    uint64_t r0 = splitmix64(st);
    uint64_t r1 = splitmix64(st);
    uint64_t r2 = splitmix64(st);
    uint64_t r3 = splitmix64(st);
    uint64_t p0 = (r0 & (n_pages - 1)) << page_mask_shift;
    uint64_t p1 = (r1 & (n_pages - 1)) << page_mask_shift;
    uint64_t p2 = (r2 & (n_pages - 1)) << page_mask_shift;
    uint64_t p3 = (r3 & (n_pages - 1)) << page_mask_shift;
    // Random 128B cache line offset (16 uint64s per 128B line, 512 lines per 64KB page)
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

// Build a random cyclic permutation over n_nodes elements at stride_bytes
void init_pchase_cycle(Buffer& b, size_t n_nodes, size_t stride_bytes, uint64_t seed) {
  std::vector<uint64_t> perm(n_nodes);
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937_64 rng(seed);
  std::shuffle(perm.begin(), perm.end(), rng);

  size_t stride_u64 = stride_bytes / sizeof(uint64_t);
  if (b.mode == BackingMode::HBM_GMMU) {
    // Build on host in chunks or via device helper; for simplicity, write only the strided elements
    // Allocate compact host array of (idx, next) and scatter on GPU
    std::vector<uint64_t> next_u64(n_nodes);
    for (size_t i = 0; i < n_nodes; ++i) {
      uint64_t cur = perm[i];
      uint64_t nxt = perm[(i + 1) % n_nodes];
      next_u64[cur] = nxt * stride_u64;
    }
    uint64_t* d_next = nullptr;
    CUDA_CHECK(cudaSetDevice(b.gpu_id));
    CUDA_CHECK(cudaMalloc(&d_next, n_nodes * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_next, next_u64.data(), n_nodes * sizeof(uint64_t), cudaMemcpyHostToDevice));
    // Simple kernel to scatter
    // We'll use a tiny lambda? No, call a kernel defined below.
    CUDA_CHECK(cudaFree(d_next));
  } else {
    uint64_t* p = static_cast<uint64_t*>(b.ptr);
    for (size_t i = 0; i < n_nodes; ++i) {
      uint64_t cur = perm[i];
      uint64_t nxt = perm[(i + 1) % n_nodes];
      // Add deterministic pseudo-random 128B line offset within each 64KB page if stride >= 64KB
      uint64_t cur_off = (stride_bytes >= PAGE_64K) ? (((cur * 2654435761ULL) & 511ULL) << 4) : 0;
      uint64_t nxt_off = (stride_bytes >= PAGE_64K) ? (((nxt * 2654435761ULL) & 511ULL) << 4) : 0;
      p[cur * stride_u64 + cur_off] = nxt * stride_u64 + nxt_off;
    }
  }
}

__global__ void scatter_pchase_kernel(uint64_t* __restrict__ dst,
                                      const uint64_t* __restrict__ next_idx,
                                      size_t n_nodes,
                                      size_t stride_u64,
                                      int use_page_offset) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n_nodes) {
    uint64_t cur_off = use_page_offset ? (((i * 2654435761ULL) & 511ULL) << 4) : 0;
    uint64_t nxt = next_idx[i];
    uint64_t nxt_off = use_page_offset ? (((nxt * 2654435761ULL) & 511ULL) << 4) : 0;
    dst[i * stride_u64 + cur_off] = nxt * stride_u64 + nxt_off;
  }
}

void init_pchase_cycle_any(Buffer& b, size_t n_nodes, size_t stride_bytes, uint64_t seed) {
  std::vector<uint64_t> perm(n_nodes);
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937_64 rng(seed);
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<uint64_t> next_node(n_nodes);
  for (size_t i = 0; i < n_nodes; ++i) {
    next_node[perm[i]] = perm[(i + 1) % n_nodes];
  }
  size_t stride_u64 = stride_bytes / sizeof(uint64_t);
  int use_off = (stride_bytes >= PAGE_64K) ? 1 : 0;
  if (b.mode == BackingMode::HBM_GMMU) {
    CUDA_CHECK(cudaSetDevice(b.gpu_id));
    uint64_t* d_next = nullptr;
    CUDA_CHECK(cudaMalloc(&d_next, n_nodes * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_next, next_node.data(), n_nodes * sizeof(uint64_t), cudaMemcpyHostToDevice));
    size_t blocks = (n_nodes + 255) / 256;
    scatter_pchase_kernel<<<blocks, 256>>>(static_cast<uint64_t*>(b.ptr), d_next, n_nodes, stride_u64, use_off);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_next));
  } else {
    uint64_t* p = static_cast<uint64_t*>(b.ptr);
    for (size_t i = 0; i < n_nodes; ++i) {
      uint64_t cur_off = use_off ? (((i * 2654435761ULL) & 511ULL) << 4) : 0;
      uint64_t nxt = next_node[i];
      uint64_t nxt_off = use_off ? (((nxt * 2654435761ULL) & 511ULL) << 4) : 0;
      p[i * stride_u64 + cur_off] = nxt * stride_u64 + nxt_off;
    }
  }
}

double measure_pchase_ns(Buffer& b, int n_iters, int repeats) {
  CUDA_CHECK(cudaSetDevice(b.gpu_id));
  uint64_t *d_ns = nullptr, *d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_ns, sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));
  std::vector<double> vals;
  for (int r = 0; r < repeats; ++r) {
    pchase_kernel<<<1, 1>>>(static_cast<const uint64_t*>(b.ptr), 0, n_iters, d_ns, d_sink);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint64_t ns = 0;
    CUDA_CHECK(cudaMemcpy(&ns, d_ns, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    vals.push_back(static_cast<double>(ns) / n_iters);
  }
  CUDA_CHECK(cudaFree(d_ns));
  CUDA_CHECK(cudaFree(d_sink));
  std::sort(vals.begin(), vals.end());
  return vals[vals.size() / 2];
}

struct GatherResult {
  double median_ms;
  double gops_s;
  double eff_128b_gbs;
};

GatherResult measure_gather(Buffer& b, int blocks, int threads, int iters_per_thread, int repeats, uint64_t seed) {
  CUDA_CHECK(cudaSetDevice(b.gpu_id));
  uint64_t* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));
  uint64_t n_pages = b.size / PAGE_64K;
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  // Warmup
  random_gather_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(b.ptr), n_pages, 13, iters_per_thread, seed, d_sink);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> times_ms;
  for (int r = 0; r < repeats; ++r) {
    CUDA_CHECK(cudaEventRecord(ev0));
    random_gather_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(b.ptr), n_pages, 13, iters_per_thread, seed + r + 1, d_sink);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    times_ms.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_sink));
  std::sort(times_ms.begin(), times_ms.end());
  double med = times_ms[times_ms.size() / 2];
  double total_ops = (double)blocks * threads * iters_per_thread;
  double gops = total_ops / (med * 1e6);
  double gbs = (total_ops * 128.0) / (med * 1e6);
  return {med, gops, gbs};
}

int main() {
  int dev_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_count));
  int pma = 0, host_pt = 0, cma = 0, sm_count = 0, l2_bytes = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&host_pt, cudaDevAttrPageableMemoryAccessUsesHostPageTables, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&cma, cudaDevAttrConcurrentManagedAccess, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0));
  printf("DEVICE_INFO: count=%d sm_count=%d l2_mb=%.1f pageable_access=%d uses_host_pt=%d concurrent_managed=%d\n",
         dev_count, sm_count, l2_bytes / (1024.0 * 1024.0), pma, host_pt, cma);
  fflush(stdout);

  int gather_blocks = sm_count * 4;
  int gather_threads = 256;
  int gather_iters = 512;  // total ops ~ 148*4*256*512 ~ 77M random accesses

  // =========================================================================
  // PROBE 1A: Single-GPU Translation-Isolated Reach Sweep (GPU0 -> NUMA 0)
  // =========================================================================
  printf("\n=== PROBE_1A_SINGLE_GPU_REACH (GPU0 -> NUMA0) ===\n");
  printf("mode,numa,size_mb,rss_mb,anon_huge_mb,kpage_kb,actual_node,pchase_ns,gather_ms,gather_gops,gather_128b_gbs\n");
  fflush(stdout);

  // Sizes: 16MB, 64MB, 256MB, 512MB, 1GB, 4GB, 16GB, 64GB
  std::vector<size_t> sizes_mb = {16, 64, 256, 512, 1024, 4096, 16384, 65536};
  std::vector<BackingMode> modes = {
      BackingMode::ATS_64K,
      BackingMode::ATS_512M,
      BackingMode::GMMU_REG_64K,
      BackingMode::HBM_GMMU
  };

  for (BackingMode m : modes) {
    for (size_t sz_mb : sizes_mb) {
      if (m == BackingMode::ATS_512M && sz_mb < 512) continue;
      size_t sz = sz_mb * 1024ULL * 1024ULL;
      Buffer b = alloc_buffer(sz, m, 0, 0);
      size_t n_pages = sz / PAGE_64K;
      init_pchase_cycle_any(b, n_pages, PAGE_64K, 12345);
      double ns = measure_pchase_ns(b, 40000, 3);
      GatherResult gr = measure_gather(b, gather_blocks, gather_threads, gather_iters, 5, 67890);
      printf("%s,%d,%zu,%.1f,%.1f,%zu,%d,%.2f,%.3f,%.4f,%.2f\n",
             mode_name(m), 0, sz_mb, b.smaps.rss_kb / 1024.0, b.smaps.anon_huge_kb / 1024.0,
             b.smaps.kernel_page_kb, b.actual_node, ns, gr.median_ms, gr.gops_s, gr.eff_128b_gbs);
      fflush(stdout);
      free_buffer(b);
    }
  }

  // =========================================================================
  // PROBE 1C: Cross-Socket NUMA Amplification (GPU0 -> NUMA 1)
  // =========================================================================
  printf("\n=== PROBE_1C_CROSS_SOCKET_NUMA (GPU0 -> NUMA1) ===\n");
  printf("mode,numa,size_mb,rss_mb,anon_huge_mb,kpage_kb,actual_node,pchase_ns,gather_ms,gather_gops,gather_128b_gbs\n");
  fflush(stdout);
  std::vector<size_t> remote_sizes_mb = {512, 4096, 16384, 65536};
  std::vector<BackingMode> remote_modes = {
      BackingMode::ATS_64K,
      BackingMode::ATS_512M,
      BackingMode::GMMU_REG_64K
  };
  for (BackingMode m : remote_modes) {
    for (size_t sz_mb : remote_sizes_mb) {
      size_t sz = sz_mb * 1024ULL * 1024ULL;
      Buffer b = alloc_buffer(sz, m, 1, 0);
      size_t n_pages = sz / PAGE_64K;
      init_pchase_cycle_any(b, n_pages, PAGE_64K, 12345);
      double ns = measure_pchase_ns(b, 40000, 3);
      GatherResult gr = measure_gather(b, gather_blocks, gather_threads, gather_iters, 5, 67890);
      printf("%s,%d,%zu,%.1f,%.1f,%zu,%d,%.2f,%.3f,%.4f,%.2f\n",
             mode_name(m), 1, sz_mb, b.smaps.rss_kb / 1024.0, b.smaps.anon_huge_kb / 1024.0,
             b.smaps.kernel_page_kb, b.actual_node, ns, gr.median_ms, gr.gops_s, gr.eff_128b_gbs);
      fflush(stdout);
      free_buffer(b);
    }
  }

  // =========================================================================
  // PROBE 1B: Same-Socket (GPU0+GPU1 -> NUMA0) vs Cross-Socket (GPU0->NUMA0 + GPU2->NUMA1)
  // =========================================================================
  printf("\n=== PROBE_1B_DUAL_GPU_SMMU_CONTENTION ===\n");
  printf("config,mode,size_mb,solo_gops,corun_gpuA_gops,corun_gpuB_gops,slowdown_gpuA,slowdown_gpuB\n");
  fflush(stdout);

  std::vector<size_t> dual_sizes_mb = {16384, 65536};
  for (size_t sz_mb : dual_sizes_mb) {
    size_t sz = sz_mb * 1024ULL * 1024ULL;
    for (BackingMode m : {BackingMode::ATS_64K, BackingMode::ATS_512M, BackingMode::GMMU_REG_64K}) {
      // Allocate two disjoint buffers on NUMA0 for GPU0 & GPU1, and one on NUMA1 for GPU2
      Buffer b0 = alloc_buffer(sz, m, 0, 0);
      Buffer b1 = alloc_buffer(sz, m, 0, 1);
      Buffer b2 = alloc_buffer(sz, m, 1, 2);

      // Solo baseline on GPU0
      GatherResult solo0 = measure_gather(b0, gather_blocks, gather_threads, gather_iters, 5, 111);

      // Helper to run 2 GPUs concurrently with barrier start
      auto run_pair = [&](Buffer& ba, Buffer& bb, double& gops_a, double& gops_b) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        GatherResult ra, rb;
        std::thread ta([&]() {
          CUDA_CHECK(cudaSetDevice(ba.gpu_id));
          ready.fetch_add(1);
          while (!go.load()) {}
          ra = measure_gather(ba, gather_blocks, gather_threads, gather_iters, 5, 222);
        });
        std::thread tb([&]() {
          CUDA_CHECK(cudaSetDevice(bb.gpu_id));
          ready.fetch_add(1);
          while (!go.load()) {}
          rb = measure_gather(bb, gather_blocks, gather_threads, gather_iters, 5, 333);
        });
        while (ready.load() < 2) {}
        go.store(true);
        ta.join();
        tb.join();
        gops_a = ra.gops_s;
        gops_b = rb.gops_s;
      };

      double same_a = 0, same_b = 0;
      run_pair(b0, b1, same_a, same_b);
      printf("same_socket_0_1,%s,%zu,%.4f,%.4f,%.4f,%.3f,%.3f\n",
             mode_name(m), sz_mb, solo0.gops_s, same_a, same_b,
             solo0.gops_s / same_a, solo0.gops_s / same_b);
      fflush(stdout);

      double cross_a = 0, cross_b = 0;
      run_pair(b0, b2, cross_a, cross_b);
      printf("cross_socket_0_2,%s,%zu,%.4f,%.4f,%.4f,%.3f,%.3f\n",
             mode_name(m), sz_mb, solo0.gops_s, cross_a, cross_b,
             solo0.gops_s / cross_a, solo0.gops_s / cross_b);
      fflush(stdout);

      free_buffer(b0);
      free_buffer(b1);
      free_buffer(b2);
    }
  }

  printf("\nPILOT_DONE\n");
  return 0;
}
