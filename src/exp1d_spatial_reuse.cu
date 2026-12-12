#include <cuda_runtime.h>
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

struct SmapsInfo { size_t rss_kb = 0, anon_huge_kb = 0; };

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

__global__ void clock_warmup_kernel(uint64_t* sink, int iters) {
  uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  uint64_t x = tid + 1;
  for (int i = 0; i < iters; ++i) x = x * 6364136223846793005ULL + 1442695040888963407ULL;
  if (tid == 0) *sink = x;
}

// Each warp cooperatively visits random 64KB pages, and within each page reads
// k distinct 128B cache lines (each lane reading 1+ lines in parallel -> full ILP & coalescing)
__global__ void warp_reuse_gather_kernel(const uint64_t* __restrict__ buf,
                                         uint64_t n_pages,
                                         int k_lines,
                                         int visits_per_warp,
                                         uint64_t seed,
                                         uint64_t* __restrict__ out_sink) {
  uint64_t warp_id = (blockIdx.x * (uint64_t)blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  uint64_t st = seed ^ (warp_id * 0x9e3779b97f4a7c15ULL + 1ULL);
  uint64_t acc = 0;
  for (int v = 0; v < visits_per_warp; ++v) {
    uint64_t r = splitmix64(st);
    uint64_t p = (__umul64hi(r, n_pages)) << 13;
    // All 32 lanes in the warp share the SAME 64KB page p, reading k_lines distinct 128B lines
    uint64_t base_line = (r >> 32) & (512ULL - k_lines);
    const uint64_t* base = buf + p + (base_line << 4);
    for (int j = lane; j < k_lines; j += 32) {
      uint64_t val;
      asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(val) : "l"(base + (j << 4)));
      acc ^= val;
    }
  }
  if (warp_id == 0 && lane == 0) *out_sink = acc;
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

int main() {
  int sm_count = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
  CUDA_CHECK(cudaSetDevice(0));
  uint64_t* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));
  clock_warmup_kernel<<<608, 256>>>(d_sink, 50000);
  CUDA_CHECK(cudaDeviceSynchronize());

  size_t sz = 64ULL * 1024ULL * 1024ULL * 1024ULL;
  uint64_t n_pages = sz / PAGE_64K;
  int blocks = sm_count * 8, threads = 256;  // 8 warps/block * 1216 blocks = 9728 warps
  int total_warps = blocks * (threads / 32);
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  printf("=== EXP1D_CLEAN_SPATIAL_REUSE (GPU0 -> NUMA0, 64GB) ===\n");
  printf("mode,anon_huge_mb,k_lines,vector_bytes,med_glines_s,eff_128b_gbs\n");

  for (bool huge : {true, false}) {
    void* ptr = alloc_aligned_mmap(sz, huge, 0);
    SmapsInfo sm = query_smaps(ptr);
    for (int k : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
      int visits = std::max(64, 4096 / k);
      double total_lines = (double)total_warps * visits * k;
      warp_reuse_gather_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(ptr), n_pages, k, visits, 1, d_sink);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<double> vals;
      for (int r = 0; r < 5; ++r) {
        CUDA_CHECK(cudaEventRecord(ev0));
        warp_reuse_gather_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(ptr), n_pages, k, visits, 100 + r, d_sink);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        vals.push_back(total_lines / (ms * 1e6));
      }
      std::sort(vals.begin(), vals.end());
      double med = vals[2];
      printf("%s,%.1f,%d,%d,%.4f,%.2f\n",
             huge ? "ats_512m" : "ats_64k", sm.anon_huge_kb / 1024.0, k, k * 128, med, med * 128.0);
      fflush(stdout);
    }
    munmap(ptr, sz);
  }
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_sink));
  printf("EXP1D_DONE\n");
  return 0;
}
