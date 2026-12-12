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
    // VMA header lines start with hex digits and contain '-' before first space
    uintptr_t start = 0, end = 0;
    char perms[8];
    if (sscanf(line.c_str(), "%lx-%lx %4s", &start, &end, perms) == 3 &&
        (perms[0] == 'r' || perms[0] == '-')) {
      if (target >= start && target < end) {
        in_vma = true;
      } else if (in_vma) {
        break;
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

// Sample 64 evenly-spaced pages and return (count_on_expected, count_on_other, first_other_node)
void sample_numa_nodes(void* base, size_t size, int expected, int& on_exp, int& on_other, int& sample_other) {
  on_exp = 0; on_other = 0; sample_other = -1;
  constexpr int N = 64;
  void* pages[N];
  int status[N];
  size_t step = (size / N) & ~(PAGE_64K - 1);
  for (int i = 0; i < N; ++i) pages[i] = static_cast<uint8_t*>(base) + i * step;
  if (move_pages(0, N, pages, nullptr, status, 0) == 0) {
    for (int i = 0; i < N; ++i) {
      if (status[i] == expected) on_exp++;
      else { on_other++; if (sample_other == -1) sample_other = status[i]; }
    }
  }
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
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
    // Use modulo-free fast range reduction (works for non-power-of-2 n_pages!)
    uint64_t p0 = ((__umul64hi(r0, n_pages)) << 13);
    uint64_t p1 = ((__umul64hi(r1, n_pages)) << 13);
    uint64_t p2 = ((__umul64hi(r2, n_pages)) << 13);
    uint64_t p3 = ((__umul64hi(r3, n_pages)) << 13);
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

double run_gather(int gpu_id, void* ptr, size_t size, int blocks, int threads, int iters, int reps) {
  CUDA_CHECK(cudaSetDevice(gpu_id));
  uint64_t* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));
  uint64_t n_pages = size / PAGE_64K;
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  random_gather_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(ptr), n_pages, iters, 1, d_sink);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> ms_list;
  for (int r = 0; r < reps; ++r) {
    CUDA_CHECK(cudaEventRecord(ev0));
    random_gather_kernel<<<blocks, threads>>>(static_cast<const uint64_t*>(ptr), n_pages, iters, 100 + r, d_sink);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    ms_list.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_sink));
  std::sort(ms_list.begin(), ms_list.end());
  double med = ms_list[ms_list.size() / 2];
  return ((double)blocks * threads * iters) / (med * 1e6);
}

int main() {
  int sm_count = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
  int blocks = sm_count * 4, threads = 256, iters = 256;

  // 1. Check all 4 GPUs solo on local NUMA (GPU0/1->NUMA0, GPU2/3->NUMA1) for 16GB ats_64k & ats_512m
  printf("=== PART1_ALL_4_GPUS_SOLO (16GB local NUMA) ===\n");
  printf("gpu,numa,mode,rss_mb,anon_huge_mb,kpage_kb,pre_on_node,post_on_node,post_other_node,gops\n");
  for (int gpu = 0; gpu < 4; ++gpu) {
    int node = (gpu < 2) ? 0 : 1;
    for (bool huge : {false, true}) {
      size_t sz = 16ULL * 1024ULL * 1024ULL * 1024ULL;
      void* ptr = alloc_aligned_mmap(sz, huge, node);
      SmapsInfo sm = query_smaps(ptr);
      int pre_ok, pre_oth, pre_s;
      sample_numa_nodes(ptr, sz, node, pre_ok, pre_oth, pre_s);
      double gops = run_gather(gpu, ptr, sz, blocks, threads, iters, 3);
      int post_ok, post_oth, post_s;
      sample_numa_nodes(ptr, sz, node, post_ok, post_oth, post_s);
      printf("%d,%d,%s,%.1f,%.1f,%zu,%d,%d,%d,%.4f\n",
             gpu, node, huge ? "ats_512m" : "ats_64k",
             sm.rss_kb / 1024.0, sm.anon_huge_kb / 1024.0, sm.kernel_page_kb,
             pre_ok, post_ok, post_s, gops);
      fflush(stdout);
      munmap(ptr, sz);
    }
  }

  // 2. Fine-grained cliff sweep on GPU0 -> NUMA0: 1,2,4,6,8,10,12,16,20,24,28,32,40,48,64,96 GB
  printf("\n=== PART2_FINE_CLIFF_SWEEP (GPU0 -> NUMA0, ats_64k vs ats_512m) ===\n");
  printf("mode,size_gb,n_64k_pages,rss_mb,anon_huge_mb,gops,eff_128b_gbs\n");
  std::vector<size_t> gbs = {1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64, 96};
  for (size_t gb : gbs) {
    size_t sz = gb * 1024ULL * 1024ULL * 1024ULL;
    void* ptr = alloc_aligned_mmap(sz, false, 0);
    SmapsInfo sm = query_smaps(ptr);
    double gops = run_gather(0, ptr, sz, blocks, threads, iters, 3);
    printf("ats_64k,%zu,%zu,%.1f,%.1f,%.4f,%.2f\n",
           gb, sz / PAGE_64K, sm.rss_kb / 1024.0, sm.anon_huge_kb / 1024.0, gops, gops * 128.0);
    fflush(stdout);
    munmap(ptr, sz);
  }
  for (size_t gb : {1, 4, 16, 32, 64, 96}) {
    size_t sz = gb * 1024ULL * 1024ULL * 1024ULL;
    void* ptr = alloc_aligned_mmap(sz, true, 0);
    SmapsInfo sm = query_smaps(ptr);
    double gops = run_gather(0, ptr, sz, blocks, threads, iters, 3);
    printf("ats_512m,%zu,%zu,%.1f,%.1f,%.4f,%.2f\n",
           gb, sz / PAGE_64K, sm.rss_kb / 1024.0, sm.anon_huge_kb / 1024.0, gops, gops * 128.0);
    fflush(stdout);
    munmap(ptr, sz);
  }

  printf("\nDIAG_DONE\n");
  return 0;
}
