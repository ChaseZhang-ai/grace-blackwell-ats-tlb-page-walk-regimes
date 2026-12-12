# Hardware reproduction

[Overview](../README.md) · [CUDA sources](../src) · [Reference measurements](../data)

## 1. Match the system

The original run used two Grace ARM64 sockets (490 GB LPDDR5X each), four GB300 GPUs (SM 10.3), Ubuntu kernel 7.0.0-1025-nvidia-64k and CUDA 13.2.78. Install a compatible host compiler, GNU Make, libnuma development headers and numactl. Activate the Python environment from the [quick start](../README.md#quick-start).

~~~bash
uname -a
nvcc --version
nvidia-smi topo -m
numactl --hardware
getconf PAGESIZE
cat /sys/kernel/mm/transparent_hugepage/enabled
cat /sys/kernel/mm/transparent_hugepage/hpage_pmd_size
ulimit -l
~~~

- Check that CUDA ordinals 0 and 1 are local to NUMA node 0, and 2 and 3 to node 1. GPU visibility masks can reorder these. The CUDA code hardcodes this pairing.
- Expect 65536-byte pages, THP set to madvise, a 536870912-byte PMD and intermediate page sizes disabled. The programs request backing per mapping. They leave global THP policy unchanged.
- Reserve the node. Round 4 allocates four disjoint 64 GiB buffers simultaneously, two on each socket. Leave additional headroom on both nodes and ensure that host registration, memory binding and page queries are allowed. A memory-constrained container may terminate the run.

## 2. Compile and measure

~~~bash
make cuda
bash scripts/measure.sh
~~~

The Makefile targets sm_103 using C++17 and -O3. These are portable build choices for this release. The original compiler command was unavailable. All six programs also compiled with CUDA 13.3.73 on x86-64 during packaging. Execution requires the target system.

Each run creates a unique directory under build/ with six stdout logs, stderr files and four figure pairs. For a single experiment, invoke the corresponding executable directly, for example:

~~~bash
build/bin/diag_cliff > build/diagnostic.log
~~~

## 3. Check before interpreting

Check stderr, the pilot flags (pageable_access and uses_host_pt should both equal 1), NUMA placement and round 2 anon_huge_mb. For 512 MiB backing the huge-page count in MiB should track the allocation size. For 64 KiB backing it should be zero. A completed program alone cannot establish successful backing. Record the driver, kernel, clocks, affinity and THP state alongside new measurements.

Compare Exp1A at 16384 and 16640 MiB. Use the eight points above 16 GiB from round 2 for the fitted rate. The model fixes reach at 16 GiB and assumes uniform random visits. Plot annotations for reach, the cooperative roofline and the bandwidth ceiling are reference assumptions. Revisit them when changing hardware. Relative errors here describe the fitting sample.

## Data provenance

Each file contains named sections with CSV headers. The release normalizes line endings and discards transfer progress and wrapper output outside benchmark boundaries. The workload transcript ended with EXP3_DONE before a separate invocation of Exp2 failed to find its binary. Figure 3 and the skew panel use the completed round 4 capture. The clean spatial experiment replaces the earlier crossover section for Figure 2. Round 1 is exploratory and includes clock ramp effects.

The archive contains benchmark summaries, not individual timing samples for every repetition. Workloads generate synthetic inputs in CUDA/C++ and measure representative kernels. The repository does not implement an automatic system-wide promotion service or independently validate the paper’s proposed hardware mechanisms.
