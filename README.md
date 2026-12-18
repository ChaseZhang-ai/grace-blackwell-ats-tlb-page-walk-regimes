# The 16 GiB Translation Cliff

[**Read the paper**](paper/paper.pdf) · [Results](#results) · [Quick start](#quick-start) · [Source and data](#from-source-to-figure) · [Run on GB300](docs/reproduce.md) · [Citation](#citation)

**Adding just 256 MiB to a 16 GiB table nearly halved random-read throughput.** On Grace–Blackwell with 64 KiB pages, the GPU went from **3.6162 to 1.8629 Gops/s**. The drop starts when the table outgrows the address range that cached translations can cover.

<picture>
  <source media="(max-width: 740px)" srcset="docs/highlights/overview-mobile.svg">
  <img width="100%" src="docs/highlights/overview.svg" alt="Median throughput falls 48.5% from 16 to 16.25 GiB and reaches 0.1238 Gops/s at 20 GiB with 64 KiB pages.">
</picture>

[Boundary measurements](data/round03_exp1_microarch.log) · [Detailed view](docs/reach.svg) · One GPU reading local Grace memory. Effective translation reach is inferred from timing.

## Results

### 1. Where does throughput fall?

At 64 KiB per page, 16 GiB spans 262,144 virtual pages. The boundary appears across ordinary mappings, registered host buffers and CUDA host allocations. Their throughput beyond the boundary differs.

[![At 96 GiB, 512 MiB pages sustain 3.7339 Gops/s versus 0.0290 Gops/s on 64 KiB pages.](docs/highlights/comparison.svg)](data/round02_diag_cliff.log)

In a [separate sweep](data/round02_diag_cliff.log), 512 MiB transparent huge pages kept throughput above 3.7 Gops/s through 96 GiB. The **129×** comparison is between page sizes at the same 96 GiB working set.

![Figure 1. Four backing modes and a close-up of the throughput drop near 16 GiB](docs/fig1_cliff_and_model.png)

For a uniform random working set of size **W** GiB above 16 GiB, the model estimates the miss probability as **1 − 16/W**. Multiply each measured operation rate by this probability to estimate the walk rate. Across eight [sweep points](data/round02_diag_cliff.log) from 20 to 96 GiB, the mean is **24.68 ± 0.39 million walks/s** (sample standard deviation). The mean absolute percentage error on those same points is **1.27%**.

### 2. How much data can one translation serve?

~~~mermaid
flowchart LR
    A[GPU virtual address] --> B{Translation cached?}
    B -->|Hit| D[Access Grace memory]
    B -->|Miss on ATS path| C[Request translation via ATS]
    C --> D
    D --> E[Read more lines on this page]
~~~

The diagram shows the simplified Address Translation Services (ATS) model. At 64 GiB, a warp reading 128 bytes per visit achieves 6.98 GB/s on base pages. Reading 8 KiB per visit lifts effective bandwidth to 361.89 GB/s. Adding thread blocks alone has much less effect.

![Figure 2. Cooperative spatial reuse and concurrency scaling](docs/fig2_translation_roofline.png)

### 3. Does placement matter?

The four-GPU run uses disjoint buffers. At 64 GiB per GPU, aggregate throughput relative to GPU 0 is **4.73×** with base pages and **2.23×** with huge pages. The base-page run starts from a much lower rate and still finishes at only 0.1534 Gops/s versus 8.4129 Gops/s.

~~~mermaid
flowchart LR
    G0[GPU 0] --- N0[Grace · NUMA 0]
    G1[GPU 1] --- N0
    N0 <-->|Cross-socket access| N1[Grace · NUMA 1]
    N1 --- G2[GPU 2]
    N1 --- G3[GPU 3]
~~~

![Figure 3. Aggregate speedup by GPU placement and pointer-chase latency by NUMA node](docs/fig3_multi_gpu_and_numa.png)

### 4. Which workloads benefit?

The CUDA kernels exercise embedding pooling, GraphSAGE aggregation and ANN reranking on generated inputs. At 64 GiB the DLRM and GraphSAGE cases show **39×–171×** speedups. The **3,914×** ANN result is an extreme single configuration. Inspect the [timings](data/round05_exp3_real_workloads.log) before extrapolating to an application.

![Figure 4. Zipf skew and kernel speedups by table size](docs/fig4_zipf_and_workloads.png)

## Quick start

Replay the measurements on a CPU with Linux, Python 3.14, GNU Make and sha256sum. No CUDA installation or external dataset is required.

~~~bash
git clone https://github.com/ChaseZhang-ai/grace-blackwell-ats-tlb-page-walk-regimes.git
cd grace-blackwell-ats-tlb-page-walk-regimes
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make replay
~~~

| Command | What to expect |
| --- | --- |
| **make check** | Verify SHA-256 checksums, 14 sections, 336 rows and the fitted rate with the Python standard library |
| **make replay** | Run checks and write four PNG and four PDF figures to **build/figures/** |
| **make paper** | Rebuild **build/main.pdf** with pdfLaTeX and BibTeX, including the regenerated plots |
| **make cuda** | Compile the six benchmarks. See the [hardware guide](docs/reproduce.md) before running them |

The [original PDF](paper/paper.pdf) is preserved. Regenerated charts move legends outside the axes and compute selected labels from the measurements, so typesetting can differ.

## From source to figure

| Experiment | CUDA source | Measurement |
| --- | --- | --- |
| Pilot and device flags | [pilot_ats_tlb](src/pilot_ats_tlb.cu) | [Round 1](data/round01_pilot.log) |
| Fig. 1 · Working-set sweep | [diag_cliff](src/diag_cliff.cu) | [Round 2](data/round02_diag_cliff.log) |
| Figs. 1–2 · Boundary, backing, concurrency | [exp1](src/exp1_microarch_isolation.cu) | [Round 3](data/round03_exp1_microarch.log) |
| Fig. 2 · Spatial reuse | [exp1d](src/exp1d_spatial_reuse.cu) | [Round 3, clean sweep](data/round03_exp1d_spatial_reuse.log) |
| Figs. 3–4 · Scaling, NUMA, skew | [exp2](src/exp2_multi_gpu_smmu_numa.cu) | [Round 4](data/round04_exp2_multi_gpu_numa_zipf.log) |
| Fig. 4 · Workload kernels | [exp3](src/exp3_real_workloads.cu) | [Round 5](data/round05_exp3_real_workloads.log) |

[Validation](analysis/check.py) · [Plotting and model fit](analysis/plot.py) · [LaTeX](paper/main.tex) · [References](paper/references.bib) · [Provenance and limitations](docs/reproduce.md#data-provenance)

## Citation

This repository accompanies *The 16 GiB Translation Cliff: Dissecting ATS vs. GMMU Reach, 64 KB/512 MB Page Regimes, and the Translation Roofline on Grace-Blackwell*. It includes the v02 manuscript, six CUDA experiments and the measurements behind all four figures.

The manuscript is anonymous. Cite this version as a research artifact until publication details are available.

~~~bibtex
@misc{translationcliff2026,
  title = {The 16 {GiB} Translation Cliff: Dissecting {ATS} vs. {GMMU} Reach, 64 {KB}/512 {MB} Page Regimes, and the Translation Roofline on Grace-Blackwell},
  year = {2026},
  note = {Research artifact, manuscript v02},
  url = {https://github.com/ChaseZhang-ai/grace-blackwell-ats-tlb-page-walk-regimes}
}
~~~
