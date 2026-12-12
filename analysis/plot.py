import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Rebuild the four translation figures")
parser.add_argument("--data", type=Path, default=ROOT / "data")
parser.add_argument("--out", type=Path, default=ROOT / "build/figures")
args = parser.parse_args()
DATA_DIR, OUT_DIR = args.data, args.out
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

from check import validate

tables = validate(DATA_DIR)
# Parse all datasets
r2_sweep = tables["PART2_FINE_CLIFF_SWEEP"]
e1a = tables["EXP1A_RAZOR_CLIFF_BOUNDARY"]
e1b = tables["EXP1B_BACKING_MODES"]
e1c = tables["EXP1C_CONCURRENCY_SATURATION"]
e1d = tables["EXP1D_CLEAN_SPATIAL_REUSE"]
e2a = tables["EXP2A_MULTI_GPU_SMMU_CONTENTION"]
e2b = tables["EXP2B_CROSS_SOCKET_NUMA_AMPLIFICATION"]
e2c = tables["EXP2C_ZIPFIAN_SKEW_64GB"]
e3 = tables["EXP3_REAL_IRREGULAR_WORKLOADS"]

# Compute exact model fit metrics for Round 2 (20GB..96GB)
mu_vals = []
for row in r2_sweep:
    if row["mode"] == "ats_64k":
        w = float(row["size_gb"])
        if w > 16.0:
            g = float(row["gops"])
            pmiss = 1.0 - 16.0 / w
            mu_vals.append(g * pmiss)
mu_hat = float(np.mean(mu_vals))
mu_std = float(np.std(mu_vals, ddof=1))
rel_errs = []
for row in r2_sweep:
    if row["mode"] == "ats_64k":
        w = float(row["size_gb"])
        g = float(row["gops"])
        if w > 16.0:
            pred = mu_hat / (1.0 - 16.0 / w)
            rel_errs.append(abs(pred - g) / g * 100.0)
print(f"MODEL_FIT_ATS_64K: mu_hat={mu_hat*1e3:.2f} +/- {mu_std*1e3:.2f} M walks/s, post-cliff MAPE={np.mean(rel_errs):.2f}%, max_err={np.max(rel_errs):.2f}%")

# Model fit for cudaHostAlloc (20GB, 32GB)
cha_mu = []
for row in e1b:
    if row["mode"] == "cuda_host_alloc" and float(row["size_gb"]) > 16.0:
        w = float(row["size_gb"])
        g = float(row["med_gops"])
        cha_mu.append(g * (1.0 - 16.0 / w))
print(f"MODEL_FIT_CUDA_HOST_ALLOC: mu_hat={np.mean(cha_mu)*1e3:.2f} M walks/s")

# =========================================================================
# FIGURE 1: (a) Full Working-Set Sweep + Model, (b) Razor-Sharp 16 GiB Cliff Edge
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.65))

# Panel (a)
w_64k = [float(r["size_gb"]) for r in r2_sweep if r["mode"] == "ats_64k"]
g_64k = [float(r["gops"]) for r in r2_sweep if r["mode"] == "ats_64k"]
w_512m = [float(r["size_gb"]) for r in r2_sweep if r["mode"] == "ats_512m"]
g_512m = [float(r["gops"]) for r in r2_sweep if r["mode"] == "ats_512m"]
w_reg = [float(r["size_gb"]) for r in e1b if r["mode"] == "gmmu_reg_64k"]
g_reg = [float(r["med_gops"]) for r in e1b if r["mode"] == "gmmu_reg_64k"]
w_cha = [float(r["size_gb"]) for r in e1b if r["mode"] == "cuda_host_alloc"]
g_cha = [float(r["med_gops"]) for r in e1b if r["mode"] == "cuda_host_alloc"]

ax1.plot(w_512m, g_512m, "o-", color="#1b7837", lw=1.7, ms=4.5, label="512MB THP ATS")
ax1.plot(w_64k, g_64k, "s-", color="#d73027", lw=1.7, ms=4.2, label="64KB ATS (default)")
ax1.plot(w_reg, g_reg, "^--", color="#4575b4", lw=1.2, ms=4.2, alpha=0.85, label="cudaHostRegister (64KB)")
ax1.plot(w_cha, g_cha, "D:", color="#762a83", lw=1.3, ms=4.0, label="cudaHostAlloc (64KB)")

# Analytical model curve
w_grid = np.linspace(1.0, 96.0, 400)
m_curve = [min(3.68, mu_hat / (1.0 - 16.0 / w)) if w > 16.0 else 3.68 for w in w_grid]
ax1.plot(w_grid, m_curve, "--", color="black", lw=1.1, alpha=0.85, label=f"Analytical Model (MAPE {np.mean(rel_errs):.1f}%)")

ax1.axvline(16.0, color="#666666", ls=":", lw=1.0)
ax1.annotate("16 GiB ($2^{18}$ pages)\nATC reach cliff", xy=(16.0, 0.35), xytext=(26, 0.45),
             arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8), fontsize=7.5)
ax1.annotate(f"{g_512m[-1]/g_64k[-1]:.0f}$\\times$", xy=(96, g_64k[-1]), xytext=(72, 0.14),
             arrowprops=dict(arrowstyle="->", color="#d73027", lw=0.9), fontsize=8, fontweight="bold", color="#d73027")

ax1.set_yscale("log")
ax1.set_xlim(0, 100)
ax1.set_ylim(0.018, 8.0)
ax1.set_xlabel("Working Set Size $W$ (GiB)")
ax1.set_ylabel("Random-Page Gather (Gops/s)")
ax1.set_title("(a) Reach Cliff Across Backing Modes (1–96 GiB)")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), frameon=False, fontsize=7.2)

# Panel (b): Zoomed cliff edge (14..20 GiB)
mb_1a = [float(r["size_mb"]) / 1024.0 for r in e1a]
g_1a = [float(r["med_gops"]) for r in e1a]
iqr_1a = [float(r["iqr_gops"]) / 2.0 for r in e1a]
m_1a = [min(3.61, mu_hat / (1.0 - 16.0 / w)) if w > 16.0 else 3.61 for w in mb_1a]

ax2.errorbar(mb_1a, g_1a, yerr=iqr_1a, fmt="s-", color="#d73027", lw=1.6, ms=4, capsize=2, label="Measured 64KB ATS")
ax2.plot(mb_1a, m_1a, "--", color="black", lw=1.2, label="Model: $\\mu_{\\mathrm{walk}} / (1 - 16/W)$")
ax2.axvline(16.0, color="#666666", ls=":", lw=1.0)
edge = dict(zip(mb_1a, g_1a))
ax2.annotate(f"+1.56% past 16 GiB\n$\\rightarrow$ {edge[16]/edge[16.25]:.2f}$\\times$ drop", xy=(16.25, edge[16.25]), xytext=(17.1, 2.35),
             arrowprops=dict(arrowstyle="->", color="#d73027", lw=0.8), fontsize=7.5)
ax2.set_xlim(13.8, 20.3)
ax2.set_ylim(0, 4.1)
ax2.set_xlabel("Working Set Size $W$ (GiB)")
ax2.set_ylabel("Random-Page Gather (Gops/s)")
ax2.set_title("(b) Throughput near the 16 GiB boundary")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), frameon=False, fontsize=7.2)

fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.41, wspace=0.27)
plt.savefig(f"{OUT_DIR}/fig1_cliff_and_model.png")
plt.savefig(f"{OUT_DIR}/fig1_cliff_and_model.pdf")
plt.close()

# =========================================================================
# FIGURE 2: (a) Translation Roofline (exp1d), (b) Concurrency Saturation (exp1c)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.65))

vb_64 = [float(r["vector_bytes"]) for r in e1d if r["mode"] == "ats_64k"]
bw_64 = [float(r["eff_128b_gbs"]) for r in e1d if r["mode"] == "ats_64k"]
vb_512 = [float(r["vector_bytes"]) for r in e1d if r["mode"] == "ats_512m"]
bw_512 = [float(r["eff_128b_gbs"]) for r in e1d if r["mode"] == "ats_512m"]

ax1.plot(vb_512, bw_512, "o-", color="#1b7837", lw=1.7, ms=4.5, label="512MB THP ATS (64 GiB)")
ax1.plot(vb_64, bw_64, "s-", color="#d73027", lw=1.7, ms=4.5, label="64KB ATS (64 GiB)")

# Roofline envelope
vb_grid = np.logspace(np.log10(128), np.log10(32768), 200)
# Slope from k=1..64: ~0.045 G-visits/s * bytes (warp-cooperative amortizes slightly above single-thread)
slope_gbs = [min(615.0, (b * 0.0350) / 0.75) for b in vb_grid]
ax1.plot(vb_grid, slope_gbs, "--", color="black", lw=1.1, alpha=0.85, label=r"Eq. (2) Coop. Roofline ($\mu_{\mathrm{coop}}$=35M/s, $B^*\!\approx$13.2KB)")
ax1.axvline(13107, color="#666666", ls=":", lw=1.0)
ax1.axvspan(128, 1024, color="#fdae61", alpha=0.22, label="DLRM / GNN / ANN (0.1–1 KB)")

ax1.set_xscale("log", base=2)
ax1.set_yscale("log")
ax1.set_xticks([128, 512, 2048, 8192, 32768])
ax1.set_xticklabels(["128B", "512B", "2KB", "8KB", "32KB"])
ax1.set_ylim(4, 1000)
ax1.set_xlabel("Contiguous Vector Bytes per Page Visit ($128k$ B)")
ax1.set_ylabel("Effective Bandwidth (GB/s)")
ax1.set_title("(a) Grace-Blackwell Translation Roofline (64 GiB)")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), frameon=False, fontsize=7.2)

# Panel (b): Concurrency saturation
for mode, sz, col, mk, lbl in [
    ("ats_512m", "64", "#1b7837", "o-", "512MB THP (64 GiB)"),
    ("ats_64k", "16", "#4575b4", "^--", "64KB ATS (16 GiB, pre-cliff)"),
    ("ats_64k", "64", "#d73027", "s-", "64KB ATS (64 GiB, post-cliff)"),
]:
    xs = [int(r["blocks"]) for r in e1c if r["mode"] == mode and r["size_gb"] == sz]
    ys = [float(r["eff_128b_gbs"]) for r in e1c if r["mode"] == mode and r["size_gb"] == sz]
    ax2.plot(xs, ys, mk, color=col, lw=1.6, ms=4.2, label=lbl)

one = next(float(r["eff_128b_gbs"]) for r in e1c if r["mode"] == "ats_64k" and r["size_gb"] == "64" and r["blocks"] == "1")
ax2.annotate(f"1 block = {one / ys[-1]:.0%} of\n608-block rate", xy=(1, one), xytext=(4, 9.5),
             arrowprops=dict(arrowstyle="->", color="#d73027", lw=0.8), fontsize=7.5, color="#d73027")
ax2.set_xscale("log", base=2)
ax2.set_yscale("log")
ax2.set_xticks([1, 4, 16, 76, 152, 608])
ax2.set_xticklabels(["1", "4", "16", "76", "152", "608"])
ax2.set_ylim(1.5, 900)
ax2.set_xlabel("Active Thread Blocks (256 threads/block)")
ax2.set_ylabel("Effective Bandwidth (GB/s)")
ax2.set_title("(b) Concurrency Scaling (1 SM vs. 152 SMs)")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), frameon=False, fontsize=7.2)

fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.41, wspace=0.27)
plt.savefig(f"{OUT_DIR}/fig2_translation_roofline.png")
plt.savefig(f"{OUT_DIR}/fig2_translation_roofline.pdf")
plt.close()

# =========================================================================
# FIGURE 3: (a) Multi-GPU Scaling Inversion (exp2a), (b) Cross-Socket NUMA Latency (exp2b)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.65))

cfgs = ["solo_gpu0", "same_socket_0_1", "cross_socket_0_2", "quad_gpu_0_1_2_3"]
cfg_labels = ["1 GPU\n(G0)", "2 GPU\nSame-Skt\n(G0+G1)", "2 GPU\nCross-Skt\n(G0+G2)", "4 GPU\nFull Tray"]

def get_agg(cfg, mode, sz):
    for r in e2a:
        if r["config"] == cfg and r["mode"] == mode and r["size_gb"] == sz:
            return float(r["agg_gops"])
    raise ValueError((cfg, mode, sz))

x = np.arange(len(cfgs))
w = 0.28
# Normalize to solo_gpu0 to clearly compare scaling factor!
s_512_64 = [get_agg(c, "ats_512m", "64") / get_agg("solo_gpu0", "ats_512m", "64") for c in cfgs]
s_64_16 = [get_agg(c, "ats_64k", "16") / get_agg("solo_gpu0", "ats_64k", "16") for c in cfgs]
s_64_64 = [get_agg(c, "ats_64k", "64") / get_agg("solo_gpu0", "ats_64k", "64") for c in cfgs]

b1 = ax1.bar(x - w, s_512_64, w, color="#1b7837", label="512MB THP (64 GiB, data-bound)")
b2 = ax1.bar(x, s_64_16, w, color="#4575b4", label="64KB ATS (16 GiB, pre-cliff)")
b3 = ax1.bar(x + w, s_64_64, w, color="#d73027", label="64KB ATS (64 GiB, walk-bound)")

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 0.07, f"{h:.2f}", ha="center", va="bottom", fontsize=6.1)

ax1.set_xticks(x)
ax1.set_xticklabels(cfg_labels)
ax1.set_ylim(0, 5.4)
ax1.set_ylabel("Aggregate Speedup vs. Solo GPU0")
ax1.set_title("(a) Multi-GPU Scaling: Data vs. Walk Regime")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), frameon=False, fontsize=7.2)

# Panel (b): Pointer-chase latency local vs remote NUMA
for mode, node, col, mk, lbl in [
    ("ats_512m", "0", "#1b7837", "o-", "512MB Local (NUMA 0)"),
    ("ats_512m", "1", "#66bd63", "o--", "512MB Remote (NUMA 1)"),
    ("ats_64k", "0", "#d73027", "s-", "64KB Local (NUMA 0)"),
    ("ats_64k", "1", "#f46d43", "s--", "64KB Remote (NUMA 1)"),
]:
    xs = [float(r["size_gb"]) for r in e2b if r["mode"] == mode and r["numa"] == node]
    ys = [float(r["pchase_ns"]) for r in e2b if r["mode"] == mode and r["numa"] == node]
    ax2.plot(xs, ys, mk, color=col, lw=1.6, ms=4.2, label=lbl)

ax2.axvline(16.0, color="#666666", ls=":", lw=1.0)
ax2.set_xscale("log", base=2)
ax2.set_xticks([1, 4, 16, 32, 64])
ax2.set_xticklabels(["1", "4", "16", "32", "64"])
ax2.set_ylim(600, 2600)
ax2.set_xlabel("Working Set Size $W$ (GiB)")
ax2.set_ylabel("Pointer-Chase Latency (ns)")
ax2.set_title("(b) Single-Thread Latency: Local vs. Cross-Socket")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), frameon=False, fontsize=7.2)

fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.41, wspace=0.27)
plt.savefig(f"{OUT_DIR}/fig3_multi_gpu_and_numa.png")
plt.savefig(f"{OUT_DIR}/fig3_multi_gpu_and_numa.pdf")
plt.close()

# =========================================================================
# FIGURE 4: (a) Zipfian Skew at 64 GiB (exp2c), (b) Real Workloads Speedup (exp3)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.65))

alphas = [float(r["alpha"]) for r in e2c]
g64_z = [float(r["ats_64k_gops"]) for r in e2c]
g512_z = [float(r["ats_512m_gops"]) for r in e2c]
sp_z = [float(r["speedup_512m_over_64k"]) for r in e2c]

ax1.plot(alphas, g512_z, "o-", color="#1b7837", lw=1.7, ms=4.8, label="512MB THP ATS")
ax1.plot(alphas, g64_z, "s-", color="#d73027", lw=1.7, ms=4.8, label="64KB ATS (default)")
for a, y64, sp in zip(alphas, g64_z, sp_z):
    ax1.annotate(f"{sp:.0f}$\\times$", xy=(a, y64), xytext=(a, y64 * 1.65),
                 ha="center", fontsize=7, fontweight="bold", color="#d73027")

ax1.set_yscale("log")
ax1.set_ylim(0.02, 10.0)
ax1.set_xlabel("Zipfian Skew Exponent $\\alpha$ (64 GiB Table)")
ax1.set_ylabel("Random-Page Gather (Gops/s)")
ax1.set_title("(a) Access skew at 64 GiB")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), frameon=False, fontsize=7.2)

# Panel (b): Real workloads speedup at 16, 32, 64 GiB
wl_specs = [
    ("dlrm_emb", "uniform", "256", "DLRM\n256B\nUnif"),
    ("dlrm_emb", "zipf0.8", "256", "DLRM\n256B\nZipf"),
    ("dlrm_emb", "uniform", "1024", "DLRM\n1KB\nUnif"),
    ("gnn_sage", "uniform", "1024", "GNN\n1KB\nUnif"),
    ("gnn_sage", "zipf0.8", "1024", "GNN\n1KB\nZipf"),
    ("ann_rerank", "uniform", "256", "ANN\n256B\nUnif"),
]

def get_wl_speedup(wl, dist, vb, sz):
    for r in e3:
        if r["workload"] == wl and r["dist"] == dist and r["vec_bytes"] == vb and r["size_gb"] == sz and r["mode"] == "ats_512m":
            return float(r["speedup_vs_64k"])
    raise ValueError((wl, dist, vb, sz))

x = np.arange(len(wl_specs))
bw_bar = 0.25
sp16 = [get_wl_speedup(w, d, v, "16") for w, d, v, _ in wl_specs]
sp32 = [get_wl_speedup(w, d, v, "32") for w, d, v, _ in wl_specs]
sp64 = [get_wl_speedup(w, d, v, "64") for w, d, v, _ in wl_specs]


ax2.bar(x - bw_bar, sp16, bw_bar, color="#91bfdb", label="16 GiB (pre-cliff)")
ax2.bar(x, sp32, bw_bar, color="#fc8d59", label="32 GiB (2$\\times$ cliff)")
bars64 = ax2.bar(x + bw_bar, sp64, bw_bar, color="#d73027", label="64 GiB (4$\\times$ cliff)")

for i, bar in enumerate(bars64):
    h = sp64[i]
    lbl = f"{h:.0f}$\\times$"
    ax2.text(bar.get_x() + bar.get_width()/2, h * 1.15, lbl, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#d73027")

ax2.set_yscale("log")
ax2.set_ylim(0.7, 12000)
ax2.set_xticks(x)
ax2.set_xticklabels([lbl for _, _, _, lbl in wl_specs], fontsize=7)
ax2.set_ylabel("Speedup: 512MB THP over 64KB ATS")
ax2.set_title("(b) End-to-End Irregular Workload Speedup")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), frameon=False, fontsize=7.2)

fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.41, wspace=0.27)
plt.savefig(f"{OUT_DIR}/fig4_zipf_and_workloads.png")
plt.savefig(f"{OUT_DIR}/fig4_zipf_and_workloads.pdf")
plt.close()

print("ALL_FIGURES_GENERATED_SUCCESSFULLY")
