#!/usr/bin/env python3
"""Generate unified, consistent matplotlib figures for the Lab 6 report."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.path.abspath(__file__)).parent.parent
OUT = ROOT / "submission" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# One consistent, clean matplotlib theme for every figure in the report.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PRIMARY = "#1f5a8a"
SECONDARY = "#d95f02"
TEAL = "#1b7837"
MUTED = "#6c7a89"


def fig1_layer_profile() -> None:
    layers = ["Dense 2", "Dense 1", "Conv 6", "Conv 1", "Conv 5", "Conv 3", "Conv 4", "Conv 2"]
    ms = [5, 63, 104, 156, 207, 250, 582, 1396]

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    bars = ax.barh(layers, ms, color=[PRIMARY if l != "Conv 2" else SECONDARY for l in layers], height=0.65)
    for b, v in zip(bars, ms):
        ax.text(v + 20, b.get_y() + b.get_height() / 2, f"{v} ms", va="center", fontsize=8.5)
    ax.set_xlim(0, 1600)
    ax.set_xlabel("Naive layer latency (ms) on ZedBoard (archived baseline)")
    ax.set_title("Per-Layer Latency Profile: Conv2 Dominates Runtime")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_zedboard_layer_profile.png", dpi=200)
    plt.close(fig)


def fig2_access_patterns() -> None:
    # Source-level Conv2 (5x5x32x32) trace illustration matching our loop orders
    # Naive: p, q, m, c, r, s -> weight index = ((r*S + s)*C + c)*M + m
    S, C, M = 5, 32, 32
    naive_idx = []
    for m in range(1):
        for c in range(2):
            for r in range(5):
                for s in range(5):
                    naive_idx.append(((r * S + s) * C + c) * M + m)
    # Repeat pattern to 160 reads
    naive_seq = []
    for c in range(7):
        for r in range(5):
            for s in range(5):
                if len(naive_seq) < 160:
                    naive_seq.append(((r * S + s) * C + (c % C)) * M + 0)

    # Reordered/tiled: r, s, c, m innermost
    reordered_seq = list(range(160))

    # Input window reuse for an 8x8 output tile with 5x5 filter -> 12x12 input patch
    reuse = np.zeros((12, 12), dtype=int)
    for p in range(8):
        for q in range(8):
            reuse[p:p + 5, q:q + 5] += 1

    # Output store order for 8x8 tile
    out_order = np.arange(1, 65).reshape(8, 8)

    fig = plt.figure(figsize=(8.0, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.42, wspace=0.30)

    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(naive_seq, color=SECONDARY, linewidth=1.3, label="Naive (m, c, r, s) — strided by M=32")
    ax0.plot(reordered_seq, color=PRIMARY, linewidth=2.0, label="Reordered / tiled (r, s, c, m) — unit stride")
    ax0.set_xlabel("Consecutive weight read number")
    ax0.set_ylabel("Weight array index")
    ax0.set_ylim(-1500, 33000)
    ax0.set_title("Conv2 Weight Access Sequence (First 160 Reads)")
    ax0.legend(loc="upper right", ncol=2, frameon=True)

    ax1 = fig.add_subplot(gs[1, 0])
    im1 = ax1.imshow(reuse, cmap="Blues", vmin=0, vmax=25)
    ax1.set_title("Input Window Reuse (8x8 Output Tile)")
    ax1.set_xlabel("Input column")
    ax1.set_ylabel("Input row")
    ax1.grid(False)
    cbar = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Reads / channel")

    ax2 = fig.add_subplot(gs[1, 1])
    ax2.imshow(out_order, cmap="Blues")
    for r in range(8):
        for c in range(8):
            val = out_order[r, c]
            ax2.text(c, r, str(val), ha="center", va="center",
                     color="white" if val > 36 else "#111111", fontsize=7.5)
    ax2.set_title("Output Tile Store Order (8x8)")
    ax2.set_xlabel("Output column")
    ax2.set_ylabel("Output row")
    ax2.grid(False)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_conv2_access_patterns.png", dpi=200)
    plt.close(fig)


def fig3_tiling_sweeps() -> None:
    tiles = [2, 4, 8, 16, 32]
    zb_full = [1985.342, 1900.442, 1899.453, 1932.485, 2042.847]
    zb_conv2 = [1450.384, 1370.893, 1349.534, 1416.140, 1515.546]
    xeon_int8 = [16.9094, 16.6848, 16.5710, 16.4185, 16.1010]
    tg1_int8 = [36.9751, 32.6775, 29.8114, 30.0046, 28.9898]

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.3))

    # Panel A: ZedBoard
    ax = axes[0]
    ax.plot(tiles, zb_full, marker="o", color=PRIMARY, linewidth=1.8, label="Full network (tiled)")
    ax.plot(tiles, zb_conv2, marker="s", color=SECONDARY, linewidth=1.8, label="Conv2 only (tiled)")
    ax.axhline(1245.807, color=PRIMARY, linestyle=":", linewidth=1.3, label="Full reordered (1245.8)")
    ax.axhline(1202.249, color=SECONDARY, linestyle=":", linewidth=1.3, label="Conv2 reordered (1202.2)")
    ax.set_xticks(tiles)
    ax.set_title("ZedBoard (FP32, 32 KB L1)")
    ax.set_xlabel("Spatial tile size")
    ax.set_ylabel("Mean latency (ms)")
    ax.legend(fontsize=7.2, loc="best")

    # Panel B: Xeon Gold 6354
    ax = axes[1]
    ax.plot(tiles, xeon_int8, marker="o", color=PRIMARY, linewidth=1.8, label="INT8 tiled (mean)")
    ax.set_xticks(tiles)
    ax.set_ylim(14.5, 18.0)
    ax.set_title("Xeon Gold 6354 (INT8, 1.25 MB L2)")
    ax.set_xlabel("Spatial tile size")
    ax.set_ylabel("Mean latency (ms)")
    ax.legend(fontsize=7.5, loc="best")

    # Panel C: Google Tensor G1
    ax = axes[2]
    ax.plot(tiles, tg1_int8, marker="o", color=TEAL, linewidth=1.8, label="INT8 tiled (mean)")
    ax.set_xticks(tiles)
    ax.set_ylim(26.0, 39.0)
    ax.set_title("Tensor G1 (INT8, up to 1 MB L2)")
    ax.set_xlabel("Spatial tile size")
    ax.set_ylabel("Mean latency (ms)")
    ax.legend(fontsize=7.5, loc="best")

    fig.suptitle("Spatial Tiling Sweep Across Cache Hierarchies (100 runs each)", fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_tiling_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig4_i7_12700() -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.0, 3.5))

    # Left: Thread scaling
    t1 = [1, 2, 4, 6, 8, 12, 16, 32, 64]
    m1 = [1.713990, 0.983711, 0.636417, 0.573301, 0.545858, 0.545074, 0.540414, 0.634042, 0.831097]
    t2 = [2, 4, 8, 16, 32, 64]
    m2 = [1.002510, 0.641107, 0.560754, 0.546988, 0.635293, 0.841049]
    ax0.plot(t1, m1, marker="o", color=PRIMARY, linewidth=1.8, label="Sweep 1 (3,000 runs)")
    ax0.plot(t2, m2, marker="s", linestyle="--", color=SECONDARY, linewidth=1.6, label="Sweep 2 (3,000 runs)")
    ax0.axvline(16, color=MUTED, linestyle=":", linewidth=1.0)
    ax0.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax0.set_xlabel("Worker threads (LAB6_THREADS)")
    ax0.set_ylabel("Mean latency (ms)")
    ax0.set_title("i7-12700 Thread Scaling (AVX-VNNI)")
    ax0.legend(loc="upper right")

    # Right: Compiler ISA / SIMD sweep
    labels = ["Auto-vec off", "SSE2", "AVX", "Native (AVX2)", "Explicit VNNI"]
    vals = [4.888820, 4.131130, 2.758330, 1.685630, 0.540461]
    colors = [MUTED, MUTED, PRIMARY, PRIMARY, TEAL]
    y = np.arange(len(labels))
    bars = ax1.barh(y, vals, color=colors, height=0.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 5.8)
    ax1.set_xlabel("Mean latency (ms), 16 threads, 3,000 runs")
    ax1.set_title("i7-12700 SIMD Instruction Progression")
    ax1.grid(axis="y", visible=False)
    for b, v in zip(bars, vals):
        ax1.text(v + 0.08, b.get_y() + b.get_height() / 2, f"{v:.3f} ms", va="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig4_x86_threading_and_simd.png", dpi=200)
    plt.close(fig)


def fig5_vtune_and_1265u() -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.0, 3.2))

    # Left: VTune hotspots
    items = ["VNNI dot product", "Condition wait", "Mutex lock", "Mutex unlock", "Activation quantize", "Other"]
    pct = [29.9, 18.4, 9.6, 8.1, 7.8, 26.3]
    y = np.arange(len(items))
    bars = ax0.barh(y, pct, color=[TEAL, SECONDARY, SECONDARY, SECONDARY, PRIMARY, MUTED], height=0.6)
    ax0.set_yticks(y)
    ax0.set_yticklabels(items)
    ax0.invert_yaxis()
    ax0.set_xlim(0, 36)
    ax0.set_xlabel("Attributed CPU time (%)")
    ax0.set_title("i7-12700 VTune Hotspots (LAB6_MODE=simd)")
    ax0.grid(axis="y", visible=False)
    for b, v in zip(bars, pct):
        ax0.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)

    # Right: i7-1265U laptop comparison
    m_labels = ["Tiled (MSVC)", "SIMD fallback (MSVC)", "Intel VNNI (icx)"]
    m_vals = [44.2894, 13.4949, 1.07168]
    y2 = np.arange(len(m_labels))
    bars2 = ax1.barh(y2, m_vals, color=[MUTED, PRIMARY, TEAL], height=0.55)
    ax1.set_yticks(y2)
    ax1.set_yticklabels(m_labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 53)
    ax1.set_xlabel("Mean latency (ms), 100 runs")
    ax1.set_title("Windows Laptop i7-1265U (INT8)")
    ax1.grid(axis="y", visible=False)
    for b, v in zip(bars2, m_vals):
        ax1.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.3f} ms", va="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig5_vtune_and_1265u.png", dpi=200)
    plt.close(fig)


def fig6_tensor_g1() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.5))

    # Panel A: Modes Q8 vs FP32 (log scale or zoomed, let's show INT8 & FP32 cleanly with bars)
    ax = axes[0]
    modes = ["naive", "tiled", "threaded", "simd"]
    q8 = [143.7102, 25.1535, 10.0169, 2.9103]
    fp32 = [158.8763, 28.0428, 10.4730, 11.0747]
    x = np.arange(len(modes))
    w = 0.36
    ax.bar(x - w / 2, q8, width=w, color=TEAL, label="INT8 (sdot SIMD)")
    ax.bar(x + w / 2, fp32, width=w, color=PRIMARY, label="FP32")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_yscale("log")
    ax.set_ylim(1.5, 450)
    ax.set_ylabel("Mean latency (ms, log scale)")
    ax.set_title("Tensor G1: Execution Modes")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="x", visible=False)

    # Panel B: Thread scaling
    ax = axes[1]
    threads = [1, 2, 4, 6, 8]
    th_ms = [27.3139, 15.0407, 11.2910, 11.4569, 13.0367]
    sd_ms = [3.8991, 2.3618, 3.0750, 2.1481, 2.6856]
    ax.plot(threads, th_ms, marker="s", color=PRIMARY, linewidth=1.8, label="threaded (scalar)")
    ax.plot(threads, sd_ms, marker="o", color=TEAL, linewidth=1.8, label="simd (sdot)")
    ax.set_xticks(threads)
    ax.set_xlabel("Threads (LAB6_THREADS)")
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title("Tensor G1: Thread Scaling (INT8)")
    ax.legend(fontsize=7.5)

    # Panel C: Cluster affinity
    ax = axes[2]
    cl_labels = ["1x A55", "4x A55", "1x A76", "1x X1", "2x A76", "2x X1", "4x X1+A76", "8x All"]
    cl_vals = [21.3822, 10.5081, 5.3626, 4.3927, 3.4079, 3.4098, 3.8409, 4.0202]
    y = np.arange(len(cl_labels))
    bars = ax.barh(y, cl_vals, color=[MUTED, MUTED, PRIMARY, PRIMARY, TEAL, TEAL, TEAL, PRIMARY], height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(cl_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 26)
    ax.set_xlabel("Mean latency (ms)")
    ax.set_title("Tensor G1: Core Cluster Pinning")
    ax.grid(axis="y", visible=False)
    for b, v in zip(bars, cl_vals):
        ax.text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(OUT / "fig6_tensor_g1_benchmarks.png", dpi=200)
    plt.close(fig)


def fig7_power_and_comparison() -> None:
    cpu_log = Path(
        r"C:\Users\Sumedh Singh\.gemini\antigravity\brain\2605ba70-b491-4450-a0c4-e7f64ad630d0\.system_generated\tasks\task-200.log"
    )
    tpu_log = Path(
        r"C:\Users\Sumedh Singh\.gemini\antigravity\brain\2605ba70-b491-4450-a0c4-e7f64ad630d0\.system_generated\tasks\task-303.log"
    )

    def parse_power(path: Path, tag: str):
        times, p_tot, phases = [], [], []
        t = 0.0
        for ln in path.read_text().splitlines():
            parts = ln.split()
            if parts and parts[0] in ("IDLE", tag, "POST"):
                if parts[0] == tag:
                    bv, bi, _, uv, ui = (map(int, parts[1:6]) if tag == "SIMD" else (int(parts[1]), int(parts[2]), 0, int(parts[3]), int(parts[4])))
                else:
                    bv, bi, uv, ui = (map(int, (parts[2], parts[3], parts[5], parts[6])) if tag == "SIMD" else map(int, parts[2:6]))
                pu = (uv * 1e-6) * (ui * 1e-6)
                pb = (bv * 1e-6) * (-bi * 1e-6)
                times.append(t)
                p_tot.append(pu + pb)
                phases.append(parts[0])
                t += 0.25
        return times, p_tot, phases

    c_t, c_p, c_ph = parse_power(cpu_log, "SIMD")
    g_t, g_p, g_ph = parse_power(tpu_log, "TPU")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.2, 3.5))

    ax0.plot(c_t, c_p, marker="o", markersize=3.0, color=SECONDARY, linewidth=1.6, label="CPU sdot 6T (6.85 W active, 568 inf/s)")
    ax0.plot(g_t, g_p, marker="s", markersize=3.0, color=TEAL, linewidth=1.6, label="Edge TPU NNAPI (3.88 W active, 1,787 inf/s)")
    ax0.set_xlabel("Elapsed sample time (s)")
    ax0.set_ylabel("Total device power (W)")
    ax0.set_title("Pixel 6a Power: CPU (sdot) vs. Edge TPU")
    ax0.set_ylim(0, 10.8)
    ax0.legend(fontsize=7.3, loc="upper right")

    # Right: Best platform throughput (inferences/sec)
    plats = ["ZedBoard\n(FP32)", "T1000\n(TF FP32)", "Tensor G1\nCPU sdot", "i7-1265U\n(VNNI)", "Tensor G1\nEdge TPU", "i7-12700\n(VNNI)"]
    inf_s = [1000 / 1245.807, 1000 / 5.877, 1000 / 1.75925, 1000 / 1.07168, 1000 / 0.5542, 1000 / 0.540414]
    bars = ax1.bar(plats, inf_s, color=[MUTED, MUTED, PRIMARY, PRIMARY, TEAL, PRIMARY], width=0.58)
    ax1.set_ylabel("Throughput (inferences/s)")
    ax1.set_title("Cross-Platform Best Inference Throughput")
    ax1.set_ylim(0, 2200)
    ax1.tick_params(axis="x", labelsize=7.8)
    ax1.grid(axis="x", visible=False)
    for b, v in zip(bars, inf_s):
        ax1.text(b.get_x() + b.get_width() / 2, v + 35, f"{v:.1f}/s" if v < 10 else f"{v:.0f}/s",
                 ha="center", va="bottom", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(OUT / "fig7_power_and_comparison.png", dpi=200)
    plt.close(fig)


def main() -> None:
    fig1_layer_profile()
    fig2_access_patterns()
    fig3_tiling_sweeps()
    fig4_i7_12700()
    fig5_vtune_and_1265u()
    fig6_tensor_g1()
    fig7_power_and_comparison()
    print(f"Generated 7 unified figures in {OUT}")


if __name__ == "__main__":
    main()
