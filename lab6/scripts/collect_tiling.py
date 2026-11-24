#!/usr/bin/env python3
"""Compile/run tiling sizes 2, 4, 8, 16, 32 (PC, not bare-metal).

Usage from the bundle root, after placing data/image_0.bin and data/model/*.bin:
    python3 scripts/collect_tiling.py

Uses the same model, weights, image, compiler optimizations and N in all runs.
Requires the full dataset; it was NOT included in the uploaded ZIP.
"""
import csv
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DATA = Path(os.getenv("LAB6_DATA", str(ROOT / "data"))).resolve()
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SOURCES = ["ML.cpp", "Model.cpp", "Quantization.cpp", "Utils.cpp"] + [
    str(p.relative_to(SRC)) for p in sorted((SRC / "layers").glob("*.cpp"))
]
rows = []
for tile in (2, 4, 8, 16, 32):
    target = OUT / f"ml_tile{tile}"
    subprocess.run([
        os.getenv("CXX", "g++"), "-std=c++17", "-O3", "-pthread","-march=native",
        f"-DLAB6_TILE_SIZE={tile}", *SOURCES, "-o", str(target)],
        cwd=SRC, check=True)
    env = dict(os.environ)
    env.update({"LAB6_DATA": str(DATA), "LAB6_MODE": "tiled", "LAB6_RUNS": "100", "QBITS": "8"})
    output = subprocess.run([str(target)], env=env, cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout
    match = re.search(r"tiled: mean ([0-9.]+) ms, min ([0-9.]+) ms", output)
    if not match:
        raise RuntimeError("Could not parse benchmark for tile " + str(tile) + "\n" + output)
    rows.append({"tile_size": tile, "mean_ms": float(match[1]), "min_ms": float(match[2])})
    print(rows[-1])

with (OUT / "tiling_latency.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=["tile_size", "mean_ms", "min_ms"])
    writer.writeheader()
    writer.writerows(rows)

try:
    import matplotlib.pyplot as plt
    plt.plot([r["tile_size"] for r in rows], [r["mean_ms"] for r in rows], marker="o")
    plt.xlabel("Spatial tile size")
    plt.ylabel("Mean inference latency (ms; 100 samples)")
    plt.title("Lab 6: Tiling sweep")
    plt.xticks([2, 4, 8, 16, 32])
    plt.tight_layout()
    plt.savefig(OUT / "tiling_latency.png", dpi=180)
    plt.close()
except ImportError:
    print("matplotlib not installed; CSV created but no PNG plot")
