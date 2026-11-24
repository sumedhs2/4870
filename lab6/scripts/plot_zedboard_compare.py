#!/usr/bin/env python3
"""Visualize ZedBoard naive-vs-accelerated layer comparisons from UART output.

Example:
    ./scripts/flash_vitis 2>&1 | tee zedboard_run.log
    python3 scripts/plot_zedboard_compare.py zedboard_run.log

The script parses lines like:
    Layer 0: max |accel - naive| = 0  [EXACT]   naive 158 ms, accel 3916 ms
and creates a plot of per-layer runtime and error.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "matplotlib is required. Install it with: pip install matplotlib"
    ) from exc


LAYER_RE = re.compile(
    r"Layer\s+(\d+):\s+max \|accel - naive\| =\s*([0-9.eE+-]+)\s*\[[^\]]*\]\s*naive\s+([0-9.eE+-]+)\s*ms,\s*accel\s+([0-9.eE+-]+)\s*ms",
    re.IGNORECASE,
)
TOTAL_RE = re.compile(
    r"Total:\s*naive\s+([0-9.eE+-]+)\s*ms,\s*accelerated\s+([0-9.eE+-]+)\s*ms",
    re.IGNORECASE,
)


def parse_log(path: Path) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    layers: List[Dict[str, float]] = []
    totals: Dict[str, float] = {}

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = LAYER_RE.search(line)
            if m:
                layer_id = int(m.group(1))
                error = float(m.group(2))
                naive_ms = float(m.group(3))
                accel_ms = float(m.group(4))
                layers.append(
                    {
                        "layer": layer_id,
                        "error": error,
                        "naive_ms": naive_ms,
                        "accel_ms": accel_ms,
                    }
                )
                continue

            m = TOTAL_RE.search(line)
            if m:
                totals = {
                    "naive_ms": float(m.group(1)),
                    "accelerated_ms": float(m.group(2)),
                }

    if not layers:
        raise ValueError(
            f"No layer comparison lines were found in '{path}'.\n"
            "Expected lines like: 'Layer 0: max |accel - naive| = ... naive 158 ms, accel 3916 ms'"
        )

    layers.sort(key=lambda x: x["layer"])
    return layers, totals


def make_plot(layers: List[Dict[str, float]], totals: Dict[str, float], output: Path) -> None:
    layer_ids = [item["layer"] for item in layers]
    naive_times = [item["naive_ms"] for item in layers]
    accel_times = [item["accel_ms"] for item in layers]
    errors = [item["error"] for item in layers]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)

    ax = axes[0]
    ax.bar(layer_ids, naive_times, label="Naive", width=0.4, alpha=0.8)
    ax.bar([x + 0.4 for x in layer_ids], accel_times, label="Accelerated", width=0.4, alpha=0.8)
    ax.set_title("Per-layer runtime comparison")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Runtime (ms)")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)

    ax2 = axes[1]
    ax2.plot(layer_ids, errors, marker="o", color="crimson", linewidth=2)
    ax2.set_title("Max absolute difference between accelerated and naive outputs")
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Max |accel - naive|")
    ax2.grid(True, linestyle="--", alpha=0.3)

    if totals:
        fig.suptitle(
            f"Total: naive {totals['naive_ms']:.1f} ms, accelerated {totals['accelerated_ms']:.1f} ms",
            y=1.02,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=200)
    print(f"Saved plot to: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize naive-vs-accelerated layer comparisons from the ZedBoard UART log."
    )
    parser.add_argument("log", type=Path, help="Path to the text log captured from flash_vitis output")
    parser.add_argument(
        "-o",
        type=Path,
        default=Path("output/zedboard_compare.png"),
        help="Output image path (default: output/zedboard_compare.png)",
    )
    args = parser.parse_args()

    log_path = args.log
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    layers, totals = parse_log(log_path)
    make_plot(layers, totals, args.o)


if __name__ == "__main__":
    main()
