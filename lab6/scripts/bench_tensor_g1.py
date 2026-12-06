#!/usr/bin/env python3
"""Cross-compile and run Lab 6 benchmarks on a Google Tensor G1 (Pixel 6/6 Pro/6a) via ADB.

Usage (from repository root):
    python scripts/bench_tensor_g1.py
    python scripts/bench_tensor_g1.py --runs 100 --serial <adb_serial>
    python scripts/bench_tensor_g1.py --build-only
    python scripts/bench_tensor_g1.py --skip-build

Requires:
    - adb (auto-detected from PATH or C:\\Android_Studio\\platform-tools\\adb.exe)
    - Android NDK clang++ (auto-detected from ANDROID_NDK_HOME / Android SDK / tools/ndk)
    - Real model data in data/image_0.bin and data/model/*.bin
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(os.path.abspath(__file__)).parent.parent
SRC = ROOT / "src"
DEFAULT_DATA = ROOT / "data"
OUT = ROOT / "results" / "tensor_g1"
BIN_DIR = OUT / "bin"
REMOTE_DIR = "/data/local/tmp/lab6_tensor_g1"

SOURCES = ["ML.cpp", "Model.cpp", "Quantization.cpp", "Utils.cpp"] + [
    str(p.relative_to(SRC)).replace("\\", "/") for p in sorted((SRC / "layers").glob("*.cpp"))
]

TILE_SIZES = (2, 4, 8, 16, 32)
THREAD_COUNTS = (1, 2, 4, 6, 8)
# Tensor G1 (GS101) core layout: cpu0-3 = 4x A55, cpu4-5 = 2x A76, cpu6-7 = 2x X1
CLUSTERS = [
    ("1x_A55_little", "01", 1),
    ("1x_A76_mid", "10", 1),
    ("1x_X1_big", "40", 1),
    ("4x_A55_little", "0f", 4),
    ("2x_A76_mid", "30", 2),
    ("2x_X1_big", "c0", 2),
    ("4x_X1+A76", "f0", 4),
    ("8x_all_cores", "ff", 8),
]


def find_adb(explicit: Optional[str]) -> str:
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if env_adb := os.getenv("ADB"):
        candidates.append(Path(env_adb))
    if which_adb := shutil.which("adb"):
        candidates.append(Path(which_adb))
    candidates.extend([
        Path.home() / "Downloads/platform-tools-latest-windows/platform-tools/adb.exe",
        Path(r"C:\Android_Studio\platform-tools\adb.exe"),
        Path.home() / "AppData/Local/Android/Sdk/platform-tools/adb.exe",
        Path.home() / "Android/Sdk/platform-tools/adb",
    ])
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError(
        "adb not found. Add platform-tools to PATH or pass --adb <path-to-adb>."
    )


def find_ndk_clang(explicit: Optional[str], api_level: int) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Specified clang++ not found: {p}")
        return p
    if env_clang := os.getenv("ANDROID_CLANG"):
        p = Path(env_clang)
        if p.exists():
            return p

    ndk_roots: List[Path] = []
    for var in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "NDK_HOME"):
        if val := os.getenv(var):
            ndk_roots.append(Path(val))

    sdk_candidates = [
        Path(r"C:\Android_Studio\ndk"),
        Path.home() / "AppData/Local/Android/Sdk/ndk",
        Path.home() / "Android/Sdk/ndk",
        ROOT / "tools" / "ndk",
    ]
    for base in sdk_candidates:
        if base.is_dir():
            for child in sorted(base.iterdir(), reverse=True):
                if child.is_dir():
                    ndk_roots.append(child)

    host_tag = "windows-x86_64" if platform.system() == "Windows" else (
        "darwin-x86_64" if platform.system() == "Darwin" else "linux-x86_64"
    )
    suffix = ".cmd" if platform.system() == "Windows" else ""

    for ndk in ndk_roots:
        bin_dir = ndk / "toolchains" / "llvm" / "prebuilt" / host_tag / "bin"
        if not bin_dir.is_dir():
            # Fallback for arm64 macOS prebuilt dir or generic llvm bin
            prebuilt = ndk / "toolchains" / "llvm" / "prebuilt"
            if prebuilt.is_dir():
                dirs = [d for d in prebuilt.iterdir() if d.is_dir()]
                if dirs:
                    bin_dir = dirs[0] / "bin"
        if not bin_dir.is_dir():
            continue

        exact = bin_dir / f"aarch64-linux-android{api_level}-clang++{suffix}"
        if exact.exists():
            return exact

        # Pick highest available API level if requested one isn't present
        matches = sorted(bin_dir.glob(f"aarch64-linux-android*-clang++{suffix}"), reverse=True)
        if matches:
            return matches[0]

    raise FileNotFoundError(
        "Android NDK aarch64 clang++ not found.\n"
        "Install Android NDK (via Android Studio SDK Manager or sdkmanager 'ndk;27.2.12479018') "
        "and set ANDROID_NDK_HOME, or pass --clang <path-to-aarch64-linux-android-clang++>."
    )


def run_cmd(cmd: List[str], cwd: Optional[Path] = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=check)


def adb_base(adb_path: str, serial: Optional[str]) -> List[str]:
    return [adb_path, "-s", serial] if serial else [adb_path]


def check_device(adb_path: str, serial: Optional[str]) -> str:
    res = run_cmd([adb_path, "devices", "-l"], check=True)
    lines = [ln.strip() for ln in res.stdout.splitlines()[1:] if ln.strip()]
    ready: List[Tuple[str, str]] = []
    other: List[str] = []
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 2 and parts[1] == "device":
            ready.append((parts[0], ln))
        else:
            other.append(ln)

    if serial:
        for dev_id, _ in ready:
            if dev_id == serial:
                return dev_id
        raise RuntimeError(f"Requested device '{serial}' not ready.\nadb devices -l:\n{res.stdout}")

    if not ready:
        detail = "\n".join(other) if other else "(none)"
        raise RuntimeError(
            "No authorized Android device found over ADB.\n"
            f"adb devices -l:\n{detail}\n"
            "Connect your Pixel (Tensor G1) with USB debugging enabled and accept the RSA prompt."
        )
    if len(ready) > 1:
        ids = ", ".join(d for d, _ in ready)
        raise RuntimeError(f"Multiple ADB devices attached ({ids}). Pass --serial <id>.")
    return ready[0][0]


def adb_shell(adb_path: str, serial: str, command: str, check: bool = True) -> subprocess.CompletedProcess:
    return run_cmd([*adb_base(adb_path, serial), "shell", command], check=check)


def compile_arm64(clang: Path, out_bin: Path, tile_size: int, enable_dotprod: bool, rebuild: bool) -> Path:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    src_mtimes = max((SRC / s).stat().st_mtime for s in SOURCES)
    hdr_mtimes = max(p.stat().st_mtime for p in SRC.rglob("*.h"))
    newest_src = max(src_mtimes, hdr_mtimes)

    if not rebuild and out_bin.exists() and out_bin.stat().st_mtime >= newest_src:
        print(f"[build] Up to date: {out_bin.name}")
        return out_bin

    arch_flag = "-march=armv8.2-a+dotprod" if enable_dotprod else "-march=armv8-a"
    cmd = [
        str(clang),
        "-std=c++17",
        "-O3",
        "-pthread",
        arch_flag,
        "-mtune=cortex-x1",
        "-DLAB6_ENABLE_NEON",
        f"-DLAB6_TILE_SIZE={tile_size}",
        "-static-libstdc++",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        *SOURCES,
        "-o",
        str(out_bin),
    ]
    print(f"[build] Compiling {out_bin.name} ({arch_flag}, tile={tile_size})...")
    res = subprocess.run(cmd, cwd=SRC, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Compilation failed for {out_bin.name}:\n{res.stdout}\n{res.stderr}")
    return out_bin


def collect_device_info(adb_path: str, serial: str) -> str:
    script = (
        "echo '=== PROPERTIES ==='; "
        "for k in ro.product.model ro.product.device ro.hardware ro.soc.model ro.board.platform "
        "ro.build.version.release ro.product.cpu.abi; do echo \"$k=$(getprop $k)\"; done; "
        "echo '=== CPU FREQS ==='; "
        "for c in /sys/devices/system/cpu/cpu[0-9]; do "
        "f=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null || echo n/a); "
        "echo \"$(basename $c): max_freq_khz=$f\"; done; "
        "echo '=== CPUINFO ==='; "
        "grep -E '^(processor|BogoMIPS|Features|CPU implementer|CPU architecture|CPU variant|CPU part|Hardware)' /proc/cpuinfo"
    )
    res = adb_shell(adb_path, serial, script, check=False)
    info = res.stdout.strip()
    (OUT / "device_info.txt").write_text(info + "\n", encoding="utf-8")
    return info


def push_assets(adb_path: str, serial: str, data_dir: Path, binaries: List[Path], force_push: bool) -> None:
    if not (data_dir / "image_0.bin").exists() or not (data_dir / "model").is_dir():
        raise FileNotFoundError(f"Model data not found under {data_dir}")

    adb_shell(adb_path, serial, f"mkdir -p {REMOTE_DIR}/data/model")

    # Push data files only if missing or size differs (unless --force-push)
    remote_sizes: Dict[str, int] = {}
    if not force_push:
        ls_res = adb_shell(
            adb_path,
            serial,
            f"ls -l {REMOTE_DIR}/data/image_0.bin {REMOTE_DIR}/data/model/*.bin 2>/dev/null",
            check=False,
        )
        for line in ls_res.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 5:
                path_str = parts[-1]
                for tok in parts[3:6]:
                    if tok.isdigit():
                        remote_sizes[path_str] = int(tok)
                        break

    data_files = [data_dir / "image_0.bin", *sorted((data_dir / "model").glob("*.bin"))]
    pushed_data = 0
    for f in data_files:
        rel = f.relative_to(data_dir).as_posix()
        remote_path = f"{REMOTE_DIR}/data/{rel}"
        if force_push or remote_sizes.get(remote_path) != f.stat().st_size:
            run_cmd([*adb_base(adb_path, serial), "push", str(f), remote_path])
            pushed_data += 1
    print(f"[adb] Data files pushed: {pushed_data}/{len(data_files)}")

    for b in binaries:
        run_cmd([*adb_base(adb_path, serial), "push", str(b), f"{REMOTE_DIR}/{b.name}"])
    names = " ".join(f"{REMOTE_DIR}/{b.name}" for b in binaries)
    adb_shell(adb_path, serial, f"chmod +x {names}")


def run_remote(adb_path: str, serial: str, env_vars: Dict[str, str], binary: str, taskset_mask: Optional[str] = None) -> str:
    env_str = " ".join(f"{k}={v}" for k, v in env_vars.items())
    prefix = f"taskset {taskset_mask} " if taskset_mask else ""
    cmd = f"cd {REMOTE_DIR} && {env_str} {prefix}./{binary}"
    res = adb_shell(adb_path, serial, cmd)
    return res.stdout


def parse_bench_table(output: str) -> List[Dict[str, object]]:
    # Matches rows from LAB6_BENCH=1:
    # naive           12.3456      12.0000
    # Max output error relative to naive: 0
    rows: List[Dict[str, object]] = []
    lines = output.splitlines()
    row_re = re.compile(r"^(naive|tiled|threaded|simd)\s+([0-9.]+)\s+([0-9.]+)$")
    err_re = re.compile(r"Max output error relative to naive:\s*([0-9.eE+-]+)")
    for i, ln in enumerate(lines):
        m = row_re.match(ln.strip())
        if m:
            err = float("nan")
            if i + 1 < len(lines):
                em = err_re.search(lines[i + 1])
                if em:
                    err = float(em.group(1))
            rows.append({
                "mode": m.group(1),
                "mean_ms": float(m.group(2)),
                "min_ms": float(m.group(3)),
                "max_err": err,
            })
    if not rows:
        raise RuntimeError(f"Failed to parse LAB6_BENCH output:\n{output}")
    return rows


def parse_single_mode(output: str, mode: str) -> Tuple[float, float, float]:
    m = re.search(rf"{re.escape(mode)}:\s*mean\s+([0-9.]+)\s*ms,\s*min\s+([0-9.]+)\s*ms", output)
    em = re.search(r"Max output error relative to naive:\s*([0-9.eE+-]+)", output)
    if not m:
        raise RuntimeError(f"Failed to parse '{mode}' output:\n{output}")
    err = float(em.group(1)) if em else float("nan")
    return float(m.group(1)), float(m.group(2)), err


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_plots(
    modes_q8: List[Dict[str, object]],
    modes_fp32: List[Dict[str, object]],
    thread_rows: List[Dict[str, object]],
    cluster_rows: List[Dict[str, object]],
    tiling_rows: List[Dict[str, object]],
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not installed; skipping PNG plots (CSVs saved).")
        return

    # 1. Modes comparison (Q8 vs FP32)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    modes = [r["mode"] for r in modes_q8]
    x = list(range(len(modes)))
    w = 0.36
    q8_vals = [float(r["mean_ms"]) for r in modes_q8]
    fp_vals = [float(r["mean_ms"]) for r in modes_fp32]
    ax.bar([i - w / 2 for i in x], q8_vals, width=w, label="INT8 (QBITS=8)")
    ax.bar([i + w / 2 for i in x], fp_vals, width=w, label="FP32 (QBITS=32)")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title("Google Tensor G1: Inference Latency by Mode")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT / "modes_latency.png", dpi=180)
    plt.close(fig)

    # 2. Thread scaling
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for mode in ("threaded", "simd"):
        sub = [r for r in thread_rows if r["mode"] == mode]
        ax.plot([int(r["threads"]) for r in sub], [float(r["mean_ms"]) for r in sub], marker="o", label=mode)
    ax.set_xlabel("Threads (LAB6_THREADS)")
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title("Google Tensor G1: Thread Scaling (QBITS=8)")
    ax.set_xticks(list(THREAD_COUNTS))
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT / "threads_scaling.png", dpi=180)
    plt.close(fig)

    # 3. Cluster affinity
    if cluster_rows:
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        labels = [str(r["cluster"]) for r in cluster_rows]
        vals = [float(r["mean_ms"]) for r in cluster_rows]
        ax.bar(labels, vals)
        ax.set_ylabel("Mean latency (ms)")
        ax.set_title("Google Tensor G1: Core Cluster Affinity (SIMD, QBITS=8)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(OUT / "clusters_latency.png", dpi=180)
        plt.close(fig)

    # 4. Spatial tiling sweep
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot([int(r["tile_size"]) for r in tiling_rows], [float(r["mean_ms"]) for r in tiling_rows], marker="o")
    ax.set_xlabel("Spatial tile size")
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title("Google Tensor G1: Spatial Tiling Sweep (QBITS=8)")
    ax.set_xticks(list(TILE_SIZES))
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT / "tiling_latency.png", dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and run Lab 6 benchmarks on Google Tensor G1 via ADB.")
    parser.add_argument("--runs", type=int, default=100, help="Timed inferences per measurement (default: 100)")
    parser.add_argument("--api", type=int, default=31, help="Android NDK API level (default: 31)")
    parser.add_argument("--serial", default=os.getenv("ANDROID_SERIAL"), help="ADB device serial")
    parser.add_argument("--adb", default=None, help="Path to adb executable")
    parser.add_argument("--clang", default=None, help="Path to aarch64-linux-android*-clang++")
    parser.add_argument("--data", type=Path, default=Path(os.getenv("LAB6_DATA", str(DEFAULT_DATA))),
                        help="Path to data directory containing image_0.bin and model/")
    parser.add_argument("--build-only", action="store_true", help="Cross-compile ARM64 binaries and exit without ADB")
    parser.add_argument("--skip-build", action="store_true", help="Reuse prebuilt binaries in results/tensor_g1/bin")
    parser.add_argument("--rebuild", action="store_true", help="Force recompile of ARM64 binaries")
    parser.add_argument("--force-push", action="store_true", help="Re-push model data even if already on device")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    main_bin = BIN_DIR / "ml_tensor_g1"
    tile_bins = {t: BIN_DIR / f"ml_tensor_g1_tile{t}" for t in TILE_SIZES}
    all_bins = [main_bin, *tile_bins.values()]

    if not args.skip_build:
        clang = find_ndk_clang(args.clang, args.api)
        print(f"[build] Using NDK compiler: {clang}")
        compile_arm64(clang, main_bin, tile_size=8, enable_dotprod=True, rebuild=args.rebuild)
        for t, path in tile_bins.items():
            compile_arm64(clang, path, tile_size=t, enable_dotprod=True, rebuild=args.rebuild)
    else:
        for b in all_bins:
            if not b.exists():
                raise FileNotFoundError(f"--skip-build specified, but missing binary: {b}")

    if args.build_only:
        print(f"[build] Binaries ready in {BIN_DIR}")
        return 0

    adb_path = find_adb(args.adb)
    serial = check_device(adb_path, args.serial)
    print(f"[adb] Connected device: {serial} (via {adb_path})")

    raw_log: List[str] = []
    info = collect_device_info(adb_path, serial)
    raw_log.append("=== DEVICE INFO ===\n" + info)
    if "asimddp" not in info:
        print("[warn] 'asimddp' not reported in /proc/cpuinfo; verify target is Tensor G1 (ARMv8.2-A+dotprod).")

    push_assets(adb_path, serial, Path(os.path.abspath(args.data)), all_bins, args.force_push)

    runs_str = str(args.runs)
    base_env = {"LAB6_DATA": "./data", "LAB6_RUNS": runs_str}

    print(f"\n[bench] Running mode comparison (QBITS=8, {runs_str} runs)...")
    out_q8 = run_remote(adb_path, serial, {**base_env, "QBITS": "8", "LAB6_BENCH": "1"}, main_bin.name)
    raw_log.append("=== MODES QBITS=8 ===\n" + out_q8)
    modes_q8 = parse_bench_table(out_q8)
    write_csv(OUT / "modes_q8.csv", ["mode", "mean_ms", "min_ms", "max_err"], modes_q8)
    print(out_q8.strip())

    print(f"\n[bench] Running mode comparison (QBITS=32, {runs_str} runs)...")
    out_fp32 = run_remote(adb_path, serial, {**base_env, "QBITS": "32", "LAB6_BENCH": "1"}, main_bin.name)
    raw_log.append("=== MODES QBITS=32 ===\n" + out_fp32)
    modes_fp32 = parse_bench_table(out_fp32)
    write_csv(OUT / "modes_fp32.csv", ["mode", "mean_ms", "min_ms", "max_err"], modes_fp32)
    print(out_fp32.strip())

    print(f"\n[bench] Running thread scaling sweep {THREAD_COUNTS} (QBITS=8)...")
    thread_rows: List[Dict[str, object]] = []
    for mode in ("threaded", "simd"):
        for tc in THREAD_COUNTS:
            out = run_remote(
                adb_path, serial,
                {**base_env, "QBITS": "8", "LAB6_MODE": mode, "LAB6_THREADS": str(tc)},
                main_bin.name,
            )
            raw_log.append(f"=== MODE={mode} THREADS={tc} ===\n" + out)
            mean_ms, min_ms, err = parse_single_mode(out, mode)
            row = {"mode": mode, "threads": tc, "mean_ms": mean_ms, "min_ms": min_ms, "max_err": err}
            thread_rows.append(row)
            print(f"  {mode:8s} threads={tc}: mean={mean_ms:.4f} ms, min={min_ms:.4f} ms, err={err}")
    write_csv(OUT / "threads_scaling.csv", ["mode", "threads", "mean_ms", "min_ms", "max_err"], thread_rows)

    print("\n[bench] Running Tensor G1 cluster affinity sweep (SIMD, QBITS=8)...")
    cluster_rows: List[Dict[str, object]] = []
    for label, mask, tc in CLUSTERS:
        try:
            out = run_remote(
                adb_path, serial,
                {**base_env, "QBITS": "8", "LAB6_MODE": "simd", "LAB6_THREADS": str(tc)},
                main_bin.name,
                taskset_mask=mask,
            )
            raw_log.append(f"=== CLUSTER={label} MASK={mask} ===\n" + out)
            mean_ms, min_ms, err = parse_single_mode(out, "simd")
            row = {"cluster": label, "mask": mask, "threads": tc, "mean_ms": mean_ms, "min_ms": min_ms, "max_err": err}
            cluster_rows.append(row)
            print(f"  {label:14s} (mask={mask}, T={tc}): mean={mean_ms:.4f} ms, min={min_ms:.4f} ms")
        except Exception as exc:
            print(f"  [skip] {label} (mask={mask}): {exc}")
    if cluster_rows:
        write_csv(OUT / "clusters.csv", ["cluster", "mask", "threads", "mean_ms", "min_ms", "max_err"], cluster_rows)

    print(f"\n[bench] Running spatial tiling sweep {TILE_SIZES} (QBITS=8)...")
    tiling_rows: List[Dict[str, object]] = []
    for t in TILE_SIZES:
        out = run_remote(
            adb_path, serial,
            {**base_env, "QBITS": "8", "LAB6_MODE": "tiled"},
            tile_bins[t].name,
        )
        raw_log.append(f"=== TILE={t} ===\n" + out)
        mean_ms, min_ms, err = parse_single_mode(out, "tiled")
        row = {"tile_size": t, "mean_ms": mean_ms, "min_ms": min_ms, "max_err": err}
        tiling_rows.append(row)
        print(f"  tile={t:2d}: mean={mean_ms:.4f} ms, min={min_ms:.4f} ms, err={err}")
    write_csv(OUT / "tiling_latency.csv", ["tile_size", "mean_ms", "min_ms", "max_err"], tiling_rows)

    (OUT / "benchmark_raw.log").write_text("\n\n".join(raw_log) + "\n", encoding="utf-8")
    generate_plots(modes_q8, modes_fp32, thread_rows, cluster_rows, tiling_rows)

    print(f"\n[done] All Tensor G1 results written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
