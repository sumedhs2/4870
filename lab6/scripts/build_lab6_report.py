#!/usr/bin/env python3
"""Build a clean, submission-ready Lab 6 DOCX report and convert it to PDF via Word."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

ROOT = Path(os.path.abspath(__file__)).parent.parent
SUB = ROOT / "submission"
FIGS = SUB / "figures"
DOCX_PATH = SUB / "lab6_report_3.docx"
PDF_PATH = SUB / "lab6_report_3.pdf"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x55, 0x55, 0x55)


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        tcMar.append(el)
    tcPr.append(tcMar)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Calibri"
    run.font.size = Pt(13.5 if level == 1 else 11.5)
    run.font.color.rgb = NAVY


def add_body(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.name = "Calibri"
        r0.font.size = Pt(10.5)
        r0.font.color.rgb = DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK


def add_bullet(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.name = "Calibri"
        r0.font.size = Pt(10.5)
        r0.font.color.rgb = DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK


def add_code_block(doc: Document, title: str, code: str) -> None:
    p_t = doc.add_paragraph()
    p_t.paragraph_format.space_before = Pt(4)
    p_t.paragraph_format.space_after = Pt(1)
    p_t.paragraph_format.keep_with_next = True
    rt = p_t.add_run(title)
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(9.5)
    rt.font.color.rgb = NAVY

    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.2)
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.05
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F4F6F8"/>'))
    r = p.add_run(code.strip())
    r.font.name = "Consolas"
    r.font.size = Pt(8.5)
    r.font.color.rgb = DARK


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for c_idx, h in enumerate(headers):
        cell = table.rows[0].cells[c_idx]
        set_cell_shading(cell, "1B365D")
        set_cell_margins(cell, 70, 70, 90, 90)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row in enumerate(rows, start=1):
        bg = "F7F9FB" if r_idx % 2 == 0 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx].cells[c_idx]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, 60, 60, 90, 90)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = "Calibri"
            r.font.size = Pt(9.5)
            r.font.color.rgb = DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, filename: str, caption: str, width_in: float = 6.4) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIGS / filename), width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(6)
    r = cp.add_run(caption)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(9.0)
    r.font.color.rgb = MUTED


def build_doc() -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)

    # Header / title block
    tp = doc.add_paragraph()
    tp.paragraph_format.space_after = Pt(2)
    rt = tp.add_run("CprE 4870/5870 — Lab 6: Multithreading, Tiling, and SIMD")
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(17)
    rt.font.color.rgb = NAVY

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(8)
    rs = sp.add_run("CPU Neural Network Inference Optimization Across ZedBoard, x86, and Google Tensor G1")
    rs.font.name = "Calibri"
    rs.font.size = Pt(11)
    rs.font.color.rgb = MUTED

    add_table(
        doc,
        ["Student(s)", "Lab Partner Number", "Submission Date"],
        [["Sumedh Singh and Layne Bennet (Team 03)", "3", "December 3, 2026"]],
    )

    # 1. Objective and Test Platforms
    add_heading(doc, "1. Objective and Test Setup")
    add_body(
        doc,
        "The goal of this lab is to optimize our Lab 2 convolutional neural network in C++ using hardware-aware memory "
        "access reordering, cache tiling, multithreading, SIMD vectorization, and 8-bit integer quantization. The network "
        "contains six convolutional layers, three max-pooling layers, and two dense layers (~131.6 million MACs per inference). "
        "Every benchmark uses a warm-up inference outside the timed region and reports mean and minimum latency excluding file I/O."
    )
    add_table(
        doc,
        ["Platform", "CPU / Toolchain", "Workload Measured"],
        [
            ["ZedBoard (Zynq-7000)", "2x Arm Cortex-A9 @ 667 MHz, Vitis bare-metal (-O3)", "FP32 Conv2-only & full network (100 runs)"],
            ["Lab Machine (Linux)", "Intel Core i7-12700 (8P+4E), Intel icpx -O3", "INT8 thread scaling (1-64) & ISA sweep (3,000 runs)"],
            ["Lab Server (Linux)", "Intel Xeon Gold 6354 (4 CPUs @ 3.00 GHz), g++ -O3", "INT8 spatial tiling sweep 2-32 (100 runs)"],
            ["Windows Laptop", "Intel Core i7-1265U (2P+8E), MSVC / Intel icx", "INT8 tiled vs VNNI sanity check (100 runs)"],
            ["Pixel 6a (Tensor G1)", "2x Cortex-X1 + 2x A76 + 4x A55, NDK r28c clang++ via ADB", "INT8/FP32 modes, threads, clusters, tiling & power"],
        ],
    )

    # 2. Cache Hierarchy and Bottleneck
    add_heading(doc, "2. Cache Hierarchy and Bottleneck Identification")
    add_body(
        doc,
        "In our baseline ZedBoard profile, Conv2 dominated total inference latency at 1,396 ms out of 2,764 ms (~50.5% of runtime), "
        "followed by Conv4 at 582 ms (Figure 1). Conv2 performs 56 x 56 x 32 x (5 x 5 x 32) = 80.28 million MACs, accounting for "
        "61% of the network's total arithmetic."
    )
    add_figure(doc, "fig1_zedboard_layer_profile.png", "Figure 1. Per-layer naive latency on the ZedBoard; Conv2 is the primary bottleneck.")

    add_body(
        doc,
        "Because memory bandwidth is much slower than CPU arithmetic, keeping active weights, inputs, and partial sums inside L1/L2 "
        "cache is critical. The table below summarizes the cache hierarchy across our target processors."
    )
    add_table(
        doc,
        ["Processor", "L1 Instruction", "L1 Data", "L2 Cache", "L3 / System Cache"],
        [
            ["ZedBoard Cortex-A9 (2 cores)", "32 KB / core", "32 KB / core", "512 KB shared", "None"],
            ["Intel Core i7-12700 / Xeon 6354", "32 KB / P-core", "48 KB / P-core", "1.25 MB private / P-core", "25 MB+ shared L3"],
            ["Google Tensor G1 (GS101, 8 cores)", "64 KB (X1/A76), 32 KB (A55)", "64 KB (X1/A76), 32 KB (A55)", "1 MB (X1), 256 KB (A76), 128 KB (A55)", "4 MB shared L3 + 8 MB SLC"],
        ],
    )

    # 3. Memory Access Reordering
    add_heading(doc, "3. Memory Access Reordering")
    add_body(
        doc,
        "Weights are stored in memory in [R][S][C][M] order, meaning output channel m is contiguous in memory. The naive "
        "convolution loop order (p -> q -> m -> c -> r -> s) holds m outside (c, r, s), causing consecutive weight reads to "
        "stride by M = 32 floats (128 bytes) and forcing the input feature map to be re-traversed 32 separate times per output pixel."
    )
    add_body(
        doc,
        "Reordering the loop to p -> q -> r -> (s, c) -> m places m in the innermost loop. For each input value loaded once, "
        "all M = 32 output-channel weights are read sequentially with unit stride, improving both spatial locality (full cache-line "
        "utilization) and temporal reuse of input activations (Figure 2)."
    )
    add_figure(
        doc,
        "fig2_conv2_access_patterns.png",
        "Figure 2. Conv2 weight stride (top), overlapping 5x5 input reuse across an 8x8 tile (bottom left), and sequential output stores (bottom right)."
    )
    add_table(
        doc,
        ["ZedBoard FP32 Workload (100 runs)", "Naive Conv2 (ms)", "Reordered Conv2 (ms)", "Speedup"],
        [
            ["Full network (only Conv2 changed)", "1,629.518", "1,245.807", "1.308x (23.55% faster)"],
            ["Conv2 layer alone", "1,439.015", "1,202.249", "1.197x (16.45% faster)"],
        ],
    )

    # 4. Cache Tiling and Why Cache Size Drives Behavior
    add_heading(doc, "4. Cache Tiling and Architecture Comparison")
    add_body(
        doc,
        "Cache tiling blocks the output height and width into (pTile x qTile) tiles alongside a 32-channel output slice (mTile = 32) "
        "so that an overlapping patch of input activations and output accumulators stays resident in cache across neighboring output pixels. "
        "We swept tile sizes 2, 4, 8, 16, and 32 across three hardware cache tiers (Figure 3)."
    )
    add_table(
        doc,
        ["Tile Size", "ZedBoard Full FP32 (ms)", "ZedBoard Conv2 FP32 (ms)", "Xeon 6354 INT8 (ms)", "Tensor G1 INT8 (ms)"],
        [
            ["Naive (untiled)", "1,629.518", "1,439.015", "—", "143.710"],
            ["Reordered (untiled)", "1,245.807", "1,202.249", "—", "—"],
            ["2 x 2", "1,985.342", "1,450.384", "16.909", "36.975"],
            ["4 x 4", "1,900.442", "1,370.893", "16.685", "32.678"],
            ["8 x 8", "1,899.453", "1,349.534", "16.571", "29.811"],
            ["16 x 16", "1,932.485", "1,416.140", "16.419", "30.005"],
            ["32 x 32", "2,042.847", "1,515.546", "16.101", "28.990"],
        ],
    )
    add_figure(doc, "fig3_tiling_comparison.png", "Figure 3. Tile size sweep across ZedBoard (32 KB L1), Xeon 6354 (1.25 MB L2), and Tensor G1 (up to 1 MB L2).")

    add_body(
        doc,
        "On the ZedBoard Cortex-A9, 8 x 8 was the fastest tiled block size for Conv2 (1,349.534 ms, 1.066x over naive). An 8 x 8 x 32 "
        "FP32 output tile uses 8,192 bytes and its 12 x 12 x 32 input patch uses 18,432 bytes (~26.6 KB combined), fitting inside the "
        "32 KB L1 data cache. At 16 x 16 (32 KB output + 50 KB input = ~82 KB) and 32 x 32 (128 KB output alone), the working set spills "
        "out of L1 into the 512 KB L2 and latency worsens. Small tiles (2 x 2) suffer from loop-control overhead, which is also why the "
        "extra outer tiling loops made full-network ZedBoard execution slower than simple loop reordering (1,245.8 ms).",
        bold_prefix="Why ZedBoard prefers 8 x 8 while Xeon and Tensor G1 prefer 32 x 32: "
    )
    add_body(
        doc,
        "By contrast, on the Xeon Gold 6354 and Tensor G1 INT8 runs, all weights are 1-byte int8 instead of 4-byte float (Conv2 weights "
        "shrink from 100 KB to 25 KB and the entire 60 x 60 x 32 input is 115.2 KB). Since both fit completely inside the 1.25 MB Xeon L2 "
        "and Tensor G1's 1 MB Cortex-X1 L2 / 4 MB shared L3, larger tiles never trigger capacity misses and 32 x 32 wins slightly by "
        "amortizing outer-loop overhead (28.99 ms on Tensor G1, 16.10 ms on Xeon)."
    )

    # 5. Multithreading on i7-12700
    add_heading(doc, "5. Multithreading Analysis (Intel Core i7-12700)")
    add_body(
        doc,
        "Because the ZedBoard runs bare-metal without OS threads, multithreading was evaluated on the lab Intel Core i7-12700 "
        "(8 P-cores + 4 E-cores = 20 logical threads) using a persistent C++ thread pool in Parallel.h across 1 to 64 worker threads "
        "(3,000 INT8 inferences per point with AVX-VNNI enabled)."
    )
    add_table(
        doc,
        ["Threads", "Sweep 1 Mean (ms)", "Sweep 2 Mean (ms)", "Speedup vs 1 Thread"],
        [
            ["1", "1.71399", "—", "1.00x"],
            ["2", "0.98371", "1.00251", "1.74x"],
            ["4", "0.63642", "0.64111", "2.69x"],
            ["6", "0.57330", "—", "2.99x"],
            ["8", "0.54586", "0.56075", "3.14x"],
            ["12", "0.54507", "—", "3.14x"],
            ["16", "0.54041", "0.54699", "3.17x"],
            ["32", "0.63404", "0.63529", "2.70x"],
            ["64", "0.83110", "0.84105", "2.06x"],
        ],
    )
    add_body(
        doc,
        "Scaling is strong up to 8 threads (3.14x) and plateaus between 8 and 16 threads (0.5404 ms minimum mean). Beyond 16 threads, "
        "latency climbs back to 0.831 ms at 64 threads because each layer's parallel region is very short (~50 us), so condition-variable "
        "wakeups and mutex contention outweigh extra cores—especially once threads overflow onto slower E-cores or oversubscribe 20 hardware "
        "contexts. Intel VTune Hotspots on the 16-thread VNNI run confirms this: vnniBlock<4> took 29.9% of cumulative CPU time while "
        "condition-variable wait (18.4%) and mutex lock/unlock (17.7% combined) accounted for 36.1% (Figure 5)."
    )
    add_figure(doc, "fig4_x86_threading_and_simd.png", "Figure 4. i7-12700 INT8 thread scaling (left) and compiler ISA / VNNI progression (right).")

    # 6. SIMD & Assembly on x86
    add_heading(doc, "6. SIMD Vectorization and x86 Assembly Analysis")
    add_body(
        doc,
        "We evaluated progressive SIMD instruction sets on the i7-12700 using Intel icpx -O3 at 16 threads (3,000 runs, INT8). "
        "The first four runs use the auto-vectorized threaded kernel, while the final run switches to the hand-written 8-bit AVX-VNNI "
        "kernel in ConvolutionalLayer::computeSIMD and DenseLayer::computeSIMD (shifting signed activations by +128 via XOR 0x80 and "
        "subtracting (zi + 128) * sum(w) from the quantized bias)."
    )
    add_table(
        doc,
        ["Build / Mode", "Intel icpx Target Flags", "Mean (ms)", "Speedup vs Scalar"],
        [
            ["Auto-vec off / threaded", "-march=x86-64 -fno-vectorize -fno-slp-vectorize", "4.88882", "1.00x"],
            ["SSE2 / threaded", "-march=x86-64 -msse2", "4.13113", "1.18x"],
            ["AVX / threaded", "-march=x86-64 -mavx", "2.75833", "1.77x"],
            ["Native AVX2 / threaded", "-march=native -mavx2", "1.68563", "2.90x"],
            ["Explicit AVX-VNNI / simd", "-march=native -mavx2 -mavxvnni", "0.54046", "9.05x"],
        ],
    )
    add_figure(doc, "fig5_vtune_and_1265u.png", "Figure 5. VTune Hotspots CPU time on i7-12700 (left) and Windows i7-1265U INT8 comparison (right).")

    add_body(
        doc,
        "Disassembly with objdump -d -M intel explains why each ISA step improves performance (around 64 loop instructions per 16 INT8 MACs "
        "for scalar vs 28 for AVX and 11 for AVX2, before fusing into vpdpbusd):"
    )
    add_code_block(
        doc,
        "x86 Inner-Loop Disassembly (Scalar vs SSE2 vs AVX2 vs Explicit AVX-VNNI):",
        "; Scalar (-fno-vectorize): ~1 MAC per 3 instructions\n"
        "movsx esi, byte ptr [r8 + 4*r9 - 0x3]  ; imul esi, eax  ; add dword ptr [rdi - 0xc], esi\n\n"
        "; SSE2 (-msse2): lacks pmovsxbd/pmulld, emulates 32-bit multiply via unpack + psrad + pmuludq\n"
        "punpcklbw xmm7, xmm5  ; punpckhwd xmm4, xmm7  ; psrad xmm4, 0x18  ; pmuludq xmm5, xmm10\n\n"
        "; AVX2 (-march=native): 8 int32 lanes/reg, unrolled 2x (16 MACs/iter)\n"
        "vpmovsxbd ymm1, QWORD PTR [r10+rcx*1+0x8] ; vpmulld ymm1, ymm0, ymm1 ; vpaddd ymm1, ymm1, [r14+rcx*4+0x20]\n\n"
        "; Explicit AVX-VNNI (LAB6_MODE=simd): VEX 0xC4 prefix, 32 int8xuint8->int32 MACs per vpdpbusd\n"
        "vmovdqu ymm1, YMMWORD PTR [rax] ; vpbroadcastd ymm2, DWORD PTR [rdi+rcx*4] ; {vex} vpdpbusd ymm0, ymm2, ymm1"
    )
    add_body(
        doc,
        "A matching sanity test on an i7-1265U Windows laptop (100 runs, INT8) showed the same pattern: MSVC scalar tiled took 44.289 ms, "
        "MSVC fallback SIMD took 13.495 ms, and Intel icx with explicit AVX-VNNI dropped to 1.072 ms (0.992 ms min)."
    )

    # 7. Google Tensor G1 (Pixel 6a via ADB)
    add_heading(doc, "7. Mobile ARMv8.2-A Benchmark: Google Tensor G1 (ADB)")
    add_body(
        doc,
        "To evaluate modern Arm SIMD and heterogeneous big.MID.little scaling, we cross-compiled the codebase with Android NDK r28c "
        "(aarch64-linux-android31-clang++ -O3 -march=armv8.2-a+dotprod -mtune=cortex-x1 -static-libstdc++) and ran benchmarks directly "
        "on a Google Pixel 6a (Tensor G1 / gs101) over ADB (/data/local/tmp/lab6_tensor_g1). Reading /proc/cpuinfo confirmed asimddp "
        "hardware dot-product support across 4x Cortex-A55 (1.80 GHz), 2x Cortex-A76 (2.25 GHz), and 2x Cortex-X1 (2.80 GHz)."
    )
    add_body(
        doc,
        "We implemented custom ARMv8.2-A DotProd kernels (dotprodBlock in Convolutional.cpp and DenseLayer::computeSIMD in Dense.cpp) "
        "using vdotq_s32 (sdot). Because ARM's sdot natively multiplies signed int8 x int8 -> int32 (unlike x86 vpdpbusd which requires "
        "uint8 x int8), the Tensor G1 kernel feeds signed quantized activations directly without an extra XOR pass and folds -zi * sum(w) "
        "into the bias. Every Tensor G1 run matched the naive baseline with 0.0 error."
    )
    add_table(
        doc,
        ["Tensor G1 Mode (100 runs)", "INT8 Mean (ms)", "INT8 Min (ms)", "FP32 Mean (ms)", "FP32 Min (ms)"],
        [
            ["naive", "143.7102", "137.1159", "158.8763", "143.3637"],
            ["tiled (8x8)", "25.1535", "22.4575", "28.0428", "24.3321"],
            ["threaded (8 threads)", "10.0169", "8.2815", "10.4730", "8.3874"],
            ["simd (sdot, 8 threads)", "2.9103", "1.8298", "11.0747", "8.7463"],
        ],
    )
    add_figure(doc, "fig6_tensor_g1_benchmarks.png", "Figure 6. Pixel 6a (Tensor G1) mode comparison (left), thread scaling (center), and taskset cluster affinity (right).")

    add_body(
        doc,
        "Thread scaling and taskset core-cluster pinning highlight Tensor G1's asymmetric architecture: pinning 1 thread to a Cortex-A55 "
        "took 21.38 ms, whereas 1x Cortex-A76 took 5.36 ms and 1x Cortex-X1 took 4.39 ms (2.62 ms min). Using 6 threads (avoiding two of "
        "the slow A55 cores) gave the best default mean at 2.1481 ms (1.5120 ms min), while pinning strictly to the 4 performance cores "
        "(2x X1 + 2x A76, taskset f0) achieved the overall lowest single-run minimum of 1.4816 ms. Disassembling ml_tensor_g1 with "
        "llvm-objdump verified 30 emitted sdot instructions:"
    )
    add_code_block(
        doc,
        "ARM64 Tensor G1 Disassembly (llvm-objdump -d results/tensor_g1/bin/ml_tensor_g1):",
        "55370: 4e829480   sdot v0.4s, v4.16b, v2.16b   ; 16 signed int8 MACs/instruction\n"
        "55374: 4e839481   sdot v1.4s, v4.16b, v3.16b\n"
        "5537c: 4e8294b6   sdot v22.4s, v5.16b, v2.16b\n"
        "55380: 4e8394b5   sdot v21.4s, v5.16b, v3.16b"
    )

    add_heading(doc, "7.1 Power Draw and Performance per Watt (Pixel 6a)", level=2)
    add_body(
        doc,
        "Because per-rail ODPM sysfs files are SELinux-restricted on non-rooted Android, we measured board-level power directly from the "
        "Maxim fuel gauge (/sys/class/power_supply/maxfg) and USB rail (/sys/class/power_supply/usb) at 0.25 s intervals before, during, "
        "and after a sustained 4,000-inference run (LAB6_MODE=simd LAB6_THREADS=6 QBITS=8). Over those 4,000 inferences, mean latency "
        "settled to 1.75925 ms (1.28939 ms min), equal to 568.42 inferences/s (74.80 GMAC/s)."
    )
    add_table(
        doc,
        ["Metric (Pixel 6a)", "CPU sdot 6T (4,000 runs)", "Edge TPU NNAPI (15,000 runs)"],
        [
            ["Mean / Min Latency", "1.759 ms / 1.289 ms", "0.5595 ms / 0.4141 ms (burst: 0.5542 ms)"],
            ["Throughput", "568.42 inf/s (74.80 GMAC/s)", "1,787.3 inf/s (235.20 GMAC/s; burst: 1,804.4 inf/s)"],
            ["Baseline device power (idle + cooldown)", "2.629 W", "1.676 W"],
            ["Active device power (during load)", "6.852 W", "3.875 W"],
            ["Incremental workload power (Delta P)", "4.224 W", "2.199 W"],
            ["Perf/Watt (incremental load power)", "134.57 inf/s/W (17.71 GMAC/s/W)", "812.76 inf/s/W (106.96 GMAC/s/W)"],
            ["Energy per inference (incremental / total)", "7.43 mJ / 12.06 mJ", "1.23 mJ / 2.17 mJ"],
        ],
    )

    add_heading(doc, "7.2 Edge TPU Offload via Android NNAPI (google-edgetpu)", level=2)
    add_body(
        doc,
        "Because Tensor G1 includes an on-die Google Edge TPU (/dev/abrolhos), we also built an Android NNAPI runner "
        "(scripts/bench_tensor_g1_tpu.cpp) targeting QUANT8_ASYMM_SIGNED and pinned exclusively to the google-edgetpu "
        "accelerator device via ANeuralNetworksCompilation_createForDevices. Calling ANeuralNetworksModel_getSupportedOperationsForDevices "
        "confirmed that all 13 graph operations (Conv1-Conv6, MaxPool1-MaxPool3, Reshape, Dense1, Dense2, and Softmax) executed on the Edge TPU "
        "without CPU fallback, matching the FP32 reference top-1 prediction (class 163 on image_0.bin)."
    )
    add_body(
        doc,
        "Across 15,000 continuous runs, the Edge TPU averaged 0.5595 ms (0.4141 ms min; 0.5542 ms mean over 3,000 NNAPI Burst FMQ runs), "
        "effectively matching the 65 W+ desktop i7-12700 AVX-VNNI latency (0.5404 ms) while drawing only 2.199 W of incremental board power "
        "(812.76 inf/s/W, 1.23 mJ/inference)—roughly 6.0x higher perf/watt than Tensor G1's 6-core ARM sdot CPU run (Figure 7)."
    )
    add_figure(doc, "fig7_power_and_comparison.png", "Figure 7. Pixel 6a live power draw (CPU sdot vs. Edge TPU) and cross-platform best throughput.")

    # 8. Need for Speed & TensorBoard Comparison
    add_heading(doc, "8. Best Implementation vs. Lab 1 TensorFlow / TensorBoard")
    add_body(
        doc,
        "Combining loop reordering, cache blocking, 16 worker threads, and explicit AVX-VNNI INT8 dot products achieved our fastest "
        "x86 result on the i7-12700: 0.540414 ms mean (0.493586 ms min), or ~1,850.4 inferences/s when looping over image_0.bin. "
        "For comparison, the Lab 1 TensorFlow FP32 notebook on an NVIDIA T1000 GPU recorded 5.877 ms fastest direct call (and 5.968 ms/image "
        "in the 1,000-image TensorBoard XPlane GPU span, ~167.6 images/s, with 0.523 ms/image in summed GPU kernels excluding launch gaps). "
        "While the precision and input batching differ (INT8 CPU vs FP32 GPU), eliminating Python/framework launch overhead brings our C++ "
        "CPU wall-clock latency (~0.54 ms) right down to the GPU's raw kernel-only execution time (~0.52 ms)."
    )
    add_table(
        doc,
        ["Platform & Best Configuration", "Mean Latency (ms)", "Min Latency (ms)", "Throughput (inf/s)"],
        [
            ["ZedBoard Cortex-A9 (FP32 Reordered, 100 runs)", "1,245.807", "—", "0.80"],
            ["NVIDIA T1000 GPU (Lab 1 TF FP32, direct / 1k span)", "5.968 (span)", "5.877 (direct)", "167.6"],
            ["Pixel 6a Tensor G1 CPU (INT8 sdot, 6T, 4,000 runs)", "1.759", "1.289", "568.4"],
            ["Windows i7-1265U (INT8 AVX-VNNI, 100 runs)", "1.072", "0.992", "933.1"],
            ["Pixel 6a Tensor G1 Edge TPU (NNAPI Burst, 3,000 runs)", "0.5542", "0.4141 (std 15k)", "1,804.4"],
            ["Linux i7-12700 (INT8 AVX-VNNI, 16T, 3,000 runs)", "0.5404", "0.4936", "1,850.4"],
        ],
    )

    # 9. Conclusion
    add_heading(doc, "9. Conclusion")
    add_body(
        doc,
        "On the ZedBoard's small 32 KB L1 cache, loop reordering cut full-network FP32 latency by 23.55% (1,629.5 ms to 1,245.8 ms) and "
        "8 x 8 tiling was the best block size for Conv2 before larger tiles spilled L1. On larger L2/L3 caches (Xeon 6354 and Tensor G1), "
        "INT8 working sets stayed cache-resident across all tile sizes, making 32 x 32 slightly faster due to lower loop overhead. Combining "
        "multithreading with hardware int8 dot-product instructions delivered the largest CPU gains: explicit AVX-VNNI reached 0.540 ms on "
        "the i7-12700 (9.05x over scalar), and explicit ARMv8.2-A sdot reached 1.759 ms (568.4 inf/s, 134.6 inf/s/W delta) on the Pixel 6a "
        "Tensor G1 CPU. Offloading the full quantized graph to Tensor G1's Edge TPU over NNAPI pushed mobile performance to 0.554 ms "
        "(1,804.4 inf/s) at just 2.20 W incremental power (812.8 inf/s/W, 1.23 mJ/inference)."
    )

    # 10. AI Disclosure Statement
    add_heading(doc, "10. AI Disclosure Statement")
    add_body(
        doc,
        "Google Antigravity IDE using Gemini 4 Hydrogen (High effort).",
        bold_prefix="AI Tool, Model, and Effort Level: "
    )
    add_body(
        doc,
        "AI assistance was used for the following specific tasks in this lab, and all outputs and measurements were verified on real hardware:"
    )
    add_bullet(doc, "Implemented the ARMv8.2-A DotProd (vdotq_s32 / sdot) SIMD kernels in Convolutional.cpp and Dense.cpp.", bold_prefix="ARM64 / Tensor G1 Kernels: ")
    add_bullet(doc, "Created the NDK r28c cross-compile and ADB runner scripts (scripts/bench_tensor_g1.py and scripts/bench_tensor_g1_tpu.cpp) and executed all live Pixel 6a (Tensor G1 CPU and Edge TPU) latency, thread-scaling, cluster-pinning, tiling, and fuel-gauge power/perf-per-watt benchmarks over ADB.", bold_prefix="ADB Benchmarking, Edge TPU & Power Measurement: ")
    add_bullet(doc, "Standardized the matplotlib figures into one visual style, cleaned the submission code folder (submission/lab6_code_3), and edited/formatted this report.", bold_prefix="Code Cleanup & Report Formatting: ")

    # 11. References
    add_heading(doc, "11. References")
    add_bullet(doc, "CprE 4870/5870, \"Lab 6: Multithreading, Tiling, and SIMD,\" course handout.")
    add_bullet(doc, "AMD, Zynq-7000 SoC Technical Reference Manual (UG585), Application Processing Unit cache specifications.")
    add_bullet(doc, "Arm Architecture Reference Manual & Cortex-X1 / Cortex-A76 / Cortex-A55 Technical Reference Manuals (ARMv8.2-A DotProd).")
    add_bullet(doc, "Lab 1 Tiny ImageNet TensorFlow notebook and TensorBoard XPlane GPU profile captures (NVIDIA T1000).")
    add_bullet(doc, "Hardware benchmark logs: ZedBoard UART logs, i7-12700 icpx/VTune/objdump outputs, Xeon 6354 tiling sweep, and Pixel 6a ADB logs.")

    doc.save(DOCX_PATH)
    print(f"Saved DOCX: {DOCX_PATH}")

    # Export to PDF via Microsoft Word COM
    ps_cmd = (
        f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
        f"$d = $w.Documents.Open('{DOCX_PATH}'); "
        f"$d.SaveAs([ref]'{PDF_PATH}', [ref]17); "
        f"$d.Close(); $w.Quit()"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True)
    if res.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(f"Word PDF export failed: {res.stdout}\n{res.stderr}")
    print(f"Saved PDF: {PDF_PATH} ({PDF_PATH.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    build_doc()
