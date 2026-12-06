/*
 * CprE 4870/5870 Lab 6: Cortex-A9 memory-reordering and tiling experiment.
 *
 * Uses the actual saved Conv1 activation, Conv2 weights/bias, and Conv2 output
 * from image_0. Files are already uploaded by lab scripts/upload_data to data/. Output shape: 56x56x32; kernel: 5x5x32x32.
 *
 * This is an isolated CONV2-layer benchmark, NOT a whole-network latency test.
 * No threads, PL accelerator, or x86 intrinsics are used.
 *
 * Build as an ARM Cortex-A9 standalone C application in Vitis; add xilffs to
 * the BSP and use the same network-transferred data/ tree as the original ML.cpp. Compile with -O3 consistently.
 * To test on a desktop for sanity: gcc -std=c99 -O3 -DHOST_TEST -DTEST_RUNS=1
 *  zedboard_conv2_bench.c -lm -o conv2_smoke && ./conv2_smoke <sd_card_path>
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(HOST_TEST)
# include <stdlib.h>
# include <time.h>
# define COUNTS_PER_SECOND 1000000000ULL
static uint64_t now_ticks(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#else
# include "ff.h"
# include "xtime_l.h"
static uint64_t now_ticks(void) {
    XTime t;
    XTime_GetTime(&t);
    return (uint64_t)t;
}
#endif

#ifndef TEST_RUNS
#define TEST_RUNS 100
#endif
#define H 60u
#define W 60u
#define C 32u
#define R 5u
#define S 5u
#define M 32u
#define OH (H - R + 1u)
#define OW (W - S + 1u)
#define IN_N (H*W*C)
#define W_N (R*S*C*M)
#define OUT_N (OH*OW*M)
#define MAX_TILE 32u

/* DDR-resident arrays; never put the 128 KiB tile accumulator on the stack. */
static float input[IN_N];
static float weights[W_N];
static float bias[M];
static float expected[OUT_N];
static float baseline[OUT_N];
static float output[OUT_N];
static float tile_acc[MAX_TILE*MAX_TILE*M];
static volatile uint32_t audit_sink;

#ifdef HOST_TEST
static const char *data_dir = ".";
static int load_exact(const char *fname, float *dest, size_t count) {
    char path[1024];
    if (snprintf(path, sizeof(path), "%s/%s", data_dir, fname) >= (int)sizeof(path)) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return 0; }
    const size_t got = fread(dest, sizeof(float), count, f);
    const int trailing = fgetc(f);
    fclose(f);
    if (got != count || trailing != EOF) { fprintf(stderr, "Unexpected file size: %s\n", path); return 0; }
    return 1;
}
#else
static FATFS fatfs;
static int load_exact(const char *fname, float *dest, size_t count) {
    char path[160];
    FIL file;
    UINT bytes = 0u;
    const UINT want = (UINT)(count * sizeof(float));
    /* Mirror the original ML.cpp's `data` basePath. File-transfer server
     * creates this directory through `curl 192.168.1.2/data/...`. */
    if (snprintf(path, sizeof(path), "data/%s", fname) >= (int)sizeof(path)) {
        printf("ERROR path too long: %s\r\n", fname); return 0;
    }
    FRESULT open_rc = f_open(&file, path, FA_READ);
    if (open_rc != FR_OK) { printf("ERROR: cannot open %s (FatFs=%d)\r\n", path, (int)open_rc); return 0; }
    const FRESULT status = f_read(&file, dest, want, &bytes);
    f_close(&file);
    if (status != FR_OK || bytes != want) {
        printf("ERROR: short read %s got %lu expected %lu\r\n", path,
               (unsigned long)bytes, (unsigned long)want);
        return 0;
    }
    return 1;
}
#endif

static float relu(float x) { return (x > 0.0f) ? x : 0.0f; }

/* Original Conv2 FP32 loop order: p, q, m, c, r, s.
 * Each weight for a fixed m is reached at stride M=32 floats; the same input
 * pixel is reread for each of M output channels. */
static void conv_naive(float *dst) {
    for (unsigned p = 0; p < OH; ++p)
        for (unsigned q = 0; q < OW; ++q)
            for (unsigned m = 0; m < M; ++m) {
                float sum = bias[m];
                for (unsigned c = 0; c < C; ++c)
                    for (unsigned r = 0; r < R; ++r)
                        for (unsigned s = 0; s < S; ++s) {
                            const float x = input[((p+r)*W + (q+s))*C + c];
                            const float w = weights[(((r*S+s)*C+c)*M) + m];
                            sum += x*w;
                        }
                dst[(p*OW + q)*M + m] = relu(sum);
            }
}

/* Reorder to p,q,r,s,c,m. One activation drives M consecutive weights and
 * adjacent output accumulators. Uses the SAME original weight file/layout. */
static void conv_reordered(float *dst) {
    for (unsigned p = 0; p < OH; ++p)
        for (unsigned q = 0; q < OW; ++q) {
            float acc[M];
            for (unsigned m = 0; m < M; ++m) acc[m] = bias[m];
            for (unsigned r = 0; r < R; ++r)
                for (unsigned s = 0; s < S; ++s)
                    for (unsigned c = 0; c < C; ++c) {
                        const float x = input[((p+r)*W + (q+s))*C + c];
                        const float *w = &weights[((r*S+s)*C+c)*M];
                        for (unsigned m = 0; m < M; ++m)
                            acc[m] += x*w[m];
                    }
            for (unsigned m = 0; m < M; ++m)
                dst[(p*OW + q)*M + m] = relu(acc[m]);
        }
}

/* True 2-D output tiling. The tile accumulator is reused across the entire
 * kernel, and a loaded weight row is reused across all positions in a tile.
 * The largest tile intentionally exceeds L1 so the block-size effect is real.
 * Constant tile size per run; same math and data for every configuration. */
static void conv_tiled(float *dst, unsigned t) {
    for (unsigned p0 = 0; p0 < OH; p0 += t)
        for (unsigned q0 = 0; q0 < OW; q0 += t) {
            const unsigned hp = (p0 + t <= OH) ? t : (OH - p0);
            const unsigned wq = (q0 + t <= OW) ? t : (OW - q0);
            for (unsigned ip = 0; ip < hp; ++ip)
                for (unsigned iq = 0; iq < wq; ++iq)
                    for (unsigned m = 0; m < M; ++m)
                        tile_acc[(ip*t + iq)*M+m] = bias[m];
            for (unsigned r = 0; r < R; ++r)
                for (unsigned s = 0; s < S; ++s)
                    for (unsigned c = 0; c < C; ++c) {
                        const float *w = &weights[((r*S+s)*C+c)*M];
                        for (unsigned ip = 0; ip < hp; ++ip)
                            for (unsigned iq = 0; iq < wq; ++iq) {
                                const float x = input[(((p0+ip+r)*W + (q0+iq+s))*C)+c];
                                float *acc = &tile_acc[(ip*t + iq)*M];
                                for (unsigned m = 0; m < M; ++m) acc[m] += x*w[m];
                            }
                    }
            for (unsigned ip = 0; ip < hp; ++ip)
                for (unsigned iq = 0; iq < wq; ++iq)
                    for (unsigned m = 0; m < M; ++m)
                        dst[((p0+ip)*OW + q0+iq)*M+m] = relu(tile_acc[(ip*t+iq)*M+m]);
        }
}

static float max_abs_diff(const float *a, const float *b) {
    float largest = 0.0f;
    for (unsigned i = 0; i < OUT_N; ++i) {
        const float d = fabsf(a[i] - b[i]);
        if (!isfinite(d)) return INFINITY;
        if (d > largest) largest = d;
    }
    return largest;
}
static uint32_t scaled_error(float e) {
    if (!isfinite(e) || e >= 4294.0f) return UINT32_MAX;
    return (uint32_t)(e * 1000000.0f + 0.5f);
}

static void kernel(unsigned mode, unsigned tile, float *dst) {
    if (mode == 0u) conv_naive(dst);
    else if (mode == 1u) conv_reordered(dst);
    else conv_tiled(dst, tile);
}

static void measure(const char *name, unsigned mode, unsigned tile) {
    uint64_t total = 0u, minimum = UINT64_MAX;
    kernel(mode, tile, output); // 1 warm-up inference excluded
    const float err_baseline = max_abs_diff(output, baseline);
    const float err_reference = max_abs_diff(output, expected);
    if (!isfinite(err_baseline) || !isfinite(err_reference)) {
        printf("ERROR: nonfinite result in %s tile=%lu\r\n", name, (unsigned long)tile);
        return;
    }
    for (unsigned n = 0; n < TEST_RUNS; ++n) {
        const uint64_t start = now_ticks();
        kernel(mode, tile, output);
        const uint64_t end = now_ticks();
        const uint64_t delta = end - start;
        total += delta;
        if (delta < minimum) minimum = delta;
        /* Read a deterministic output after each run to discourage dead-code elimination. */
        audit_sink ^= (uint32_t)(fabsf(output[(n*53u)%OUT_N])*1000.0f);
    }
    const uint64_t avg_ticks = total / TEST_RUNS;
    const uint32_t mean_us = (uint32_t)((avg_ticks * 1000000ULL) / (uint64_t)COUNTS_PER_SECOND);
    const uint32_t min_us = (uint32_t)((minimum * 1000000ULL) / (uint64_t)COUNTS_PER_SECOND);
    printf("RESULT,%s,%lu,%u,%lu,%lu,%lu,%lu\r\n", name, (unsigned long)tile,
           (unsigned)TEST_RUNS, (unsigned long)mean_us, (unsigned long)min_us,
           (unsigned long)scaled_error(err_baseline), (unsigned long)scaled_error(err_reference));
}

int main(int argc, char **argv) {
#if defined(HOST_TEST)
    if (argc > 1) data_dir = argv[1];
#else
    (void)argc; (void)argv;
    if (f_mount(&fatfs, "/", 1) != FR_OK) {
        printf("ERROR: FatFs mount failed.\r\n");
        return 1;
    }
#endif
    printf("LAB6 ZEDBOARD CONV2 FP32 | shape 60x60x32 => 56x56x32 | %u timed runs + 1 warmup\r\n",
           (unsigned)TEST_RUNS);
    printf("Timing excludes file I/O, initialization, and correctness validation.\r\n");
    if (!load_exact("image_0_data/layer_0_output.bin", input, IN_N) ||
        !load_exact("model/conv2_weights.bin", weights, W_N) ||
        !load_exact("model/conv2_biases.bin", bias, M) ||
        !load_exact("image_0_data/layer_1_output.bin", expected, OUT_N)) return 2;

    conv_naive(baseline);
    const float baseline_ref_err = max_abs_diff(baseline, expected);
    printf("REFERENCE_CHECK,naive_vs_saved_output_error_x1e6,%lu\r\n",
           (unsigned long)scaled_error(baseline_ref_err));
    if (!isfinite(baseline_ref_err)) return 3;
    printf("RESULT_HEADER,mode,tile,runs,mean_us,min_us,max_error_vs_naive_x1e6,max_error_vs_saved_x1e6\r\n");
    measure("naive", 0, 0);
    measure("reordered", 1, 0);
    const unsigned tile_sizes[] = {2,4,8,16,32};
    for (unsigned i = 0; i < sizeof(tile_sizes)/sizeof(tile_sizes[0]); ++i)
        measure("tiled", 2, tile_sizes[i]);
    printf("DONE,all_scenarios_complete,audit=%lu\r\n", (unsigned long)audit_sink);
    return 0;
}
