// mac_test.cpp  --  Lab 3: talk to the int8 MAC through the AXI FIFO and test it.
//
// Build for the ZedBoard (Vitis): add this file to the sw project and define ZEDBOARD
// (or edit the #define below). Without ZEDBOARD it builds on a PC against a small
// software model of the FIFO + MAC, so you can check the test logic before using hardware.
//
// Word format sent to the FIFO: low 16 bits = {weight[7:0], activation[7:0]}.
// The Subset Converter drops the upper 16 bits. The MAC returns one 32-bit running
// sum per input pair; the last word of a packet is the dot product of that packet.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// #define ZEDBOARD

#ifdef ZEDBOARD
#include "xil_io.h"
#include "xllfifo_hw.h"
#include "xparameters.h"
#include "xtime_l.h"
static double now_us() {
    XTime t;
    XTime_GetTime(&t);
    return 1.0e6 * (double)t / (double)COUNTS_PER_SECOND;
}
#define FIFO_BASE XPAR_AXI_FIFO_0_BASEADDR
#else
#include <chrono>
// ---- software model of the FIFO + MAC (host only) ----
#define FIFO_BASE 0u
#define XLLF_TDFD_OFFSET 1u
#define XLLF_TLF_OFFSET 2u
#define XLLF_RDFO_OFFSET 3u
#define XLLF_RLF_OFFSET 4u
#define XLLF_RDFD_OFFSET 5u
namespace mock {
static std::vector<uint32_t> tx, rx;
static size_t rx_pos = 0;
static uint32_t tx_len = 0;
static bool first = true;
static int32_t acc = 0;
}  // namespace mock
static void Xil_Out32(uint32_t addr, uint32_t v) {
    using namespace mock;
    uint32_t off = addr - FIFO_BASE;
    if (off == XLLF_TLF_OFFSET) {
        tx_len = v;
    } else if (off == XLLF_TDFD_OFFSET) {
        tx.push_back(v);
        if (tx_len && tx.size() * 4 == tx_len) {  // packet complete -> run the MAC
            for (size_t i = 0; i < tx.size(); ++i) {
                int8_t x = (int8_t)(tx[i] & 0xFF);
                int8_t w = (int8_t)((tx[i] >> 8) & 0xFF);
                int32_t p = (int32_t)w * (int32_t)x;
                acc = first ? p : acc + p;
                first = (i + 1 == tx.size());  // TLAST on the last beat restarts
                rx.push_back((uint32_t)acc);
            }
            tx.clear();
            tx_len = 0;
        }
    }
}
static uint32_t Xil_In32(uint32_t addr) {
    using namespace mock;
    uint32_t off = addr - FIFO_BASE;
    if (off == XLLF_RDFO_OFFSET) return (uint32_t)(rx.size() - rx_pos);
    if (off == XLLF_RLF_OFFSET) return (uint32_t)((rx.size() - rx_pos) * 4) | 0x80000000u;
    if (off == XLLF_RDFD_OFFSET) {
        uint32_t v = rx[rx_pos++];
        if (rx_pos == rx.size()) { rx.clear(); rx_pos = 0; }
        return v;
    }
    return 0;
}
static double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}
#endif

// ------------------------------------------------------------------------------
static const int MAX_PKT = 256;  // keep packets well under the FIFO depth (check your IP settings)

static inline uint32_t pack(int8_t w, int8_t x) { return ((uint32_t)(uint8_t)w << 8) | (uint32_t)(uint8_t)x; }

// Send one packet of n pairs. TLF (length in BYTES) must be written BEFORE the last word.
static void mac_send(const int8_t* w, const int8_t* x, int n) {
    for (int i = 0; i < n - 1; ++i) Xil_Out32(FIFO_BASE + XLLF_TDFD_OFFSET, pack(w[i], x[i]));
    Xil_Out32(FIFO_BASE + XLLF_TLF_OFFSET, (uint32_t)n * 4);
    Xil_Out32(FIFO_BASE + XLLF_TDFD_OFFSET, pack(w[n - 1], x[n - 1]));
}

// Receive the n result words of a packet (one running sum per input pair).
// Returns the number of words read, or -1 on timeout.
static int mac_recv(int32_t* out, int n) {
    int count = 0;
    long spins = 0;
    while (count < n) {
        if (Xil_In32(FIFO_BASE + XLLF_RDFO_OFFSET) == 0) {
            if (++spins > 50000000L) return -1;
            continue;
        }
        uint32_t bytes = Xil_In32(FIFO_BASE + XLLF_RLF_OFFSET) & 0x7FFFFFFFu;  // pops the length entry
        for (uint32_t i = 0; i < bytes && count < n; i += 4)
            out[count++] = (int32_t)Xil_In32(FIFO_BASE + XLLF_RDFD_OFFSET);
    }
    return count;
}

// Dot product of any length: chunks of <= MAX_PKT pairs, each chunk restarts the accumulator.
static bool mac_dot(const int8_t* w, const int8_t* x, int n, int32_t* result) {
    static int32_t buf[MAX_PKT];
    int32_t total = 0;
    for (int off = 0; off < n; off += MAX_PKT) {
        int len = (n - off < MAX_PKT) ? (n - off) : MAX_PKT;
        mac_send(w + off, x + off, len);
        if (mac_recv(buf, len) != len) return false;
        total += buf[len - 1];
    }
    *result = total;
    return true;
}

// Software reference: running sums, same as the hardware outputs.
static void sw_running(const int8_t* w, const int8_t* x, int n, int32_t* out) {
    int32_t acc = 0;
    for (int i = 0; i < n; ++i) { acc += (int32_t)w[i] * x[i]; out[i] = acc; }
}

// ------------------------------------------------------------------------------
struct Result { const char* name; int run; int fail; };
static std::vector<Result> results;

static int check_packet(const int8_t* w, const int8_t* x, int n) {
    std::vector<int32_t> hw(n), sw(n);
    mac_send(w, x, n);
    if (mac_recv(hw.data(), n) != n) return 1;
    sw_running(w, x, n, sw.data());
    for (int i = 0; i < n; ++i) if (hw[i] != sw[i]) return 1;
    return 0;
}

static void test_directed() {
    Result r = {"directed edge cases", 0, 0};
    struct C { int8_t w, x; };
    const C pairs[] = {{-128, -128}, {-128, 127}, {127, 127}, {0, 55}, {-1, 1}, {1, -1}, {127, -128}};
    for (const C& c : pairs) { int8_t w = c.w, x = c.x; r.run++; r.fail += check_packet(&w, &x, 1); }
    int8_t w5[5] = {3, -5, 7, -128, 1}, x5[5] = {4, 6, -8, -128, 1};  // 12,-18,-74,16310,16311
    r.run++; r.fail += check_packet(w5, x5, 5);
    results.push_back(r);
}

static void test_back_to_back() {
    Result r = {"back-to-back packets", 0, 0};
    int8_t w[3] = {2, 4, 9}, x[3] = {3, 5, 9};
    for (int k = 0; k < 20; ++k) { r.run++; r.fail += check_packet(w, x, 3); }  // each must restart at 6
    results.push_back(r);
}

static void test_random() {
    Result r = {"random packets (1..256 pairs)", 0, 0};
    srand(1234);
    int8_t w[MAX_PKT], x[MAX_PKT];
    for (int t = 0; t < 300; ++t) {
        int n = 1 + rand() % MAX_PKT;
        for (int i = 0; i < n; ++i) {
            int p = rand() % 10;  // bias toward extreme values
            w[i] = (p == 0) ? -128 : (p == 1) ? 127 : (int8_t)(rand() % 256 - 128);
            x[i] = (p == 2) ? -128 : (p == 3) ? 127 : (int8_t)(rand() % 256 - 128);
        }
        r.run++; r.fail += check_packet(w, x, n);
    }
    results.push_back(r);
}

static void test_conv2_filter() {
    Result r = {"Conv 2 filter (800 pairs, chunked)", 0, 0};
    srand(99);
    std::vector<int8_t> w(800), x(800);
    for (int t = 0; t < 50; ++t) {
        int32_t expect = 0;
        for (int i = 0; i < 800; ++i) {
            w[i] = (int8_t)(rand() % 256 - 128);
            x[i] = (int8_t)(rand() % 256 - 128);
            expect += (int32_t)w[i] * x[i];
        }
        int32_t got = 0;
        r.run++;
        if (!mac_dot(w.data(), x.data(), 800, &got) || got != expect) r.fail++;
    }
    {  // worst case: every product is (-128)*(-128) -> 800 * 16384
        for (int i = 0; i < 800; ++i) { w[i] = -128; x[i] = -128; }
        int32_t got = 0;
        r.run++;
        if (!mac_dot(w.data(), x.data(), 800, &got) || got != 800 * 16384) r.fail++;
    }
    results.push_back(r);
}

static void test_performance() {
    const int N = 800, REPS = 200;
    std::vector<int8_t> w(N, 3), x(N, 5);
    int32_t sink = 0, hw_val = 0;
    volatile int32_t keep = 0;

    double t0 = now_us();
    for (int i = 0; i < REPS; ++i) mac_dot(w.data(), x.data(), N, &hw_val);
    double hw_us = now_us() - t0;

    t0 = now_us();
    for (int i = 0; i < REPS; ++i) {
        int32_t acc = 0;
        for (int j = 0; j < N; ++j) acc += (int32_t)w[j] * x[j];
        sink += acc;
        keep = sink;
    }
    double sw_us = now_us() - t0;
    (void)keep;
    printf("\nPerformance: %d dot products of %d pairs\n", REPS, N);
    printf("  hardware path : %ld us total, %ld ns per MAC\n", (long)hw_us, (long)(1000.0 * hw_us / (REPS * N)));
    printf("  software loop : %ld us total, %ld ns per MAC\n", (long)sw_us, (long)(1000.0 * sw_us / (REPS * N)));
}

// ILA demo: produce a MAC output equal to your team number (set TEAM_NUMBER from Canvas).
// Products are 127*1 repeated plus one remainder term, so the final output = TEAM_NUMBER.
#define TEAM_NUMBER 7
static void ila_demo() {
    int8_t w[MAX_PKT], x[MAX_PKT];
    int n = 0, left = TEAM_NUMBER;
    while (left >= 127 && n < MAX_PKT) { w[n] = 127; x[n] = 1; ++n; left -= 127; }
    if (left > 0 || n == 0) { w[n] = (int8_t)left; x[n] = 1; ++n; }
    int32_t out[MAX_PKT];
    mac_send(w, x, n);
    int got = mac_recv(out, n);
    printf("ILA demo: %d beats sent, final output = %ld (expected %d)\n", n, (long)out[got - 1], TEAM_NUMBER);
}

int main() {
    test_directed();
    test_back_to_back();
    test_random();
    test_conv2_filter();

    printf("\n%-38s %6s %6s  %s\n", "Test", "Run", "Fail", "Status");
    int bad = 0;
    for (const Result& r : results) {
        printf("%-38s %6d %6d  %s\n", r.name, r.run, r.fail, r.fail ? "FAIL" : "PASS");
        bad += r.fail;
    }
    printf("\nOverall: %s\n", bad ? "FAIL" : "PASS");

    test_performance();
    ila_demo();
    return bad ? 1 : 0;
}