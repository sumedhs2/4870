#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "real_model_data.h"

#ifdef HOST_TEST
#include <chrono>
#else
#include <cstdlib>
#include <iostream>
namespace ML {
using ui8 = uint8_t;
using ui32 = uint32_t;
}
#define ZEDBOARD
#include "MLP.h"
#include "xtime_l.h"
#endif

#ifndef HOST_TEST
// A flushed snapshot lets JTAG read progress independently of the UART.
struct BoardImageResult {
    uint32_t cpu_us, fpga_us, cpu_class, fpga_class, matching_logits;
};
struct LaneResult {
    uint32_t lanes, fpga_us, matching_logits;
};
struct BottleneckResult {
    uint32_t cpu_us, fpga_us, matching_bytes, output_bytes;
};
struct BoardRunReport {
    uint32_t signature, state, completed_images, fp32_agreement;
    BoardImageResult image[REAL_MODEL_IMAGE_COUNT];
    LaneResult width[2];
    BottleneckResult bottleneck;
};
extern "C" {
alignas(64) volatile BoardRunReport lab7_board_report;
}

static void publish_board_state(uint32_t state) {
    lab7_board_report.state = state;
    Xil_DCacheFlushRange(reinterpret_cast<UINTPTR>(&lab7_board_report), sizeof(lab7_board_report));
}
#endif

namespace {
constexpr int channels_per_run = 4;
constexpr int max_taps = 2048;
constexpr int activation_bytes = 1 << 17;
constexpr int classes = 200;
// Represent final logits as signed bytes in units of 1/8 of a logit.
constexpr int logit_units = 8;

struct Layer {
    int height, width, channels, outputs, kernel;
    bool pool, relu;
    const int8_t* weights;
    const int32_t* bias;
    uint32_t scale;
    int zero;
    bool depthwise = false;
    int output_width() const { return width - kernel + 1; }
    int output_height() const { return height - kernel + 1; }
    int plane() const {
        const int step = pool ? 2 : 1;
        return (output_width()/step) * (output_height()/step);
    }
    int taps() const { return channels * kernel * kernel; }
};

uint32_t q32(double gain) {
    return static_cast<uint32_t>(gain * 4294967296.0 + 0.5);
}

const Layer layers[] = {
    {64, 64, 3, 32, 5, false, true, model_conv_weights, model_conv_biases[0], q32(model_conv_gain[0]), model_conv_next_zi[0]},
    {60, 60, 32, 32, 5, true, true, model_conv_weights+2400, model_conv_biases[1], q32(model_conv_gain[1]), model_conv_next_zi[1]},
    {28, 28, 32, 64, 3, false, true, model_conv_weights+28000, model_conv_biases[2], q32(model_conv_gain[2]), model_conv_next_zi[2]},
    {26, 26, 64, 64, 3, true, true, model_conv_weights+46432, model_conv_biases[3], q32(model_conv_gain[3]), model_conv_next_zi[3]},
    {12, 12, 64, 64, 3, false, true, model_conv_weights+83296, model_conv_biases[4], q32(model_conv_gain[4]), model_conv_next_zi[4]},
    {10, 10, 64, 128, 3, true, true, model_conv_weights+120160, model_conv_biases[5], q32(model_conv_gain[5]), model_conv_next_zi[5]},
    {1, 1, 2048, 256, 1, false, true, model_dense1_weights, model_dense1_bias, q32(model_dense_gain[0]), model_dense_next_zi[0]},
    {1, 1, 256, classes, 1, false, false, model_dense2_weights, model_dense2_bias, q32(logit_units*model_dense_gain[1]), 0},
};
alignas(64) int8_t first_activation[activation_bytes], second_activation[activation_bytes];

int8_t weight_for(const Layer& layer, int c, int y, int x, int output) {
    if (layer.depthwise) {
        // The regular convolution engine consumes all input channels.
        return c == output ? layer.weights[(y * layer.kernel + x) * layer.channels + c] : 0;
    }
    int source = (y * layer.kernel + x) * layer.channels + c;
    if (layer.channels == 2048) {
        // BRAM contains 128 planes of 4x4. Original dense weights expect HWC.
        source = (c % 16) * 128 + c / 16;
    }
    return layer.weights[source * layer.outputs + output];
}

void to_planar(const int8_t* image, int8_t* planar) {
    for (int c = 0; c < 3; ++c)
        for (int p = 0; p < 64*64; ++p)
            planar[c*64*64+p] = image[p*3+c];
}

int32_t rounded_bias(const Layer& layer, int output_channel) {
    // The template takes the high product word. A half-output-unit offset
    // in the accumulator gives nearest-integer requantization for this model.
    const uint64_t rounding = (uint64_t{1} << 31) + layer.scale/2;
    return layer.bias[output_channel] + static_cast<int32_t>(rounding / layer.scale);
}

int8_t requantize(const Layer& layer, int32_t sum) {
    const int64_t product = static_cast<int64_t>(sum) * layer.scale;
    constexpr int64_t divisor = int64_t{1} << 32;
    // Match the arithmetic right shift in the VHDL for negative products.
    int64_t scaled = product / divisor;
    if (product < 0 && product % divisor != 0) --scaled;
    if (layer.relu && scaled < 0) scaled = 0;
    scaled += layer.zero;
    if (scaled < -128) return -128;
    if (scaled > 127) return 127;
    return static_cast<int8_t>(scaled);
}

void cpu_layer(const Layer& layer, const int8_t* input, int8_t* output) {
    const int step = layer.pool ? 2 : 1;
    const int out_w = layer.output_width() / step;
    const int out_h = layer.output_height() / step;
    for (int oc = 0; oc < layer.outputs; ++oc) {
        const int32_t bias = rounded_bias(layer, oc);
        for (int oy = 0; oy < out_h; ++oy)
            for (int ox = 0; ox < out_w; ++ox) {
                int8_t best = -128;
                for (int py = 0; py < step; ++py)
                    for (int px = 0; px < step; ++px) {
                        int32_t sum = bias;
                        const int first_input = layer.depthwise ? oc : 0;
                        const int end_input = layer.depthwise ? oc + 1 : layer.channels;
                        for (int c = first_input; c < end_input; ++c)
                            for (int ky = 0; ky < layer.kernel; ++ky)
                                for (int kx = 0; kx < layer.kernel; ++kx) {
                                    const int addr = (c*layer.height + step*oy+py+ky)
                                                     * layer.width + step*ox+px+kx;
                                    sum += input[addr] * weight_for(layer, c, ky, kx, oc);
                                }
                        const int8_t value = requantize(layer, sum);
                        if (value > best) best = value;
                    }
                output[(oc*out_h+oy)*out_w+ox] = best;
            }
    }
}

void cpu_inference(const int8_t* image, int8_t* result) {
    int8_t* input = first_activation;
    int8_t* output = second_activation;
    to_planar(image, input);
    for (const Layer& layer : layers) {
        cpu_layer(layer, input, output);
        int8_t* completed = output;
        output = input;
        input = completed;
    }
    std::memcpy(result, input, classes);
}

#ifndef HOST_TEST
constexpr unsigned poll_limit = 50000000;
alignas(64) int8_t weights[max_taps];
const UINTPTR filter_banks[] = {
    reinterpret_cast<UINTPTR>(MLP_FILTER0), reinterpret_cast<UINTPTR>(MLP_FILTER1),
    reinterpret_cast<UINTPTR>(MLP_FILTER2), reinterpret_cast<UINTPTR>(MLP_FILTER3),
};

bool wait_dma() {
    for (unsigned i = 0; i < poll_limit; ++i) {
        const uint32_t status = Xil_In32(XPAR_AXI_CDMA_0_BASEADDR + XAXICDMA_SR_OFFSET);
        if (status & XAXICDMA_SR_ERR_ALL_MASK) {
            std::printf("CDMA status 0x%08lx\n", static_cast<unsigned long>(status));
            return false;
        }
        if (status & XAXICDMA_SR_IDLE_MASK) return true;
    }
    std::puts("CDMA timeout");
    return false;
}

bool transfer(UINTPTR destination, UINTPTR source, unsigned bytes) {
    if (!wait_dma()) return false;
    memcpy_dma_start(reinterpret_cast<void*>(destination), reinterpret_cast<const void*>(source), bytes);
    return wait_dma();
}

bool check_board_interfaces() {
    if (!(Xil_In32(MLP_CTRLA) & MLP_CTRLA_CONV_IDLE)) return false;
    Xil_Out32(MLP_CTRLB, 0);
    alignas(64) static uint32_t tx[16] = {0x54ab128f};
    alignas(64) static uint32_t rx[16] = {};
    const UINTPTR tx_address = reinterpret_cast<UINTPTR>(tx);
    const UINTPTR rx_address = reinterpret_cast<UINTPTR>(rx);
    const UINTPTR bram = reinterpret_cast<UINTPTR>(MLP_INPUTS);
    Xil_DCacheFlushRange(tx_address, sizeof(tx));
    Xil_DCacheFlushRange(rx_address, sizeof(rx));
    if (!transfer(bram, tx_address, sizeof(tx))) return false;
    if (!transfer(rx_address, bram, sizeof(rx))) return false;
    Xil_DCacheInvalidateRange(rx_address, sizeof(rx));
    return std::memcmp(tx, rx, sizeof(tx)) == 0;
}

bool upload_group(const Layer& layer, int first_channel, int active_lanes) {
    const unsigned bytes = (layer.taps() + 3u) & ~3u;
    for (int lane = 0; lane < active_lanes; ++lane) {
        int tap = 0;
        for (int c = 0; c < layer.channels; ++c)
            for (int y = 0; y < layer.kernel; ++y)
                for (int x = 0; x < layer.kernel; ++x)
                    weights[tap++] = weight_for(layer, c, y, x, first_channel+lane);
        while (static_cast<unsigned>(tap) < bytes) weights[tap++] = 0;
        Xil_DCacheFlushRange(reinterpret_cast<UINTPTR>(weights), bytes);
        if (!transfer(filter_banks[lane], reinterpret_cast<UINTPTR>(weights), bytes)) return false;
    }
    return true;
}

void configure_layer(const Layer& layer) {
    const int filter_row_step = 1 - layer.kernel + layer.width;
    const int channel_step = filter_row_step - layer.width*layer.kernel + layer.width*layer.height;
    const int output_step = channel_step - layer.width*layer.height*layer.channels + 1;
    Xil_Out32(MLP_FILTER_W, layer.kernel);
    Xil_Out32(MLP_FILTER_H, layer.kernel);
    Xil_Out32(MLP_FILTER_C, layer.channels);
    Xil_Out32(MLP_OUTPUT_W, layer.output_width());
    Xil_Out32(MLP_OUTPUT_H, layer.output_height());
    Xil_Out32(MLP_INPUT_END_DIFF_FW, filter_row_step);
    Xil_Out32(MLP_INPUT_END_DIFF_FH, channel_step);
    Xil_Out32(MLP_INPUT_END_DIFF_FC, output_step);
    Xil_Out32(MLP_INPUT_END_DIFF_OW, output_step + layer.kernel - 1);
    Xil_Out32(MLP_OUTPUT_ELEMENTS_PER_CHANNEL, layer.plane());
    Xil_Out32(MLP_Q_SCALE, layer.scale);
    Xil_Out32(MLP_Q_ZERO, layer.zero);
}

bool wait_core() {
    for (unsigned i = 0; i < poll_limit; ++i) {
        if (Xil_In32(MLP_CTRLA) & MLP_CTRLA_CONV_IDLE) return true;
    }
    std::puts("Accelerator timeout");
    return false;
}

bool upload_activations(const int8_t* input, unsigned bytes) {
    const UINTPTR address = reinterpret_cast<UINTPTR>(input);
    Xil_DCacheFlushRange(address, bytes);
    return transfer(reinterpret_cast<UINTPTR>(MLP_INPUTS), address, bytes);
}

bool download_activations(int8_t* output, unsigned bytes) {
    const UINTPTR address = reinterpret_cast<UINTPTR>(output);
    Xil_DCacheFlushRange(address, bytes);
    if (!transfer(address, reinterpret_cast<UINTPTR>(MLP_INPUTS), bytes)) return false;
    Xil_DCacheInvalidateRange(address, bytes);
    return true;
}

int group_width(const Layer& layer, int channel, int requested_lanes) {
    const int remaining = layer.outputs - channel;
    return remaining < requested_lanes ? remaining : requested_lanes;
}

bool fpga_layer(const Layer& layer, uint32_t& banks, int requested_lanes) {
    configure_layer(layer);
    const uint32_t options = (layer.pool ? MLP_CTRLB_MAX_POOLING : 0)
                           | (layer.relu ? MLP_CTRLB_RELU : 0);
    int width = group_width(layer, 0, requested_lanes);
    if (!upload_group(layer, 0, width)) return false;

    for (int channel = 0; channel < layer.outputs;) {
        // CDMA can stage the next filters in the alternate banks.
        banks ^= MLP_CTRLB_SWAP_FILTERS;
        Xil_Out32(MLP_CTRLB, banks | options);
        Xil_Out32(MLP_LAST_LANE, width - 1);
        if (Xil_In32(MLP_LAST_LANE) != static_cast<uint32_t>(width - 1)) return false;
        Xil_Out32(MLP_OUTPUT_INITIAL_OFFSET, channel * layer.plane());
        for (int lane = 0; lane < width; ++lane)
            Xil_Out32(MLP_MAC0_BIAS + 4*lane, rounded_bias(layer, channel+lane));
        Xil_Out32(MLP_CTRLA, 0);

        channel += width;
        if (channel < layer.outputs) {
            width = group_width(layer, channel, requested_lanes);
            if (!upload_group(layer, channel, width)) return false;
        }
        if (!wait_core()) return false;
    }

    banks ^= MLP_CTRLB_SWAP_ACTIVATIONS;
    Xil_Out32(MLP_CTRLB, banks);
    return true;
}

bool fpga_inference(const int8_t* image, int8_t* result, int lanes = channels_per_run) {
    uint32_t banks = 0;
    Xil_Out32(MLP_CTRLB, banks);
    to_planar(image, first_activation);
    if (!upload_activations(first_activation, 64*64*3)) return false;
    for (const Layer& layer : layers) {
        if (!fpga_layer(layer, banks, lanes)) return false;
    }
    return download_activations(result, classes);
}

bool run_fpga_tile(const Layer& layer, const int8_t* input, int8_t* output) {
    uint32_t banks = 0;
    Xil_Out32(MLP_CTRLB, banks);
    const unsigned input_bytes = layer.height * layer.width * layer.channels;
    const unsigned output_bytes = layer.plane() * layer.outputs;
    return upload_activations(input, input_bytes)
        && fpga_layer(layer, banks, channels_per_run)
        && download_activations(output, output_bytes);
}

bool run_fpga_staged_layer(const Layer& layer, const int8_t* input, int8_t* output) {
    if (!layer.depthwise) return run_fpga_tile(layer, input, output);

    // Depthwise channels are independent. Tile them into groups of four
    // so the existing dense datapath sees only 36 taps per output at 3x3.
    const int filter_area = layer.kernel * layer.kernel;
    const int input_plane = layer.height * layer.width;
    int8_t tile_weights[3*3*channels_per_run];
    for (int channel = 0; channel < layer.channels; channel += channels_per_run) {
        const int width = group_width(layer, channel, channels_per_run);
        Layer tile = layer;
        tile.channels = width;
        tile.outputs = width;
        tile.weights = tile_weights;
        tile.bias = layer.bias + channel;
        for (int position = 0; position < filter_area; ++position) {
            for (int lane = 0; lane < width; ++lane) {
                tile_weights[position*width+lane] = layer.weights[position*layer.channels+channel+lane];
            }
        }
        if (!run_fpga_tile(tile, input + channel*input_plane, output + channel*layer.plane())) return false;
    }
    return true;
}
#endif

// A MobileNetV2-shaped 14x14 inverted residual block on deterministic INT8 data.
constexpr int mobile_side = 14;
constexpr int mobile_input_channels = 24;
constexpr int mobile_expanded_channels = 144;
constexpr int mobile_pixels = mobile_side * mobile_side;
constexpr int mobile_bytes = mobile_input_channels * mobile_pixels;
constexpr int mobile_expanded_bytes = mobile_expanded_channels * mobile_pixels;
constexpr int mobile_padded_side = mobile_side + 2;
constexpr int mobile_relu6 = 48; // Six in a signed tensor with eight quantized units per unit.

alignas(64) int8_t mobile_input[mobile_bytes];
alignas(64) int8_t mobile_expanded[mobile_expanded_bytes];
alignas(64) int8_t mobile_padded[mobile_expanded_channels * mobile_padded_side * mobile_padded_side];
alignas(64) int8_t mobile_cpu[mobile_bytes], mobile_fpga[mobile_bytes];
int8_t expand_weights[mobile_input_channels * mobile_expanded_channels];
int8_t depthwise_weights[9 * mobile_expanded_channels];
int8_t project_weights[mobile_input_channels * mobile_expanded_channels];
int32_t mobile_bias[mobile_expanded_channels];

int8_t fixture(int index, unsigned seed) {
    uint32_t value = static_cast<uint32_t>(index) + seed;
    value = (value ^ (value >> 16)) * 0x7feb352du;
    value = (value ^ (value >> 15)) * 0x846ca68bu;
    return static_cast<int8_t>((value ^ (value >> 16)) % 13) - 6;
}

void initialize_bottleneck() {
    for (int i = 0; i < mobile_bytes; ++i) mobile_input[i] = fixture(i, 1);
    for (int i = 0; i < mobile_input_channels * mobile_expanded_channels; ++i) {
        expand_weights[i] = fixture(i, 17);
        project_weights[i] = fixture(i, 47);
    }
    for (int i = 0; i < 9 * mobile_expanded_channels; ++i) depthwise_weights[i] = fixture(i, 89);
    for (int i = 0; i < mobile_expanded_channels; ++i) mobile_bias[i] = fixture(i, 131);
}

void clamp_relu6(int8_t* data) {
    for (int i = 0; i < mobile_expanded_bytes; ++i)
        if (data[i] > mobile_relu6) data[i] = mobile_relu6;
}

void pad_expansion() {
    std::memset(mobile_padded, 0, sizeof(mobile_padded));
    for (int c = 0; c < mobile_expanded_channels; ++c)
        for (int y = 0; y < mobile_side; ++y)
            std::memcpy(mobile_padded + (c*mobile_padded_side + y+1)*mobile_padded_side+1,
                        mobile_expanded + (c*mobile_side + y)*mobile_side, mobile_side);
}

using LayerRunner = bool (*)(const Layer&, const int8_t*, int8_t*);

bool run_cpu_staged_layer(const Layer& layer, const int8_t* input, int8_t* output) {
    cpu_layer(layer, input, output);
    return true;
}

bool run_bottleneck(LayerRunner run, int8_t* output) {
    const Layer expansion {mobile_side, mobile_side, mobile_input_channels,
        mobile_expanded_channels, 1, false, true, expand_weights, mobile_bias, q32(0.125), 0};
    const Layer depthwise {mobile_padded_side, mobile_padded_side, mobile_expanded_channels,
        mobile_expanded_channels, 3, false, true, depthwise_weights, mobile_bias, q32(0.25), 0, true};
    const Layer projection {mobile_side, mobile_side, mobile_expanded_channels,
        mobile_input_channels, 1, false, false, project_weights, mobile_bias, q32(0.0625), 0};

    if (!run(expansion, mobile_input, mobile_expanded)) return false;
    clamp_relu6(mobile_expanded);
    pad_expansion();
    if (!run(depthwise, mobile_padded, mobile_expanded)) return false;
    clamp_relu6(mobile_expanded);
    if (!run(projection, mobile_expanded, output)) return false;
    for (int i = 0; i < mobile_bytes; ++i) {
        const int sum = output[i] + mobile_input[i];
        output[i] = sum < -128 ? -128 : sum > 127 ? 127 : static_cast<int8_t>(sum);
    }
    return true;
}

int matching_bytes(const int8_t* expected, const int8_t* got, int size) {
    int equal = 0;
    for (int i = 0; i < size; ++i)
        if (expected[i] == got[i]) ++equal;
    return equal;
}

int softmax(const int8_t* logits, double& probability) {
    int best = 0;
    for (int i = 1; i < classes; ++i)
        if (logits[i] > logits[best]) best = i;
    double sum = 0;
    for (int i = 0; i < classes; ++i)
        sum += std::exp((logits[i] - logits[best]) / static_cast<double>(logit_units));
    probability = 1.0 / sum;
    return best;
}

double seconds() {
#ifdef HOST_TEST
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
#else
    XTime time;
    XTime_GetTime(&time);
    return static_cast<double>(time) / COUNTS_PER_SECOND;
#endif
}
} // namespace

int main() {
    alignas(64) static int8_t cpu[256];
    double cpu_total = 0;
    int top1_matches = 0;
#ifndef HOST_TEST
    alignas(64) static int8_t fpga[256];
    double fpga_total = 0;
    lab7_board_report.signature = 0x4c414237;
    lab7_board_report.completed_images = 0;
    lab7_board_report.fp32_agreement = 0;
    publish_board_state(1); // Checking the board interfaces.
    if (!check_board_interfaces()) {
        publish_board_state(0xe1);
        std::puts("FAIL AXI-Lite idle or CDMA BRAM round trip");
        return 1;
    }
    publish_board_state(2);
    std::puts("PASS AXI-Lite idle and CDMA BRAM round trip");
#endif
    for (int image = 0; image < REAL_MODEL_IMAGE_COUNT; ++image) {
        double probability = 0;
        double start = seconds();
        cpu_inference(model_images[image], cpu);
        const int cpu_class = softmax(cpu, probability);
        const double cpu_time = seconds() - start;
        cpu_total += cpu_time;
        if (cpu_class == model_reference_topclass[image]) ++top1_matches;
        std::printf("Image %d CPU %.3f ms, class %d, probability %.4f, FP32 class %d\n",
                    image+1, cpu_time*1000, cpu_class, probability, model_reference_topclass[image]);
#ifndef HOST_TEST
        auto& entry = lab7_board_report.image[image];
        entry.cpu_us = static_cast<uint32_t>(cpu_time * 1000000.0 + 0.5);
        entry.cpu_class = cpu_class;
        entry.matching_logits = 0;
        publish_board_state(3); // FPGA inference running.
        start = seconds();
        if (!fpga_inference(model_images[image], fpga)) {
            publish_board_state(0xe2);
            return 1;
        }
        const int fpga_class = softmax(fpga, probability);
        const double fpga_time = seconds() - start;
        fpga_total += fpga_time;
        entry.fpga_us = static_cast<uint32_t>(fpga_time * 1000000.0 + 0.5);
        entry.fpga_class = fpga_class;
        for (int i = 0; i < classes; ++i) {
            if (cpu[i] != fpga[i]) {
                publish_board_state(0xe3);
                std::printf("FAIL logit %d: CPU %d FPGA %d\n", i, cpu[i], fpga[i]);
                return 1;
            }
            ++entry.matching_logits;
        }
        lab7_board_report.completed_images = image + 1;
        lab7_board_report.fp32_agreement = top1_matches;
        publish_board_state(2);
        std::printf("Image %d FPGA %.3f ms, class %d, 200/200 logits match CPU\n",
                    image+1, fpga_time*1000, fpga_class);
        if (image == 0) {
            for (int i = 0; i < 2; ++i) {
                const int lanes = i+1;
                start = seconds();
                if (!fpga_inference(model_images[image], fpga, lanes)) {
                    publish_board_state(0xe4);
                    return 1;
                }
                double ignored_probability = 0;
                (void)softmax(fpga, ignored_probability);
                auto& width = lab7_board_report.width[i];
                width.lanes = lanes;
                width.fpga_us = static_cast<uint32_t>((seconds()-start)*1000000.0+0.5);
                width.matching_logits = matching_bytes(cpu, fpga, classes);
                std::printf("%d lanes, %lu us, %lu/200 matching logits\n", lanes,
                            static_cast<unsigned long>(width.fpga_us),
                            static_cast<unsigned long>(width.matching_logits));
                if (width.matching_logits != classes) {
                    publish_board_state(0xe4);
                    return 1;
                }
            }
        }
#endif
    }
    initialize_bottleneck();
    double mobile_start = seconds();
    if (!run_bottleneck(run_cpu_staged_layer, mobile_cpu)) return 1;
    const double mobile_cpu_time = seconds() - mobile_start;
    std::printf("MobileNetV2-shaped block CPU %.3f ms, %d output bytes\n",
                mobile_cpu_time*1000, mobile_bytes);
#ifndef HOST_TEST
    publish_board_state(5); // Running the MobileNetV2-shaped block.
    mobile_start = seconds();
    if (!run_bottleneck(run_fpga_staged_layer, mobile_fpga)) {
        publish_board_state(0xe5);
        return 1;
    }
    const double mobile_fpga_time = seconds() - mobile_start;
    const int matched = matching_bytes(mobile_cpu, mobile_fpga, mobile_bytes);
    auto& bottleneck = lab7_board_report.bottleneck;
    bottleneck.cpu_us = static_cast<uint32_t>(mobile_cpu_time*1000000.0+0.5);
    bottleneck.fpga_us = static_cast<uint32_t>(mobile_fpga_time*1000000.0+0.5);
    bottleneck.matching_bytes = matched;
    bottleneck.output_bytes = mobile_bytes;
    std::printf("MobileNetV2-shaped block FPGA %.3f ms, %d/%d bytes match\n",
                mobile_fpga_time*1000, matched, mobile_bytes);
    if (matched != mobile_bytes) {
        publish_board_state(0xe6);
        return 1;
    }
#endif
    std::printf("CPU %.3f images/s, FP32 top-1 agreement %d/%d\n",
                REAL_MODEL_IMAGE_COUNT/cpu_total, top1_matches, REAL_MODEL_IMAGE_COUNT);
#ifndef HOST_TEST
    std::printf("FPGA %.3f images/s, speedup %.3fx\n",
                REAL_MODEL_IMAGE_COUNT/fpga_total, cpu_total/fpga_total);
    publish_board_state(4);
    std::puts("RESULT: PASS");
#endif
    return 0;
}
