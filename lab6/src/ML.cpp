#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Config.h"
#include "Model.h"
#include "QuantDefault.h"
#include "Utils.h"

#ifdef ZEDBOARD
#include <file_transfer/file_transfer.h>
#endif

// Lab 6 runner. Model structure and parameters are the same as the Lab 2 model.
// By default quantization is 8-bit (optional in Lab 6); QBITS=32 selects fp32.
namespace ML {

Model buildToyModel(const Path modelPath) {
    Model model;
    logInfo("--- Building Toy Model ---");

    // --- Conv 1: L1 ---
    // Input shape: 64x64x3
    // Output shape: 60x60x32

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {64, 64, 3}},                                    // Input Data
        LayerParams{sizeof(fp32), {60, 60, 32}},                                   // Output Data
        LayerParams{sizeof(fp32), {5, 5, 3, 32}, modelPath / "conv1_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {32}, modelPath / "conv1_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(1.00f, 0.44f, 0.30f));
    
    // --- Conv 2: L2 ---
    // Input shape: 60x60x32
    // Output shape: 56x56x32

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {60, 60, 32}},                                    // Input Data
        LayerParams{sizeof(fp32), {56, 56, 32}},                                   // Output Data
        LayerParams{sizeof(fp32), {5, 5, 32, 32}, modelPath / "conv2_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {32}, modelPath / "conv2_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(1.67f, 0.03f, 0.49f));

    // --- MPL 1: L3 ---
    // Input shape: 56x56x32
    // Output shape: 28x28x32

    model.addLayer<MaxPoolingLayer>(
        LayerParams{sizeof(fp32), {56, 56, 32}},                                    // Input Data
        LayerParams{sizeof(fp32), {28, 28, 32}},                                   // Output Data
        LayerParams{sizeof(fp32), {2, 2}, modelPath / "mpl1_weights.bin"}           // Weights
    );
    // --- Conv 3: L4 ---
    // Input shape: 28x28x32
    // Output shape: 26x26x64
    
    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {28, 28, 32}},                                    // Input Data
        LayerParams{sizeof(fp32), {26, 26, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {3, 3, 32, 64}, modelPath / "conv3_weights.bin"}, // 3x3 kernel
        LayerParams{sizeof(fp32), {64}, modelPath / "conv3_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(4.17f, 0.05f, 0.69f));

  
    // --- Conv 4: L5 ---
    // Input shape: 26x26x64
    // Output shape: 24x24x64
    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {26, 26, 64}},                                   // Input Data
        LayerParams{sizeof(fp32), {24, 24, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {3, 3, 64, 64}, modelPath / "conv4_weights.bin"}, // 3x3 kernel
        LayerParams{sizeof(fp32), {64}, modelPath / "conv4_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(3.59f, 0.03f, 0.54f));


    // --- MPL 2: L6 ---
    // Input shape: 24x24x64
    // Output shape: 12x12x64

    model.addLayer<MaxPoolingLayer>(
        LayerParams{sizeof(fp32), {24, 24, 64}},                                    // Input Data
        LayerParams{sizeof(fp32), {12, 12, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {2, 2}, modelPath / "mpl2_weights.bin"}           // Weights
    );
    // --- Conv 5: L7 ---
    // Input shape: 12x12x64
    // Output shape: 10x10x64

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {12, 12, 64}},                                   // Input Data
        LayerParams{sizeof(fp32), {10, 10, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {3, 3, 64, 64}, modelPath / "conv5_weights.bin"}, // 3x3 kernel
        LayerParams{sizeof(fp32), {64}, modelPath / "conv5_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(3.62f, 0.07f, 0.54f));

    // --- Conv 6: L8 ---
    // Input shape: 10x10x64
    // Output shape: 8x8x128

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {10, 10, 64}},                                   // Input Data
        LayerParams{sizeof(fp32), {8, 8, 128}},                                    // Output Data
        LayerParams{sizeof(fp32), {3, 3, 64, 128}, modelPath / "conv6_weights.bin"}, // 3x3 kernel
        LayerParams{sizeof(fp32), {128}, modelPath / "conv6_biases.bin"}            // Bias
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(5.99f, 0.13f, 0.51f));


    // --- MPL 3: L9 ---
    // Input shape: 8x8x128
    // Output shape: 4x4x128
    model.addLayer<MaxPoolingLayer>(
        LayerParams{sizeof(fp32), {8, 8, 128}},                                     // Input Data
        LayerParams{sizeof(fp32), {4, 4, 128}},                                    // Output Data
        LayerParams{sizeof(fp32), {2, 2}, modelPath / "mpl3_weights.bin"}           // Weights
    );
    // Flatten is implicit in the first dense layer (4*4*128 = 2048).

    // --- Dense 1: L11 ---
    // Input shape: 4x4x128 -> flatten to 2048
    // Output shape: 256
    model.addLayer<DenseLayer>(
        LayerParams{sizeof(fp32), {4, 4, 128}},                                    // Input Data (flattened implicitly before multiply)
        LayerParams{sizeof(fp32), {256}},                                         // Output Data
        LayerParams{sizeof(fp32), {2048, 256}, modelPath / "dense1_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {256}, modelPath / "dense1_biases.bin"},       // Bias
        DenseLayer::ActivationType::RELU                                           // Activation
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(9.14f, 0.16f, 0.56f));


    // --- Dense 2: L12 ---
    // Input shape: 256
    // Output shape: 200
    model.addLayer<DenseLayer>(
        LayerParams{sizeof(fp32), {256}},                                         // Input Data
        LayerParams{sizeof(fp32), {200}},                                         // Output Data
        LayerParams{sizeof(fp32), {256, 200}, modelPath / "dense2_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {200}, modelPath / "dense2_biases.bin"},      // Bias
        DenseLayer::ActivationType::SOFTMAX                                       // Activation
    );
    model.getLayer(model.getNumLayers()-1).setQuantParams(quant::makeQuantParams(16.14f, 0.57f, 1.32f));

    return model;
}

namespace {

Layer::InfType parseMode(const std::string& name) {
    if (name == "naive") return Layer::InfType::NAIVE;
    if (name == "tiled") return Layer::InfType::TILED;
    if (name == "threaded") return Layer::InfType::THREADED;
    if (name == "simd") return Layer::InfType::SIMD;
    if (name == "accelerated") return Layer::InfType::ACCELERATED;
    throw std::invalid_argument("Unknown LAB6_MODE: " + name);
}

std::vector<int> parseLayerBits(const std::string& s) {
    std::vector<int> bits;
    std::stringstream stream(s);
    std::string field;
    while (std::getline(stream, field, ',')) {
        if (!field.empty()) bits.push_back(std::stoi(field));
    }
    return bits;
}

std::string environment(const char* name, const std::string& defaultValue) {
    if (const char* value = std::getenv(name)) return value;
    return defaultValue;
}

int positiveInt(const char* name, int fallback) {
    if (const char* value = std::getenv(name)) {
        const int result = std::atoi(value);
        if (result > 0) return result;
    }
    return fallback;
}

struct Timing {
    double mean = 0.0;
    double minimum = 0.0;
};

// Warm up outside the measured region, then time N full inferences.
// The output is volatile to the caller (via the model's output buffer) and is
// also used in validation; no inference call is skipped by the compiler.
Timing benchmark(const Model& model, const LayerData& input, Layer::InfType mode, int repeats) {
    model.inference(input, mode);
    double sumMs = 0.0;
    double minMs = std::numeric_limits<double>::infinity();
    for (int n = 0; n < repeats; ++n) {
#ifdef ZEDBOARD
        XTime start, stop;
        XTime_GetTime(&start);
        const LayerData& output = model.inference(input, mode);
        XTime_GetTime(&stop);
        const double milliseconds = static_cast<double>(stop - start) * 1000.0 / COUNTS_PER_SECOND;
#else
        const auto start = std::chrono::steady_clock::now();
        const LayerData& output = model.inference(input, mode);
        const auto stop = std::chrono::steady_clock::now();
        const double milliseconds = std::chrono::duration<double, std::milli>(stop - start).count();
#endif
        (void)output;
        sumMs += milliseconds;
        minMs = std::min(minMs, milliseconds);
    }
    return {sumMs / repeats, minMs};
}

void compareMode(const Model& model, const LayerData& image, Layer::InfType mode) {
    const LayerData reference(model.inference(image, Layer::InfType::NAIVE));
    const LayerData& measured = model.inference(image, mode);
    const float diff = measured.maxDiff<fp32>(reference);
    std::cout << "Max output error relative to naive: " << diff << '\n';
}

} // namespace

void runLab6() {
    const int defaultBits = DEFAULT_QBITS;
    const int bits = positiveInt("QBITS", defaultBits);
    if (bits != 8 && bits != 4 && bits != 2 && bits != 32)
        throw std::invalid_argument("QBITS must be 2, 4, 8, or 32");
    quant::setBits(bits);
    quant::setClip(std::stof(environment("CLIP_ACT", std::to_string(DEFAULT_CLIP_ACT))),
                   std::stof(environment("CLIP_W", std::to_string(DEFAULT_CLIP_W))));

    const Path dataRoot(environment("LAB6_DATA", "data").c_str());
    Model model = buildToyModel(dataRoot / "model");
    const std::string defaultLayerBits = DEFAULT_LAYER_BITS;
    const std::string layerBits = environment("LAYER_BITS", defaultLayerBits);
    if (!layerBits.empty()) model.setLayerBits(parseLayerBits(layerBits));
    model.allocLayers();

    LayerData image(model[0].getInputParams(), dataRoot / "image_0.bin");
    image.loadData();
    const int runs = positiveInt("LAB6_RUNS", 100);
    const std::string modeName = environment("LAB6_MODE", "tiled");
    std::cout << "Bits: " << bits << ", samples: " << runs << " (warm-up excluded)\n";

    if (environment("LAB6_BENCH", "0") == "1") {
        std::cout << "Mode          Mean (ms)     Min (ms)\n";
        for (const auto& entry : std::vector<std::pair<std::string, Layer::InfType>>{
                 {"naive", Layer::InfType::NAIVE},
                 {"tiled", Layer::InfType::TILED},
                 {"threaded", Layer::InfType::THREADED},
                 {"simd", Layer::InfType::SIMD}}) {
            const Timing t = benchmark(model, image, entry.second, runs);
            std::cout << std::left << std::setw(13) << entry.first << std::right
                      << std::setw(12) << std::fixed << std::setprecision(4) << t.mean
                      << std::setw(13) << t.minimum << '\n';
            compareMode(model, image, entry.second);
        }
    } else {
        const Layer::InfType mode = parseMode(modeName);
        const Timing t = benchmark(model, image, mode, runs);
        std::cout << modeName << ": mean " << t.mean << " ms, min " << t.minimum << " ms\n";
        compareMode(model, image, mode);
    }
    model.freeLayers();
}

} // namespace ML



int main() {
    try {
        ML::runLab6();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Lab 6 error: " << e.what() << '\n';
        return 1;
    }
}

