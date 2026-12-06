// Synthetic correctness regression. Does not require the full model dataset.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../Model.h"

using namespace ML;
namespace fs = std::filesystem;

static void binaryFile(const fs::path& path, const std::vector<float>& values) {
    std::ofstream file(path, std::ios::binary);
    if (!file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float)))
        throw std::runtime_error("Could not write synthetic weights");
}

static std::vector<float> data(std::size_t n, int seed = 1) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i)
        v[i] = 0.8f * std::sin(static_cast<float>(i * 7 + seed) * 0.21f);
    return v;
}

static void check(Layer& layer, LayerData& input, int bits, const std::string& label) {
    quant::setBits(bits);
    layer.computeNaive(input);
    const LayerData baseline(layer.getOutputData());
    const auto cases = std::vector<std::pair<std::string, Layer::InfType>>{
        {"tiled", Layer::InfType::TILED},
        {"threaded", Layer::InfType::THREADED},
        {"simd", Layer::InfType::SIMD}};
    for (const auto& c : cases) {
        switch (c.second) {
            case Layer::InfType::TILED: layer.computeTiled(input); break;
            case Layer::InfType::THREADED: layer.computeThreaded(input); break;
            case Layer::InfType::SIMD: layer.computeSIMD(input); break;
            default: break;
        }
        const float difference = layer.getOutputData().maxDiff<float>(baseline);
        const float tol = (bits == 32) ? 2e-4f : 1e-5f;
        std::cout << label << " " << bits << "bit " << c.first << " max diff=" << difference << '\n';
        if (!(difference <= tol))
            throw std::runtime_error("Mismatch in " + label + " " + c.first);
    }
}

static void convTest(const fs::path& dir) {
    constexpr std::size_t H = 5, W = 6, C = 7, R = 3, S = 2, M = 11;
    auto weight = dir / "conv_weights.bin", bias = dir / "conv_bias.bin";
    binaryFile(weight, data(R*S*C*M, 5));
    binaryFile(bias, data(M, 17));
    ConvolutionalLayer layer({sizeof(float), {H,W,C}}, {sizeof(float), {H-R+1,W-S+1,M}},
                             {sizeof(float), {R,S,C,M}, weight.string().c_str()},
                             {sizeof(float), {M}, bias.string().c_str()});
    layer.setQuantParams(quant::makeQuantParams(1.0f, 0.3f, 0.8f));
    layer.allocLayer();
    LayerData input({sizeof(float), {H,W,C}});
    input.allocData();
    auto in = data(H*W*C, 19);
    for (std::size_t i=0;i<in.size();++i) input.get<float>(i) = in[i];
    for (int bits : {32,8,4,2}) check(layer,input,bits,"conv");
    layer.freeLayer();
}

static void denseTest(const fs::path& dir, DenseLayer::ActivationType activation, const std::string& name) {
    constexpr std::size_t N = 37, M = 9; // intentionally not multiples of 32 or 8
    auto weight = dir / (name + "_weights.bin"), bias = dir / (name + "_bias.bin");
    binaryFile(weight, data(N*M,3));
    binaryFile(bias, data(M, 4));
    DenseLayer layer({sizeof(float), {N}}, {sizeof(float), {M}},
                     {sizeof(float), {N,M}, weight.string().c_str()},
                     {sizeof(float), {M}, bias.string().c_str()}, activation);
    layer.setQuantParams(quant::makeQuantParams(1.0f, 0.3f, 0.8f));
    layer.allocLayer();
    LayerData input({sizeof(float), {N}});
    input.allocData();
    auto in = data(N, 43);
    for (std::size_t i=0;i<N;++i) input.get<float>(i) = in[i];
    for (int bits : {32,8,4,2}) check(layer,input,bits,name);
    if (activation == DenseLayer::ActivationType::SOFTMAX) {
        float total = 0;
        for (std::size_t j=0;j<M;++j) total += layer.getOutputData().get<float>(j);
        if (std::fabs(total - 1.0f) > 1e-5f) throw std::runtime_error("Softmax not normalized");
    }
    layer.freeLayer();
}

static void poolTest() {
    MaxPoolingLayer layer({sizeof(float), {6,4,3}}, {sizeof(float), {3,2,3}},
                          {sizeof(float), {2,2}});
    layer.allocLayer();
    LayerData input({sizeof(float), {6,4,3}});
    input.allocData();
    auto in = data(6*4*3);
    for (std::size_t i=0;i<in.size();++i) input.get<float>(i)=in[i];
    check(layer,input,32,"pool");
    layer.freeLayer();
}

int main() {
    try {
        const fs::path dir = fs::temp_directory_path() / "lab6_synthetic_layers";
        fs::create_directories(dir);
        convTest(dir);
        denseTest(dir,DenseLayer::ActivationType::RELU,"dense-relu");
        denseTest(dir,DenseLayer::ActivationType::SOFTMAX,"dense-softmax");
        denseTest(dir,DenseLayer::ActivationType::NONE,"dense-none");
        poolTest();
        std::cout << "ALL SYNTHETIC LAYER TESTS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
