#include <android/NeuralNetworks.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> loadFloats(const std::string& path, size_t expectedCount) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open " + path);
    std::vector<float> buf(expectedCount);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(expectedCount * sizeof(float)));
    if (!ifs) throw std::runtime_error("Short read in " + path);
    return buf;
}

struct QuantSpec {
    float ixMax;
    float ixAvg;
    float wxMax;
    float si() const { return 127.0f / std::max(ixAvg, std::fabs(ixMax - ixAvg)); }
    float sw() const { return 127.0f / wxMax; }
    float sb() const { return si() * sw(); }
    int8_t zi() const {
        float r = -std::round(ixAvg * si());
        return static_cast<int8_t>(std::clamp(r, -128.0f, 127.0f));
    }
};

std::vector<int8_t> quantizeWeightsConvOHWI(const std::vector<float>& hwio, size_t R, size_t S, size_t C, size_t M,
                                            float sw) {
    std::vector<int8_t> out(R * S * C * M);
    for (size_t r = 0; r < R; ++r)
        for (size_t s = 0; s < S; ++s)
            for (size_t c = 0; c < C; ++c)
                for (size_t m = 0; m < M; ++m) {
                    float w = hwio[((r * S + s) * C + c) * M + m];
                    int q = static_cast<int>(std::clamp(std::round(sw * w), -128.0f, 127.0f));
                    out[((m * R + r) * S + s) * C + c] = static_cast<int8_t>(q);
                }
    return out;
}

std::vector<int8_t> quantizeWeightsDenseOI(const std::vector<float>& io, size_t inCount, size_t outCount, float sw) {
    std::vector<int8_t> out(inCount * outCount);
    for (size_t i = 0; i < inCount; ++i)
        for (size_t j = 0; j < outCount; ++j) {
            float w = io[i * outCount + j];
            int q = static_cast<int>(std::clamp(std::round(sw * w), -128.0f, 127.0f));
            out[j * inCount + i] = static_cast<int8_t>(q);
        }
    return out;
}

std::vector<int32_t> quantizeBias(const std::vector<float>& bf, float sb) {
    std::vector<int32_t> out(bf.size());
    for (size_t i = 0; i < bf.size(); ++i) out[i] = static_cast<int32_t>(std::lround(sb * bf[i]));
    return out;
}

void checkNN(int rc, const char* what) {
    if (rc != ANEURALNETWORKS_NO_ERROR)
        throw std::runtime_error(std::string(what) + " failed with NNAPI error " + std::to_string(rc));
}

struct GraphBuilder {
    ANeuralNetworksModel* model = nullptr;
    uint32_t nextIdx = 0;
    std::vector<std::vector<int8_t>> i8Store;
    std::vector<std::vector<int32_t>> i32Store;
    std::vector<int32_t> scalars;
    std::vector<std::string> opNames;

    GraphBuilder() { checkNN(ANeuralNetworksModel_create(&model), "Model_create"); }
    ~GraphBuilder() {
        if (model) ANeuralNetworksModel_free(model);
    }

    uint32_t addQuantTensor(const std::vector<uint32_t>& dims, float scale, int32_t zp) {
        ANeuralNetworksOperandType t{};
        t.type = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED;
        t.dimensionCount = static_cast<uint32_t>(dims.size());
        t.dimensions = dims.data();
        t.scale = scale;
        t.zeroPoint = zp;
        checkNN(ANeuralNetworksModel_addOperand(model, &t), "addOperand(quant)");
        return nextIdx++;
    }

    uint32_t addConstWeights(const std::vector<uint32_t>& dims, const std::vector<int8_t>& w, float scale) {
        ANeuralNetworksOperandType t{};
        t.type = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED;
        t.dimensionCount = static_cast<uint32_t>(dims.size());
        t.dimensions = dims.data();
        t.scale = scale;
        t.zeroPoint = 0;
        checkNN(ANeuralNetworksModel_addOperand(model, &t), "addOperand(weights)");
        uint32_t idx = nextIdx++;
        i8Store.push_back(w);
        auto& dst = i8Store.back();
        checkNN(ANeuralNetworksModel_setOperandValue(model, idx, dst.data(), dst.size()), "setOperandValue(i8)");
        return idx;
    }

    uint32_t addConstBias(const std::vector<uint32_t>& dims, const std::vector<int32_t>& b, float scale) {
        ANeuralNetworksOperandType t{};
        t.type = ANEURALNETWORKS_TENSOR_INT32;
        t.dimensionCount = static_cast<uint32_t>(dims.size());
        t.dimensions = dims.data();
        t.scale = scale;
        t.zeroPoint = 0;
        checkNN(ANeuralNetworksModel_addOperand(model, &t), "addOperand(bias)");
        uint32_t idx = nextIdx++;
        i32Store.push_back(b);
        auto& dst = i32Store.back();
        checkNN(ANeuralNetworksModel_setOperandValue(model, idx, dst.data(), dst.size() * sizeof(int32_t)),
                "setOperandValue(i32)");
        return idx;
    }

    uint32_t addConstI32Vec(const std::vector<int32_t>& v) {
        uint32_t dim = static_cast<uint32_t>(v.size());
        ANeuralNetworksOperandType t{};
        t.type = ANEURALNETWORKS_TENSOR_INT32;
        t.dimensionCount = 1;
        t.dimensions = &dim;
        checkNN(ANeuralNetworksModel_addOperand(model, &t), "addOperand(shape)");
        uint32_t idx = nextIdx++;
        i32Store.push_back(v);
        auto& dst = i32Store.back();
        checkNN(ANeuralNetworksModel_setOperandValue(model, idx, dst.data(), dst.size() * sizeof(int32_t)),
                "setOperandValue(shape)");
        return idx;
    }

    uint32_t addScalarI32(int32_t val) {
        ANeuralNetworksOperandType t{};
        t.type = ANEURALNETWORKS_INT32;
        checkNN(ANeuralNetworksModel_addOperand(model, &t), "addOperand(scalar)");
        uint32_t idx = nextIdx++;
        scalars.push_back(val);
        checkNN(ANeuralNetworksModel_setOperandValue(model, idx, &scalars.back(), sizeof(int32_t)),
                "setOperandValue(scalar)");
        return idx;
    }

    void addOp(ANeuralNetworksOperationType op, const std::vector<uint32_t>& ins,
               const std::vector<uint32_t>& outs, const std::string& label) {
        checkNN(ANeuralNetworksModel_addOperation(model, op, static_cast<uint32_t>(ins.size()), ins.data(),
                                                  static_cast<uint32_t>(outs.size()), outs.data()),
                label.c_str());
        opNames.push_back(label);
    }
};

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string dataDir = (argc > 1) ? argv[1] : "./data";
        int runs = (argc > 2) ? std::atoi(argv[2]) : 100;

        uint32_t numDevices = 0;
        checkNN(ANeuralNetworks_getDeviceCount(&numDevices), "getDeviceCount");
        ANeuralNetworksDevice* tpuDev = nullptr;
        for (uint32_t i = 0; i < numDevices; ++i) {
            ANeuralNetworksDevice* d = nullptr;
            ANeuralNetworks_getDevice(i, &d);
            const char* name = nullptr;
            ANeuralNetworksDevice_getName(d, &name);
            if (name && std::string(name) == "google-edgetpu") {
                tpuDev = d;
                break;
            }
        }
        if (!tpuDev) throw std::runtime_error("google-edgetpu NNAPI device not found");

        const QuantSpec qConv1{1.00f, 0.44f, 0.30f};
        const QuantSpec qConv2{1.67f, 0.03f, 0.49f};
        const QuantSpec qConv3{4.17f, 0.05f, 0.69f};
        const QuantSpec qConv4{3.59f, 0.03f, 0.54f};
        const QuantSpec qConv5{3.62f, 0.07f, 0.54f};
        const QuantSpec qConv6{5.99f, 0.13f, 0.51f};
        const QuantSpec qDense1{9.14f, 0.16f, 0.56f};
        const QuantSpec qDense2{16.14f, 0.57f, 1.32f};

        GraphBuilder gb;
        uint32_t xIn = gb.addQuantTensor({1, 64, 64, 3}, 1.0f / qConv1.si(), qConv1.zi());

        auto addConv = [&](const std::string& name, uint32_t inId, size_t R, size_t S, size_t C, size_t M,
                           size_t outH, size_t outW, const QuantSpec& qThis, const QuantSpec& qNext,
                           const std::string& wFile, const std::string& bFile) -> uint32_t {
            auto wf = loadFloats(dataDir + "/model/" + wFile, R * S * C * M);
            auto bf = loadFloats(dataDir + "/model/" + bFile, M);
            uint32_t wId = gb.addConstWeights(
                {static_cast<uint32_t>(M), static_cast<uint32_t>(R), static_cast<uint32_t>(S), static_cast<uint32_t>(C)},
                quantizeWeightsConvOHWI(wf, R, S, C, M, qThis.sw()), 1.0f / qThis.sw());
            uint32_t bId = gb.addConstBias({static_cast<uint32_t>(M)}, quantizeBias(bf, qThis.sb()), 1.0f / qThis.sb());
            uint32_t p0 = gb.addScalarI32(0), p1 = gb.addScalarI32(0), p2 = gb.addScalarI32(0), p3 = gb.addScalarI32(0);
            uint32_t sw = gb.addScalarI32(1), sh = gb.addScalarI32(1);
            uint32_t act = gb.addScalarI32(ANEURALNETWORKS_FUSED_RELU);
            uint32_t outId = gb.addQuantTensor(
                {1, static_cast<uint32_t>(outH), static_cast<uint32_t>(outW), static_cast<uint32_t>(M)},
                1.0f / qNext.si(), qNext.zi());
            gb.addOp(ANEURALNETWORKS_CONV_2D, {inId, wId, bId, p0, p1, p2, p3, sw, sh, act}, {outId}, name);
            return outId;
        };

        auto addPool = [&](const std::string& name, uint32_t inId, size_t outH, size_t outW, size_t C,
                           const QuantSpec& qNext) -> uint32_t {
            uint32_t p0 = gb.addScalarI32(0), p1 = gb.addScalarI32(0), p2 = gb.addScalarI32(0), p3 = gb.addScalarI32(0);
            uint32_t sw = gb.addScalarI32(2), sh = gb.addScalarI32(2);
            uint32_t kw = gb.addScalarI32(2), kh = gb.addScalarI32(2);
            uint32_t act = gb.addScalarI32(ANEURALNETWORKS_FUSED_NONE);
            uint32_t outId = gb.addQuantTensor(
                {1, static_cast<uint32_t>(outH), static_cast<uint32_t>(outW), static_cast<uint32_t>(C)},
                1.0f / qNext.si(), qNext.zi());
            gb.addOp(ANEURALNETWORKS_MAX_POOL_2D, {inId, p0, p1, p2, p3, sw, sh, kw, kh, act}, {outId}, name);
            return outId;
        };

        uint32_t c1 = addConv("Conv1", xIn, 5, 5, 3, 32, 60, 60, qConv1, qConv2, "conv1_weights.bin", "conv1_biases.bin");
        uint32_t c2 = addConv("Conv2", c1, 5, 5, 32, 32, 56, 56, qConv2, qConv3, "conv2_weights.bin", "conv2_biases.bin");
        uint32_t m1 = addPool("MaxPool1", c2, 28, 28, 32, qConv3);
        uint32_t c3 = addConv("Conv3", m1, 3, 3, 32, 64, 26, 26, qConv3, qConv4, "conv3_weights.bin", "conv3_biases.bin");
        uint32_t c4 = addConv("Conv4", c3, 3, 3, 64, 64, 24, 24, qConv4, qConv5, "conv4_weights.bin", "conv4_biases.bin");
        uint32_t m2 = addPool("MaxPool2", c4, 12, 12, 64, qConv5);
        uint32_t c5 = addConv("Conv5", m2, 3, 3, 64, 64, 10, 10, qConv5, qConv6, "conv5_weights.bin", "conv5_biases.bin");
        uint32_t c6 = addConv("Conv6", c5, 3, 3, 64, 128, 8, 8, qConv6, qDense1, "conv6_weights.bin", "conv6_biases.bin");
        uint32_t m3 = addPool("MaxPool3", c6, 4, 4, 128, qDense1);

        uint32_t flatShape = gb.addConstI32Vec({1, 2048});
        uint32_t flat = gb.addQuantTensor({1, 2048}, 1.0f / qDense1.si(), qDense1.zi());
        gb.addOp(ANEURALNETWORKS_RESHAPE, {m3, flatShape}, {flat}, "Reshape");

        uint32_t d1w = gb.addConstWeights(
            {256, 2048},
            quantizeWeightsDenseOI(loadFloats(dataDir + "/model/dense1_weights.bin", 2048 * 256), 2048, 256, qDense1.sw()),
            1.0f / qDense1.sw());
        uint32_t d1b = gb.addConstBias({256}, quantizeBias(loadFloats(dataDir + "/model/dense1_biases.bin", 256), qDense1.sb()),
                                       1.0f / qDense1.sb());
        uint32_t d1Act = gb.addScalarI32(ANEURALNETWORKS_FUSED_RELU);
        uint32_t d1 = gb.addQuantTensor({1, 256}, 1.0f / qDense2.si(), qDense2.zi());
        gb.addOp(ANEURALNETWORKS_FULLY_CONNECTED, {flat, d1w, d1b, d1Act}, {d1}, "Dense1");

        uint32_t d2w = gb.addConstWeights(
            {200, 256},
            quantizeWeightsDenseOI(loadFloats(dataDir + "/model/dense2_weights.bin", 256 * 200), 256, 200, qDense2.sw()),
            1.0f / qDense2.sw());
        uint32_t d2b = gb.addConstBias({200}, quantizeBias(loadFloats(dataDir + "/model/dense2_biases.bin", 200), qDense2.sb()),
                                       1.0f / qDense2.sb());
        uint32_t d2Act = gb.addScalarI32(ANEURALNETWORKS_FUSED_NONE);
        uint32_t d2 = gb.addQuantTensor({1, 200}, 0.125f, 0);
        gb.addOp(ANEURALNETWORKS_FULLY_CONNECTED, {d1, d2w, d2b, d2Act}, {d2}, "Dense2");

        ANeuralNetworksOperandType betaT{};
        betaT.type = ANEURALNETWORKS_FLOAT32;
        checkNN(ANeuralNetworksModel_addOperand(gb.model, &betaT), "addOperand(beta)");
        uint32_t betaIdx = gb.nextIdx++;
        float beta = 1.0f;
        checkNN(ANeuralNetworksModel_setOperandValue(gb.model, betaIdx, &beta, sizeof(float)), "setOperandValue(beta)");
        uint32_t smOut = gb.addQuantTensor({1, 200}, 1.0f / 256.0f, -128);
        gb.addOp(ANEURALNETWORKS_SOFTMAX, {d2, betaIdx}, {smOut}, "Softmax");

        checkNN(ANeuralNetworksModel_identifyInputsAndOutputs(gb.model, 1, &xIn, 1, &smOut), "identifyIO");
        checkNN(ANeuralNetworksModel_finish(gb.model), "Model_finish");

        std::vector<uint8_t> supported(gb.opNames.size(), 0);
        checkNN(ANeuralNetworksModel_getSupportedOperationsForDevices(
                    gb.model, &tpuDev, 1, reinterpret_cast<bool*>(supported.data())),
                "getSupportedOperationsForDevices");
        for (size_t i = 0; i < gb.opNames.size(); ++i) {
            if (!supported[i]) throw std::runtime_error("Unsupported op on google-edgetpu: " + gb.opNames[i]);
        }

        ANeuralNetworksCompilation* comp = nullptr;
        checkNN(ANeuralNetworksCompilation_createForDevices(gb.model, &tpuDev, 1, &comp), "Compilation_createForDevices");
        checkNN(ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER), "setPreference");
        checkNN(ANeuralNetworksCompilation_finish(comp), "Compilation_finish");

        auto imgF = loadFloats(dataDir + "/image_0.bin", 64 * 64 * 3);
        std::vector<int8_t> imgI8(imgF.size());
        for (size_t i = 0; i < imgF.size(); ++i) {
            int q = static_cast<int>(std::clamp(std::round(qConv1.si() * imgF[i]) + qConv1.zi(), -128.0f, 127.0f));
            imgI8[i] = static_cast<int8_t>(q);
        }
        std::vector<int8_t> outI8(200);

        // 1. Standard compute with hardware timing
        auto runStd = [&](uint64_t* hwNs, uint64_t* drvNs) {
            ANeuralNetworksExecution* exec = nullptr;
            checkNN(ANeuralNetworksExecution_create(comp, &exec), "Execution_create");
            checkNN(ANeuralNetworksExecution_setInput(exec, 0, nullptr, imgI8.data(), imgI8.size()), "setInput");
            checkNN(ANeuralNetworksExecution_setOutput(exec, 0, nullptr, outI8.data(), outI8.size()), "setOutput");
            ANeuralNetworksExecution_setMeasureTiming(exec, true);
            checkNN(ANeuralNetworksExecution_compute(exec), "Execution_compute");
            if (hwNs) ANeuralNetworksExecution_getDuration(exec, ANEURALNETWORKS_DURATION_ON_HARDWARE, hwNs);
            if (drvNs) ANeuralNetworksExecution_getDuration(exec, ANEURALNETWORKS_DURATION_IN_DRIVER, drvNs);
            ANeuralNetworksExecution_free(exec);
        };

        runStd(nullptr, nullptr);
        double sumWall = 0.0, minWall = std::numeric_limits<double>::infinity();
        double sumHw = 0.0, minHw = std::numeric_limits<double>::infinity();
        double sumDrv = 0.0;
        int hwValid = 0, drvValid = 0;
        for (int n = 0; n < runs; ++n) {
            uint64_t hwNs = UINT64_MAX, drvNs = UINT64_MAX;
            auto t0 = std::chrono::steady_clock::now();
            runStd(&hwNs, &drvNs);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            sumWall += ms;
            minWall = std::min(minWall, ms);
            if (hwNs != UINT64_MAX) {
                double hms = hwNs * 1e-6;
                sumHw += hms;
                minHw = std::min(minHw, hms);
                ++hwValid;
            }
            if (drvNs != UINT64_MAX) {
                sumDrv += drvNs * 1e-6;
                ++drvValid;
            }
        }
        std::cout << std::fixed << std::setprecision(4)
                  << "TPU standard: wall mean=" << (sumWall / runs) << " ms (min " << minWall << " ms)";
        if (hwValid) std::cout << ", on-hardware mean=" << (sumHw / hwValid) << " ms (min " << minHw << " ms)";
        if (drvValid) std::cout << ", in-driver mean=" << (sumDrv / drvValid) << " ms";
        std::cout << "\n";

        // 2. Burst execution (FMQ)
        ANeuralNetworksBurst* burst = nullptr;
        if (ANeuralNetworksBurst_create(comp, &burst) == ANEURALNETWORKS_NO_ERROR) {
            auto runBurst = [&]() {
                ANeuralNetworksExecution* exec = nullptr;
                checkNN(ANeuralNetworksExecution_create(comp, &exec), "Execution_create");
                checkNN(ANeuralNetworksExecution_setInput(exec, 0, nullptr, imgI8.data(), imgI8.size()), "setInput");
                checkNN(ANeuralNetworksExecution_setOutput(exec, 0, nullptr, outI8.data(), outI8.size()), "setOutput");
                checkNN(ANeuralNetworksExecution_burstCompute(exec, burst), "burstCompute");
                ANeuralNetworksExecution_free(exec);
            };
            runBurst();
            double bSum = 0.0, bMin = std::numeric_limits<double>::infinity();
            for (int n = 0; n < runs; ++n) {
                auto t0 = std::chrono::steady_clock::now();
                runBurst();
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                bSum += ms;
                bMin = std::min(bMin, ms);
            }
            std::cout << "TPU burst:    wall mean=" << (bSum / runs) << " ms (min " << bMin << " ms)\n";
            ANeuralNetworksBurst_free(burst);
        }

        std::vector<float> probs(200);
        for (int i = 0; i < 200; ++i) probs[i] = (static_cast<int>(outI8[i]) + 128) / 256.0f;
        auto bestIt = std::max_element(probs.begin(), probs.end());
        std::cout << "Top-1 class=" << std::distance(probs.begin(), bestIt) << " prob=" << *bestIt << "\n";

        ANeuralNetworksCompilation_free(comp);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
