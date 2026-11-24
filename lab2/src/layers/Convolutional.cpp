#include "Convolutional.h"

#include <iostream>

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {
// --- Begin Student Code ---

// Compute the convolution for the layer data
void ConvolutionalLayer::computeNaive(const LayerData& dataIn) const {

    const auto& inDims = dataIn.getParams().dims;        // H, W, C
    const auto& outDims = getOutputParams().dims;       // outH, outW, M
    const auto& wDims = weightData.getParams().dims;    // R, S, C, M

    const size_t H = inDims[0];
    const size_t W = inDims[1];
    const size_t C = inDims[2];

    const size_t outH = outDims[0];
    const size_t outW = outDims[1];
    const size_t M = outDims[2];

    const size_t R = wDims[0];
    const size_t S = wDims[1];

    for (size_t p = 0; p < outH; ++p) {
        for (size_t q = 0; q < outW; ++q) {
            for (size_t m = 0; m < M; ++m) {
                fp32 sum = 0.0f;

                for (size_t c = 0; c < C; ++c) {
                    for (size_t r = 0; r < R; ++r) {
                        for (size_t s = 0; s < S; ++s) {
                            const size_t y = p + r;
                            const size_t x = q + s;

                            if (y < H && x < W) {
                                const size_t inIdx = ((y * W + x) * C + c);
                                const size_t wIdx = (((r * S + s) * C + c) * M + m);

                                sum += dataIn.get<fp32>(inIdx) * weightData.get<fp32>(wIdx);
                            }
                        }
                    }
                }

                const size_t outIdx = ((p * outW + q) * M + m);
                fp32 val = sum + biasData.get<fp32>(m);
                // Apply ReLU activation
                if (val < 0.0f) val = 0.0f;
                getOutputData().get<fp32>(outIdx) = val;
            }
        }
    }

}

// Compute the convolution using threads
void ConvolutionalLayer::computeThreaded(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using a tiled approach
void ConvolutionalLayer::computeTiled(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using SIMD
void ConvolutionalLayer::computeSIMD(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}
}  // namespace ML
