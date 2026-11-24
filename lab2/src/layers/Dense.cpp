#include "Dense.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {
// --- Begin Student Code ---

void DenseLayer::applyActivation(std::vector<fp32>& logits) const {
    switch (activationType) {
        case ActivationType::RELU:
            for (fp32& value : logits) {
                value = std::max(0.0f, value);
            }
            break;

        case ActivationType::SOFTMAX: {
            const fp32 maxLogit = *std::max_element(logits.begin(), logits.end());
            fp32 denom = 0.0f;

            for (fp32& value : logits) {
                value = std::exp(value - maxLogit);
                denom += value;
            }

            for (fp32& value : logits) {
                value /= denom;
            }
            break;
        }

        case ActivationType::NONE:
        default:
            break;
    }
}

// Dense layer: y = X * W + b
// Flatten is handled implicitly by reading the underlying data in row-major order.
// A feature map like (H, W, C) is treated as a 1D vector of length H*W*C before the multiply.
void DenseLayer::computeNaive(const LayerData& dataIn) const {
    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();

    const size_t wRows = weightParam.dims[0];
    const size_t wCols = weightParam.dims[1];

    // Basic sanity check; dense weights are usually organized as [in_features, out_features].
    if (inCount != wRows || outCount != wCols) {
        throw std::runtime_error("Dense layer weight shape does not match input/output size");
    }

    std::vector<fp32> logits(outCount, 0.0f);

    for (size_t j = 0; j < outCount; ++j) {
        fp32 sum = biasData.get<fp32>(j);

        for (size_t i = 0; i < inCount; ++i) {
            const size_t wIdx = i * outCount + j;
            sum += dataIn.get<fp32>(i) * weightData.get<fp32>(wIdx);
        }

        logits[j] = sum;
    }

    applyActivation(logits);

    for (size_t j = 0; j < outCount; ++j) {
        getOutputData().get<fp32>(j) = logits[j];
    }
}

// Compute the dense layer using threads
void DenseLayer::computeThreaded(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the dense layer using a tiled approach
void DenseLayer::computeTiled(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the dense layer using SIMD
void DenseLayer::computeSIMD(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}
}  // namespace ML
