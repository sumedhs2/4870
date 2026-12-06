#include "Dense.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"
#include "../MacDriver.h"
#include "../Parallel.h"

namespace ML {
// --- Begin Student Code ---

namespace {

struct DenseCache {
    int bits = 0;
    size_t inCount = 0, outCount = 0;
    std::array<float, 4> fingerprint{}; // static weight/bias identity
    float Si = 0.0f, invSb = 0.0f;
    int8_t zi = 0;
    std::vector<int8_t> wq;
    std::vector<int32_t> bq;
    std::vector<int8_t> wT;
    std::vector<int32_t> biasFold;  // for signed activation input
    std::vector<int32_t> biasUnsigned; // for VNNI unsigned activation input
    bool simd = false;
};

template <class QP>
bool denseCacheMatches(const DenseCache& c, int bits, const QP& qp, size_t inCount, size_t outCount,
                      const std::array<float, 4>& fingerprint, bool wantSimd) {
    if (c.bits != bits || c.inCount != inCount || c.outCount != outCount || c.fingerprint != fingerprint) return false;
    if (bits < 32) {
        if (c.Si != quant::computeSi(qp.IxMax, qp.IxAvg) || c.invSb != 1.0f / quant::computeSb(quant::computeSi(qp.IxMax, qp.IxAvg), quant::computeSw(qp.WxMax)))
            return false;
        if (wantSimd && !c.simd) return false;
    }
    return true;
}

template <class WD, class BD, class QP>
std::shared_ptr<const DenseCache> getDenseCache(const void* key, const WD& weights, const BD& bias,
                                               size_t inCount, size_t outCount, const QP& qp, int bits,
                                               bool wantSimd) {
#if !defined(ZEDBOARD)
    static std::mutex mtx;
    std::lock_guard<std::mutex> lk(mtx);
#endif
    static std::unordered_map<const void*, std::shared_ptr<const DenseCache>> cache;

    const size_t total = inCount * outCount;

    const std::array<float, 4> fingerprint = {
        weights.template get<fp32>(0), weights.template get<fp32>(total - 1),
        bias.template get<fp32>(0), bias.template get<fp32>(outCount - 1)};
    auto& slot = cache[key];

    if (slot && denseCacheMatches(*slot, bits, qp, inCount, outCount, fingerprint, wantSimd))
        return slot;

    auto c = std::make_shared<DenseCache>();
    c->bits = bits;
    c->inCount = inCount;
    c->outCount = outCount;
    c->fingerprint = fingerprint;

    if (bits >= 32) {
        slot = c;
        return slot;
    }

    const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
    const float Sw = quant::computeSw(qp.WxMax);
    const float Sb = quant::computeSb(Si, Sw);
    c->Si = Si;
    c->invSb = 1.0f / Sb;
    c->zi = quant::quantizezi(qp.IxAvg, Si);

    c->wq.resize(total);
    for (size_t i = 0; i < total; ++i) c->wq[i] = quant::quantizewx(Sw, weights.template get<fp32>(i));
    c->bq.resize(outCount);
    for (size_t j = 0; j < outCount; ++j) c->bq[j] = quant::quantizebx(Sb, bias.template get<fp32>(j));

    if (wantSimd) {
        c->wT.assign(outCount * inCount, 0);
        c->biasFold.assign(outCount, 0);
        c->biasUnsigned.assign(outCount, 0);
        for (size_t j = 0; j < outCount; ++j) {
            int32_t sumW = 0;
            for (size_t i = 0; i < inCount; ++i) {
                const int8_t w = c->wq[i * outCount + j];
                c->wT[j * inCount + i] = w;
                sumW += w;
            }
            c->biasFold[j] = c->bq[j] - static_cast<int32_t>(c->zi) * sumW;
            c->biasUnsigned[j] = c->bq[j] - (static_cast<int32_t>(c->zi) + 128) * sumW;
        }
        c->simd = true;
    }

    slot = c;
    return slot;
}

}  // namespace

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
    const quant::QuantParams& qp = getQuantParams();

    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();

    const size_t wRows = weightParam.dims[0];
    const size_t wCols = weightParam.dims[1];

    // Basic sanity check; dense weights are usually organized as [in_features, out_features].
    if (inCount != wRows || outCount != wCols) {
        throw std::runtime_error("Dense layer weight shape does not match input/output size");
    }

    std::vector<fp32> logits(outCount, 0.0f);

    if (quant::getBits() >= 32) {
    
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
    
        return;
    }

    const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
    const float Sw = quant::computeSw(qp.WxMax);
    const float Sb = quant::computeSb(Si, Sw);
    const int8_t zi = quant::quantizezi(qp.IxAvg, Si);
    const float invSb = 1.0f / Sb;

    // Quantize once, up front, instead of inside the loops
    std::vector<int8_t> xq(inCount);
    for (size_t i = 0; i < inCount; ++i) {
        xq[i] = quant::quantizeix(Si, dataIn.get<fp32>(i), zi);
    }

    std::vector<int8_t> wq(inCount * outCount);
    for (size_t i = 0; i < wq.size(); ++i) {
        wq[i] = quant::quantizewx(Sw, weightData.get<fp32>(i));
    }

    std::vector<int32_t> bq(outCount);
    for (size_t j = 0; j < outCount; ++j) {
        bq[j] = quant::quantizebx(Sb, biasData.get<fp32>(j));
    }

    for (size_t j = 0; j < outCount; ++j) {
        int32_t sum = 0;  // integer accumulator (the fp32 bias was being added on top of bq)

        for (size_t i = 0; i < inCount; ++i) {
            const size_t wIdx = i * outCount + j;

            const int32_t xc = static_cast<int32_t>(xq[i]) - static_cast<int32_t>(zi);
            sum += xc * static_cast<int32_t>(wq[wIdx]);
        }

        sum += bq[j]; 

        // Dequantize back to fp32
        logits[j] = static_cast<fp32>(sum) * invSb;
    }

    applyActivation(logits);

    for (size_t j = 0; j < outCount; ++j) {
        getOutputData().get<fp32>(j) = logits[j];
    }
}

// Compute the dense layer using threads
void DenseLayer::computeThreaded(const LayerData& dataIn) const {
    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();
    if (inCount != weightParam.dims[0] || outCount != weightParam.dims[1])
        throw std::runtime_error("Dense layer weight shape does not match input/output size");

    std::vector<fp32> logits(outCount);
    if (quant::getBits() >= 32) {
        parallelFor(outCount, 32, [&](size_t begin, size_t end) {
            for (size_t j = begin; j < end; ++j) {
                fp32 sum = biasData.get<fp32>(j);
                for (size_t i = 0; i < inCount; ++i)
                    sum += dataIn.get<fp32>(i) * weightData.get<fp32>(i * outCount + j);
                logits[j] = sum;
            }
        });
    } else {
        const auto qc = getDenseCache(this, weightData, biasData, inCount, outCount,
                                      getQuantParams(), quant::getBits(), false);
        std::vector<int8_t> input(inCount);
        parallelFor(inCount, 1 << 15, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i)
                input[i] = quant::quantizeix(qc->Si, dataIn.get<fp32>(i), qc->zi);
        });
        parallelFor(outCount, 32, [&](size_t begin, size_t end) {
            for (size_t j = begin; j < end; ++j) {
                int32_t sum = qc->bq[j];
                for (size_t i = 0; i < inCount; ++i) {
                    const int32_t x = static_cast<int32_t>(input[i]) - qc->zi;
                    sum += x * static_cast<int32_t>(qc->wq[i * outCount + j]);
                }
                logits[j] = static_cast<float>(sum) * qc->invSb;
            }
        });
    }
    applyActivation(logits);
    for (size_t j = 0; j < outCount; ++j) getOutputData().get<fp32>(j) = logits[j];
}

// Compute the dense layer using a tiled approach
void DenseLayer::computeTiled(const LayerData& dataIn) const {
    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();
    const size_t wRows = weightParam.dims[0];
    const size_t wCols = weightParam.dims[1];

    if (inCount != wRows || outCount != wCols) {
        throw std::runtime_error("Dense layer weight shape does not match input/output size");
    }

    constexpr size_t tileIn = 64;
    constexpr size_t tileOut = 64;
    std::vector<fp32> logits(outCount, 0.0f);

    if (quant::getBits() >= 32) {
        for (size_t j0 = 0; j0 < outCount; j0 += tileOut) {
            const size_t jEnd = std::min(outCount, j0 + tileOut);
            for (size_t i0 = 0; i0 < inCount; i0 += tileIn) {
                const size_t iEnd = std::min(inCount, i0 + tileIn);
                for (size_t i = i0; i < iEnd; ++i) {
                    const fp32 x = dataIn.get<fp32>(i);
                    for (size_t j = j0; j < jEnd; ++j) {
                        logits[j] += x * weightData.get<fp32>(i * outCount + j);
                    }
                }
            }
        }

        for (size_t j = 0; j < outCount; ++j) {
            logits[j] += biasData.get<fp32>(j);
        }

        applyActivation(logits);
        for (size_t j = 0; j < outCount; ++j) {
            getOutputData().get<fp32>(j) = logits[j];
        }
        return;
    }

    const quant::QuantParams& qp = getQuantParams();
    const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
    const float Sw = quant::computeSw(qp.WxMax);
    const float Sb = quant::computeSb(Si, Sw);
    const float invSb = 1.0f / Sb;
    const int8_t zi = quant::quantizezi(qp.IxAvg, Si);

    std::vector<int8_t> xq(inCount);
    for (size_t i = 0; i < inCount; ++i) {
        xq[i] = quant::quantizeix(Si, dataIn.get<fp32>(i), zi);
    }

    std::vector<int8_t> wq(inCount * outCount);
    for (size_t i = 0; i < wq.size(); ++i) {
        wq[i] = quant::quantizewx(Sw, weightData.get<fp32>(i));
    }

    std::vector<int32_t> bq(outCount);
    for (size_t j = 0; j < outCount; ++j) {
        bq[j] = quant::quantizebx(Sb, biasData.get<fp32>(j));
    }

    // Integer accumulation is required for bit-exact agreement with the int8 baseline.
    std::vector<int32_t> sums(bq.begin(), bq.end());
    for (size_t j0 = 0; j0 < outCount; j0 += tileOut) {
        const size_t jEnd = std::min(outCount, j0 + tileOut);
        for (size_t i0 = 0; i0 < inCount; i0 += tileIn) {
            const size_t iEnd = std::min(inCount, i0 + tileIn);
            for (size_t i = i0; i < iEnd; ++i) {
                const int32_t x = static_cast<int32_t>(xq[i]) - zi;
                for (size_t j = j0; j < jEnd; ++j)
                    sums[j] += x * static_cast<int32_t>(wq[i * outCount + j]);
            }
        }
    }
    for (size_t j = 0; j < outCount; ++j)
        logits[j] = static_cast<float>(sums[j]) * invSb;

    applyActivation(logits);
    for (size_t j = 0; j < outCount; ++j) {
        getOutputData().get<fp32>(j) = logits[j];
    }
}

// Compute the dense layer using SIMD
void DenseLayer::computeSIMD(const LayerData& dataIn) const {
#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) && \
    defined(__AVX2__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
    // VNNI dot product: unsigned uint8 activations multiplied by signed int8 weights.
    // Shift signed activation x to (x+128) and compensate in the folded bias.
    if (quant::getBits() >= 32) {
        computeTiled(dataIn);
        return;
    }

    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();
    if (inCount != weightParam.dims[0] || outCount != weightParam.dims[1])
        throw std::runtime_error("Dense layer weight shape does not match input/output size");

    const auto qc = getDenseCache(this, weightData, biasData, inCount, outCount,
                                  getQuantParams(), quant::getBits(), true);
    std::vector<uint8_t> input(inCount);
    for (size_t i = 0; i < inCount; ++i) {
        const int8_t signedX = quant::quantizeix(qc->Si, dataIn.get<fp32>(i), qc->zi);
        input[i] = static_cast<uint8_t>(signedX) ^ 0x80u;
    }

    std::vector<fp32> logits(outCount);
    parallelFor(outCount, 16, [&](size_t begin, size_t end) {
        for (size_t j = begin; j < end; ++j) {
            __m256i acc = _mm256_setzero_si256();
            const int8_t* weights = qc->wT.data() + j * inCount;
            for (size_t i = 0; i < inCount; i += 32) {
                // Scratch buffers avoid out-of-bounds reads and unaligned-load assumptions.
                alignas(32) uint8_t xbuf[32] = {};
                alignas(32) int8_t wbuf[32] = {};
                const size_t count = std::min<size_t>(32, inCount - i);
                std::memcpy(xbuf, input.data() + i, count);
                std::memcpy(wbuf, weights + i, count);
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xbuf));
                const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wbuf));
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                acc = _mm256_dpbusd_epi32(acc, x, w);
#else
                acc = _mm256_dpbusd_avx_epi32(acc, x, w);
#endif
            }
            alignas(32) int32_t lanes[8];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), acc);
            int32_t sum = qc->biasUnsigned[j];
            for (int32_t v : lanes) sum += v;
            logits[j] = static_cast<float>(sum) * qc->invSb;
        }
    });
    applyActivation(logits);
    for (size_t j = 0; j < outCount; ++j)
        getOutputData().get<fp32>(j) = logits[j];
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (quant::getBits() >= 32) {
        computeTiled(dataIn);
        return;
    }

    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();
    if (inCount != weightParam.dims[0] || outCount != weightParam.dims[1])
        throw std::runtime_error("Dense layer weight shape does not match input/output size");

    const auto qc = getDenseCache(this, weightData, biasData, inCount, outCount,
                                  getQuantParams(), quant::getBits(), true);
    std::vector<int8_t> input(inCount);
    for (size_t i = 0; i < inCount; ++i)
        input[i] = quant::quantizeix(qc->Si, dataIn.get<fp32>(i), qc->zi);

    std::vector<fp32> logits(outCount);
    parallelFor(outCount, 16, [&](size_t begin, size_t end) {
        for (size_t j = begin; j < end; ++j) {
            int32x4_t acc = vdupq_n_s32(0);
            const int8_t* weights = qc->wT.data() + j * inCount;
            size_t i = 0;
            for (; i + 16 <= inCount; i += 16) {
                const int8x16_t x = vld1q_s8(input.data() + i);
                const int8x16_t w = vld1q_s8(weights + i);
                acc = vdotq_s32(acc, x, w);
            }
            if (i < inCount) {
                alignas(16) int8_t xbuf[16] = {};
                alignas(16) int8_t wbuf[16] = {};
                const size_t count = inCount - i;
                std::memcpy(xbuf, input.data() + i, count);
                std::memcpy(wbuf, weights + i, count);
                acc = vdotq_s32(acc, vld1q_s8(xbuf), vld1q_s8(wbuf));
            }
            const int32_t sum = qc->biasFold[j] + vaddvq_s32(acc);
            logits[j] = static_cast<float>(sum) * qc->invSb;
        }
    });
    applyActivation(logits);
    for (size_t j = 0; j < outCount; ++j)
        getOutputData().get<fp32>(j) = logits[j];
#else
    // No VNNI/DotProd on this target. The tiled path is portable and preserves softmax.
    computeTiled(dataIn);
#endif
}

// Dense layer with every multiply-accumulate done on the MAC (softmax/ReLU stay in fp32 on the ARM core).
void DenseLayer::computeAccelerated(const LayerData& dataIn) const {
    if (quant::getBits() >= 32) {
        computeNaive(dataIn);
        return;
    }
    mac::setPrecision(quant::getBits());

    const quant::QuantParams& qp = getQuantParams();
    const size_t inCount = dataIn.getParams().flat_count();
    const size_t outCount = getOutputParams().flat_count();

    if (inCount != weightParam.dims[0] || outCount != weightParam.dims[1]) {
        throw std::runtime_error("Dense layer weight shape does not match input/output size");
    }

    if (!accel.matches(quant::getBits(), qp)) {
        const float Si = quant::computeSi(qp.IxMax, qp.IxAvg);
        const float Sw = quant::computeSw(qp.WxMax);
        const float Sb = quant::computeSb(Si, Sw);
        accel.Si = Si;
        accel.invSb = 1.0f / Sb;
        accel.zi = quant::quantizezi(qp.IxAvg, Si);
        accel.n = inCount;
        accel.M = outCount;
        accel.wT.assign(outCount * inCount, 0);
        accel.bias.assign(outCount, 0);
        for (size_t j = 0; j < outCount; ++j) {
            int32_t sumW = 0;
            for (size_t i = 0; i < inCount; ++i) {
                const int8_t w = quant::quantizewx(Sw, weightData.get<fp32>(i * outCount + j));
                accel.wT[j * inCount + i] = w;
                sumW += w;
            }
            accel.bias[j] = quant::quantizebx(Sb, biasData.get<fp32>(j)) - static_cast<int32_t>(accel.zi) * sumW;
        }
        accel.bits = quant::getBits();
        accel.qp = qp;
        accel.valid = true;
    }

    std::vector<int8_t> xq(inCount);
    for (size_t i = 0; i < inCount; ++i) xq[i] = quant::quantizeix(accel.Si, dataIn.get<fp32>(i), accel.zi);

    std::vector<fp32> logits(outCount, 0.0f);
    for (size_t j = 0; j < outCount; ++j) {
        const int32_t sum = mac::dot(&accel.wT[j * inCount], xq.data(), inCount) + accel.bias[j];
        logits[j] = static_cast<fp32>(sum) * accel.invSb;
    }

    applyActivation(logits);
    for (size_t j = 0; j < outCount; ++j) getOutputData().get<fp32>(j) = logits[j];
}
}  // namespace ML
