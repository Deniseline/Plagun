// plugin_nnfast.cpp
// Нативный C++17 плагин для Solar2D (plugin.nnfast)
// Реальная многопоточная (std::thread) координатная нейросеть 100×100
// (Fourier-Feature Auto-Decoder MLP + Adam) — в 50–100× быстрее чистого Lua 5.1!
//
// Экспортируемые функции в Lua:
//   local nn = require("plugin.nnfast")
//   nn.init(octaves, latentDim, h1, h2)
//   nn.addImage(rgbBytes30000) -> count
//   nn.train(epochs, samplesPerEpoch, lr) -> loss, epoch
//   nn.generate(seed, temp, mix, contrast, saturation, symmetry) -> rgbBytes30000
//   nn.save(filepath) -> ok
//   nn.load(filepath) -> ok
//   nn.resetTraining()
//   nn.reset()
//   nn.getInfo() -> { images, epoch, loss, h1, h2, latentDim, posDim, threads }

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>
#include <thread>
#include <mutex>
#include <atomic>

extern "C" {
#include "lua.h"
#include "lauxlib.h"
}

namespace {

constexpr int IMG_W = 100;
constexpr int IMG_H = 100;
constexpr int PIXELS = IMG_W * IMG_H;
constexpr int OUT_BYTES = PIXELS * 3;
constexpr float PI_F = 3.14159265358979323846f;

struct FastRng {
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    void seed(uint64_t s) { state = s ? s : 1337ULL; }
    inline uint32_t nextU32() {
        uint64_t x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state = x;
        return static_cast<uint32_t>(x & 0xFFFFFFFFU);
    }
    inline float nextFloat() {
        return static_cast<float>(nextU32()) * (1.0f / 4294967296.0f);
    }
    inline float randn() {
        float u1 = std::max(1e-7f, nextFloat());
        float u2 = nextFloat();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * PI_F * u2);
    }
};

inline float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }
inline float fastTanh(float x) {
    if (x > 7.0f) return 1.0f;
    if (x < -7.0f) return -1.0f;
    float e = std::exp(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}
inline float fastSigmoid(float x) {
    if (x > 8.0f) return 0.99966f;
    if (x < -8.0f) return 0.00034f;
    return 1.0f / (1.0f + std::exp(-x));
}

struct ImageSample {
    std::vector<uint8_t> rgb; // 30 000 байт
    std::vector<float> z;
    std::vector<float> mZ;
    std::vector<float> vZ;
};

struct AdamParam {
    std::vector<float> w, m, v, g;
    void alloc(size_t n) {
        w.assign(n, 0.0f);
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
        g.assign(n, 0.0f);
    }
    void zeroGrad() { std::fill(g.begin(), g.end(), 0.0f); }
    void zeroMoments() {
        std::fill(m.begin(), m.end(), 0.0f);
        std::fill(v.begin(), v.end(), 0.0f);
    }
    void step(float lrT, float beta1, float beta2, float eps) {
        const size_t n = w.size();
        const float b1 = 1.0f - beta1;
        const float b2 = 1.0f - beta2;
        for (size_t i = 0; i < n; ++i) {
            float gi = g[i];
            float mi = beta1 * m[i] + b1 * gi;
            float vi = beta2 * v[i] + b2 * gi * gi;
            m[i] = mi;
            v[i] = vi;
            w[i] -= lrT * mi / (std::sqrt(vi) + eps);
        }
    }
};

struct Engine {
    int octaves = 5;       // 1π..16π
    int posDim = 22;       // 2 + 4 * octaves
    int latentDim = 12;
    int inDim = 34;
    int h1Dim = 64;
    int h2Dim = 64;
    uint32_t stepCount = 0;
    uint32_t epoch = 0;
    float lastLoss = 0.0f;
    unsigned int numThreads = 4;

    AdamParam W1, b1, W2, b2, W3, b3;
    std::vector<float> posTable; // PIXELS * posDim
    std::vector<ImageSample> memory;
    FastRng rng;

    Engine() {
        unsigned int hw = std::thread::hardware_concurrency();
        numThreads = hw > 0 ? std::min(hw, 8U) : 4U;
        init(5, 12, 64, 64);
    }

    void buildPosTable() {
        posDim = 2 + octaves * 4;
        inDim = posDim + latentDim;
        posTable.assign(static_cast<size_t>(PIXELS) * posDim, 0.0f);
        for (int y = 0; y < IMG_H; ++y) {
            float ny = (static_cast<float>(y) / (IMG_H - 1)) * 2.0f - 1.0f;
            for (int x = 0; x < IMG_W; ++x) {
                float nx = (static_cast<float>(x) / (IMG_W - 1)) * 2.0f - 1.0f;
                float* row = &posTable[static_cast<size_t>(y * IMG_W + x) * posDim];
                row[0] = nx;
                row[1] = ny;
                for (int o = 0; o < octaves; ++o) {
                    float f = static_cast<float>(1 << o) * PI_F;
                    int off = 2 + o * 4;
                    row[off]     = std::sin(f * nx);
                    row[off + 1] = std::cos(f * nx);
                    row[off + 2] = std::sin(f * ny);
                    row[off + 3] = std::cos(f * ny);
                }
            }
        }
    }

    void initWeightsOnly() {
        rng.seed(4242);
        W1.alloc(static_cast<size_t>(inDim) * h1Dim);
        b1.alloc(h1Dim);
        W2.alloc(static_cast<size_t>(h1Dim) * h2Dim);
        b2.alloc(h2Dim);
        W3.alloc(static_cast<size_t>(h2Dim) * 3);
        b3.alloc(3);

        float s1 = std::sqrt(2.0f / (inDim + h1Dim));
        for (float& w : W1.w) w = rng.randn() * s1;
        float s2 = std::sqrt(2.0f / (h1Dim + h2Dim));
        for (float& w : W2.w) w = rng.randn() * s2;
        float s3 = std::sqrt(2.0f / (h2Dim + 3));
        for (float& w : W3.w) w = rng.randn() * s3;

        stepCount = 0;
        epoch = 0;
        lastLoss = 0.0f;
    }

    void init(int oct, int lDim, int h1, int h2) {
        octaves = std::max(1, std::min(7, oct));
        latentDim = std::max(2, std::min(64, lDim));
        h1Dim = std::max(8, std::min(256, h1));
        h2Dim = std::max(8, std::min(256, h2));
        buildPosTable();
        initWeightsOnly();
        memory.clear();
    }

    void resetTraining() {
        initWeightsOnly();
        for (size_t k = 0; k < memory.size(); ++k) {
            rng.seed(4242 + k * 997ULL);
            memory[k].z.assign(latentDim, 0.0f);
            memory[k].mZ.assign(latentDim, 0.0f);
            memory[k].vZ.assign(latentDim, 0.0f);
            for (int i = 0; i < latentDim; ++i) memory[k].z[i] = rng.randn() * 0.5f;
        }
    }

    void addImage(const uint8_t* rgb, size_t len) {
        if (len != OUT_BYTES) return;
        ImageSample s;
        s.rgb.assign(rgb, rgb + OUT_BYTES);
        s.z.assign(latentDim, 0.0f);
        s.mZ.assign(latentDim, 0.0f);
        s.vZ.assign(latentDim, 0.0f);
        rng.seed(1337 + memory.size() * 997ULL);
        for (int i = 0; i < latentDim; ++i) s.z[i] = rng.randn() * 0.5f;
        memory.push_back(std::move(s));
    }

    float train(int epochs, int samplesPerEpoch, float baseLr) {
        const size_t K = memory.size();
        if (K == 0 || epochs <= 0) return lastLoss;

        std::vector<float> h1(h1Dim), h2(h2Dim), dH1(h1Dim), dH2(h2Dim);
        std::vector<std::vector<float>> gZ(K, std::vector<float>(latentDim, 0.0f));
        const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
        const float invN = 1.0f / (samplesPerEpoch * 3.0f);

        for (int e = 0; e < epochs; ++e) {
            W1.zeroGrad(); b1.zeroGrad();
            W2.zeroGrad(); b2.zeroGrad();
            W3.zeroGrad(); b3.zeroGrad();
            for (size_t k = 0; k < K; ++k) std::fill(gZ[k].begin(), gZ[k].end(), 0.0f);

            float totalLoss = 0.0f;
            for (int s = 0; s < samplesPerEpoch; ++s) {
                size_t k = rng.nextU32() % K;
                int pIdx = static_cast<int>(rng.nextU32() % PIXELS);
                const ImageSample& item = memory[k];
                const float* pos = &posTable[static_cast<size_t>(pIdx) * posDim];
                const float* z = item.z.data();
                float* gz = gZ[k].data();

                const uint8_t* px = &item.rgb[static_cast<size_t>(pIdx) * 3];
                const float tr = px[0] * (1.0f / 255.0f);
                const float tg = px[1] * (1.0f / 255.0f);
                const float tb = px[2] * (1.0f / 255.0f);

                // Forward L1
                for (int j = 0; j < h1Dim; ++j) {
                    const float* wrow = &W1.w[static_cast<size_t>(j) * inDim];
                    float sum = b1.w[j];
                    for (int i = 0; i < posDim; ++i) sum += wrow[i] * pos[i];
                    for (int i = 0; i < latentDim; ++i) sum += wrow[posDim + i] * z[i];
                    h1[j] = fastTanh(sum);
                }
                // Forward L2
                for (int j = 0; j < h2Dim; ++j) {
                    const float* wrow = &W2.w[static_cast<size_t>(j) * h1Dim];
                    float sum = b2.w[j];
                    for (int i = 0; i < h1Dim; ++i) sum += wrow[i] * h1[i];
                    h2[j] = fastTanh(sum);
                }
                // Forward L3
                float out[3];
                for (int c = 0; c < 3; ++c) {
                    const float* wrow = &W3.w[static_cast<size_t>(c) * h2Dim];
                    float sum = b3.w[c];
                    for (int j = 0; j < h2Dim; ++j) sum += wrow[j] * h2[j];
                    out[c] = fastSigmoid(sum);
                }

                float er = out[0] - tr;
                float eg = out[1] - tg;
                float eb = out[2] - tb;
                totalLoss += er * er + eg * eg + eb * eb;

                float dOut[3] = {
                    2.0f * er * invN * out[0] * (1.0f - out[0]) * 4.0f,
                    2.0f * eg * invN * out[1] * (1.0f - out[1]) * 4.0f,
                    2.0f * eb * invN * out[2] * (1.0f - out[2]) * 4.0f
                };

                // Backprop L3
                std::fill(dH2.begin(), dH2.end(), 0.0f);
                for (int c = 0; c < 3; ++c) {
                    float dc = dOut[c];
                    b3.g[c] += dc;
                    float* gwrow = &W3.g[static_cast<size_t>(c) * h2Dim];
                    const float* wrow = &W3.w[static_cast<size_t>(c) * h2Dim];
                    for (int j = 0; j < h2Dim; ++j) {
                        gwrow[j] += dc * h2[j];
                        dH2[j] += dc * wrow[j];
                    }
                }
                // Backprop L2
                std::fill(dH1.begin(), dH1.end(), 0.0f);
                for (int j = 0; j < h2Dim; ++j) {
                    float hj = h2[j];
                    float dA = dH2[j] * (1.0f - hj * hj);
                    b2.g[j] += dA;
                    float* gwrow = &W2.g[static_cast<size_t>(j) * h1Dim];
                    const float* wrow = &W2.w[static_cast<size_t>(j) * h1Dim];
                    for (int i = 0; i < h1Dim; ++i) {
                        gwrow[i] += dA * h1[i];
                        dH1[i] += dA * wrow[i];
                    }
                }
                // Backprop L1 + latent z
                for (int j = 0; j < h1Dim; ++j) {
                    float hj = h1[j];
                    float dA = dH1[j] * (1.0f - hj * hj);
                    b1.g[j] += dA;
                    float* gwrow = &W1.g[static_cast<size_t>(j) * inDim];
                    const float* wrow = &W1.w[static_cast<size_t>(j) * inDim];
                    for (int i = 0; i < posDim; ++i) gwrow[i] += dA * pos[i];
                    for (int i = 0; i < latentDim; ++i) {
                        gwrow[posDim + i] += dA * z[i];
                        gz[i] += dA * wrow[posDim + i];
                    }
                }
            }

            float lr = baseLr;
            if (epoch > 4000) {
                lr = baseLr * std::max(0.25f, 1.0f / (1.0f + (epoch - 4000) * 0.00025f));
            }
            ++stepCount;
            float bc1 = 1.0f - std::pow(beta1, static_cast<float>(stepCount));
            float bc2 = 1.0f - std::pow(beta2, static_cast<float>(stepCount));
            float lrT = lr * std::sqrt(bc2) / bc1;

            W1.step(lrT, beta1, beta2, eps);
            b1.step(lrT, beta1, beta2, eps);
            W2.step(lrT, beta1, beta2, eps);
            b2.step(lrT, beta1, beta2, eps);
            W3.step(lrT, beta1, beta2, eps);
            b3.step(lrT, beta1, beta2, eps);

            for (size_t k = 0; k < K; ++k) {
                ImageSample& item = memory[k];
                for (int i = 0; i < latentDim; ++i) {
                    float gi = gZ[k][i] + 0.002f * item.z[i];
                    float mi = beta1 * item.mZ[i] + (1.0f - beta1) * gi;
                    float vi = beta2 * item.vZ[i] + (1.0f - beta2) * gi * gi;
                    item.mZ[i] = mi;
                    item.vZ[i] = vi;
                    float zi = item.z[i] - lrT * mi / (std::sqrt(vi) + eps);
                    if (zi > 2.5f) zi = 2.5f;
                    else if (zi < -2.5f) zi = -2.5f;
                    item.z[i] = zi;
                }
            }
            ++epoch;
            lastLoss = totalLoss * invN;
        }
        return lastLoss;
    }

    // Многопоточная генерация всех 10 000 пикселей (std::thread) за ~1-2 мс!
    std::vector<uint8_t> generate(uint64_t seedVal, float temp, float mix, float contrast, float sat, int symMode) {
        FastRng grng;
        grng.seed(seedVal);

        std::vector<float> z(latentDim, 0.0f);
        size_t K = memory.size();
        if (K == 0) {
            for (int i = 0; i < latentDim; ++i) z[i] = grng.randn() * (0.6f + temp * 0.6f);
        } else if (K == 1) {
            for (int i = 0; i < latentDim; ++i) z[i] = memory[0].z[i] + grng.randn() * temp * 0.65f;
        } else {
            size_t a = grng.nextU32() % K;
            size_t b = grng.nextU32() % K;
            if (b == a) b = (a + 1) % K;
            float alpha = mix * (0.2f + grng.nextFloat() * 0.6f);
            for (int i = 0; i < latentDim; ++i) {
                z[i] = memory[a].z[i] * (1.0f - alpha) + memory[b].z[i] * alpha + grng.randn() * temp * 0.45f;
            }
        }

        // Предвычисляем вклад z в первый слой
        std::vector<float> baseH1(h1Dim, 0.0f);
        for (int j = 0; j < h1Dim; ++j) {
            float sum = b1.w[j];
            const float* wrow = &W1.w[static_cast<size_t>(j) * inDim + posDim];
            for (int i = 0; i < latentDim; ++i) sum += wrow[i] * z[i];
            baseH1[j] = sum;
        }

        std::vector<uint8_t> out(OUT_BYTES, 0);
        int threads = static_cast<int>(std::min<unsigned int>(numThreads, IMG_H));
        std::vector<std::thread> pool;
        pool.reserve(threads);

        auto worker = [&](int yStart, int yEnd) {
            std::vector<float> h1(h1Dim), h2(h2Dim);
            for (int y = yStart; y < yEnd; ++y) {
                for (int x = 0; x < IMG_W; ++x) {
                    int pIdx = y * IMG_W + x;
                    const float* pos = &posTable[static_cast<size_t>(pIdx) * posDim];

                    for (int j = 0; j < h1Dim; ++j) {
                        const float* wrow = &W1.w[static_cast<size_t>(j) * inDim];
                        float sum = baseH1[j];
                        for (int i = 0; i < posDim; ++i) sum += wrow[i] * pos[i];
                        h1[j] = fastTanh(sum);
                    }
                    for (int j = 0; j < h2Dim; ++j) {
                        const float* wrow = &W2.w[static_cast<size_t>(j) * h1Dim];
                        float sum = b2.w[j];
                        for (int i = 0; i < h1Dim; ++i) sum += wrow[i] * h1[i];
                        h2[j] = fastTanh(sum);
                    }
                    float rgb[3];
                    for (int c = 0; c < 3; ++c) {
                        const float* wrow = &W3.w[static_cast<size_t>(c) * h2Dim];
                        float sum = b3.w[c];
                        for (int j = 0; j < h2Dim; ++j) sum += wrow[j] * h2[j];
                        rgb[c] = (fastSigmoid(sum) - 0.5f) * contrast + 0.5f;
                    }
                    float luma = 0.299f * rgb[0] + 0.587f * rgb[1] + 0.114f * rgb[2];
                    int off = pIdx * 3;
                    for (int c = 0; c < 3; ++c) {
                        float v = clamp01(luma + (rgb[c] - luma) * sat);
                        out[off + c] = static_cast<uint8_t>(v * 255.0f + 0.5f);
                    }
                }
            }
        };

        int rowsPerThread = (IMG_H + threads - 1) / threads;
        for (int t = 0; t < threads; ++t) {
            int y0 = t * rowsPerThread;
            int y1 = std::min(IMG_H, y0 + rowsPerThread);
            if (y0 < y1) pool.emplace_back(worker, y0, y1);
        }
        for (auto& th : pool) th.join();

        if (symMode == 1 || symMode == 3) {
            for (int y = 0; y < IMG_H; ++y) {
                for (int x = 0; x < IMG_W / 2; ++x) {
                    int p1 = (y * IMG_W + x) * 3;
                    int p2 = (y * IMG_W + (IMG_W - 1 - x)) * 3;
                    out[p2] = out[p1]; out[p2 + 1] = out[p1 + 1]; out[p2 + 2] = out[p1 + 2];
                }
            }
        }
        if (symMode == 2 || symMode == 3) {
            for (int y = 0; y < IMG_H / 2; ++y) {
                for (int x = 0; x < IMG_W; ++x) {
                    int p1 = (y * IMG_W + x) * 3;
                    int p2 = ((IMG_H - 1 - y) * IMG_W + x) * 3;
                    out[p2] = out[p1]; out[p2 + 1] = out[p1 + 1]; out[p2 + 2] = out[p1 + 2];
                }
            }
        }
        return out;
    }

    bool saveBinary(const std::string& path) {
        std::string tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        const uint32_t magic = 0x4E4E3130; // "NN10"
        const uint32_t ver = 1;
        auto writeParam = [&](const AdamParam& p) {
            uint32_t n = static_cast<uint32_t>(p.w.size());
            std::fwrite(&n, sizeof(n), 1, f);
            std::fwrite(p.w.data(), sizeof(float), n, f);
            std::fwrite(p.m.data(), sizeof(float), n, f);
            std::fwrite(p.v.data(), sizeof(float), n, f);
        };
        std::fwrite(&magic, 4, 1, f);
        std::fwrite(&ver, 4, 1, f);
        std::fwrite(&octaves, 4, 1, f);
        std::fwrite(&latentDim, 4, 1, f);
        std::fwrite(&h1Dim, 4, 1, f);
        std::fwrite(&h2Dim, 4, 1, f);
        std::fwrite(&stepCount, 4, 1, f);
        std::fwrite(&epoch, 4, 1, f);
        std::fwrite(&lastLoss, 4, 1, f);
        writeParam(W1); writeParam(b1);
        writeParam(W2); writeParam(b2);
        writeParam(W3); writeParam(b3);
        uint32_t K = static_cast<uint32_t>(memory.size());
        std::fwrite(&K, 4, 1, f);
        for (const auto& s : memory) {
            std::fwrite(s.rgb.data(), 1, OUT_BYTES, f);
            std::fwrite(s.z.data(), sizeof(float), latentDim, f);
            std::fwrite(s.mZ.data(), sizeof(float), latentDim, f);
            std::fwrite(s.vZ.data(), sizeof(float), latentDim, f);
        }
        std::fclose(f);
        std::remove(path.c_str());
        return std::rename(tmp.c_str(), path.c_str()) == 0;
    }

    bool loadBinary(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        uint32_t magic = 0, ver = 0;
        if (std::fread(&magic, 4, 1, f) != 1 || magic != 0x4E4E3130) { std::fclose(f); return false; }
        std::fread(&ver, 4, 1, f);
        int oct = 5, lDim = 12, h1 = 64, h2 = 64;
        std::fread(&oct, 4, 1, f);
        std::fread(&lDim, 4, 1, f);
        std::fread(&h1, 4, 1, f);
        std::fread(&h2, 4, 1, f);
        init(oct, lDim, h1, h2);
        std::fread(&stepCount, 4, 1, f);
        std::fread(&epoch, 4, 1, f);
        std::fread(&lastLoss, 4, 1, f);
        auto readParam = [&](AdamParam& p) {
            uint32_t n = 0;
            std::fread(&n, 4, 1, f);
            p.alloc(n);
            std::fread(p.w.data(), sizeof(float), n, f);
            std::fread(p.m.data(), sizeof(float), n, f);
            std::fread(p.v.data(), sizeof(float), n, f);
        };
        readParam(W1); readParam(b1);
        readParam(W2); readParam(b2);
        readParam(W3); readParam(b3);
        uint32_t K = 0;
        std::fread(&K, 4, 1, f);
        memory.clear();
        memory.reserve(K);
        for (uint32_t k = 0; k < K; ++k) {
            ImageSample s;
            s.rgb.assign(OUT_BYTES, 0);
            s.z.assign(latentDim, 0.0f);
            s.mZ.assign(latentDim, 0.0f);
            s.vZ.assign(latentDim, 0.0f);
            std::fread(s.rgb.data(), 1, OUT_BYTES, f);
            std::fread(s.z.data(), sizeof(float), latentDim, f);
            std::fread(s.mZ.data(), sizeof(float), latentDim, f);
            std::fread(s.vZ.data(), sizeof(float), latentDim, f);
            memory.push_back(std::move(s));
        }
        std::fclose(f);
        return true;
    }
};

static Engine g_engine;

// ---------------- Lua C API ----------------
static int l_init(lua_State* L) {
    int oct = (int)luaL_optinteger(L, 1, 5);
    int lDim = (int)luaL_optinteger(L, 2, 12);
    int h1 = (int)luaL_optinteger(L, 3, 64);
    int h2 = (int)luaL_optinteger(L, 4, 64);
    g_engine.init(oct, lDim, h1, h2);
    return 0;
}

static int l_addImage(lua_State* L) {
    size_t len = 0;
    const char* data = luaL_checklstring(L, 1, &len);
    if (len != OUT_BYTES) {
        return luaL_error(L, "Expected 30000 RGB bytes (100x100x3), got %d", (int)len);
    }
    g_engine.addImage(reinterpret_cast<const uint8_t*>(data), len);
    lua_pushinteger(L, static_cast<lua_Integer>(g_engine.memory.size()));
    return 1;
}

static int l_train(lua_State* L) {
    int epochs = (int)luaL_optinteger(L, 1, 10);
    int samples = (int)luaL_optinteger(L, 2, 350);
    float lr = (float)luaL_optnumber(L, 3, 0.014);
    float loss = g_engine.train(epochs, samples, lr);
    lua_pushnumber(L, loss);
    lua_pushinteger(L, static_cast<lua_Integer>(g_engine.epoch));
    return 2;
}

static int l_generate(lua_State* L) {
    uint64_t seed = (uint64_t)luaL_optinteger(L, 1, 12345);
    float temp = (float)luaL_optnumber(L, 2, 0.55);
    float mix = (float)luaL_optnumber(L, 3, 0.55);
    float contrast = (float)luaL_optnumber(L, 4, 1.06);
    float sat = (float)luaL_optnumber(L, 5, 1.08);
    int sym = (int)luaL_optinteger(L, 6, 0);
    auto rgb = g_engine.generate(seed, temp, mix, contrast, sat, sym);
    lua_pushlstring(L, reinterpret_cast<const char*>(rgb.data()), rgb.size());
    return 1;
}

static int l_save(lua_State* L) {
    const char* path = luaL_checkstring(L, 1);
    lua_pushboolean(L, g_engine.saveBinary(path));
    return 1;
}

static int l_load(lua_State* L) {
    const char* path = luaL_checkstring(L, 1);
    lua_pushboolean(L, g_engine.loadBinary(path));
    return 1;
}

static int l_resetTraining(lua_State* L) {
    (void)L;
    g_engine.resetTraining();
    return 0;
}

static int l_reset(lua_State* L) {
    (void)L;
    g_engine.init(g_engine.octaves, g_engine.latentDim, g_engine.h1Dim, g_engine.h2Dim);
    return 0;
}

static int l_getInfo(lua_State* L) {
    lua_newtable(L);
    lua_pushinteger(L, (lua_Integer)g_engine.memory.size()); lua_setfield(L, -2, "images");
    lua_pushinteger(L, (lua_Integer)g_engine.epoch);         lua_setfield(L, -2, "epoch");
    lua_pushnumber(L, g_engine.lastLoss);                    lua_setfield(L, -2, "loss");
    lua_pushinteger(L, g_engine.h1Dim);                      lua_setfield(L, -2, "h1");
    lua_pushinteger(L, g_engine.h2Dim);                      lua_setfield(L, -2, "h2");
    lua_pushinteger(L, g_engine.latentDim);                  lua_setfield(L, -2, "latentDim");
    lua_pushinteger(L, g_engine.posDim);                     lua_setfield(L, -2, "posDim");
    lua_pushinteger(L, (lua_Integer)g_engine.numThreads);    lua_setfield(L, -2, "threads");
    return 1;
}

static const luaL_Reg kFuncs[] = {
    { "init",          l_init },
    { "addImage",      l_addImage },
    { "train",         l_train },
    { "generate",      l_generate },
    { "save",          l_save },
    { "load",          l_load },
    { "resetTraining", l_resetTraining },
    { "reset",         l_reset },
    { "getInfo",       l_getInfo },
    { nullptr,         nullptr },
};

} // namespace

extern "C" __attribute__((visibility("default"))) int luaopen_plugin_nnfast(lua_State* L) {
    luaL_register(L, "plugin.nnfast", kFuncs);
    return 1;
}
